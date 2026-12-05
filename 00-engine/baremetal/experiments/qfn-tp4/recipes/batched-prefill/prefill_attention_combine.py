"""Stage the four-rank draft attention exchange, combine programs and BF16 endpoints."""
import hashlib
import json
from pathlib import Path
import struct

HEAD_BYTES = 256 * 2
ROW = 6 * HEAD_BYTES
HEADER = struct.Struct("<6I")


def exchange_plan(tiles, case, length):
    by_position = {}
    for tile in tiles:
        rank, pos, rows = (tile[k] for k in ("rank", "position", "rows"))
        ranks = by_position.setdefault(pos, {})
        if not 0 <= rank < 4 or rank in ranks:
            raise ValueError(f"Duplicate or invalid rank at draft exchange position {pos}")
        ranks[rank] = rows, tile["partial_exchange"]
    result = bytearray()
    cursor = 0
    for pos, ranks in sorted(by_position.items()):
        if set(ranks) != set(range(4)) or len(set(ranks.values())) != 1:
            raise ValueError(f"Four ranks must exchange the same rows and precision at {pos}")
        rows, mode = ranks[0]
        offset = pos % 512
        if pos != cursor or not 1 <= rows <= min(512 - offset, length - pos):
            raise ValueError(f"Invalid draft attention chunk at {pos}")
        if mode not in ("fp16", "fp32"):
            raise ValueError(f"Unknown partial exchange precision {mode}")
        wire = 6 * (132 if mode == "fp16" else 258) * 4
        result.extend(struct.pack("<5I", case, pos - offset, offset, rows, wire))
        cursor += rows
    if cursor != length:
        raise ValueError("Incomplete four-rank attention exchange")
    return result


def install(build, programs, capture, stock, length):
    from check_prefill_attention_output import validate_output

    if stock.get("prefill_attention_output_errors"):
        raise ValueError("Stock attention output capture failed")
    recipe = Path(__file__).resolve().parents[1] / "mtp/prefill-combine-kernels.json"
    media = json.loads(recipe.read_bytes())
    if stock.get("library_sha256") != media["library_sha256"]:
        raise ValueError("Draft combine media and stock capture use different library builds")
    macros = []
    for name, pin in media["kernels"].items():
        code = (programs / f"bp_{name}.sass").read_bytes()
        if hashlib.sha256(code).hexdigest() != pin["sha256"]:
            raise ValueError(f"Wrong stock draft {name} kernel")
        (build / f"px_{name}.sass").write_bytes(code)
        macros.append(f"%define PX_{name.upper()}_REGS {pin['registers']}")
    plan, reads, refs = bytearray(), bytearray(), bytearray()
    for case in range(2):
        name = f"rank-{case}"
        report = stock["cases"][name]
        folder = capture / (name + "-prefill-attention-output")
        checked = validate_output(folder, report["prefill_attention_partials"])
        if checked != report.get("prefill_attention_output"):
            raise ValueError(f"Stock draft attention outputs changed for {name}")
        plan.extend(exchange_plan(checked["tiles"], case, length))
        pack_endpoints(case,folder,checked,"combined",70,ROW,reads,refs)
    (build / "px_kernel.inc").write_text("\n".join(macros) + "\n")
    (build / "px_plan.bin").write_bytes(plan)
    (build / "px_reads.bin").write_bytes(reads)
    path = build / "px_samples.ref"
    path.write_bytes(refs)
    return str(path.resolve()), hashlib.sha256(refs).hexdigest()


def pack_endpoints(case, folder, checked, field, depth, row_size, reads, refs):
    samples = []
    for tile in checked["tiles"]:
        rank, pos, rows = (tile[k] for k in ("rank", "position", "rows"))
        name = f"r{rank}-p{pos}-{field}"
        data = (folder / name).read_bytes()
        if len(data) != 2*row_size or hashlib.sha256(data).hexdigest() != checked["file_sha256"][name]:
            raise ValueError(f"Changed attention endpoint {folder.name}/{name}")
        for i, token in enumerate(sorted({pos, pos + rows - 1})):
            window = pos // 512 * 512
            descriptor = (case, window, rank, token, depth, row_size, (token-window)*row_size)
            samples.append((descriptor, data[i*row_size:(i+1)*row_size]))
    for descriptor, data in sorted(samples):
        _, _, rank, token, _, _, _ = descriptor
        reads.extend(struct.pack("<7I", *descriptor))
        refs.extend(HEADER.pack(case, token, depth, rank, 1, row_size) + data)


def projection_plan(case, tile):
    from projection_replay import GEMM, QUANT, ROWS_Q, geometry

    rank, pos, n = (tile[key] for key in ("rank","position","rows"))
    window = pos // 512 * 512
    cursor, prepare = 0, None
    lines = []
    for op in tile["launches"]:
        first, rows = op["first_row"], op["rows"]
        if first == -1:
            if prepare is not None or rows != 0 or op["kernel"] != QUANT:
                raise ValueError(f"Unsupported W8 preparation on rank {rank} at {pos}")
            prepare = op
            continue
        if first != cursor or not 1 <= rows <= n-cursor or pos-window+n > 512:
            raise ValueError(f"Invalid attention projection rows on rank {rank} at {pos}")
        if prepare is None and geometry(op, GEMM, [40,(rows+31)//32,1],128):
            kind = 1
        elif (rows >= 64 and prepare is not None and geometry(prepare,QUANT,[rows,1,1],96)
              and geometry(op,ROWS_Q,[(rows+127)//128,20,1],256,101376)):
            kind = 2
        else:
            raise ValueError(f"Unsupported attention projection {op['kernel']} on rank {rank} at {pos+first}")
        off = pos-window+first
        lines.append(f"    dd {case},{window},{rank},{rows},{kind},0\n"
                     f"    dq BP_X+{off*3072},PO_OUTPUT+{off*10240}\n")
        cursor += rows
        prepare = None
    if cursor != n or prepare is not None:
        raise ValueError("Incomplete attention projection trace")
    return "".join(lines)


def install_projection(build, weights, capture, stock):
    from verify_mtp_full_scores import weights_for

    # The combine stage has just authenticated both endpoints and the four-rank chunk layout.
    shards = weights_for(weights)
    lines, reads, refs = [], bytearray(), bytearray()
    for case in range(2):
        name = f"rank-{case}"
        checked = stock["cases"][name]["prefill_attention_output"]
        folder = capture / (name + "-prefill-attention-output")
        for tile in checked["tiles"]:
            lines.append(projection_plan(case,tile))
        pack_endpoints(case,folder,checked,"projected",71,10240,reads,refs)
    (build / "po_weights.bin").write_bytes(b"".join(shards))
    (build / "po_plan.inc").write_text("".join(lines))
    (build / "po_reads.bin").write_bytes(reads)
    path = build / "po_samples.ref"
    path.write_bytes(refs)
    return str(path.resolve()), hashlib.sha256(refs).hexdigest()


def _references(config, key, expected_depth, row_size, label, item):
    raw = Path(config[key+"_file"]).read_bytes()
    step = HEADER.size + row_size
    if (not raw or len(raw) % step or
            hashlib.sha256(raw).hexdigest() != config[key+"_sha256"]):
        raise ValueError(f"Invalid {label} reference")
    view = memoryview(raw)
    for start in range(0, len(raw), step):
        header = HEADER.unpack_from(view, start)
        case, token, depth, rank, rows, size = header
        if case >= 2 or depth != expected_depth or rank >= 4 or rows != 1 or size != row_size:
            raise ValueError(f"Invalid {label} endpoint geometry")
        yield header, label, item, view[start+HEADER.size:start+step]


def references(config):
    yield from _references(config, "attention_combine", 70, ROW, "combined attention", 2)


def projection_references(config):
    yield from _references(config, "attention_projection", 71, 10240, "attention output projection", 4)

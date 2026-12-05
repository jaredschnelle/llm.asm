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
        samples = []
        for tile in checked["tiles"]:
            rank, pos, rows = (tile[k] for k in ("rank", "position", "rows"))
            field = f"r{rank}-p{pos}-combined"
            data = (folder / field).read_bytes()
            if hashlib.sha256(data).hexdigest() != checked["file_sha256"][field]:
                raise ValueError(f"Changed BF16 endpoints at {name}/{field}")
            for i, token in enumerate(sorted({pos, pos + rows - 1})):
                window = pos // 512 * 512
                samples.append(((case, window, rank, token, 70, ROW, (token-window)*ROW),
                                data[i*ROW:(i+1)*ROW]))
        for descriptor, data in sorted(samples):
            _, _, rank, token, depth, size, _ = descriptor
            reads.extend(struct.pack("<7I", *descriptor))
            refs.extend(HEADER.pack(case, token, depth, rank, 1, size) + data)
    (build / "px_kernel.inc").write_text("\n".join(macros) + "\n")
    (build / "px_plan.bin").write_bytes(plan)
    (build / "px_reads.bin").write_bytes(reads)
    path = build / "px_samples.ref"
    path.write_bytes(refs)
    return str(path.resolve()), hashlib.sha256(refs).hexdigest()


def references(config):
    raw = Path(config["attention_combine_file"]).read_bytes()
    step = HEADER.size + ROW
    if (not raw or len(raw) % step or
            hashlib.sha256(raw).hexdigest() != config["attention_combine_sha256"]):
        raise ValueError("Invalid draft attention combine reference")
    view = memoryview(raw)
    for start in range(0, len(raw), step):
        header = HEADER.unpack_from(view, start)
        case, token, depth, rank, rows, size = header
        if case >= 2 or depth != 70 or rank >= 4 or rows != 1 or size != ROW:
            raise ValueError("Invalid BF16 attention endpoint geometry")
        yield header, "combined attention", 2, view[start+HEADER.size:start+step]

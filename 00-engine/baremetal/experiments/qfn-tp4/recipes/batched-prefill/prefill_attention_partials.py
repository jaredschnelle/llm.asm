"""Stage rank-local TC2 programs and the stock endpoint rows consumed by the verifier."""
import hashlib
import json
from pathlib import Path
import struct

ROW = 24 * 258 * 4
HEADER = struct.Struct("<6I")


def install(build, kernels, capture, stock):
    from check_prefill_attention_partials import validate_partials

    if stock.get("prefill_attention_partial_errors"):
        raise ValueError("Stock TC2 partial capture failed")
    recipe = Path(__file__).resolve().parents[1] / "mtp/prefill-attention-partials-check.json"
    pins = json.loads(recipe.read_bytes())["staged_sm86_kernels"]
    macros = []
    for source, precision, name in zip(kernels, ("fp16", "fp32"), ("half", "float"), strict=True):
        code = source.read_bytes()
        pin = pins[precision]
        if hashlib.sha256(code).hexdigest() != pin["sass_sha256"]:
            raise ValueError(f"Wrong {precision} staged TC2 program")
        (build / f"pa_{name}.sass").write_bytes(code)
        macros.append(f"%define PA_{name.upper()}_REGS {pin['registers']}")
        shared = pin["static_shared_bytes"] + pin["dispatch_dynamic_shared_bytes"] + 1024
        macros.append(f"%define PA_{name.upper()}_SMEM {shared}")
    (build / "pa_kernel.inc").write_text("\n".join(macros)+"\n")
    samples = []
    for case in range(2):
        name = f"rank-{case}"
        folder = capture / (name+"-prefill-attention-partials")
        observed = stock["cases"][name]
        checked = validate_partials(folder, observed["prefill_query_receive"], observed["layouts"])
        if checked != observed.get("prefill_attention_partials"):
            raise ValueError(f"Stock TC2 partials changed for {name}")
        for tile in checked["tiles"]:
            rank, pos, rows = (tile[k] for k in ("rank","position","rows"))
            field = f"r{rank}-p{pos}-partials"
            data = (folder / field).read_bytes()
            if hashlib.sha256(data).hexdigest() != checked["file_sha256"][field]:
                raise ValueError(f"Changed TC2 endpoint at {name}/{field}")
            for i, token in enumerate((pos, pos+rows-1)):
                window = pos//512*512
                samples.append(((case,window,rank,token,69,ROW,(token-window)*ROW),data[i*ROW:(i+1)*ROW]))
    reads, refs = bytearray(), bytearray()
    for descriptor, data in sorted(samples):
        case, _, rank, token, depth, size, _ = descriptor
        reads.extend(struct.pack("<7I", *descriptor))
        refs.extend(HEADER.pack(case,token,depth,rank,1,size)+data)
    (build/"pa_reads.bin").write_bytes(reads)
    path = build/"pa_samples.ref"
    path.write_bytes(refs)
    return str(path.resolve()), hashlib.sha256(refs).hexdigest()


class PartialRow:
    @staticmethod
    def describe(byte, actual, expected):
        word, lane = divmod(byte, 4)
        head, column = divmod(word, 258)
        field = ("score maximum" if column == 256 else "softmax sum" if column == 257
                 else f"value accumulator {column}")
        return f"head {head}, {field}, byte {lane}, expected 0x{expected:02x}, got 0x{actual:02x}"


def references(config):
    raw = Path(config["partial_file"]).read_bytes()
    if not raw or hashlib.sha256(raw).hexdigest()!=config["partial_sha256"] or len(raw)%(HEADER.size+ROW):
        raise ValueError("Invalid staged TC2 endpoint reference")
    view = memoryview(raw)
    for start in range(0,len(raw),HEADER.size+ROW):
        header = HEADER.unpack_from(view,start)
        case,token,depth,rank,rows,size = header
        if case>=2 or rank>=4 or depth!=69 or rows!=1 or size!=ROW:
            raise ValueError("Invalid staged TC2 endpoint geometry")
        offset = start+HEADER.size
        yield header,"TC2 partial",PartialRow,view[offset:offset+ROW]

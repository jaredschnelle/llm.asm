"""Pack four-rank post-expert reduction spans and observed residual endpoints."""
import hashlib
import struct
from pathlib import Path
from tempfile import TemporaryDirectory

from prefill_attention_combine import HEADER
from prefill_attention_residual import DMA_ROWS, RESIDUAL_BYTES, owner_spans
from prefill_ffn_replay import final_references


def install(build, capture, stock, length):
    from check_prefill_attention_residual import compile_reducer
    from check_prefill_expert_residual import validate

    plan, reads, refs = bytearray(), [], bytearray()
    if stock.get("prefill_expert_residual_errors"):
        raise ValueError("Stock expert residual capture failed")
    with TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        reducer = compile_reducer(scratch)
        for case in range(2):
            name = f"rank-{case}"
            state = stock["cases"][name]
            folder = capture/(name+"-prefill-expert-residual")
            verified = validate(folder, capture/(name+"-prefill-expert-partials"), state["prefill_expert_partials"],
                                capture/(name+"-prefill-ffn-mixer"), state["prefill_ffn_mixer"], length, reducer, scratch)
            if verified != state.get("prefill_expert_residual"):
                raise ValueError(f"Changed stock post-expert collective receipt for {name}")
            samples = []
            for unit in verified["units"]:
                for rank in range(4):
                    first, stop = owner_spans(unit, rank)
                    for pos in range(first, stop, DMA_ROWS):
                        plan.extend(struct.pack("<4I",case,rank,pos,min(DMA_ROWS,stop-pos)))
                    key = f"r{rank}-p{unit['position']}-after"
                    data = (folder/key).read_bytes()
                    if hashlib.sha256(data).hexdigest() != verified["file_sha256"][key]:
                        raise ValueError(f"Changed observed draft residual at {key}")
                    for i, token in enumerate((first, stop-1)):
                        samples.append((rank,token,data[i*RESIDUAL_BYTES:(i+1)*RESIDUAL_BYTES]))
            for rank,token,data in sorted(samples):
                reads.append(f"    dd {case},{rank},{token},88,{RESIDUAL_BYTES},0\n    dq PF_R+{token*RESIDUAL_BYTES}")
                refs.extend(HEADER.pack(case,token,88,rank,1,RESIDUAL_BYTES)+data)
    (build/"er_plan.bin").write_bytes(plan)
    (build/"er_reads.inc").write_text("\n".join(reads)+"\n")
    path = build/"er_samples.ref"
    path.write_bytes(refs)
    return str(path.resolve()), hashlib.sha256(refs).hexdigest()


def references(config):
    yield from final_references(config,"expert_residual",[(88,"residual",RESIDUAL_BYTES,4)],"draft expert")

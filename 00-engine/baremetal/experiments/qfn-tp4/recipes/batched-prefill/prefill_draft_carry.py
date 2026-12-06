"""Stage guest final-row replication and exact stock carry comparisons."""
import hashlib
import struct

from prefill_attention_combine import HEADER
from prefill_ffn_replay import final_references


def install(build, capture, stock, length):
    from check_prefill_draft_carry import ROW, validate
    from check_prefill_expert_residual import checked_file

    if stock.get("prefill_draft_carry_errors"):
        raise ValueError("Stock final draft carry validation failed")
    sources, reads, refs = [], [], bytearray()
    for case in range(2):
        name = f"rank-{case}"
        state = stock["cases"][name]
        handoff = state["prefill_handoff"]
        folder = capture/(name+"-prefill")
        verified = validate(capture/(name+"-prefill-expert-residual"),state["prefill_expert_residual"],
                            folder,handoff,length)
        if verified != state.get("prefill_draft_carry"):
            raise ValueError(f"Changed final draft carry receipt for {name}")
        owners = verified["producer_ranks"]
        sources.append(4 if len(owners)==4 else owners[0])
        for rank in range(4):
            token = length-1
            row = checked_file(folder,handoff,f"r{rank}-p{length}-chain-input")
            for depth, addr in ((89,f"PF_R+{token*ROW}"),(90,"EC_CARRY")):
                reads.append(f"    dd {case},{rank},{token},{depth},{ROW},0\n    dq {addr}")
                refs.extend(HEADER.pack(case,token,depth,rank,1,ROW)+row)
    (build/"ec_sources.bin").write_bytes(struct.pack("<2I",*sources))
    (build/"ec_reads.inc").write_text("\n".join(reads)+"\n")
    path = build/"ec_samples.ref"
    path.write_bytes(refs)
    return str(path.resolve()), hashlib.sha256(refs).hexdigest()


def references(config):
    yield from final_references(config,"draft_carry",[(89,"gathered row",40960,4),(90,"carry",40960,4)],"draft final")

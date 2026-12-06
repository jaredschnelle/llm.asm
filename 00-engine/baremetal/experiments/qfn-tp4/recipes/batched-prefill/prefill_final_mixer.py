"""Pack the single-row stock draft mixer and its observed BF16 head input."""
import hashlib
from pathlib import Path

from prefill_attention_combine import HEADER
from prefill_ffn_replay import final_references

PROGRAMS = {
    "hc_down.sass":"b24b892c52f169c42148d2d69ce42d8f5faac47aabe8d68f22d5c3ffaa62a194",
    "hc_mid.sass":"771196a1bc1eac3b80e1ae3c826bef56fb2281d5d83bc5da8b8a8c68d8ca0cb3",
    "hc_up.sass":"a7d34c19a75a798db90790ebd0a016f2736017a2cbc68ca6259dc2fdf07e2aa5",
}


def attention_macro(name):
    src=(Path(__file__).resolve().parent.parent/"mtp"/"attention_guest.inc").read_text()
    start=src.index("%macro "+name+" ")
    return src[start:src.index("%endmacro",start)+9]+"\n"


def install(build, capture, stock, media, length):
    from check_prefill_final_head import validate
    from check_prefill_expert_residual import checked_file
    from verify_mtp_head import draft_fields
    from verify_mtp_final import WEIGHTS, DRAFT_SHA

    if stock.get("prefill_final_head_errors"):
        raise ValueError("Stock final draft head capture failed")
    with draft_fields(media) as read:
        (build/"zm_weights.bin").write_bytes(read("mtp-final.bin",WEIGHTS,DRAFT_SHA))
    for name,pin in PROGRAMS.items():
        if hashlib.sha256((build/name).read_bytes()).hexdigest()!=pin:
            raise ValueError(f"Unexpected SM86 final mixer program {name}")
    # This is the same single-row kernel ABI used by the standalone MTP guest.
    (build/"zm_dispatch.inc").write_text(attention_macro("ma_mixer"))
    reads, refs = [], bytearray()
    for case in range(2):
        name=f"rank-{case}"
        state=stock["cases"][name]
        folder=capture/(name+"-prefill-final-head")
        verified=validate(folder,state["prefill_draft_carry"],state["prefill_handoff"],media)
        if verified!=state.get("prefill_final_head"):
            raise ValueError(f"Changed stock final head receipt for {name}")
        for rank in range(4):
            mixed=checked_file(folder,verified,f"r{rank}-mixed")
            reads.append(f"    dd {case},{rank},{length-1},91,{len(mixed)},0\n    dq ZM_X")
            refs.extend(HEADER.pack(case,length-1,91,rank,1,len(mixed))+mixed)
    (build/"zm_reads.inc").write_text("\n".join(reads)+"\n")
    path=build/"zm_samples.ref"
    path.write_bytes(refs)
    return str(path.resolve()),hashlib.sha256(refs).hexdigest()


def references(config):
    yield from final_references(config,"final_mixer",[(91,"BF16 head input",5120,2)],"draft mixer")

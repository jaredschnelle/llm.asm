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


ACCEPTED_FIELDS = ((207, "selected carry", 40960, 4),
                   (208, "final head x", 20480, 2),
                   (209, "final head xh", 20480, 2))


FOLLOWUP_FIELDS = ((242, "following carry", 40960, 4),
                   (243, "following final head x", 5120, 2),
                   (244, "following final head xh", 5120, 2))


def install_accepted(build, capture, stock, length, *, followup=False):
    import struct
    from verify_mtp_full_scores import source

    fields = FOLLOWUP_FIELDS if followup else ACCEPTED_FIELDS
    prefix = "p1-" if followup else "p0-"
    records = bytearray()
    for case in range(2):
        folder = capture/f"rank-{case}"
        hashes = stock["cases"][folder.name]["file_sha256"]
        for rank in range(4):
            def read(field, size):
                return source(folder, hashes, f"s0-r{rank}-{field}", size)
            selected, = struct.unpack("<i", read("accepted", 4))
            pos, = struct.unpack("<i", read(prefix+"pos", 4))
            if not 0 <= selected < 4 or pos != length+(selected+1 if followup else 0):
                raise ValueError(f"Invalid accepted row or position in {folder.name}, rank {rank}")
            final = read(prefix+"final", 40960 if followup else 4*40960)
            carry = read(prefix+"carry", 40960)
            expected = final if followup else final[selected*40960:(selected+1)*40960]
            if carry != expected or (followup and read("p2-input", 40960) != carry):
                raise ValueError(f"Draft carry disagrees with its residual or next input in {folder.name}, rank {rank}")
            size=5120 if followup else 20480
            values = (carry, read(prefix+"head-x", size), read(prefix+"head-xh", size))
            for (tag, _, size, _), value in zip(fields, values, strict=True):
                records.extend(HEADER.pack(case, length, tag, rank, 1, size))
                records.extend(value)
    path = build/("nx_final_mixer.ref" if followup else "ad_final_mixer.ref")
    path.write_bytes(records)
    return str(path.resolve()), hashlib.sha256(records).hexdigest()


def accepted_references(config):
    from prefill_ffn_replay import chained_rank_references
    yield from chained_rank_references(config, "accepted_final_mixer", ACCEPTED_FIELDS,
                                       "four-row draft final mixer", False)


def followup_references(config):
    from prefill_ffn_replay import chained_rank_references
    rows = chained_rank_references(config, "followup_final_mixer", FOLLOWUP_FIELDS,
                                   "following draft final mixer", False)
    for case in range(2):
        # Carry is published on all four ranks before the mixer dispatches.
        pending = [next(rows) for _ in range(4*len(FOLLOWUP_FIELDS))]
        yield from (item for item in pending if item[0][2]==242)
        yield from (item for item in pending if item[0][2]!=242)
    if next(rows,None) is not None:
        raise ValueError("Unexpected following final mixer records")

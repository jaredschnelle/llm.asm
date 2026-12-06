"""Stage the first selected gate row and the complete DN32 output of each rank."""
import hashlib
import json
from pathlib import Path

from prefill_attention_combine import HEADER
from prefill_ffn_replay import chained_rank_references

FIELDS=((123,"first gate",256,2),(124,"partial",10240,4))


def install(build,capture,stock,length,extent,*,second=False):
    from check_prefill_chain_experts import validate
    from check_prefill_expert_residual import checked_file
    pins=json.loads((Path(__file__).resolve().parents[1]/"mtp/expert-check.json").read_bytes())["kernels"]
    for kernel in ("experts_gu.sass","decode_dn32.sass"):
        if hashlib.sha256((build/kernel).read_bytes()).hexdigest()!=pins[kernel]["sha256"]:
            raise ValueError(f"Changed chained expert kernel {kernel}")
    if stock.get("prefill_chain_expert_errors"):
        raise ValueError("Failed stock chained expert capture")
    refs=bytearray()
    for case in range(2):
        name=f"rank-{case}"
        state=stock["cases"][name]
        folder=capture/(name+"-prefill-chain-experts")
        report=validate(folder,capture/(name+"-prefill-chain-router"),state["prefill_chain_router"],
                        capture/(name+"-prefill-chain-ffn"),state["prefill_chain_ffn"],extent)
        if report!=state.get("prefill_chain_experts") or report["positions"][0]!=length:
            raise ValueError("Changed chained expert receipt")
        for pos in report["positions"][:2 if second else 1]:
            for rank in range(4):
                prefix=f"r{rank}-p{pos}-"
                for (depth,_,size,_),field in zip(FIELDS,("gate","partial"),strict=True):
                    payload=checked_file(folder,report,prefix+field)[:size]
                    refs.extend(HEADER.pack(case,pos,depth,rank,1,size)+payload)
    path=build/"ce_samples.ref"
    path.write_bytes(refs)
    return str(path.resolve()),hashlib.sha256(refs).hexdigest()


def references(config):
    yield from chained_rank_references(config,"chain_experts",FIELDS,"chained short-row experts",
                                       config.get("second_chain_experts",False))


ACCEPTED_FIELDS = ((203, "first four-row gate", 4*256, 2),
                   (204, "four-row down partial", 4*10240, 4))


FOLLOWUP_FIELDS = ((238, "following first gate row", 256, 2),
                   (239, "following down partial", 10240, 4))


def install_accepted(build, capture, stock, length, *, followup=False):
    from verify_mtp_full_scores import source
    import struct

    rows = 1 if followup else 4
    fields = FOLLOWUP_FIELDS if followup else ACCEPTED_FIELDS
    records = bytearray()
    for case in range(2):
        name = f"rank-{case}"
        hashes = stock["cases"][name]["file_sha256"]
        for rank in range(4):
            position = length
            if followup:
                accepted, = struct.unpack("<i", source(capture/name, hashes, f"s0-r{rank}-accepted", 4))
                if not 0 <= accepted < 4:
                    raise ValueError("Invalid opening acceptance for following experts")
                position += accepted + 1
            prefix = f"s0-r{rank}-p{int(followup)}-"
            def read(field, size):
                return source(capture/name, hashes, prefix+field, size)
            count, = struct.unpack("<I", read("job-count", 4))
            if not 1 <= count <= 2*(10*rows+1) or struct.unpack("<I", read("pos", 4))[0] != position:
                raise ValueError("Draft expert count or position disagrees with the router")
            first_job = read("expert-act", count*rows*256)[:rows*256]
            partial = read("expert-part", rows*10240)
            for (tag, _, size, _), data in zip(fields, (first_job, partial), strict=True):
                records.extend(HEADER.pack(case, length, tag, rank, 1, size))
                records.extend(data)
    path = build/("nx_experts.ref" if followup else "ad_experts.ref")
    path.write_bytes(records)
    return str(path.resolve()), hashlib.sha256(records).hexdigest()


def accepted_references(config):
    yield from chained_rank_references(config, "accepted_experts", ACCEPTED_FIELDS,
                                       "four-row draft experts", False)


def followup_references(config):
    yield from chained_rank_references(config, "followup_experts", FOLLOWUP_FIELDS,
                                       "following draft experts", False)

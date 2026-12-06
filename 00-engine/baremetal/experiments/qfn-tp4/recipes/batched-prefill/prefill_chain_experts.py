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

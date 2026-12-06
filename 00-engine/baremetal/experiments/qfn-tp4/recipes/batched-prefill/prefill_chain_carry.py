"""Stage the stock carry observed both before the final mixer and after the draft call."""
import hashlib

from prefill_attention_combine import HEADER
from prefill_ffn_replay import chained_rank_references

FIELDS=((127,"carry",40960,4),)


def install(build,capture,stock,length,*,second=False):
    from check_prefill_chain_carry import validate
    from check_prefill_expert_residual import checked_file
    if stock.get("prefill_chain_carry_errors"):
        raise ValueError("Failed stock chained carry observation")
    refs=bytearray()
    for case in range(2):
        name=f"rank-{case}";state=stock["cases"][name]
        folder=capture/(name+"-prefill-chain-carry")
        report=validate(folder,capture/(name+"-prefill-chain-expert-residual"),state["prefill_chain_expert_residual"],
                        capture/(name+"-prefill"),state["prefill_handoff"])
        if report!=state.get("prefill_chain_carry") or report["positions"][0]!=length:
            raise ValueError("Changed chained carry receipt")
        for pos in range(length,length+1+int(second)):
            for rank in range(4):
                raw=checked_file(folder,report,f"r{rank}-p{pos}-carry")
                refs.extend(HEADER.pack(case,pos,127,rank,1,len(raw))+raw)
    path=build/"ck_samples.ref";path.write_bytes(refs)
    return str(path.resolve()),hashlib.sha256(refs).hexdigest()


def references(config):
    yield from chained_rank_references(config,"chain_carry",FIELDS,"chained draft carry",config.get("second_chain_final_mixer",False))

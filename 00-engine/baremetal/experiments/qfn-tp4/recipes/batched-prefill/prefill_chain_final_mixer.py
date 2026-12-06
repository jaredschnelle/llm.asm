"""Stage both precisions of each requested chained draft-head activation from the checked stock capture."""
import hashlib
from prefill_attention_combine import HEADER
from prefill_ffn_replay import chained_rank_references

FIELDS=((128,"x",5120,2),(129,"xh",5120,2))


def install(build,capture,stock,length,*,second=False):
    from check_prefill_chain_final_mixer import validate
    from check_prefill_expert_residual import checked_file
    if stock.get("prefill_chain_final_mixer_errors"):
        raise ValueError("Failed stock chained final mixer observation")
    refs=bytearray()
    for case in range(2):
        name=f"rank-{case}"
        state=stock["cases"][name]
        folder=capture/(name+"-prefill-chain-final-mixer")
        report=validate(folder,capture/(name+"-prefill-chain-carry"),state["prefill_chain_carry"])
        if report!=state.get("prefill_chain_final_mixer") or report["positions"][0]!=length:
            raise ValueError(f"Changed chained final mixer receipt for {name}")
        for pos in range(length,length+1+int(second)):
            for rank in range(4):
                for depth,field,size,_ in FIELDS:
                    data=checked_file(folder,report,f"r{rank}-p{pos}-{field}")
                    refs.extend(HEADER.pack(case,pos,depth,rank,1,size)+data)
    path=build/"cz_samples.ref"
    path.write_bytes(refs)
    return str(path.resolve()),hashlib.sha256(refs).hexdigest()


def references(config):
    yield from chained_rank_references(config,"chain_final_mixer",FIELDS,"chained final mixer",config.get("second_chain_final_mixer",False))

"""Install the independently replayed chained LL16 sum and residual samples."""
import hashlib
from prefill_attention_combine import HEADER
from prefill_ffn_replay import final_references

FIELDS=((117,"sum",10240,4),(118,"after",40960,4))


def install(build,capture,stock,length):
    from check_prefill_chain_residual import validate
    from check_prefill_expert_residual import checked_file
    if stock.get("prefill_chain_residual_errors"):
        raise ValueError("Stock chained reduction failed")
    refs=bytearray()
    for case in range(2):
        name=f"rank-{case}"
        state=stock["cases"][name]
        folder=capture/(name+"-prefill-chain-residual")
        report=validate(folder,capture/(name+"-prefill-chain-output"),capture/(name+"-prefill-chain-mixer"),
                        state["prefill_chain_output"],state["prefill_chain_mixer"])
        if state.get("prefill_chain_residual")!=report or report["rows"][0]["position"]!=length:
            raise ValueError("Changed chained reduction receipt")
        for rank in range(4):
            for depth,field,size,_ in FIELDS:
                raw=checked_file(folder,report,f"r{rank}-p{length}-{field}")
                refs.extend(HEADER.pack(case,length,depth,rank,1,size)+raw)
    path=build/"cr_samples.ref"
    path.write_bytes(refs)
    return str(path.resolve()),hashlib.sha256(refs).hexdigest()


def references(config):
    yield from final_references(config,"chain_residual",FIELDS,"chained attention reduction",positions=(config["ffn_length"],))

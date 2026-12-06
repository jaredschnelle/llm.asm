"""Install the FP32 shard observed before the first chained attention reduction."""
import hashlib

from prefill_attention_combine import HEADER
from prefill_ffn_replay import final_references

FIELDS=((116,"output",10240,4),)


def install(build,capture,stock,length):
    from check_prefill_chain_output import validate
    from check_prefill_expert_residual import checked_file
    if stock.get("prefill_chain_output_errors"):
        raise ValueError("Stock chained output projection failed")
    refs=bytearray()
    for case in range(2):
        name=f"rank-{case}"
        state=stock["cases"][name]
        folder=capture/(name+"-prefill-chain-output")
        report=validate(folder,capture/(name+"-prefill-chain-combine"),state["prefill_chain_combine"])
        if state.get("prefill_chain_output")!=report or report["rows"][0]["position"]!=length:
            raise ValueError("Changed chained W8 output receipt")
        for row in report["rows"][:4]:
            if row["block_threads"]!=160:
                raise ValueError("Chained guest W8 projection requires the observed five-warp stock launch")
            rank=row["rank"]
            raw=checked_file(folder,report,f"r{rank}-p{length}-output")
            refs.extend(HEADER.pack(case,length,116,rank,1,len(raw))+raw)
    path=build/"co_samples.ref"
    path.write_bytes(refs)
    return str(path.resolve()),hashlib.sha256(refs).hexdigest()


def references(config):
    yield from final_references(config,"chain_output",FIELDS,"chained W8 output",positions=(config["ffn_length"],))

"""Package the observations at the first draft attention mixer after prefill."""
import hashlib

from prefill_attention_combine import HEADER
from prefill_ffn_replay import final_references

FIELDS = ((96,"token",4,4),(97,"position",4,4),(98,"embedding",5120,2),(99,"carry",40960,4),
          (100,"en",5120,2),(101,"hn",20480,2),(102,"fe",10240,4),(103,"fh",40960,4),(104,"combined",40960,4))


def install(build,capture,stock,length,model):
    from check_prefill_chain_projection import validate
    from check_prefill_expert_residual import checked_file

    if stock.get("prefill_chain_projection_errors"):
        raise ValueError("Stock chained projection capture failed")
    data=bytearray()
    for case in range(2):
        name=f"rank-{case}"
        state=stock["cases"][name]
        folder=capture/(name+"-prefill-chain-projection")
        report=validate(folder,capture/(name+"-prefill"),state["prefill_handoff"],state["prefill_final_head"],model)
        if report!=state.get("prefill_chain_projection") or report["positions"][0]!=length:
            raise ValueError(f"Changed first chained projection receipt for {name}")
        for rank in range(4):
            for depth,field,size,_ in FIELDS:
                value=checked_file(folder,report,f"r{rank}-p{length}-{field}")
                data.extend(HEADER.pack(case,length,depth,rank,1,size)+value)
    path=build/"zc_samples.ref"
    path.write_bytes(data)
    return str(path.resolve()),hashlib.sha256(data).hexdigest()


def references(config):
    yield from final_references(config,"chain_projection",FIELDS,"chained draft projection",
                                positions=(config["ffn_length"],))

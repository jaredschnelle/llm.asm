"""Package the observations at the first draft attention mixer after prefill."""
import hashlib

from prefill_attention_combine import HEADER
from prefill_ffn_replay import final_references

FIELDS = ((96,"token",4,4),(97,"position",4,4),(98,"embedding",5120,2),(99,"carry",40960,4),
          (100,"en",5120,2),(101,"hn",20480,2),(102,"fe",10240,4),(103,"fh",40960,4),(104,"combined",40960,4))


def install(build,capture,stock,length,model,second=False):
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
        for pos in report["positions"][:2 if second else 1]:
            for rank in range(4):
                prefix=f"r{rank}-p{pos}-"
                if pos!=length:
                    for field,stage,upstream in (("token","draft-head","id"),("carry","carry","carry")):
                        previous=capture/(name+"-prefill-chain-"+stage)
                        receipt=state["prefill_chain_"+stage.replace("-","_")]
                        producer=checked_file(previous,receipt,f"r{rank}-p{length}-{upstream}")
                        if producer!=checked_file(folder,report,prefix+field):
                            raise ValueError(f"Second chained {field} differs from the first call on {name} rank {rank}")
                for depth,field,size,_ in FIELDS:
                    value=checked_file(folder,report,prefix+field)
                    data.extend(HEADER.pack(case,pos,depth,rank,1,size)+value)
    path=build/"zc_samples.ref"
    path.write_bytes(data)
    return str(path.resolve()),hashlib.sha256(data).hexdigest()


def head_positions(config):
    start=config["ffn_length"]
    return (start,start+1) if config.get("second_chain_heads") else (start,)


def references(config):
    yield from final_references(config,"chain_projection",FIELDS,"chained draft projection",
                                positions=head_positions(config))

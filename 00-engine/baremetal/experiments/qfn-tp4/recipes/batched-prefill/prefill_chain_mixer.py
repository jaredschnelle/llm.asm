"""Pack the first chained draft attention row observed at the stock QSA consumer."""
import hashlib

from prefill_attention_combine import HEADER
from prefill_ffn_replay import final_references

FIELDS = ((105,"injection",16,4),(106,"x",5120,2),(107,"xh",5120,2))


def install(build,capture,stock,length):
    from check_prefill_chain_mixer import validate
    from check_prefill_expert_residual import checked_file

    if stock.get("prefill_chain_mixer_errors"):
        raise ValueError("Stock chained attention mixer capture failed")
    data=bytearray()
    for case in range(2):
        name=f"rank-{case}"
        state=stock["cases"][name]
        folder=capture/(name+"-prefill-chain-mixer")
        report=validate(folder,capture/(name+"-prefill-chain-projection"),state["prefill_chain_projection"])
        if report!=state.get("prefill_chain_mixer") or report["positions"][0]!=length:
            raise ValueError(f"Changed first chained attention mixer receipt for {name}")
        for rank in range(4):
            for depth,field,size,_ in FIELDS:
                row=checked_file(folder,report,f"r{rank}-p{length}-{field}")
                data.extend(HEADER.pack(case,length,depth,rank,1,size)+row)
    path=build/"cm_samples.ref"
    path.write_bytes(data)
    return str(path.resolve()),hashlib.sha256(data).hexdigest()


def references(config):
    yield from final_references(config,"chain_mixer",FIELDS,"chained attention mixer",
                                positions=(config["ffn_length"],))

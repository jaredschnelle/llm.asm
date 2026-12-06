"""Install the directly observed six-head BF16 output for each chained attention combine."""
import hashlib
import json
from pathlib import Path

from prefill_attention_combine import HEADER
from prefill_ffn_replay import final_references

FIELDS=((115,"combined",3072,2),)


def install(build,capture,stock,length,second=False):
    from check_prefill_chain_combine import validate
    from check_prefill_expert_residual import checked_file
    pin=json.loads((Path(__file__).resolve().parents[1]/"mtp/score-check.json").read_bytes())
    if hashlib.sha256((build/"qs_combine.sass").read_bytes()).hexdigest()!=pin["kernels"]["qs_combine"]:
        raise ValueError("Unexpected chained combine kernel")
    if stock.get("prefill_chain_combine_errors"):
        raise ValueError("Stock chained combine capture failed")
    refs=bytearray()
    for case in range(2):
        name=f"rank-{case}";state=stock["cases"][name]
        folder=capture/(name+"-prefill-chain-combine")
        report=validate(folder,capture/(name+"-prefill-chain-score"),capture/(name+"-prefill-chain-heads"),
                        state["prefill_chain_score"],state["prefill_chain_heads"])
        if report!=state.get("prefill_chain_combine") or state["prefill_chain_heads"]["positions"]!=[length,length+1]:
            raise ValueError("Changed chained combine receipt")
        for pos in range(length,length+1+int(second)):
            for rank in range(4):
                data=checked_file(folder,report,f"r{rank}-p{pos}-combined")
                refs.extend(HEADER.pack(case,pos,115,rank,1,len(data))+data)
    path=build/"cb_samples.ref"
    path.write_bytes(refs)
    return str(path.resolve()),hashlib.sha256(refs).hexdigest()


def references(config):
    length=config["ffn_length"]
    positions=range(length,length+1+int(config.get("second_chain_combine",False)))
    rows=final_references(config,"chain_combine",FIELDS,"chained attention combine",positions=positions)
    for case in range(2):
        for pos in positions:
            for rank in range(4):
                item=next(rows,None)
                if item is None or item[0]!=(case,pos,115,rank,1,3072):
                    raise ValueError("Missing or out-of-order chained combine result")
                yield item
    if next(rows,None) is not None:
        raise ValueError("Unexpected trailing chained combine result")

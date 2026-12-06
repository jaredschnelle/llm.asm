"""Install the measured split geometry, score kernels and rank-local softmax references."""
import hashlib
import json
from pathlib import Path
import struct

from prefill_attention_combine import HEADER
from prefill_ffn_replay import final_references

FIELDS=((114,"partial",24768,4),)


def install(build,media,capture,stock,length,second=False):
    from check_prefill_chain_score import validate
    from check_prefill_expert_residual import checked_file
    from verify_mtp_dense_scores import tile_bounds
    from check_prefill_chain_receive import validate as receive
    pins=json.loads((Path(__file__).resolve().parents[1]/"mtp/full-score-kernels.json").read_bytes())
    macros=[]
    for name,pin in pins["kernels"].items():
        raw=(media/(name+".sass")).read_bytes()
        if len(raw)!=pin["code_bytes"] or hashlib.sha256(raw).hexdigest()!=pin["sha256"]:
            raise ValueError(f"Changed chained score program {name}")
        (build/(name+".sass")).write_bytes(raw)
        macros.extend((f"%define {name.upper()}_REGS {pin['registers']}",f"%define {name.upper()}_SHARED {pin['shared_bytes']}"))
    (build/"mtp_dense_launch.inc").write_text("\n".join(macros)+"\n")
    positions=range(length,length+1+int(second))
    plans={pos:bytearray() for pos in positions}
    refs=bytearray()
    if stock.get("prefill_chain_score_errors") or stock.get("prefill_chain_receive_errors"):
        raise ValueError("Stock chained attention capture failed")
    layouts=list(struct.iter_unpack("<4i",(build/"pp_layout.bin").read_bytes()))
    if len(layouts)!=8:raise ValueError("Expected two four-rank cache layouts")
    for case in range(2):
        name=f"rank-{case}"
        state=stock["cases"][name]
        folder=capture/(name+"-prefill-chain-score")
        queries=capture/(name+"-prefill-chain-receive")
        remote=receive(queries,capture/(name+"-prefill-chain-prepared"),state["prefill_chain_prepared"])
        report=validate(folder,queries,remote,state["layouts"])
        if (remote!=state.get("prefill_chain_receive") or report!=state.get("prefill_chain_score") or
                remote["positions"]!=[length,length+1]):
            raise ValueError("Changed stock chained attention receipt")
        for row_index,pos in enumerate(positions):
            rows=report["rows"][4*row_index:4*row_index+4]
            if [(r["position"],r["rank"]) for r in rows]!=[(pos,rank) for rank in range(4)]:
                raise ValueError(f"Stale or incomplete score plan at {name} token {pos}")
            for rank,row in enumerate(rows):
                *stripe,slots=layouts[case*4+rank]
                if row["consumer"]!=2 or list(state["layouts"][rank][:3])!=stripe:
                    raise ValueError(f"Dense decode requires k_qsa_dec and the measured cache stripe at {name} rank {rank}")
                splits=row["splits"]
                bounds=tile_bounds(stripe,pos,1,splits,slots)
                if struct.unpack_from("<i",bounds)[0]!=row["visible_keys"]:
                    raise ValueError(f"Causal key count differs from stock at {name} rank {rank} token {pos}")
                plans[pos].extend(struct.pack("<2I",splits,slots)+bounds)
                raw=checked_file(folder,report,f"r{rank}-p{pos}-partial")
                refs.extend(HEADER.pack(case,pos,114,rank,1,len(raw))+raw)
    (build/"cs_plan.bin").write_bytes(plans[length])
    if second:
        (build/"c2_score_plan.bin").write_bytes(plans[length+1])
    path=build/"cs_samples.ref"
    path.write_bytes(refs)
    return str(path.resolve()),hashlib.sha256(refs).hexdigest()


def references(config):
    from prefill_attention_partials import PartialRow
    length=config["ffn_length"]
    positions=range(length,length+1+int(config.get("second_chain_score",False)))
    rows=final_references(config,"chain_score",FIELDS,"chained attention score",positions=positions)
    for case in range(2):
        for pos in positions:
            for rank in range(4):
                item=next(rows,None)
                if item is None or item[0]!=(case,pos,114,rank,1,24768):
                    raise ValueError("Missing or out-of-order chained attention partial")
                yield item[0],item[1],PartialRow(),item[3]
    if next(rows,None) is not None:
        raise ValueError("Unexpected trailing chained attention partial")

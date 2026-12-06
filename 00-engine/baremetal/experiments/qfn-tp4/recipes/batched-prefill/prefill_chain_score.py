"""Install the measured split geometry, score kernels and first chained softmax reference."""
import hashlib
import json
from pathlib import Path
import struct

from prefill_attention_combine import HEADER
from prefill_ffn_replay import final_references

FIELDS=((114,"partial",24768,4),)


def install(build,media,capture,stock,length):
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
    plan,refs=bytearray(),bytearray()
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
        for rank,row in enumerate(report["rows"][:4]):
            stripe=layouts[case*4+rank][:3]
            slots=layouts[case*4+rank][3]
            if row["consumer"]!=2 or tuple(state["layouts"][rank][:3])!=stripe:
                raise ValueError(f"Dense decode score requires the matching k_qsa_dec kernel and cache stripe at {name} rank {rank}")
            splits=row["splits"]
            plan.extend(struct.pack("<2I",splits,slots)+tile_bounds(stripe,length,1,splits,slots))
            raw=checked_file(folder,report,f"r{rank}-p{length}-partial")
            refs.extend(HEADER.pack(case,length,114,rank,1,len(raw))+raw)
    (build/"cs_plan.bin").write_bytes(plan)
    path=build/"cs_samples.ref"
    path.write_bytes(refs)
    return str(path.resolve()),hashlib.sha256(refs).hexdigest()


def references(config):
    from prefill_attention_partials import PartialRow
    for header,name,_,data in final_references(config,"chain_score",FIELDS,"chained attention score",positions=(config["ffn_length"],)):
        yield header,name,PartialRow(),data

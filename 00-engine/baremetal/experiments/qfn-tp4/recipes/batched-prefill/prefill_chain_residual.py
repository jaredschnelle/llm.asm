"""Install the independently replayed chained LL16 sum and residual samples."""
import hashlib
from prefill_attention_combine import HEADER
from prefill_ffn_replay import chained_rank_references

FIELDS=((117,"sum",10240,4),(118,"after",40960,4))


EXPERT_FIELDS=((125,"sum",10240,4),(126,"after",40960,4))


def install(build,capture,stock,length,expert=False,*,second=False):
    from check_prefill_chain_residual import validate
    from check_prefill_expert_residual import checked_file
    key="prefill_chain_expert_residual" if expert else "prefill_chain_residual"
    producer,mixer=("experts","ffn") if expert else ("output","mixer")
    fields=EXPERT_FIELDS if expert else FIELDS
    if stock.get(key+"_errors"):
        raise ValueError("Stock chained reduction failed")
    refs=bytearray()
    for case in range(2):
        name=f"rank-{case}"
        state=stock["cases"][name]
        folder=capture/(name+"-"+key.replace("_","-"))
        report=validate(folder,capture/(name+"-prefill-chain-"+producer),capture/(name+"-prefill-chain-"+mixer),
                        state["prefill_chain_"+producer],state["prefill_chain_"+mixer],
                        previous=state["prefill_chain_residual"] if expert else None)
        if state.get(key)!=report or report["rows"][0]["position"]!=length:
            raise ValueError("Changed chained reduction receipt")
        for pos in range(length,length+1+int(second)):
            for rank in range(4):
                for depth,field,size,_ in fields:
                    raw=checked_file(folder,report,f"r{rank}-p{pos}-{field}")
                    refs.extend(HEADER.pack(case,pos,depth,rank,1,size)+raw)
    path=build/("cx_samples.ref" if expert else "cr_samples.ref")
    path.write_bytes(refs)
    return str(path.resolve()),hashlib.sha256(refs).hexdigest()


def references(config):
    yield from chained_rank_references(config,"chain_residual",FIELDS,"chained attention reduction",
                                       config.get("second_chain_residual",False))


def expert_references(config):
    yield from chained_rank_references(config,"chain_expert_residual",EXPERT_FIELDS,"chained expert reduction",
                                       config.get("second_chain_experts",False))


FOUR_ROW_FIELDS = ((197,"attention-sum",4*10240), (198,"ffn-residual",4*40960))


def install_accepted(build, capture, stock, length):
    import struct
    from verify_mtp_full_scores import source

    data=bytearray()
    for case in ("rank-0","rank-1"):
        hashes=stock["cases"][case]["file_sha256"]
        for rank in range(4):
            prefix=f"s0-r{rank}-p0-"
            if source(capture/case,hashes,prefix+"pos",4)!=struct.pack("<i",length):
                raise ValueError(f"Wrong opening residual position in {case}, rank {rank}")
            for _,field,size in FOUR_ROW_FIELDS:
                data.extend(source(capture/case,hashes,prefix+field,size))
    path=build/"ad_residual.ref"
    path.write_bytes(data)
    return str(path.resolve()),hashlib.sha256(data).hexdigest()


def accepted_references(config):
    from pathlib import Path

    data=Path(config["accepted_residual_file"]).read_bytes()
    if len(data)!=8*sum(size for _,_,size in FOUR_ROW_FIELDS) or hashlib.sha256(data).hexdigest()!=config["accepted_residual_sha256"]:
        raise ValueError("Invalid four-row draft residual reference")
    view=memoryview(data)
    offset=0
    for case in range(2):
        for rank in range(4):
            for tag,field,size in FOUR_ROW_FIELDS:
                yield (case,config["ffn_length"],tag,rank,1,size),"four-row draft "+field,4,view[offset:offset+size]
                offset+=size

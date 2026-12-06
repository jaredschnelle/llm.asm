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


FOLLOWUP_FIELDS = ((214,"tokens",4,4), (215,"pos",4,4), (216,"input",40960,4),
                   (217,"combined",40960,4), (218,"attention-inject",16,4),
                   (219,"attention-input",5120,2), (220,"qkv-projection",16384,4),
                   (221,"index-projection",2560,4))


def install_followup(build, capture, stock, length):
    import struct
    from verify_mtp_full_scores import source

    records=bytearray()
    for case in range(2):
        folder=capture/f"rank-{case}"
        hashes=stock["cases"][folder.name]["file_sha256"]
        values={}
        replicated={}
        for rank in range(4):
            def read(field, size):
                return source(folder, hashes, f"s0-r{rank}-{field}", size)
            accepted,=struct.unpack("<i",read("accepted",4))
            start,=struct.unpack("<i",read("p0-pos",4))
            if not 0<=accepted<4 or start!=length:
                raise ValueError("Unexpected target position or accepted count for chained projection")
            ids=read("p0-ids",16)
            row={name:read("p1-"+name,size) for _,name,size,_ in FOLLOWUP_FIELDS}
            if (row["tokens"]!=ids[accepted*4:accepted*4+4] or row["input"]!=read("p0-carry",40960)
                    or row["pos"]!=struct.pack("<i",start+accepted+1)):
                raise ValueError("The next draft row differs from its live token, carry or target position")
            for name,raw in row.items():
                if name in ("tokens","pos") and replicated.setdefault(name,raw)!=raw:
                    raise ValueError(f"Disagreement across ranks for the next draft {name}")
            values[rank]=row
        for group in (FOLLOWUP_FIELDS[:4],FOLLOWUP_FIELDS[4:]):
            for rank in range(4):
                for tag,name,size,_ in group:
                    records.extend(HEADER.pack(case,length,tag,rank,1,size))
                    records.extend(values[rank][name])
    path=build/"nx_projection.ref"
    path.write_bytes(records)
    return str(path.resolve()),hashlib.sha256(records).hexdigest()


def followup_references(config):
    pos=config["ffn_length"]
    rows=final_references(config,"followup_projection",FOLLOWUP_FIELDS,"post-acceptance single-row draft",positions=[pos])
    for case in range(2):
        for group in (FOLLOWUP_FIELDS[:4],FOLLOWUP_FIELDS[4:]):
            for rank in range(4):
                for tag,_,size,_ in group:
                    item=next(rows,None)
                    if item is None or item[0]!=(case,pos,tag,rank,1,size):
                        raise ValueError("Incomplete post-acceptance single-row draft references")
                    yield item
    if next(rows,None) is not None:
        raise ValueError("Extra post-acceptance single-row draft reference")

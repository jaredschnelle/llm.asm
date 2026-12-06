"""Compare one-row prepared queries, K/V and the persistent draft cache after its append."""
import hashlib

from prefill_attention_combine import HEADER
from prefill_cache_reference import PLANES,cache_references
from prefill_ffn_replay import final_references

FIELDS=((110,"prepared-q",6144,4),(111,"prepared-kv",4096,4),(112,"cache",1040,1))


def install(build,capture,stock,length,second=False):
    pos=length+int(second)
    from check_prefill_chain_prepared import validate
    from check_prefill_expert_residual import checked_file
    if stock.get("prefill_chain_prepared_errors"):
        raise ValueError("Stock chained preparation capture failed")
    data=bytearray()
    for case in range(2):
        name=f"rank-{case}"
        state=stock["cases"][name]
        folder=capture/(name+"-prefill-chain-prepared")
        report=validate(folder,capture/(name+"-prefill-chain-heads"),state["prefill_chain_heads"],state["layouts"])
        if report!=state.get("prefill_chain_prepared") or report["positions"][:1+int(second)]!=list(range(length,pos+1)):
            raise ValueError(f"Changed stock chained preparation receipt for {name}")
        owner=report["owners"][str(pos)]["rank"]
        for rank in range(4):
            for depth,field,size,_ in FIELDS:
                row=(bytes(size) if depth==112 and rank!=owner else
                     checked_file(folder,report,f"r{rank}-p{pos}-{field}"))
                data.extend(HEADER.pack(case,pos,depth,rank,1,size)+row)
    path=build/("c2p_samples.ref" if second else "cp_samples.ref")
    path.write_bytes(data)
    return str(path.resolve()),hashlib.sha256(data).hexdigest()


def references(config,second=False):
    length=config["ffn_length"]+int(second)
    key="second_prepared" if second else "chain_prepared"
    rows=final_references(config,key,FIELDS,"chained draft preparation",positions=(length,))
    if second:
        # The first append is already committed, including rows owned by other ranks.
        prefixes=(item for item in references(config) if item[0][2]==112)
    else:
        prefixes=cache_references(config)
    for cache_header,_,layout,prefix in prefixes:
        case,_,_,rank,_,_=cache_header
        if layout.length!=length:
            raise ValueError("Inconsistent chained cache prefix length")
        for depth,_,size,_ in FIELDS:
            item=next(rows,None)
            if item is None or item[0]!=(case,length,depth,rank,1,size):
                raise ValueError("Missing or out-of-order chained preparation reference")
            if depth!=112:
                yield item
                continue
            slot=layout.slot(length)
            row=item[3]
            if slot is None:
                if any(row):raise ValueError("Unexpected chained cache row for nonowner")
                cache=prefix
            else:
                if slot!=layout.count(length) or slot>=layout.capacity:
                    raise ValueError("Chained cache append falls outside the next free slot")
                cache=bytearray(prefix)
                base=offset=0
                for _,width in PLANES:
                    start=base+slot*width
                    cache[start:start+width]=row[offset:offset+width]
                    base+=width*layout.capacity
                    offset+=width
            yield (case,length,112,rank,1,len(cache)),item[1],layout._replace(length=length+1),memoryview(cache)
    if next(rows,None) is not None:
        raise ValueError("Trailing chained preparation references")


def exchange_references(config,second=False):
    """Assemble a receiver row from the four independently observed stock producers."""
    length=config["ffn_length"]+int(second)
    key="second_prepared" if second else "chain_prepared"
    rows=final_references(config,key,FIELDS,"chained draft preparation",positions=(length,))
    for case in range(2):
        slices=[]
        for owner in range(4):
            for depth,_,size,_ in FIELDS:
                item=next(rows,None)
                if item is None or item[0]!=(case,length,depth,owner,1,size):
                    raise ValueError("Missing or out-of-order chained query producer")
                if depth==110:
                    slices.append(item[3])
        query=b"".join(slices)
        for rank in range(4):
            yield (case,length,113,rank,1,len(query)),"chained query exchange",4,query
    if next(rows,None) is not None:
        raise ValueError("Trailing chained query producer")

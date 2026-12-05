"""Stage the stock draft router's observed input ownership, partitions and endpoints."""
import hashlib

from prefill_attention_combine import HEADER

FIELDS=((76,"x","PF_X",5120,2),(77,"logits","FR_LOGITS",2112,4),(78,"ids","FR_IDS",40,4),
        (79,"weights","FR_WEIGHTS",40,4),(80,"shared","FR_SHARED",4,4))
PINS={
    "bp_recast.sass":"5f43fe58c0b67c347b501a798116ddad2edb4a3c79f923d9350bf270616b951c",
    "bp_r8.sass":"4182d4b3a9d69f114e7bd8c58708aa77a47f7baaf0c8dc874683f3f8a5fa6f2e",
    "bp_router.sass":"2703edc49e937bf4129488030cfd002eaf441651788fe65802d3748504ca5c17",
    "bp_top.sass":"9790f998faaca0269c53bb0eee83bd0b06d6281bab7de6d59d0c9c260bb19e37",
    "bp_top_cb2.bin":"8191cd68605104a22123bf9c69bf764bd7afb3053626cdb1eec15185dc20f1d8",
}
WEIGHTS_SHA="66125ce6b9b3aa5fd48160b150179abf2ec5f148dcaac0de4445c15b8056e8f5"


def gather_plan(units,length):
    cursor=0
    for u in units:
        pos,n=u["position"],u["rows"]
        if pos!=cursor or not 12<=n<=length-pos:
            raise ValueError("Invalid draft FFN owner range")
        if u["own_rows"]:
            for rank in range(4):
                first,stop=pos+n*rank//4,pos+n*(rank+1)//4
                while first<stop:
                    count=min(512,stop-first)
                    yield rank,first,count
                    first+=count
            yield 4,pos,n
        cursor+=n
    if cursor!=length:
        raise ValueError("Incomplete draft FFN ownership")


def install(build,capture,stock,length,weights):
    import numpy as np
    from check_prefill_router import SAMPLE,validate

    raw=weights.read_bytes()
    if len(raw)!=1372800 or hashlib.sha256(raw).hexdigest()!=WEIGHTS_SHA:
        raise ValueError("Unexpected MTP router weights")
    for field,digest in PINS.items():
        if hashlib.sha256((build/field).read_bytes()).hexdigest()!=digest:
            raise ValueError(f"Unexpected router executable or constant in {field}")
    if stock.get("prefill_router_errors"):
        raise ValueError("Stock draft router capture failed")
    plan,spans,reads,refs=[],[],[],bytearray()
    for case in range(2):
        name=f"rank-{case}"
        report=stock["cases"][name]
        folder=capture/(name+"-prefill-router")
        checked=validate(folder,capture/(name+"-prefill-ffn-mixer"),report["prefill_ffn_mixer"],length)
        if checked!=report.get("prefill_router"):
            raise ValueError(f"Changed draft router receipt for {name}")
        for rank,first,count in gather_plan(report["prefill_attention_residual"]["units"],length):
            spans.append(f"    dd {case},{(length-1)//512*512},{rank},{first},{count}")
        samples=[]
        for part in checked["partitions"]:
            pos,n=part["position"],part["rows"]
            pointers=",".join(f"{base}+{pos*size}" for _,_,base,size,_ in FIELDS)
            plan.append(f"    dd {case},{n}\n    dq {pointers}")
            for rank in range(4):
                key=f"r{rank}-p{pos}-samples"
                data=(folder/key).read_bytes()
                if hashlib.sha256(data).hexdigest()!=checked["file_sha256"][key]:
                    raise ValueError(f"Changed router endpoints at {key}")
                for row,t in zip(np.frombuffer(data,SAMPLE),part["tokens"],strict=True):
                    for depth,field,base,size,_ in FIELDS:
                        samples.append((rank,t,depth,base,size,row[field].tobytes()))
        for rank,t,depth,base,size,data in sorted(samples):
            reads.append(f"    dd {case},{rank},{t},{depth},{size},0\n    dq {base}+{t*size}")
            refs.extend(HEADER.pack(case,t,depth,rank,1,size)+data)
    for key,lines in (("plan",plan),("spans",spans),("reads",reads)):
        (build/f"fr_{key}.inc").write_text("\n".join(lines)+"\n")
    (build/"fr_weights.bin").write_bytes(raw)
    path=build/"fr_samples.ref"
    path.write_bytes(refs)
    return str(path.resolve()),hashlib.sha256(refs).hexdigest()


def references(config):
    from prefill_ffn_replay import final_references
    yield from final_references(config,"router",[(d,field,size,item) for d,field,_,size,item in FIELDS],"draft router")

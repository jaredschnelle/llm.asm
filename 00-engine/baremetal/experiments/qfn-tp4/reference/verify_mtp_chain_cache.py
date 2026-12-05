"""Compare a selected draft cache append or overwrite with stock CUDA on one headless GPU."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from verify_mtp_cache import IQ, KV, POOL, QB, TAIL, compare_case, equal, kernel_receipt, norms, open_device, sha
from verify_mtp_residual import checked, same


def read_projections(opening, chain, projection):
    receipts = [json.loads(p.read_bytes()) for p in (opening,chain,projection)]
    base,selected,inputs = receipts
    same(selected["projection_sha256"],sha(projection),"selected projection provenance")
    same((selected["execution"],selected["logical_ranks"]),("stock CUDA",4),"selected attention source")
    same(inputs["execution"],"stock CUDA","selected projection source")
    same(selected["stock_cubin_sha256"],inputs["stock_cubin_sha256"],"selected stock module")
    first,following = {},{}
    for m in range(1,5):
        for rank in range(4):
            for name,size in (("qkv",16384),("index",2560)):
                file=f"MTP-r{rank}-{name}.f32"
                key=f"attention/rows-{m}/{file}"
                first[m,rank,name]=checked(Path(base["capture"])/key,size*m,base["output_sha256"][key])
                for row in range(m):
                    case=f"rows-{m}/selected-{row}/attention"
                    key=f"{case}/{file}"
                    following[m,row,rank,name]=checked(chain.parent/case/"rows-1"/file,size,selected["output_sha256"][key])
    return first, following


def compare_selections(first, following, evaluate, record_opening, record):
    # Each alternative starts at the same completed opening batch on this logical rank.
    for m in range(1,5):
        for rank in range(4):
            state=evaluate(rank,1094,m,first[m,rank,"qkv"],first[m,rank,"index"])
            record_opening(m,rank,state)
            for row in range(m):
                pos=1094+row+1
                after=evaluate(rank,pos,1,following[m,row,rank,"qkv"],following[m,row,rank,"index"],state)
                record(m,row,rank,pos,after)


def capture(args):
    sources={k:getattr(args,k) for k in ("opening","chain","projection","cache")}
    digests={k:sha(p) for k,p in sources.items()}
    first,following=read_projections(args.opening,args.chain,args.projection)
    cache=json.loads(args.cache.read_bytes())
    same(cache["input_receipt_sha256"],digests["opening"],"opening cache provenance")
    kernels=kernel_receipt(args.stock,args.cubin,args.guest)
    same(cache["kernels"],kernels,"opening cache kernels")
    norm=norms(args.model,args.media)
    same(hashlib.sha256(norm).hexdigest(),cache["norm_sha256"],"opening cache norms")
    if args.output.exists():
        raise FileExistsError(args.output)
    # Independently captured full opening state at the same position, layout and width.
    previous={}
    for r in range(4):
        for field,size in (("kv",KV),("tail",TAIL),("pool",POOL),("qb",4*QB),("iq",4*IQ)):
            key=f"pos-1094-rows-4/rank-{r}/{field}.bin"
            p=args.cache.parent/key
            previous[r,field]=checked(p,size)
            same(hashlib.sha256(previous[r,field]).hexdigest(),cache["output_sha256"][key],key)
    d=open_device(args,norm)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        out=Path(tmp)/"capture";out.mkdir()
        hashes={}
        def save(case,after):
            case.mkdir(parents=True)
            for field,data in after.items():
                path=case/(field+".bin")
                path.write_bytes(data)
                hashes[str(path.relative_to(out))]=hashlib.sha256(data).hexdigest()
        def record_opening(m,rank,state):
            if m==4:
                for field,data in state.items():
                    equal(data,previous[rank,field],f"opening rank {rank} {field}")
            save(out/f"rows-{m}/opening/rank-{rank}",state)
        def record(m,row,rank,pos,after):
            if pos!=1095+row:
                raise ValueError("Selected draft position disagrees with the accepted prefix")
            save(out/f"rows-{m}/selected-{row}/rank-{rank}",after)
        compare_selections(first,following,lambda *args:compare_case(d,*args),record_opening,record)
        same(len(hashes),280,"opening and selected cache field count")
        same({k:sha(p) for k,p in sources.items()},digests,"receipts changed during capture")
        result=dict(execution="stock and guest CUDA kernels on 8c4c",opening_position=1094,
                    cases_per_rank=10,logical_ranks=4,source_sha256=digests,kernels=kernels,
                    history="seeded before opening; opening writes retained for each selected row",
                    output_sha256=hashes,physical_uefi_comparison="pending")
        (out/"chain-cache.json").write_text(json.dumps(result,indent=2)+"\n")
        out.rename(args.output)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("opening","chain","projection","cache","output","model","media","stock","cubin","guest"):
        p.add_argument(key,type=Path)
    capture(p.parse_args())

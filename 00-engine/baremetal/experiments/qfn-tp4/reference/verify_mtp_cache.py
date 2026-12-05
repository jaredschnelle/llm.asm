"""Compare stock draft QSA cache preparation with the UEFI kernels on one headless GPU."""
import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory

import numpy as np

from build_mtp_media import NORMS
from pack_qfn_deltanet import Tensors
from prompt_schedule_reference import idle, sha

RECIPES = Path(__file__).resolve().parents[1] / "recipes"
sys.path.insert(0, str(RECIPES / "sparse-boundary"))
sys.path.insert(0, str(RECIPES / "mtp"))

ROWS = 516
QB = 28 * 256 * 4
IQ = 4 * 128 * 4
TAIL = 32 * 128 * 4
POOL = ROWS // 4 * 128 * 2
KV = ROWS * 1040
K = 0
V = ROWS * 512
KS = 2 * V
VS = KS + ROWS * 8
GUARD = bytes.fromhex("5ea7c1d0") * 4
CASES = [(0,m) for m in range(1,5)] + [(510,4),(1094,4),(2046,4)]


def owned(rank, pos):
    offset = pos % 2048 - rank * 512
    return pos // 2048 * 512 + offset if 0 <= offset < 512 else None


def equal(actual, expected, field):
    if actual != expected:
        first = next((i for i,(a,b) in enumerate(zip(actual,expected)) if a != b), min(len(actual),len(expected)))
        raise ValueError(f"{field} differs at byte {first}")


def norms(model, media):
    field = "MTP-qsa-norms.bf16"
    layout = json.loads((media/"draft-layout.json").read_bytes())
    entry = layout["fields"][field]
    with (media/"draft-weights.bin").open("rb") as f:
        f.seek((entry["sector"] - layout["base_sectors"])*512)
        data = f.read(entry["bytes"])
    if len(data)!=1536 or hashlib.sha256(data).hexdigest()!=entry["sha256"]:
        raise ValueError("Invalid draft attention normalization field")
    tensors = Tensors(model/"mtp-int4.safetensors")
    try:
        offset = 0
        for name,width in NORMS:
            vector=tensors.array("mtp.layers.0.self_attn."+name+".weight","BF16")
            if vector.shape!=(width,):
                raise ValueError(name)
            equal(data[offset:offset+2*width],vector.tobytes(),name)
            offset += 2*width
            del vector
    finally:
        tensors.data.close()
    return data


def encode_fp8(v):
    # November SM86 fast math folds division by 448 into a multiply by its FP32 reciprocal.
    if not np.isfinite(v).all():
        raise ValueError("Non-finite KV head")
    maximum = np.max(np.abs(v),axis=2)
    scale = np.where(maximum==0, np.float32(1), maximum*np.float32(1/448))
    grid = np.array([i/512 if i<8 else (1+(i%8)/8)*2**(i//8-7) for i in range(127)],dtype="<f4")
    scaled = v/scale[:,:,None]
    mag = np.abs(scaled)
    upper = np.minimum(np.searchsorted(grid,mag),126)
    lower = np.maximum(0,upper-1)
    up,down = grid[upper]-mag,mag-grid[lower]
    use_lower = (down<up) | ((down==up) & ((upper&1)==1))
    codes = np.where(use_lower,lower,upper).astype(np.uint8) | (np.signbit(v).astype(np.uint8)<<7)
    return codes,scale


def value_cache(proj):
    values=np.frombuffer(proj,dtype="<f4").reshape(-1,4096)[:,3584:].reshape(-1,2,256)
    return encode_fp8(values)


def update_tail(tail, index, pos):
    words=np.frombuffer(index,dtype="<u4").reshape(-1,640)[:,512:]
    rounded = (words + 0x7fff + ((words>>16)&1)) & np.uint32(0xffff0000)
    updated=bytearray(tail)
    for t,row in enumerate(rounded):
        offset=((pos+t)%32)*512
        updated[offset:offset+512]=row.tobytes()
    return bytes(updated)


def check_archive(trace):
    for layer in range(3,48,4):
        def field(rank,name):
            return (trace/f"L{layer:02}-r{rank}-qsa-{name}.bin").read_bytes()
        v,scales = value_cache(field(0,"proj"))
        equal(v.tobytes(),field(0,"v"),f"layer {layer} FP8 V")
        equal(scales.tobytes(),field(0,"vs"),f"layer {layer} V scales")
        for rank in range(4):
            expected=update_tail(bytes(TAIL),field(rank,"index"),0)
            equal(expected[:2048],field(rank,"index-tail"),f"layer {layer} rank {rank} index tail")
            equal(field(rank,"index-query"),field(0,"index-query"),f"layer {layer} replicated index query")
    return {"trunk_layers":12,"value_cache_bytes":12*2048,"value_scale_words":12*8,
            "index_tail_bytes":12*4*2048,"replicated_index_query_bytes_per_rank":12*8192}


def check_boundary(run):
    from check_sparse_boundary import verify
    records=verify(run)["snapshots"]
    for record in records:
        rank,visible,rows=(record[key] for key in ("rank","visible","rows"))
        def field(name):
            return (run/"trace"/f"v{visible}-r{rank}-{name}.bin").read_bytes()
        pos=visible-1
        local=owned(rank,pos)
        if local is not None:
            if local!=rows-1:
                raise ValueError("Stock trace cache owner disagrees with row layout")
            kv=field("kv")
            v,scale=value_cache(field("proj"))
            equal(kv[rows*512+local*512:rows*512+(local+1)*512],v.tobytes(),"boundary V")
            start=rows*(1024+8)+local*8
            equal(kv[start:start+8],scale.tobytes(),"boundary V scale")
        if visible==2052:
            before=(run/"trace"/f"v2051-r{rank}-tail.bin").read_bytes()
            equal(field("tail"),update_tail(before,field("index"),pos),"boundary index history")
    return {"positions":[2050,2051],"rank_snapshots":len(records),"appended_value_rows":2,
            "prior_index_ring_checked_on_ranks":4}


def initial(pos):
    # Cache contents that precede a boundary case are fixtures. The real projection rows supply every new key.
    ring=np.zeros((32,128),dtype="<f4") if pos==0 else (
        (np.arange(4096,dtype=np.int32).reshape(32,128)%113-56).astype("<f4")/64)
    return {"kv":b"\xff"*KV, "tail":ring.tobytes(), "pool":b"\xff"*POOL}


def check_writes(rank,pos,m,proj,index,before,after):
    v,scale=value_cache(proj)
    allowed={k:bytearray(vv) for k,vv in before.items()}
    for t in range(m):
        absolute=pos+t
        row=owned(rank,absolute)
        qb=np.frombuffer(after["qb"],dtype="<f4").reshape(m,28,256)[t]
        valid=np.zeros(28,dtype=bool)
        valid[rank*6:rank*6+6]=True
        valid[24:]=True
        if not np.isfinite(qb[valid]).all() or qb[~valid].tobytes()!=b"\xff"*(18*256*4):
            raise ValueError(f"Unexpected query or KV lanes on rank {rank}, position {absolute}")
        projection_v=proj[t*16384+3584*4:(t+1)*16384]
        equal(qb[26:].tobytes(),projection_v,"uncompressed value heads")
        if row is None:
            continue
        if row>=ROWS:
            raise ValueError("Case exceeds the compact cache")
        kc,ks=encode_fp8(qb[None,24:26,:])
        for base,stride in ((K,512),(V,512),(KS,8),(VS,8)):
            region=slice(base+row*stride,base+(row+1)*stride)
            value=after["kv"][region]
            if base==V:
                equal(value,v[t].tobytes(),"FP8 value cache")
            elif base==VS:
                equal(value,scale[t].tobytes(),"FP32 value scales")
            elif base==KS:
                equal(value,ks.tobytes(),"FP32 key scales")
            else:
                equal(value,kc.tobytes(),"FP8 key cache")
            allowed["kv"][region]=value
        if absolute%4==3:
            block=(row//4)*256
            pooled=after["pool"][block:block+256]
            if np.any((np.frombuffer(pooled,dtype="<u2")&0x7f80)==0x7f80):
                raise ValueError("Unwritten or non-finite pooled key")
            allowed["pool"][block:block+256]=pooled
    for name in ("kv","pool"):
        equal(after[name],bytes(allowed[name]),f"rank {rank} {name} outside owned rows")
    equal(after["tail"],update_tail(before["tail"],index,pos),f"rank {rank} index tail")
    if not np.isfinite(np.frombuffer(after["iq"],dtype="<f4")).all():
        raise ValueError("Non-finite index query")


def kernel_receipt(stock, native, guest):
    from build_projection_kernels import section_data

    if sha(stock)!="221759a4708a8acf34cba3fdcd93ac0b6ea440d93cabab6abbfdb397d69ce603":
        raise ValueError("Unexpected Chevron SM86 cubin")
    result={"stock_cubin":sha(stock),"candidate_cubin":sha(native)}
    for name in ("bs_prep","bs_index"):
        code=section_data(native,name)
        equal(code,(guest/"firmware/build"/(name+".sass")).read_bytes(),name)
        result[name]=hashlib.sha256(code).hexdigest()
    return result


def compare_case(d, rank, pos, m, proj, index, before=None):
    from verify_sparse_attention import plan
    from verify_boundary import U

    for key,data in (("proj",proj),("index",index),("pos",struct.pack("<i",pos))):
        d.put(key,data)
    def at(key,offset):
        return U(d.mem[key]+offset)
    seed=initial(pos) if before is None else {key:before[key] for key in ("kv","tail","pool")}
    if [len(seed[key]) for key in ("kv","tail","pool")] != [KV,TAIL,POOL]:
        raise ValueError("Invalid carried draft cache")
    output=dict(seed,qb=b"\xff"*(m*QB),iq=b"\xff"*(m*IQ))
    def launch(candidate):
        for key,data in output.items():
            d.put(key,data+GUARD)
        if candidate:
            for row in range(m):
                d.kernel("native-prep",(10,1),256,at("proj",row*16384),"norm",at("qb",row*QB),"kv",rank,pos+row)
                d.kernel("native-index",(1,1),128,at("index",row*2560),at("norm",1024),
                         at("iq",row*IQ),"tail","pool",rank,pos+row)
        else:
            d.kernel("stock-prep",(10,m),256,"proj",4096,"norm",at("norm",512),"pos","qb",
                     at("kv",K),at("kv",V),at("kv",KS),at("kv",VS),plan(rank),6,rank*6,
                     U(0),U(0),U(0),(U*5)())
            d.kernel("stock-index",(1,1),128,"index",640,at("norm",1024),at("norm",1280),
                     "pos","iq","tail","pool",plan(rank),m,U(0))
        state={}
        for key,value in output.items():
            raw=d.get(key,len(value)+len(GUARD))
            equal(raw[len(value):],GUARD,f"{key} end guard")
            state[key]=raw[:len(value)]
        return state
    stock=launch(False)
    check_writes(rank,pos,m,proj,index,seed,stock)
    replay=launch(True)
    for key in stock:
        equal(replay[key],stock[key],f"position {pos}, rows {m}, rank {rank}, {key}")
    return stock


def open_device(args,norm):
    from verify_boundary import Device, call

    idle()
    call("cuInit",0)
    d=Device("0000:81:00.0")
    d.load(args.stock,{"stock-prep":"k_qsa_prepE","stock-index":"k_idx_prepE"})
    d.load(args.cubin,{"native-prep":"bs_prep","native-index":"bs_index"})
    d.put("norm",norm)
    for key,size in (("proj",4*16384),("index",4*2560),("pos",4),("qb",4*QB),("iq",4*IQ),
                     ("tail",TAIL),("pool",POOL),("kv",KV)):
        d.alloc(key,size+len(GUARD))
    return d


def capture(args):
    kernels=kernel_receipt(args.stock,args.cubin,args.guest)
    norm=norms(args.model,args.media)
    receipt=json.loads(args.attention_receipt.read_bytes())
    reference=Path(receipt["capture"])
    if args.output.exists():
        raise FileExistsError(args.output)
    # Validate all input files before touching the headless GPU.
    inputs={}
    for rank in range(4):
        for m in range(1,5):
            for name,width in (("qkv",16384),("index",2560)):
                key=f"attention/rows-{m}/MTP-r{rank}-{name}.f32"
                raw=(reference/key).read_bytes()
                if len(raw)!=m*width or hashlib.sha256(raw).hexdigest()!=receipt["output_sha256"][key]:
                    raise ValueError(f"Changed stock projection {key}")
                inputs[rank,m,name]=raw
    d=open_device(args,norm)
    fields={}
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        out=Path(tmp)/"capture"; out.mkdir()
        for pos,m in CASES:
            for rank in range(4):
                state=compare_case(d,rank,pos,m,inputs[rank,m,"qkv"],inputs[rank,m,"index"])
                case=out/f"pos-{pos}-rows-{m}"/f"rank-{rank}"
                case.mkdir(parents=True)
                for name,raw in state.items():
                    file=case/(name+".bin")
                    file.write_bytes(raw)
                    fields[str(file.relative_to(out))]=hashlib.sha256(raw).hexdigest()
            print(f"Matched stock and guest cache preparation on all four logical ranks at {pos}, {m} rows",flush=True)
        result={"device":"0000:81:00.0","cases":CASES,"input_receipt_sha256":sha(args.attention_receipt),
                "norm_sha256":hashlib.sha256(norm).hexdigest(),"kernels":kernels,"output_sha256":fields,
                "nonzero_position_history":"seeded ring for cache-write tests","physical_uefi_validation":"pending"}
        (out/"cache.json").write_text(json.dumps(result,indent=2)+"\n")
        out.rename(args.output)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    audit=sub.add_parser("audit",help="Check actual archived trunk outputs, draft norms and guest kernel bytes without a GPU")
    audit.add_argument("trace",type=Path)
    audit.add_argument("boundary",type=Path,help="Stock trace spanning positions 2050 and 2051")
    run=sub.add_parser("capture",help="Compare stock and guest cache updates on headless 8c4c")
    run.add_argument("attention_receipt",type=Path)
    run.add_argument("output",type=Path)
    for p in (audit,run):
        for name in ("model","media","stock","cubin","guest"):
            p.add_argument(name,type=Path)
    args=parser.parse_args()
    if args.command=="audit":
        result=check_archive(args.trace)
        result["boundary"]=check_boundary(args.boundary)
        result["norm_sha256"]=hashlib.sha256(norms(args.model,args.media)).hexdigest()
        result["kernels"]=kernel_receipt(args.stock,args.cubin,args.guest)
        print(json.dumps(result,indent=2))
    else:
        capture(args)

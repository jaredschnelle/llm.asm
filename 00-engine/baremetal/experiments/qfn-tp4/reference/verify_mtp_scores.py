"""Check the first four causal draft attention rows against Chevron's SM86 decode and combine kernels."""
import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

import numpy as np

from verify_mtp_cache import GUARD, K, V, KS, VS, KV, QB, RECIPES, equal
from prompt_schedule_reference import idle, sha

PART = 24*258*4
COMBINED = 6*256*2
SHARED = 4*2*16*264*2 + 4*2*16*4
STRIPE = 512
RANKS = range(4)


def compact(raw):
    if len(raw)!=KV:
        raise ValueError("Wrong input cache capacity")
    return b"".join(raw[base:base+4*stride] for base,stride in ((K,512),(V,512),(KS,8),(VS,8)))


def check_owner_cache(data, m):
    if len(data)!=4160:
        raise ValueError("Wrong compact cache capacity")
    for offset in (0,2048):
        fp8=np.frombuffer(data,dtype="u1",offset=offset,count=m*512)
        if np.any((fp8&127)==127):
            raise ValueError("Non-finite FP8 on the opening cache owner")
    for offset in (4096,4128):
        scales=np.frombuffer(data,dtype="<f4",offset=offset,count=2*m)
        if not np.all(np.isfinite(scales)&(scales>0)):
            raise ValueError("Invalid opening cache scale")


def check_output_projection(device,rank,rows,reference,label):
    from verify_boundary import U
    initial=b"\xa5"*(4*10240)+GUARD
    device.put("output",initial)
    weight=device.mem[f"weight-{rank}"]
    device.kernel("oproject",(160,1),160,U(weight),U(weight+2560*1536),1536,"out",1536,"output",2560,rows)
    equal(device.get("output",len(initial)),reference+initial[rows*10240:],label)


def owner_queries(local, m):
    all_heads=np.empty((m,28,256),dtype="<f4")
    all_heads.fill(np.nan)
    slices=[]
    for rank,raw in enumerate(local):
        q=np.frombuffer(raw,dtype="<f4").reshape(m,28,256)[:,rank*6:(rank+1)*6,:]
        if not np.isfinite(q).all():
            raise ValueError(f"Non-finite query on rank {rank}")
        all_heads[:,rank*6:(rank+1)*6,:]=q
        slices.append(q.tobytes())
    return all_heads.tobytes(),slices


def archived(trace, layer):
    def read(rank,name):
        return (trace/f"L{layer:02}-r{rank}-qsa-{name}.bin").read_bytes()
    local=[]; kv=[]; proj=[]; parts=[]; combined=[]
    for rank in RANKS:
        q=np.full((4,28,256),0xffffffff,dtype="<u4").view("<f4")
        for t in range(4):
            q[t,rank*6:(rank+1)*6]=np.frombuffer(read(rank,f"q-row{t}"),"<f4").reshape(6,256)
        local.append(q.tobytes())
        kv.append(b"".join(read(rank,k) for k in ("k","v","ks","vs")) if rank==0 else b"\xff"*4160)
        proj.append(read(rank,"proj"))
        parts.append(read(rank,"softmax-part"))
        combined.append(read(rank,"combined"))
    return (local,kv,proj),(parts,combined)


def audit_layer(inputs,outputs):
    local,kv,proj=inputs
    partial,combined=outputs
    data=kv[0]
    check_owner_cache(data,4)
    def fragments(offset):
        u=np.frombuffer(data,dtype="u1",count=2048,offset=offset).astype("<u2")
        # The SM86 MMA helper shifts the FP8 bit pattern into an FP16 fragment and scales separately.
        return (((u&127)<<7)|((u&128)<<8)).view("<f2").astype("<f4").reshape(4,2,256)
    k,v=fragments(0),fragments(2048)
    ks,vs=(np.frombuffer(data,"<f4",count=8,offset=i).reshape(4,2)*256 for i in (4096,4128))
    owner=np.frombuffer(partial[0],"<f4").reshape(4,24,258)
    if not np.isfinite(owner).all():
        raise ValueError("Non-finite rank 0 attention partial")
    for raw in partial[1:]:
        empty=np.frombuffer(raw,"<f4").reshape(4,24,258)
        if np.any(empty[:,:,:256]!=0) or np.any(empty[:,:,256]!=-np.inf) or np.any(empty[:,:,257]!=0):
            raise ValueError("A non-owner contributed to opening attention")
    all_q,_=owner_queries(local,4)
    q=np.frombuffer(all_q,"<f4").reshape(4,28,256)
    maxima_error=mass_error=numerator_error=0.
    adjacent=0
    for rank in RANKS:
        head=rank//2
        owned=owner[:,rank*6:(rank+1)*6,:]
        for t in range(4):
            rounded=(q[t,rank*6:(rank+1)*6]/16).astype("<f2").astype("<f4")
            scores=(rounded@k[:t+1,head].T)*ks[:t+1,head]
            maxima=scores.max(axis=1)
            weights=np.exp(scores-maxima[:,None])
            mass=weights.sum(axis=1)
            numerator=(weights*vs[:t+1,head]).astype("<f2").astype("<f4")@v[:t+1,head]
            maxima_error=max(maxima_error,float(np.max(np.abs(maxima-owned[t,:,256]))))
            mass_error=max(mass_error,float(np.max(np.abs(mass-owned[t,:,257]))))
            err=np.abs(numerator-owned[t,:,:256])/np.maximum(1,np.abs(owned[t,:,:256]))
            numerator_error=max(numerator_error,float(err.max()))
            if t==0 and not np.array_equal(numerator,owned[t,:,:256]):
                raise ValueError("Single-key attention numerator differs")
        gates=np.frombuffer(proj[rank],"<f4").reshape(4,4096)[:,1536:3072].reshape(4,6,256)
        y=owned[:,:,:256]/owned[:,:,257,None]*(np.float32(1)/(np.float32(1)+np.exp(-gates)))
        u=y.view("<u4")
        rounded=((u+0x7fff+((u>>16)&1))>>16).astype("<i4")
        expected=np.frombuffer(combined[rank],"<u2").reshape(4,6,256).astype("<i4")
        distances=np.abs(rounded-expected)
        if np.max(distances)>1:
            raise ValueError("Combined BF16 output differs by more than one representable step")
        adjacent+=int(np.count_nonzero(distances))
    if max(maxima_error,mass_error,numerator_error)>0.00005:
        raise ValueError("Archived causal scores exceed the CPU replay tolerance")
    return maxima_error,mass_error,numerator_error,adjacent


def audit(trace):
    results=[audit_layer(*archived(trace,layer)) for layer in range(3,48,4)]
    return dict(trunk_layers=12,causal_head_rows=12*24*4,combined_bf16_words=12*4*4*1536,
                max_score_absolute_error=max(r[0] for r in results),
                max_softmax_mass_absolute_error=max(r[1] for r in results),
                max_numerator_error_scaled_by_max_one_or_abs_reference=max(r[2] for r in results),
                combined_bf16_adjacent=sum(r[3] for r in results))


class OpeningReplay:
    def __init__(self, device, cache_bytes=4160):
        self.d=device
        self.cache_bytes=cache_bytes
        # The original kernel reads slot 1 for sequence 1, using a 512-row stride between senders.
        self.d.alloc("inbox",2*4*STRIPE*6*258*4)
        self.d.alloc("control",40)
        for name,size in (("q",4*QB),("full-q",4*QB),("kv",cache_bytes),("proj",4*16384),
                          ("splits",8*(4*PART+len(GUARD))),("partials",4*4*PART),
                          ("part",4*PART+len(GUARD)),("out",4*COMBINED+len(GUARD))):
            self.d.alloc(name,size)
        self.d.put("pos",struct.pack("<i",0))

    def inbox(self, stripes, width):
        # Populate one local CUDA allocation with the sender rows consumed by stock decode.
        for rank,raw in enumerate(stripes):
            if len(raw)%width or not 1<=len(raw)//width<=4:
                raise ValueError("Unexpected sender stripe")
            self.d.put("inbox",raw,(4+rank)*STRIPE*width)
        ctrl=self.d.mem["control"]
        self.d.put("control",struct.pack("<10I",1,1,1,1,0,0,0,0,0,0))
        return (ctypes.c_uint64*11)(*([self.d.mem["inbox"]]*4),*([ctrl]*4),ctrl+16,ctrl+20,ctrl+24)

    def check_exchange(self):
        equal(self.d.get("control",8,16),struct.pack("<II",1,0),"completed stock exchange sequence")

    def stock_partial(self,query,cache,owners,m,splits,layout):
        from verify_boundary import U
        d=self.d
        slots,remainder=divmod(len(cache),1040)
        if (remainder or slots<1 or len(cache)>self.cache_bytes or not 1<=m<=4 or
                not 1<=splits<=8 or len(query)!=m*QB):
            raise ValueError("Invalid cache or decode launch shape")
        split_stride=4*PART+len(GUARD)
        pointers=[d.mem["splits"]+i*split_stride for i in range(splits)]
        dst=(U*8)(*pointers)
        d.put("q",query); d.put("kv",cache)
        exchange=self.inbox(owners,6*256*4)
        for i in range(splits):
            d.put("splits",b"\xff"*(m*PART)+GUARD,i*split_stride)
        base=d.mem["kv"]
        planes=[U(base+slots*offset) for offset in (0,512,1024,1032)]
        d.kernel("decode",(2,m,splits),128,"q",*planes,"pos",dst,layout,exchange,
                 U(0),U(0),640,U(0),U(0),ctypes.c_bool(False),(U*5)(),U(0),shared=SHARED)
        self.check_exchange()
        if splits>1:
            d.kernel("merge",(24,m),256,dst,splits)
        for i in range(splits):
            equal(d.get("splits",len(GUARD),i*split_stride+m*PART),GUARD,"stock split guard")
        return d.get("splits",m*PART)

    def stock_combined(self,partials,projection,m,rank,layout):
        d=self.d
        d.put("proj",projection)
        stripes=[np.frombuffer(raw,"<f4").reshape(m,24,258)[:,rank*6:(rank+1)*6,:].tobytes()
                 for raw in partials]
        exchange=self.inbox(stripes,6*258*4)
        d.put("part",partials[rank])
        d.put("out",b"\xff"*(m*COMBINED)+GUARD)
        d.kernel("combine",(6,m),256,"part",m,"proj",4096,"out",1536,exchange,layout,6*256)
        self.check_exchange()
        stock=d.get("out",m*COMBINED+len(GUARD))
        equal(stock[-len(GUARD):],GUARD,"stock combine guard")
        return stock

    def run(self, inputs, m):
        from verify_sparse_attention import plan
        d=self.d
        q,kv,proj=inputs
        check_owner_cache(kv[0],m)
        full,owners=owner_queries(q,m)
        d.put("full-q",full)
        expected=[]; candidate=[]
        for rank in RANKS:
            if len(kv[rank])!=4160:
                raise ValueError("Opening KV buffer must have four cache slots")
            stock=self.stock_partial(q[rank],kv[rank],owners,m,8,plan(rank))
            d.put("part",b"\xff"*(m*PART)+GUARD)
            d.kernel("attention",(2,m),32,"full-q","kv","part",rank)
            actual=d.get("part",m*PART+len(GUARD))
            equal(actual,stock+GUARD,f"rank {rank} opening softmax partial and guard")
            values=np.frombuffer(stock,"<f4").reshape(m,24,258)
            if rank==0:
                mass=values[:,:,257]
                if not np.isfinite(values).all() or np.any(mass<1) or np.any(mass>np.arange(1,m+1)[:,None]+1e-6):
                    raise ValueError("Invalid causal mass on owning rank")
            elif np.any(values[:,:,:256]!=0) or np.any(values[:,:,256]!=-np.inf) or np.any(values[:,:,257]!=0):
                raise ValueError("Unexpected non-owner opening partial")
            expected.append(stock);candidate.append(actual[:-len(GUARD)])
        # Guest combine uses fixed four-row rank slots even for a short logical batch.
        d.put("partials",b"\xff"*(4*4*PART))
        for rank,raw in enumerate(candidate):
            d.put("partials",raw,rank*4*PART)
        combined=[]
        for rank in RANKS:
            stock=self.stock_combined(expected,proj[rank],m,rank,plan(rank))
            d.put("out",b"\xa5"*(m*COMBINED)+GUARD)
            d.kernel("guest-combine",(6,m),256,"partials","proj","out",rank)
            equal(d.get("out",m*COMBINED+len(GUARD)),stock,f"rank {rank} opening gated BF16 output")
            words=np.frombuffer(stock[:-len(GUARD)],dtype="<u2")
            if np.any((words&0x7f80)==0x7f80):
                raise ValueError("Non-finite combined output")
            combined.append(stock[:-len(GUARD)])
        return expected,combined


def kernels(stock,native,guest):
    from build_projection_kernels import section_data
    pinned=json.loads((RECIPES/"mtp/cache-prep-check.json").read_bytes())["kernels"]["stock_cubin"]
    if sha(stock)!=pinned:
        raise ValueError("Unexpected stock CUDA binary")
    result={"stock":pinned,"candidate":sha(native)}
    for name in ("qs_attention","qs_combine"):
        file=guest/"firmware/build"/(name+".sass")
        equal(section_data(native,name),file.read_bytes(),name)
        result[name]=sha(file)
    return result


def draft_inputs(cache_path, attention_path):
    cache=json.loads(cache_path.read_bytes())
    attention=json.loads(attention_path.read_bytes())
    if cache["input_receipt_sha256"]!=sha(attention_path):
        raise ValueError("Draft cache and projections came from different captures")
    def read(root,receipt,key,size):
        raw=(root/key).read_bytes()
        if len(raw)!=size or hashlib.sha256(raw).hexdigest()!=receipt["output_sha256"][key]:
            raise ValueError(f"Changed input {key}")
        return raw
    inputs={}
    for m in range(1,5):
        q=[]; kv=[]; proj=[]
        for rank in RANKS:
            prefix=f"pos-0-rows-{m}/rank-{rank}/"
            q.append(read(cache_path.parent,cache,prefix+"qb.bin",m*QB))
            kv.append(compact(read(cache_path.parent,cache,prefix+"kv.bin",KV)))
            proj.append(read(Path(attention["capture"]),attention,f"attention/rows-{m}/MTP-r{rank}-qkv.f32",m*16384))
        inputs[m]=(q,kv,proj)
    return inputs


def capture(a):
    from verify_boundary import Device, call
    code=kernels(a.stock,a.cubin,a.guest)
    inputs=draft_inputs(a.cache_receipt,a.attention_receipt)
    archive,original=archived(a.trace,47)
    if a.output.exists():
        raise FileExistsError(a.output)
    idle()
    call("cuInit",0)
    d=Device("0000:81:00.0")
    d.load(a.stock,{"decode":"k_qsa_decE","merge":"k_attn_mergeE","combine":"k_qsa_comb2E"})
    d.load(a.cubin,{"attention":"qs_attention","guest-combine":"qs_combine"})
    call("cuFuncSetAttribute",d.ops["decode"],8,SHARED)
    replay=OpeningReplay(d)
    control=replay.run(archive,4)
    for actual,observed in zip(control,original,strict=True):
        for rank in RANKS:
            equal(actual[rank],observed[rank],f"rank {rank} archived layer 47")
    outputs={}
    with TemporaryDirectory(dir=a.output.parent) as tmp:
        out=Path(tmp)/"capture"; out.mkdir()
        for m,case in inputs.items():
            partial,combined=replay.run(case,m)
            dest=out/f"rows-{m}";dest.mkdir()
            for rank in RANKS:
                for name,raw in (("part.f32",partial[rank]),("combined.bf16",combined[rank])):
                    path=dest/f"r{rank}-{name}"
                    path.write_bytes(raw);outputs[str(path.relative_to(out))]=sha(path)
            print(f"{m} opening draft rows: all four logical ranks matched Chevron bit for bit",flush=True)
        record=dict(cache_receipt_sha256=sha(a.cache_receipt),attention_receipt_sha256=sha(a.attention_receipt),
                    kernels=code,output_sha256=outputs,device="0000:81:00.0",positions=[0,1,2,3],
                    archived_layer_47="matched",physical_uefi_validation="pending")
        (out/"scores.json").write_text(json.dumps(record,indent=2)+"\n")
        out.rename(a.output)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    cpu=sub.add_parser("audit",help="Compare archived trunk arithmetic on CPU")
    gpu=sub.add_parser("capture",help="Replay stock and guest draft kernels on 8c4c")
    for cmd in (cpu,gpu):
        for name in ("trace","stock","cubin","guest"):
            cmd.add_argument(name,type=Path)
    for name in ("cache_receipt","attention_receipt","output"):
        gpu.add_argument(name,type=Path)
    a=parser.parse_args()
    if a.command=="audit":
        print(json.dumps(dict(arithmetic=audit(a.trace),kernels=kernels(a.stock,a.cubin,a.guest)),indent=2))
    else:
        capture(a)

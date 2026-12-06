"""Check Chevron's short-row fused draft expert router and capture its rank-local jobs."""
import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory

import numpy as np

from prompt_schedule_reference import idle, sha
from verify_mtp_residual import checked, same

RECIPES=Path(__file__).resolve().parents[1]/"recipes"
sys.path[:0]=[str(RECIPES/"mtp"),str(RECIPES/"sparse-boundary")]
H,N,EXPERTS,TOP,GROUPS=2560,528,512,10,5
GROUP_BYTES=506880
MAX_JOBS=GROUPS*(4*TOP+1)
STRIDE=32
RANKS=range(4)
SIZES={"logits.f32":N*4,"ids.i32":TOP*4,"weights.f32":TOP*4,"shared.f32":4}
SYMBOL="_ZN5flash9k_route_fEPK5uint4PK13__nv_bfloat16S5_iPfPjS6_PiS6_S6_S8_PKiPKcNS_7ColdTabEiPNS_6MoeJobES6_S8_S7_"
POISON=b"\xa5"


def bf16(raw):
    return (np.frombuffer(raw,"<u2").astype("<u4")<<16).view("<f4")


def unpack_w8_tiles(quant, scale, width):
    """Recover signed coefficients and BF16 block scales from stock W8 tiles."""
    if width<=0 or width%128:
        raise ValueError("W8 input width must be a positive multiple of 128")
    groups=width//128
    rows=len(quant)//width
    if rows%16 or len(quant)!=rows*width or len(scale)!=rows*groups*2:
        raise ValueError("Invalid W8 tile extents")
    q=np.frombuffer(quant,dtype=np.int8).reshape(rows//16,width//32,8,4,2,2,2,2)
    q=q.transpose(0,6,2,1,4,5,3,7).reshape(rows,groups,128)
    scales=bf16(scale).reshape(rows//16,groups,16).transpose(0,2,1).reshape(rows,groups)
    return q,scales


def cpu_w8_block(quant, scale, source, warps):
    """Replay complete 16-row W8 tiles with the chosen number of equal K splits."""
    q,scales=unpack_w8_tiles(quant,scale,H)
    groups=q.shape[1]
    if warps<1 or groups%warps:
        raise ValueError("Invalid W8 warp count")
    q=q.astype("<f4")
    x=bf16(source).astype("<f2").astype("<f4").reshape(-1,groups,128)
    dots=np.einsum("egi,tgi->teg",q,x,dtype="<f4",optimize=False)
    step=groups//warps
    splits=[]
    for first in range(0,groups,step):
        acc=np.zeros(dots.shape[:2],dtype="<f4")
        for k in range(first,first+step):
            acc=(dots[:,:,k].astype("<f8")*scales[:,k]+acc).astype("<f4")
        splits.append(acc)
    return sum(splits[1:],splits[0])


def cpu_logits(packed,source):
    """Replay the router's five-warp W8 projection."""
    logits=cpu_w8_block(packed[:N*H],packed[N*H:],source,5)
    if not np.isfinite(logits).all() or logits[:,EXPERTS+1:].any():
        raise ValueError("Nonfinite router output or nonzero padding")
    return logits


def routing(logits,ids_raw,w_raw,sh_raw):
    if not np.isfinite(logits).all() or logits[:,EXPERTS+1:].any():
        raise ValueError("Nonfinite router logit or nonzero padding")
    ids=np.argsort(-logits[:,:EXPERTS],axis=1,kind="stable")[:,:TOP].astype("<i4")
    same(ids.tobytes(),ids_raw,"top-10 expert IDs")
    values=np.take_along_axis(logits,ids,axis=1).astype("<f8")
    probs=np.exp(values-values[:,:1]);probs/=probs.sum(axis=1,keepdims=True)
    weights=np.frombuffer(w_raw,"<f4").reshape(ids.shape)
    shared=np.frombuffer(sh_raw,"<f4").reshape(len(ids))
    werr=float(np.max(np.abs(probs-weights)))
    serr=float(np.max(np.abs(1/(1+np.exp(-logits[:,EXPERTS].astype("<f8")))-shared)))
    if not np.isfinite([werr,serr]).all() or max(werr,serr)>1e-6:
        raise ValueError("Routed weights or shared gate disagree with router logits")
    return werr,serr


def rank_map(rank):
    keys=np.arange((EXPERTS+1)*GROUPS,dtype="<i4")
    return np.where(keys%4==rank,keys//4,-1).astype("<i4")


def job_rows(rank,ids_raw,w_raw,sh_raw):
    ids=np.frombuffer(ids_raw,"<i4").reshape(-1,TOP)
    weights=np.frombuffer(w_raw,"<f4").reshape(ids.shape)
    shared=np.frombuffer(sh_raw,"<f4")
    selected=set(ids.flat)|{EXPERTS}
    gm=rank_map(rank)
    keys=[key for key,local in enumerate(gm) if local>=0 and key//GROUPS in selected]
    rows=np.zeros((len(keys),len(ids)),dtype="<f4")
    for i,key in enumerate(keys):
        expert=key//GROUPS
        if expert==EXPERTS:
            rows[i]=shared
        else:
            t,k=np.nonzero(ids==expert)
            rows[i,t]=weights[t,k]
    return np.asarray(keys,"<i4"),gm[keys],rows


def layer_data(trace,layer):
    def read(rank,name,size):
        return checked(trace/f"L{layer:02}-r{rank}-{name}.bin",size)
    def replicas(name,size):
        original=read(0,name,size)
        for rank in (1,2,3):
            same(read(rank,name,size),original,f"layer {layer} {name} rank {rank}")
        return original
    q=read(0,"router-q",N*H)+read(0,"router-s",N*H//64)
    x=replicas("mlp-x",4*H*2)
    fields={name:replicas("expert-"+tag,4*SIZES[name]) for name,tag in
            (("ids.i32","ids"),("weights.f32","weights"),("shared.f32","shared"))}
    count=[]
    for rank in RANKS:
        same(read(rank,"group-map",(EXPERTS+1)*GROUPS*4),rank_map(rank).tobytes(),"balanced four-rank group placement")
        count.append(struct.unpack("<i",read(rank,"job-count",4))[0])
    return q,x,fields,count


def audit(trace,layer0):
    checks=jobs=0
    worst_weight=worst_shared=0.
    for layer in range(48):
        q,x,f,counts=layer_data(trace,layer)
        lg=cpu_logits(q,x)
        werr,serr=routing(lg,f["ids.i32"],f["weights.f32"],f["shared.f32"])
        worst_weight=max(worst_weight,werr);worst_shared=max(worst_shared,serr)
        union=set()
        for rank in RANKS:
            keys,_,_=job_rows(rank,f["ids.i32"],f["weights.f32"],f["shared.f32"])
            if len(keys)!=counts[rank] or union.intersection(keys):
                raise ValueError("Stock rank group counts disagree with balanced routing")
            union.update(keys);jobs+=len(keys)
        checks+=len(f["ids.i32"])//4
        if layer==0:
            reference=(layer0/"rank-0.bin").read_bytes()[:4*N*4]
            for rank in RANKS:
                raw=(layer0/f"rank-{rank}.bin").read_bytes()
                same(raw[:4*N*4],reference,"archived layer 0 logits")
                ids=f["ids.i32"];weights=f["weights.f32"];shared=f["shared.f32"]
                keys,local,jw=job_rows(rank,ids,weights,shared)
                pos=4*N*4
                for field in (ids,weights,shared,keys.tobytes()):
                    same(raw[pos:pos+len(field)],field,"archived layer 0 route and logical jobs")
                    pos+=len(field)
                captured=np.frombuffer(raw,"<f4",count=len(keys)*STRIDE,offset=pos).reshape(-1,STRIDE)
                same(captured[:,:4].tobytes(),jw.tobytes(),"archived layer 0 per-job row weights")
                same((layer0/f"jobs-{rank}.bin").read_bytes(),local.tobytes(),"archived layer 0 local jobs")
            stock=np.frombuffer(reference,"<f4").reshape(4,N)
            bit_equal=int(np.count_nonzero(lg.view("<u4")==stock.view("<u4")))
            max_logit=float(np.max(np.abs(lg-stock)))
            if max_logit>1e-5:
                raise ValueError("CPU router logits exceed the archived layer 0 tolerance")
    return dict(archived_layers=48,opening_rows_per_layer=4,top10_ids=checks,rank_job_counts=48*4,
                matched_job_total=jobs,layer0_exact_logits=bit_equal,layer0_logit_count=4*N,
                layer0_max_absolute_logit_error=max_logit,max_normalized_weight_error=worst_weight,
                max_shared_gate_error=worst_shared)


class StockRouter:
    def __init__(self,d):
        self.d=d
        for name,size in (("q",N*H),("s",N*H//64),("x",4*H*2),("part",5*33*32*4*4),("counter",4),
                          ("map",(EXPERTS+1)*GROUPS*4),("groups",642*GROUP_BYTES),
                          ("jobs",MAX_JOBS*32),("jw",MAX_JOBS*STRIDE*4),("nj",4),
                          *((name,4*width) for name,width in SIZES.items())):
            d.alloc(name,size+16)

    def checked_output(self,key,active,capacity):
        raw=self.d.get(key,capacity+16)
        same(raw[active:],POISON*(capacity+16-active),f"{key} inactive rows and guard")
        return raw[:active]

    def run(self,packed,x,m,rank):
        from verify_boundary import U
        d=self.d
        d.put("q",packed[:N*H]);d.put("s",packed[N*H:]);d.put("x",x)
        gm=rank_map(rank);ndev=int(np.count_nonzero(gm>=0))
        d.put("map",gm.tobytes())
        for key,size in (("part",5*33*32*4*4),("jobs",MAX_JOBS*32),("jw",MAX_JOBS*STRIDE*4),("nj",4),
                         *((name,4*width) for name,width in SIZES.items())):
            d.put(key,POISON*(size+16))
        d.put("counter",bytes(4)+POISON*16)
        cold=(U*2)(0,0)
        d.kernel("route",(9,5),512,"q","s","x",m,"part","counter","logits.f32","ids.i32","weights.f32","shared.f32",
                 U(0),"map","groups",cold,ndev,"jobs","jw","nj",U(0))
        same(d.get("counter",20),bytes(4)+POISON*16,"fused router completion counter")
        same(d.get("part",16,5*33*32*4*4),POISON*16,"split output guard")
        fields={name:self.checked_output(name,m*width,4*width) for name,width in SIZES.items()}
        lg=np.frombuffer(fields["logits.f32"],"<f4").reshape(m,N)
        routing(lg,fields["ids.i32"],fields["weights.f32"],fields["shared.f32"])
        keys,local,weights=job_rows(rank,fields["ids.i32"],fields["weights.f32"],fields["shared.f32"])
        n,=struct.unpack("<i",self.checked_output("nj",4,4))
        if n!=len(keys) or not 1<=n<=MAX_JOBS:
            raise ValueError("Incorrect number of rank-local jobs")
        addr=d.mem["groups"]+local.astype("<u8")*GROUP_BYTES
        descriptors=(addr[:,None]+np.array([0,327680,337920,501760],dtype="<u8")).tobytes()
        same(self.checked_output("jobs",n*32,MAX_JOBS*32),descriptors,"stock job pointers in allocated VRAM")
        rows=np.full((n,STRIDE),0xa5a5a5a5,dtype="<u4")
        rows[:,:m]=weights.view("<u4")
        same(self.checked_output("jw",n*STRIDE*4,MAX_JOBS*STRIDE*4),rows.tobytes(),"live and inactive job weights")
        jobs={"keys.i32":keys.tobytes(),"local.i32":local.tobytes(),"job-weights.f32":weights.tobytes()}
        return fields,jobs


def draft_inputs(residual,projected):
    rec=json.loads(residual.read_bytes())
    if (rec["output_receipt_sha256"]!=sha(projected)
            or rec["archived_layer_47_mixer"]!="matched on all four archived ranks"):
        raise ValueError("Router input has no matching output projection and stock mixer control")
    inputs={}
    for m in range(1,5):
        key=f"rows-{m}/x.bf16"
        inputs[m]=checked(residual.parent/key,m*H*2,rec["output_sha256"][key])
    return inputs


def capture(a):
    from build_projection_kernels import section_data
    from verify_boundary import Device,call
    if a.output.exists():
        raise FileExistsError(a.output)
    inputs=draft_inputs(a.residual,a.projected)
    pins=json.loads((RECIPES/"mtp/router-weights.json").read_bytes())["files"]["MTP-router.bin"]
    weights=checked(a.weights,pins["bytes"],pins["sha256"])
    stock=json.loads((RECIPES/"mtp/score-check.json").read_bytes())["kernels"]["stock"]
    if sha(a.cubin)!=stock:
        raise ValueError("Changed stock flash cubin")
    code=section_data(a.cubin,SYMBOL)
    same(code,(a.guest/"firmware/build/expert_router.sass").read_bytes(),"stock and UEFI fused router instructions")
    control=audit(a.trace,a.layer0)
    idle();call("cuInit",0)
    d=Device("0000:81:00.0");d.load(a.cubin,{"route":SYMBOL});runner=StockRouter(d)
    for layer in (0,47):
        packed,x,archive,counts=layer_data(a.trace,layer)
        for rank in RANKS:
            fields,jobs=runner.run(packed,x,4,rank)
            for key,raw in archive.items():
                same(fields[key],raw,f"stock layer {layer} rank {rank} {key}")
            if layer==0:
                same(fields["logits.f32"],(a.layer0/f"rank-{rank}.bin").read_bytes()[:4*N*4],"stock layer 0 logits")
            same(len(jobs["keys.i32"])//4,counts[rank],f"stock layer {layer} job count")
    with TemporaryDirectory(dir=a.output.parent) as tmp:
        out=Path(tmp)/"result";out.mkdir()
        hashes={};counts={}
        for m,x in inputs.items():
            row_dir=out/f"rows-{m}";row_dir.mkdir()
            predicted=cpu_logits(weights,x)
            counts[str(m)]=[]
            for rank in RANKS:
                fields,jobs=runner.run(weights,x,m,rank)
                lg=np.frombuffer(fields["logits.f32"],"<f4").reshape(m,N)
                if not np.allclose(lg,predicted,rtol=5e-6,atol=1e-5):
                    raise ValueError("Stock draft logits exceed the independent W8 replay tolerance")
                if rank==0:
                    for key,raw in fields.items():
                        (row_dir/key).write_bytes(raw)
                        hashes[f"rows-{m}/{key}"]=hashlib.sha256(raw).hexdigest()
                else:
                    for key,raw in fields.items():
                        same(raw,(row_dir/key).read_bytes(),f"rank {rank} replicated {key}")
                counts[str(m)].append(len(jobs["keys.i32"])//4)
                for key,raw in jobs.items():
                    name=f"rank-{rank}-{key}"
                    (row_dir/name).write_bytes(raw);hashes[f"rows-{m}/{name}"]=hashlib.sha256(raw).hexdigest()
        record=dict(residual_receipt_sha256=sha(a.residual),weights_sha256=pins["sha256"],stock_cubin=stock,
                    route_code_sha256=hashlib.sha256(code).hexdigest(),output_sha256=hashes,jobs_per_rank=counts,
                    archived_layer0_logits_and_layers_0_47_routes="matched",cpu_archive_control=control,
                    logical_ranks=4,device="0000:81:00.0",four_gpu_uefi_router="pending")
        (out/"router.json").write_text(json.dumps(record,indent=2)+"\n")
        out.rename(a.output)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_subparsers(dest="command",required=True)
    for mode in ("audit","capture"):
        cmd=modes.add_parser(mode)
        for arg in ("trace","layer0"):
            cmd.add_argument(arg,type=Path)
        if mode=="capture":
            for arg in ("weights","cubin","guest","residual","projected","output"):
                cmd.add_argument(arg,type=Path)
    args=parser.parse_args()
    if args.command=="audit":
        print(json.dumps(audit(args.trace,args.layer0),indent=2))
    else:
        capture(args)

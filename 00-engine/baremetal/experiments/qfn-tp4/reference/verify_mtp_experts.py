"""Capture the short-row draft expert activations and both stock down-projection variants."""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from mtp_expert_math import GRP, H, errors, replay
from prepare_mtp_jobs import EXTENT_HASH, OFFSETS, compact, jobs_for_row
from verify_mtp_router import GROUP_BYTES, RANKS, RECIPES, STRIDE, checked, idle, job_rows, layer_data, same, sha

GU="_ZN5flash8k_moe_guILi1EEEvPKNS_6MoeJobEPKiPKfPK6__halfPS8_i"
DN="_ZN5flash8k_moe_dnILi1EEEvPKNS_6MoeJobEPKiPK6__halfPfi"
DN32="_ZN5flash11k_moe_dn_32ILi1EEEvPKNS_6MoeJobEPKiPK6__halfPfi"
GUARD=b"\xa5"*16
MAX_JOBS=82


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def kernel_info(cubin,guest):
    from build_projection_kernels import section_data
    stock=json.loads((RECIPES/"mtp/score-check.json").read_bytes())["kernels"]["stock"]
    if sha(cubin)!=stock:
        raise ValueError("Unexpected November flash cubin")
    tool="/usr/local/cuda/bin/cuobjdump"
    sections=subprocess.check_output([tool,"-elf",cubin],text=True)
    blocks=dict(re.findall(r"^\.nv\.info\.([^\n]+)\n(.*?)(?=^\.|\Z)",sections,re.M|re.S))
    info={}
    for symbol,file,argc in ((GU,"experts_gu.sass",6),(DN,"experts_dn.sass",5),(DN32,"decode_dn32.sass",5)):
        code=section_data(cubin,symbol)
        same(code,(guest/"firmware/build"/file).read_bytes(),file)
        params=sorted(tuple(int(x,16) for x in line) for line in re.findall(
            r"Ordinal\s*:\s*0x(\w+)\s+Offset\s*:\s*0x(\w+)\s+Size\s*:\s*0x(\w+)",blocks[symbol]))
        same(params,[(i,8*i,8 if i<argc-1 else 4) for i in range(argc)],file+" parameters")
        resources=subprocess.check_output([tool,"-res-usage","-fun",symbol,cubin],text=True)
        resource=re.search(r"REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)",resources)
        if not resource:
            raise ValueError("Missing kernel resource record")
        info[file]=dict(sha256=digest(code),parameters=argc,registers=int(resource[1]),
                        stack=int(resource[2]),static_shared=int(resource[3]),local=int(resource[4]))
    return info


def archive_cases(trace,layer0,packed_dir):
    _,_,fields,counts=layer_data(trace,0)
    packed=json.loads((packed_dir/"manifest.json").read_bytes())
    for rank in RANKS:
        keys,local,w=job_rows(rank,fields["ids.i32"],fields["weights.f32"],fields["shared.f32"])
        same(len(keys),counts[rank],"archived job count")
        xh=checked(trace/f"L00-r{rank}-mlp-xh.bin",4*H*2)
        target=checked(trace/f"L00-r{rank}-expert-part.bin",4*H*4)
        raw=(layer0/f"rank-{rank}.bin").read_bytes()
        same(raw[-len(target):],target,"independent saved expert output")
        groups=[]
        for key in keys:
            meta=packed[str(key)]
            same(meta["file"],f"e{key//5:03}-g{key%5}.bin","layer zero group filename")
            groups.append(checked(packed_dir/meta["file"],GROUP_BYTES,meta["sha256"]))
        yield rank,local,w,xh,groups,target


def numerical_control(actual,predicted):
    metrics=errors(actual,predicted)
    if metrics["relative_l2"]>0.008 or metrics["max_abs"]>0.012*metrics["peak"]:
        raise ValueError(f"Expert math exceeds CPU control tolerance: {metrics}")
    return metrics


def audit(a):
    info=kernel_info(a.cubin,a.guest)
    records=[]
    for rank,local,w,xh,groups,raw in archive_cases(a.trace,a.layer0,a.groups):
        act,eight,one=replay(xh,w,groups)
        stock=np.frombuffer(raw,"<f4").reshape(4,H)
        error=numerical_control(stock,eight)
        if not np.isfinite(act).all() or np.any(act[w==0]):
            raise ValueError("Invalid inactive expert row")
        records.append(dict(rank=rank,jobs=len(local),error=error,
                            cpu_one_vs_eight_distinct_words=int(np.count_nonzero(eight.view("<u4")!=one.view("<u4")))))
    return dict(kernels=info,layer0_archive=records,stock_archive_variant="eight-warps",
                arithmetic="CPU approximation, archived four-row trunk inputs",draft_gpu_capture="pending")


def draft_cases(residual,router,jobs,media):
    meta=json.loads(router.read_bytes())
    res=json.loads(residual.read_bytes())
    job=json.loads(jobs.read_bytes())
    pins=json.loads((RECIPES/"mtp/router-check.json").read_bytes())["harness"]
    router_weight=json.loads((RECIPES/"mtp/router-weights.json").read_bytes())["files"]["MTP-router.bin"]["sha256"]
    if (meta["residual_receipt_sha256"]!=sha(residual) or meta["logical_ranks"]!=4
            or meta["stock_cubin"]!=pins["stock_cubin_sha256"] or res["stock_cubin"]!=pins["stock_cubin_sha256"]
            or meta["route_code_sha256"]!=pins["router_sass_sha256"] or meta["weights_sha256"]!=router_weight
            or res["archived_layer_47_mixer"]!="matched on all four archived ranks"
            or meta["archived_layer0_logits_and_layers_0_47_routes"]!="matched"
            or job["router_receipt_sha256"]!=sha(router) or job["expert_extent_sha256"]!=EXTENT_HASH
            or job["group_bytes"]!=GROUP_BYTES or tuple(job["descriptor_offsets"])!=OFFSETS
            or job["jobs_per_rank"]!=meta["jobs_per_rank"]):
        raise ValueError("Draft expert captures do not share a verified stock router")
    disk=json.loads((RECIPES/"mtp/media-verification.json").read_bytes())
    if sha(media/"draft.vmdk")!=disk["descriptor_sha256"] or sha(media/"mtp.bin")!=EXTENT_HASH:
        raise ValueError("Unexpected MTP expert disk")
    sector=disk["inherited_experts"]["sector"]
    with (media/"mtp.bin").open("rb") as stream:
        for m in range(1,5):
            prefix=f"rows-{m}/"
            key=prefix+"xh.f16"
            xh=checked(residual.parent/key,m*H*2,res["output_sha256"][key])
            for rank in RANKS:
                keys,local=jobs_for_row(router.parent,meta,m,rank)
                table=compact(keys,local,rank,sector)
                file=f"rows-{m}-rank-{rank}.bin"
                actual=checked(jobs.parent/file,len(table)*16,job["table_sha256"][file])
                same(actual,b"".join(struct.pack("<4I",*r) for r in table),"expert disk read schedule")
                wname=prefix+f"rank-{rank}-job-weights.f32"
                weights=checked(router.parent/wname,len(keys)*m*4,meta["output_sha256"][wname])
                groups=[]
                for _,k,lba,_ in table:
                    stream.seek((lba-sector)*512)
                    raw=stream.read(GROUP_BYTES)
                    if len(raw)!=GROUP_BYTES or digest(raw)!=job["group_sha256"][str(k)]:
                        raise ValueError(f"Invalid weight data for group {k}")
                    groups.append(raw)
                yield m,rank,local,np.frombuffer(weights,"<f4").reshape(-1,m),xh,groups


class StockExperts:
    def __init__(self,d,set_mode):
        self.d=d
        self.set_mode=set_mode
        for key,size in (("group",642*GROUP_BYTES),("job",MAX_JOBS*32),("nj",4),
                         ("weights",MAX_JOBS*STRIDE*4),("xh",4*H*2),
                         ("act",MAX_JOBS*STRIDE*GRP*2),("out",4*H*4)):
            d.alloc(key,size+16)

    def run(self,local,weights,xh,groups):
        d=self.d
        n,m=weights.shape
        if (len(groups)!=len(local) or len(local)!=n or not 1<=n<=MAX_JOBS or not 1<=m<=4
                or len(xh)!=m*H*2 or any(not 0<=s<642 for s in local)
                or any(b<=a for a,b in zip(local,local[1:]))):
            raise ValueError("Invalid expert job layout")
        desc=bytearray()
        for slot,raw in zip(local,groups):
            if len(raw)!=GROUP_BYTES: raise ValueError("Wrong expert group size")
            off=int(slot)*GROUP_BYTES
            d.put("group",raw,off)
            desc.extend(struct.pack("<4Q",*(d.mem["group"]+off+s for s in OFFSETS)))
        d.put("job",bytes(desc))
        d.put("nj",struct.pack("<I",n))
        values=np.full((n,STRIDE),0xa5a5a5a5,"<u4")
        values[:,:m]=weights.view("<u4")
        d.put("weights",values.tobytes())
        d.put("xh",xh)
        act_bytes=MAX_JOBS*STRIDE*GRP*2
        seed=np.full((MAX_JOBS,STRIDE,GRP),0xa5a5,"<u2")
        seed[:n,:m]=0x7e04
        d.put("act",seed.tobytes()+GUARD)
        d.kernel("gu",(16,5*(10*m+1)),128,"job","nj","weights","xh","act",m)
        full=d.get("act",act_bytes+16)
        same(full[n*STRIDE*GRP*2:],b"\xa5"*((MAX_JOBS-n)*STRIDE*GRP*2+16),"unused jobs and activation guard")
        tile=np.frombuffer(full[:n*STRIDE*GRP*2],"<u2").reshape(n,STRIDE,GRP)
        if np.any(tile[:,m:]!=0xa5a5):
            raise ValueError("Expert gate/up overwrote inactive rows")
        act=tile[:,:m].copy().view("<f2")
        if not np.isfinite(act).all() or np.any(act[weights==0]):
            raise ValueError("Invalid expert gate/up or inactive job contribution")
        parts=[]
        # General kernel obeys its module's flag. The specialized DN32 kernel
        # must reproduce the ordered general kernel bit for bit on the same jobs.
        for flag,op,threads in ((0,"dn",256),(1,"dn",256),(1,"dn32",32)):
            self.set_mode(flag)
            initial=np.full((4,H),0xa5a5a5a5,"<u4")
            initial[:m]=0x7fc00004
            d.put("out",initial.tobytes()+GUARD)
            d.kernel(op,(160,1),threads,"job","nj","act","out",m)
            output=d.get("out",4*H*4+16)
            same(output[m*H*4:],b"\xa5"*((4-m)*H*4+16),"unused down projection rows and guard")
            part=np.frombuffer(output[:m*H*4],"<f4").reshape(m,H)
            if not np.isfinite(part).all() or not np.any(part):
                raise ValueError("Invalid expert down projection")
            parts.append(part)
        same(parts[1].tobytes(),parts[2].tobytes(),"ordered general kernel and November DN32")
        return act,parts[0],parts[2]


def flag_setter(d):
    from verify_boundary import U,call
    ptr=U();size=ct.c_size_t()
    call("cuModuleGetGlobal_v2",ct.byref(ptr),ct.byref(size),d.modules[-1],b"_ZN5flash11g_moe_dn_1wE")
    if size.value!=4:
        raise ValueError("Unexpected g_moe_dn_1w type")
    d.mem["one_warp"]=ptr.value
    def select(value):
        raw=struct.pack("<i",value)
        d.put("one_warp",raw)
        same(d.get("one_warp",4),raw,"down-projection mode")
    return select


def capture(a):
    from verify_boundary import Device,call
    if a.output.exists(): raise FileExistsError(a.output)
    info=kernel_info(a.cubin,a.guest)
    idle();call("cuInit",0)
    d=Device("0000:81:00.0");d.load(a.cubin,dict(gu=GU,dn=DN,dn32=DN32))
    runner=StockExperts(d,flag_setter(d))
    controls=[]
    for rank,local,w,xh,groups,raw in archive_cases(a.trace,a.layer0,a.groups):
        act,eight,one=runner.run(local,w,xh,groups)
        same(eight.tobytes(),raw,f"rank {rank} stock archived eight-warp partial")
        cpu=replay(xh,w,groups)
        controls.append(dict(rank=rank,activation=numerical_control(act,cpu[0]),down_eight=numerical_control(eight,cpu[1]),
                             down_one=numerical_control(one,cpu[2]),jobs=len(local)))
    with TemporaryDirectory(dir=a.output.parent) as tmp:
        dest=Path(tmp)/"capture";dest.mkdir()
        hashes={};metrics={};counts={}
        for m,rank,local,w,xh,groups in draft_cases(a.residual,a.router,a.jobs,a.media):
            gpu=runner.run(local,w,xh,groups)
            cpu=replay(xh,w,groups)
            prefix=f"rows-{m}/rank-{rank}-"
            (dest/f"rows-{m}").mkdir(exist_ok=True)
            counts[f"{m}-{rank}"]=len(local)
            for tag,actual,ref in zip(("act.f16","down-eight.f32","down.f32"),gpu,cpu):
                key=prefix+tag
                metrics[key]=numerical_control(actual,ref)
                raw=actual.tobytes()
                (dest/key).write_bytes(raw);hashes[key]=digest(raw)
        (dest/"experts.json").write_text(json.dumps(dict(kernels=info,jobs_per_case=counts,output_sha256=hashes,
            cpu_controls=metrics,archived_four_rank_controls=controls,device="0000:81:00.0",kernel_variant="DN32",
            matched_ordered_general_kernel=True,router_receipt_sha256=sha(a.router),residual_receipt_sha256=sha(a.residual),
            job_receipt_sha256=sha(a.jobs),draft_expert_extent_sha256=EXTENT_HASH,physical_uefi="pending"),indent=2)+"\n")
        dest.rename(a.output)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    modes=p.add_subparsers(dest="command",required=True)
    for mode in ("audit","capture"):
        cmd=modes.add_parser(mode)
        names=["cubin","guest","trace","layer0","groups"]
        if mode=="capture": names+=["residual","router","jobs","media","output"]
        for name in names: cmd.add_argument(name,type=Path)
    a=p.parse_args()
    if a.command=="audit": print(json.dumps(audit(a),indent=2))
    else: capture(a)

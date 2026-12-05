"""Replay the short-row router capture harness against saved four-card Chevron outputs on the CPU."""
import argparse
import json
from pathlib import Path
import re
import struct
import subprocess

import numpy as np

import verify_mtp_router as router
from build_projection_kernels import section_data


class ArchivedDevice:
    def __init__(self,layer0,packed,x,flip=None):
        self.layer0=layer0;self.packed=packed;self.x=x
        self.mem={};self.data={};self.sizes={}
        self.flip=flip;self.calls=0

    def alloc(self,key,n):
        self.mem[key]=0x100000000+len(self.mem)*0x20000000
        self.sizes[key]=n
        if key!="groups": self.data[key]=bytearray(n)

    def put(self,key,raw,offset=0):
        assert 0<=offset<=self.sizes[key]-len(raw)
        self.data[key][offset:offset+len(raw)]=raw

    def get(self,key,n,offset=0):
        assert 0<=n<=self.sizes[key]-offset
        return bytes(self.data[key][offset:offset+n])

    def kernel(self,op,grid,threads,*args):
        m=args[3];rank=self.calls%4
        assert op=="route" and grid==(9,5) and threads==512 and 1<=m<=4
        assert args[:3]==("q","s","x") and args[4:10]==("part","counter","logits.f32","ids.i32","weights.f32","shared.f32")
        assert args[10].value==0 and args[11:13]==("map","groups") and bytes(args[13])==bytes(16)
        assert args[14]==(642 if rank==0 else 641) and args[15:18]==("jobs","jw","nj") and args[18].value==0
        assert self.get("counter",4)==bytes(4) and self.get("x",m*5120)==self.x[:m*5120]
        assert self.get("q",router.N*router.H)+self.get("s",router.N*router.H//64)==self.packed
        map_size=2565*4
        assert self.get("map",map_size)==(self.layer0/f"placement-{rank}.bin").read_bytes()[:map_size]
        local=np.frombuffer((self.layer0/f"jobs-{rank}.bin").read_bytes(),"<i4")
        archive=(self.layer0/f"rank-{rank}.bin").read_bytes()
        offset=0
        for key,stride in router.SIZES.items():
            self.put(key,archive[offset:offset+m*stride])
            offset+=4*stride
        # Reconstruct the shorter batches from the original 4-row stock job list.
        archived_keys=np.frombuffer(archive,"<i4",len(local),offset);offset+=4*len(local)
        weights=np.frombuffer(archive,"<f4",len(local)*32,offset).reshape(-1,32)
        visible=np.frombuffer(self.get("ids.i32",40*m),"<i4")
        live=np.isin(archived_keys//5,np.append(visible,512))
        slots=local[live];ws=weights[live,:m]
        self.put("nj",struct.pack("<i",len(slots)))
        for j,slot in enumerate(slots):
            base=self.mem["groups"]+int(slot)*506880
            self.put("jobs",struct.pack("<4Q",base,base+327680,base+337920,base+501760),j*32)
            self.put("jw",ws[j].tobytes(),j*32*4)
        if self.flip:
            key,at=self.flip
            self.data[key][at]^=1
        self.calls+=1


def test(trace,layer0,cubin,guest):
    packed,x,_,_=router.layer_data(trace,0)
    device=ArchivedDevice(layer0,packed,x)
    runner=router.StockRouter(device)
    for m in range(1,5):
        for rank in router.RANKS:
            runner.run(packed,x[:m*5120],m,rank)
    faults=(("ids.i32",0),("weights.f32",3),("shared.f32",3),("logits.f32",528*4),
            ("jobs",8),("jw",3),("jw",4),("nj",0),("counter",0),("part",5*33*32*4*4))
    for fault in faults:
        device=ArchivedDevice(layer0,packed,x,fault)
        try: router.StockRouter(device).run(packed,x[:5120],1,0)
        except ValueError: pass
        else: raise ValueError(f"Accepted corrupted {fault}")
    # A tie between different experts must resolve to the lower expert index.
    lg=np.zeros((1,528),"<f4");lg[0,7]=lg[0,9]=2
    ids=np.array([[7,9,0,1,2,3,4,5,6,8]],"<i4")
    prob=np.exp(lg[0,ids].astype("<f8")-2);w=(prob/prob.sum()).astype("<f4").tobytes()
    router.routing(lg,ids.tobytes(),w,struct.pack("<f",0.5))
    ids[0,:2]=[9,7]
    try: router.routing(lg,ids.tobytes(),w,struct.pack("<f",0.5))
    except ValueError: pass
    else: raise ValueError("Accepted an inverted top-10 tie")
    tool="/usr/local/cuda/bin/cuobjdump"
    sections=subprocess.check_output([tool,"-elf",cubin],text=True)
    blocks=dict(re.findall(r"^\.nv\.info\.([^\n]+)\n(.*?)(?=^\.|\Z)",sections,re.M|re.S))
    params=sorted(tuple(int(v,16) for v in ent) for ent in re.findall(r"Ordinal\s*:\s*0x(\w+)\s+Offset\s*:\s*0x(\w+)\s+Size\s*:\s*0x(\w+)",blocks[router.SYMBOL]))
    if [size for _,_,size in params]!=[8,8,8,4,8,8,8,8,8,8,8,8,8,16,4,8,8,8,8]:
        raise ValueError("Unexpected route launch ABI")
    usage=subprocess.check_output([tool,"-res-usage","-fun",router.SYMBOL,cubin],text=True)
    if "REG:64 STACK:0 SHARED:35776 LOCAL:0" not in usage:
        raise ValueError("Unexpected stock router resources")
    path=guest/"firmware/build/expert_router.sass"
    router.same(section_data(cubin,router.SYMBOL),path.read_bytes(),"guest fused router code")
    return dict(simulated_launches=16,parameters=[{"offset":off,"bytes":size} for _,off,size in params],
                rejected_corruptions=list(faults),rejected_inverted_tie=True,router_sass_sha256=router.sha(path),
                stock_cubin_sha256=router.sha(cubin),device_registers=64,static_shared_bytes=35776)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("trace","layer0","cubin","guest"): p.add_argument(key,type=Path)
    print(json.dumps(test(**vars(p.parse_args())),indent=2))

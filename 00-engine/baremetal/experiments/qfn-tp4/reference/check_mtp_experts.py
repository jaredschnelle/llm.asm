"""Check short-row expert math and stock capture calls with analytically known W4 groups."""
import json
import struct

import numpy as np

from mtp_expert_math import GRP, H, replay, xh_order
from pack_expert_groups import fragment_matrix
from verify_mtp_experts import GROUP_BYTES, MAX_JOBS, OFFSETS, STRIDE, StockExperts, numerical_control, same


def pack(q):
    n,k=q.shape
    rows=(q.astype("<i4")+8).astype("<u4").reshape(n,-1,8)
    words=np.bitwise_or.reduce(rows << (np.arange(8,dtype="<u4")*4),axis=2)
    scales=np.ones((n,k//128),"<f2").view("<u2")
    return fragment_matrix(words,scales)


def fixture(m,rank):
    q=np.zeros((2*GRP,H),np.int8)
    g=np.arange(GRP)
    gate=(g//8)*16+(g%8)
    q[gate,(31*g+19)%H]=1
    q[gate+8,(17*g+11)%H]=-2
    dq=np.zeros((H,GRP),np.int8)
    i=np.arange(H)
    dq[i,(7*i+57)%GRP]=1
    group=pack(q)+pack(dq)
    x=((np.arange(m*H).reshape(m,H)+7*rank)%127-63).astype("<f4")/32
    xh=np.empty_like(x,dtype="<f2");xh[:,xh_order(H)]=x/16
    weights=np.array([[0.25 if t%2 else 0 for t in range(m)],
                      [1/(1<<t) for t in range(m)]],"<f4")
    gate=x[:,(31*g+19)%H]
    up=-2*x[:,(17*g+11)%H]
    v=(gate/(1+np.exp(-gate)))*up
    unpermuted=(weights[:,:,None]*v[None,:,:]/16).astype("<f2")
    act=np.empty_like(unpermuted)
    act[:,:,xh_order(GRP)]=unpermuted
    out=16*(unpermuted[:,:, (7*i+57)%GRP].astype("<f4")).sum(axis=0)
    return group,xh.tobytes(),weights,act,out


class SimulatedDevice:
    def __init__(self,group,xh,weights,act,out,local,fault=None):
        self.mem={};self.buffers={};self.groups={}
        self.group=group;self.local=local;self.weights=weights;self.xh=xh
        self.act=act;self.out=out;self.fault=fault;self.flag=None;self.calls=[]

    def alloc(self,key,n):
        self.mem[key]=0x200000000+len(self.mem)*0x20000000
        if key!="group": self.buffers[key]=bytearray(n)

    def put(self,key,raw,offset=0):
        if key=="group":
            assert offset%GROUP_BYTES==0 and offset//GROUP_BYTES in self.local and raw==self.group
            self.groups[offset//GROUP_BYTES]=True
        else:
            assert 0<=offset<=len(self.buffers[key])-len(raw)
            self.buffers[key][offset:offset+len(raw)]=raw

    def get(self,key,n,offset=0):
        return bytes(self.buffers[key][offset:offset+n])

    def select(self,v):
        self.flag=v

    def kernel(self,op,grid,threads,*args):
        n,m=self.weights.shape
        self.calls.append((op,self.flag))
        if op=="gu":
            assert grid==(16,5*(10*m+1)) and threads==128 and args==("job","nj","weights","xh","act",m)
            assert set(self.groups)==set(self.local)
            for j,slot in enumerate(self.local):
                assert struct.unpack("<4Q",self.get("job",32,32*j))==tuple(
                    self.mem["group"]+slot*GROUP_BYTES+s for s in OFFSETS)
                assert self.get("weights",4*m,j*STRIDE*4)==self.weights[j].tobytes()
                assert self.get("weights",4*(STRIDE-m),(j*STRIDE+m)*4)==b"\xa5"*(4*(STRIDE-m))
                self.put("act",self.act[j].tobytes(),j*STRIDE*GRP*2)
            assert struct.unpack("<I",self.get("nj",4))[0]==n and self.get("xh",len(self.xh))==self.xh
            faults={"inactive row":m*GRP*2,"unused job":n*STRIDE*GRP*2,"activation guard":MAX_JOBS*STRIDE*GRP*2}
            if self.fault in faults: self.buffers["act"][faults[self.fault]]^=1
            if self.fault=="unwritten activation": self.put("act",b"\x04\x7e")
            if self.fault=="inactive weight": self.put("act",b"\x00\x3c")
        else:
            assert args==("job","nj","act","out",m) and grid==(160,1) and threads==(32 if op=="dn32" else 256)
            self.put("out",self.out.tobytes())
            if self.fault=="down guard": self.buffers["out"][4*H*4]^=1
            if self.fault=="down tail": self.buffers["out"][m*H*4]^=1
            if self.fault=="unwritten down": self.put("out",struct.pack("<I",0x7fc00004))
            if self.fault=="ordered down differs" and op=="dn32": self.buffers["out"][0]^=1


def check():
    faults=("inactive row","unused job","activation guard","unwritten activation","inactive weight",
            "down guard","down tail","unwritten down","ordered down differs")
    words=0
    for m in range(1,5):
        for rank in range(4):
            group,xh,w,act,out=fixture(m,rank)
            local=[rank,640]
            cpu=replay(xh,w,[group,group])
            # All dot products have one exactly representable nonzero term per output.
            # FP16 signed zero depends on the zero-weight product and is numerically equal.
            for v,expected in zip(cpu,(act,out,out)):
                if not np.array_equal(v,expected):
                    raise ValueError("Independent sparse W4 result differs from CPU replay")
            for fault in (None,*(faults if (m,rank)==(2,1) else ())):
                d=SimulatedDevice(group,xh,w,act,out,local,fault)
                run=StockExperts(d,d.select)
                try: returned=run.run(local,w,xh,[group,group])
                except ValueError:
                    if fault is None: raise
                    continue
                if fault is not None: raise ValueError("Accepted corruption: "+fault)
                same(d.calls,[("gu",None),("dn",0),("dn",1),("dn32",1)],"launch modes")
                for got,want in zip(returned,(act,out,out)): same(got.tobytes(),want.tobytes(),"active outputs")
            words+=act.size+2*out.size
    try: numerical_control(np.ones(9),np.zeros(9))
    except ValueError: pass
    else: raise ValueError("Accepted damaged CPU result")
    return dict(row_and_rank_cases=16,checked_numeric_values=words,simulated_kernel_calls=64,
                rejected_faults=list(faults),wrong_cpu_output_rejected=True)


if __name__=="__main__":
    print(json.dumps(check(),indent=2))

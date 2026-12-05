"""Run the candidate guest kernels on four CUDA devices with staged exchanges."""
import argparse
import ctypes as C
from pathlib import Path
import re
import struct
import subprocess


cuda=C.CDLL("libcuda.so.1")
P=C.c_void_p
U=C.c_uint64
I=C.c_int
PER=24*258*4


def call(name,*args):
    rc=getattr(cuda,name)(*args)
    if rc:
        raise RuntimeError(f"{name} returned {rc}")


class Device:
    def __init__(self,bdf):
        dev=I()
        call("cuDeviceGetByPCIBusId",C.byref(dev),bdf.encode())
        self.ctx=P()
        call("cuDevicePrimaryCtxRetain",C.byref(self.ctx),dev)
        self.select()
        self.modules=[]
        self.mem={}
        self.ops={}

    def select(self):
        call("cuCtxSetCurrent",self.ctx)

    def load(self,path,operators):
        mod=P()
        call("cuModuleLoad",C.byref(mod),str(path).encode())
        self.modules.append(mod)
        symbols=re.findall(r"\s\.text\.(\S+)\s",subprocess.check_output(["objdump","-h",path],text=True))
        for op,keyword in operators.items():
            names=[s for s in symbols if keyword in s]
            if len(names)!=1:
                raise ValueError((op,names))
            fn=P()
            call("cuModuleGetFunction",C.byref(fn),mod,names[0].encode())
            self.ops[op]=fn

    def alloc(self,key,n):
        ptr=U()
        call("cuMemAlloc_v2",C.byref(ptr),C.c_size_t(n))
        self.mem[key]=ptr.value
        return ptr.value

    def put(self,key,blob,offset=0):
        if key not in self.mem:
            self.alloc(key,len(blob)+offset)
        call("cuMemcpyHtoD_v2",U(self.mem[key]+offset),blob,C.c_size_t(len(blob)))

    def get(self,key,n,offset=0):
        buf=C.create_string_buffer(n)
        call("cuMemcpyDtoH_v2",buf,U(self.mem[key]+offset),C.c_size_t(n))
        return buf.raw

    def kernel(self,op,grid,threads,*args,shared=0):
        args=[U(self.mem[arg]) if isinstance(arg,str) else I(arg) if isinstance(arg,int) else arg for arg in args]
        ptrs=(P*len(args))(*(C.addressof(a) for a in args))
        gx,gy,gz = (*grid,1) if len(grid)==2 else grid
        call("cuLaunchKernel",self.ops[op],gx,gy,gz,threads,1,1,shared,P(),ptrs,P())
        call("cuCtxSynchronize")


def check(a):
    call("cuInit",0)
    devices=[]
    seed=(a.fixture/"bs_seed.bin").read_bytes()
    inputs=(a.fixture/"bs_inputs.bin").read_bytes()
    refs=(a.fixture/"bs_expected.bin").read_bytes()
    fields={name:int(value) for name,value in re.findall(r"%define BS_(\w+) (\d+)",(a.fixture/"bs_fields.inc").read_text())}
    bops=("prep","index","score","attention","merge_warps","merge_splits","combine")
    for rank,bdf in enumerate(("84","81","83","82")):
        d=Device(f"0000:{bdf}:00.0")
        devices.append(d)
        d.load(a.cubin,{v:"bs_"+v for v in bops})
        d.load(a.gemv,{"w8":"gemv_w8_kernelE","w16":"gemv_w16_kernelILi1E"})
        d.load(a.selector,{"local":"local_keys","global":"select_staged"})
        start=rank*fields["SEED_BYTES"]
        kvn=516*1040
        d.put("kv",seed[start:start+kvn])
        d.put("tail",seed[start+kvn:start+kvn+16384])
        d.put("pooled",seed[start+kvn+16384:start+fields["SEED_BYTES"]])
        d.put("norm",a.norm.read_bytes())
        for matrix,filename in (("wq",f"L03-r{rank}-qkv.bin"),("wi","L03-index.bin"),("wo",f"L03-r{rank}-out.bin")):
            d.put(matrix,(a.weights/filename).read_bytes())
        for k,n in (("proj",16384),("indexout",2560),("qb",28*256*4),("iq",2048),("scores",640*4),
                    ("inbox",4*512*4),("selected",640*4),("count",4),("warps",32*PER),
                    ("splits",8*PER),("all",4*PER),("ab",3072),("out",10240)):
            d.alloc(k,n)
    for step,pos in enumerate((2050,2051)):
        def same(rank,field,got):
            begin=(rank*2+step)*fields["REF_BYTES"]+fields["REF_"+field]
            ref=refs[begin:begin+len(got)]
            if ref!=got:
                i=next(i for i,(x,y) in enumerate(zip(ref,got)) if x!=y)
                w=i&~3
                raise ValueError(f"visible {pos+1} rank {rank} {field} byte {i} actual {got[w:w+4].hex()} expected {ref[w:w+4].hex()}")
        for rank,d in enumerate(devices):
            d.select()
            start=(rank*2+step)*5120
            d.put("x",inputs[start:start+5120])
            d.put("pos",struct.pack("<i",pos))
            d.kernel("w8",(256,1),160,"wq",U(d.mem["wq"]+4096*2560),2560,"x",2560,"proj",4096,1)
            d.kernel("w16",(40,1),256,"wi",2560,"x",2560,"indexout",640,1,U(0))
            same(rank,"PROJ",d.get("proj",16384))
            same(rank,"INDEX",d.get("indexout",2560))
            d.kernel("prep",(10,1),256,"proj","norm","qb","kv",rank,pos)
            d.kernel("index",(1,1),128,"indexout",U(d.mem["norm"]+1024),"iq","tail","pooled",rank,pos)
            query=d.get("qb",6144,rank*6144)
            same(rank,"Q",query)
            for key,field,n in (("kv","KV",516*1040),("tail","TAIL",16384),("pooled","POOLED",129*256),("iq","INDEX_QUERY",2048)):
                same(rank,field,d.get(key,n))
            for other in devices:
                other.select()
                other.put("qb",query,rank*6144)
            d.select()
            d.put("selected",struct.pack("<i",-7)*640)
            d.put("count",struct.pack("<i",-1))
            if step:
                d.kernel("score",(1,1),256,"pooled","iq","scores",rank,pos)
                stripe=(I*3)(rank*512,512,2048)
                local=U(d.mem["inbox"]+rank*2048)
                d.kernel("local",(1,1),1024,"scores",U(0),stripe,640,local,"pos",shared=2560)
                keys=d.get("inbox",2048,rank*2048)
                for other in devices:
                    other.select()
                    other.put("inbox",keys,rank*2048)
        for rank,d in enumerate(devices):
            d.select()
            if step:
                d.kernel("global",(1,1),1024,"scores","inbox","pos",(I*3)(rank*512,512,2048),640,1,"selected","count")
            same(rank,"COUNT",d.get("count",4))
            same(rank,"SELECTED",d.get("selected",2560))
            d.kernel("attention",(2,32),32,"qb","kv","warps",rank,pos,"selected","count")
            d.kernel("merge_warps",(24,8),256,"warps","splits")
            local=U(d.mem["all"]+rank*PER)
            d.kernel("merge_splits",(24,1),256,"splits",local)
            part=d.get("all",PER,rank*PER)
            same(rank,"PARTIAL",part)
            for other in devices:
                other.select()
                other.put("all",part,rank*PER)
        for rank,d in enumerate(devices):
            d.select()
            d.kernel("combine",(6,1),256,"all","proj","ab",rank)
            same(rank,"COMBINED",d.get("ab",3072))
            d.kernel("w8",(160,1),160,"wo",U(d.mem["wo"]+2560*1536),1536,"ab",1536,"out",2560,1)
            same(rank,"OUTPUT",d.get("out",10240))
            print(f"PASS visible={pos+1} rank={rank} live projections, KV, selection, partials and output",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("cubin","gemv","selector","weights","norm","fixture"):
        parser.add_argument(name,type=Path)
    check(parser.parse_args())

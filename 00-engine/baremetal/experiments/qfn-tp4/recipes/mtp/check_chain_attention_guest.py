"""Test the guest's chained attention descriptors, selected-row wiring and guarded output comparisons."""
import ctypes as ct
from functools import lru_cache
import hashlib
import json
import struct

from cache_references import sha
from chain_references import pack_chain_attention, write_attention_fields
from check_chain_guest import CHAIN, ChainReplay, arguments, check, setup as setup_chain

TAG = 0x444100
SIZES = (5120,5120,16384,2560,16)
FAULTS = [f"attention {i} {kind}" for i in range(5) for kind in ("value","guard")]
FAULTS += ["attention rank","attention dma"]


@lru_cache(maxsize=64)
def outputs(residual, rank):
    # Directed transport fixtures. Distinct finite words identify row, field and logical rank.
    def words(label,count):
        pairs = hashlib.shake_256(label.encode()+residual).digest(2*count)
        return [int.from_bytes(pairs[i:i+2],"little")/65536 for i in range(0,len(pairs),2)]
    def floats(label,n):
        return struct.pack(f"<{n}f",*words(label,n))
    x = b"".join(struct.pack("<f",v)[2:] for v in words("x",2560))
    xh = struct.pack("<2560e",*words("xh",2560))
    return (x,xh,floats(f"query-{rank}",3072)+floats("kv",1024),floats("index",640),floats("inject",4))


def setup(fw,root,build,receipts,*args):
    defines=setup_chain(fw,root,build,receipts,*args)
    (root/"chain_attention_guest.inc").symlink_to((fw/"chain_attention_guest.inc").resolve(strict=True))
    (build/"gate.sass").symlink_to((fw/"build/gate.sass").resolve(strict=True))
    dest=root/"chain-attention"
    meta=dict(output_sha256={})
    for m in range(1,5):
        for row in range(m):
            case=f"rows-{m}/selected-{row}"
            residual=(build/f"dv_{m}_{row}_4.bin").read_bytes()
            for rank in range(4):
                names=("mixed/x.bf16","mixed/xh.f16",f"attention/MTP-r{rank}-qkv.f32",
                       f"attention/MTP-r{rank}-index.f32","mixed/inject.f32")
                for name,data in zip(names,outputs(residual,rank)):
                    group,file=name.split("/")
                    path=dest/case/group/"rows-1"/file
                    path.parent.mkdir(parents=True,exist_ok=True)
                    path.write_bytes(data)
                    meta["output_sha256"][case+"/"+name]=sha(data)
    projection=root/"chain/chain-projection.json"
    receipt=dest/"chain-attention.json"
    def reject(fn):
        try: fn()
        except ValueError: return
        raise AssertionError("Accepted damaged chained attention control")
    for execution,digest in (("CPU transport control",sha(projection.read_bytes())),("stock CUDA","0"*64)):
        receipt.write_text(json.dumps(dict(meta,execution=execution,logical_ranks=4,projection_sha256=digest)))
        reject(lambda:pack_chain_attention(build,receipt,projection))
    key="rows-3/selected-1/attention/MTP-r2-qkv.f32"
    path=dest/"rows-3/selected-1/attention/rows-1/MTP-r2-qkv.f32"
    old=path.read_bytes()
    for index,rehash in ((0,False),(-1,True)):
        bad=bytearray(old);bad[index]^=1;path.write_bytes(bad)
        if rehash: meta["output_sha256"][key]=sha(bad)
        reject(lambda:write_attention_fields(build,dest,meta))
    path.write_bytes(old);meta["output_sha256"][key]=sha(old)
    meta["output_sha256"]["unexpected"]=""
    reject(lambda:write_attention_fields(build,dest,meta))
    del meta["output_sha256"]["unexpected"]
    assert write_attention_fields(build,dest,meta)==110
    return defines+"\n%define MP_CHAIN_ATTN 1\n"


class AttentionReplay(ChainReplay):
    def __init__(self,*args):
        super().__init__(*args)
        self.ax,self.axh,self.aq,self.ai,self.ainj,self.aend,self.amix,self.aqw,self.aiw = (
            (ct.c_uint64*9).in_dll(self.lib,"da_symbols"))
        assert self.ax==self.end_chain
        self.attn_mem=[bytearray(self.aend-self.ax) for _ in range(4)]
        self.complete=0

    def region(self,rank,va,n):
        if self.ax<=va<self.aend:
            assert 0<n<=self.aend-va
            return memoryview(self.attn_mem[rank])[va-self.ax:va-self.ax+n]
        return super().region(rank,va,n)

    def handle(self,tag,rank,a,b,c):
        if tag!=8 or not TAG<c<=TAG+5:
            return super().handle(tag,rank,a,b,c)
        m=self.rows.value
        assert self.rank==rank
        src=self.total; w=self.amix
        def buf(va,n):return self.region(rank,va,n)
        values=outputs(bytes(buf(src,40960)),rank)
        addrs=(self.ax,self.axh,self.aq,self.ai,self.ainj)
        if c==TAG+1:
            assert buf(self.ax,self.aend-self.ax)==b"\xa5"*(self.aend-self.ax)
            desc=("hc_down.sass",44,1024,(21,10,128),"4QI4x2Q",(w+20480,w+3461120,src,self.partbuf,1,0,0))
        elif c==TAG+2:
            desc=("hc_mid.sass",40,1024,(1,1,512),"12Qi",(self.partbuf,src,self.hh,self.rinv,self.ainj,0,0,0,0,0,0,0,-1))
            buf(self.ainj,16)[:]=values[4]
        elif c==TAG+3:
            desc=("hc_up.sass",62,5376,(80,1,256),"9QI4x3Q",(w+3514880,w+6791680,0,0,src,w,0,self.ax,self.axh,1,0,self.hh,self.rinv))
            for i in (0,1):buf(addrs[i],SIZES[i])[:]=values[i]
        elif c==TAG+4:
            assert buf(self.ax,5120)==values[0]
            desc=("mp-gemv.bin",40,4096,(256,1,160),"2QI4xQI4xQ2I",(self.aqw,self.aqw+4096*2560,2560,self.ax,2560,self.aq,4096,1))
            buf(self.aq,SIZES[2])[:]=values[2]
        else:
            assert buf(self.ax,5120)==values[0]
            desc=("gate.sass",44,4096,(40,1,256),"QI4xQI4xQIIQ",(self.aiw,2560,self.ax,2560,self.ai,640,1,0))
            buf(self.ai,SIZES[3])[:]=values[3]
            self.complete+=1
            if (m,rank)==(2,1) and self.chain_fault in FAULTS[:-1]:
                if self.chain_fault=="attention rank":
                    buf(self.aq,SIZES[2])[:]=outputs(bytes(buf(src,40960)),0)[2]
                else:
                    _,field,kind=self.chain_fault.split()
                    i=int(field)
                    buf(addrs[i]+SIZES[i]-(kind=="value"),1)[0]^=1
                self.injected=True
        self.events.append((m,rank,8,c))
        self.records.append((m,c,*desc))
        self.packets.extend(struct.pack("<II",m,c)+ct.string_at(a,1024)+ct.string_at(b,0x9000))

    def event(self,tag,rank,a,b,c):
        if self.chain_fault=="attention dma" and (self.rows.value,rank,tag,b)==(2,1,6,self.ax):
            self.injected=True
            return 0
        return super().event(tag,rank,a,b,c)

    def run(self,expect_mismatch=False):
        descriptors=super().run(expect_mismatch)
        if not expect_mismatch:
            assert self.complete==self.rows_checked
        return descriptors

    def expected_events(self):
        events=[]
        for event in super().expected_events():
            events.append(event)
            if event[3]==CHAIN+4:
                events.extend((event[0],event[1],8,TAG+i) for i in range(1,6))
        return events

if __name__=="__main__":
    result=check(**arguments(__doc__),replay_type=AttentionReplay,prepare=setup,extra_faults=FAULTS)
    count=result["complete_projections"]
    result.update(chained_attention_cases=count,attention_launches=5*count,attention_tensors_checked=5*count,
                  attention_faults_detected=len(FAULTS),attention_reference_controls_rejected=5,
                  attention_oracle="Directed transport and descriptor control; physical numerical parity pending")
    print(json.dumps(result,indent=2))

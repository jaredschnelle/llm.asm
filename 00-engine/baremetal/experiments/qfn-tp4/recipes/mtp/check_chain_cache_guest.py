"""Replay the native opening cache snapshot, restoration and selected-row preparation on x86."""
import ctypes as ct
from hashlib import shake_256
import json
from pathlib import Path
import struct

from cache_references import FIELDS, PAGES, append_chain_snapshots, pack_chain_cache, sha
from check_chain_attention_guest import AttentionReplay, TAG as ATTENTION, setup as setup_attention
from check_chain_guest import arguments, check
from check_score_guest import HOST, pattern


TAG=0x444300
FAULTS=("opening data","opening guard","snapshot save","snapshot restore","old position",
        "position dma","retained row","selected tail","selected pool","inactive query","inactive index","selected dma")


def changes(rank,pos,qkv,index,slot):
    """Transport controls bind each write to its physical input, slot and position."""
    def generated(data,n):
        return shake_256(struct.pack("<2I",rank,pos)+data).digest(n)
    row=pos%512
    prep=[("qb",slot*28672,generated(qkv,28672))]
    idx=[("iq",slot*2048,generated(index,2048)),
         ("tail",(pos%32)*512,generated(index,512))]
    if pos//512%4==rank:
        for plane,stride in ((0,512),(516*512,512),(516*1024,8),(516*1032,8)):
            prep.append(("kv",plane+row*stride,generated(qkv+struct.pack("<I",plane),stride)))
        if pos%4==3:
            idx.append(("pool",row//4*256,generated(index,256)))
    return prep,idx


def opening_inputs(m,rank):
    return pattern(m,rank,"gate",0,m*16384),pattern(m,rank,"cache index",0,m*2560)


def setup(fw,root,build,receipts,*args):
    defines=setup_attention(fw,root,build,receipts,*args)
    (root/"chain_cache_guest.inc").symlink_to((fw/"chain_cache_guest.inc").resolve(strict=True))
    for name in ("bs_launch.inc","bs_prep.sass","bs_index.sass","mc-history.bin"):
        (build/name).symlink_to((fw/"build"/name).resolve(strict=True))
    asm=(fw/"cache_guest.inc").read_text()
    seed=asm[asm.index("mc_seed:"):asm.index("mc_compute_row:")].replace("mc_seed:","dc_seed_real:")
    cmp_pages=asm[asm.index("mc_compare_pages:"):asm.index("mc_run_cases:")]
    (root/"dc_helpers.inc").write_text(seed+cmp_pages)
    folder=root/"chain-cache"
    meta={"output_sha256":{}}
    history=(build/"mc-history.bin").read_bytes()

    def apply(state,ops):
        for field,start,data in ops:
            state[field][start:start+len(data)]=data
    def emit(case,state):
        d=folder/case;d.mkdir(parents=True)
        for field,value in state.items():
            (d/(field+".bin")).write_bytes(value)
            meta["output_sha256"][case+"/"+field+".bin"]=sha(value)
    for m in range(1,5):
        for rank in range(4):
            state={key:bytearray(b"\xff"*n*(m if rows else 1)) for key,n,rows in FIELDS}
            state["tail"][:]=history
            qkv,index=opening_inputs(m,rank)
            for row in range(m):
                prep,idx=changes(rank,1094+row,qkv[row*16384:(row+1)*16384],index[row*2560:(row+1)*2560],row)
                apply(state,prep+idx)
            emit(f"rows-{m}/opening/rank-{rank}",state)
            for row in range(m):
                after={k:bytearray(v) for k,v in state.items()}
                after["qb"]=bytearray(28672);after["iq"]=bytearray(2048)
                qkv=(build/f"da_{m}_{row}_{rank}_2.bin").read_bytes()
                index=(build/f"da_{m}_{row}_{rank}_3.bin").read_bytes()
                prep,idx=changes(rank,1095+row,qkv,index,0)
                apply(after,prep+idx)
                emit(f"rows-{m}/selected-{row}/rank-{rank}",after)
    receipt=folder/"chain-cache.json"
    receipt.write_text(json.dumps(dict(meta,execution="CPU transport control")))
    parents=[root/"attention.json",root/"chain-attention/chain-attention.json",
             root/"chain/chain-projection.json",root/"cache.json"]
    def reject(fn):
        try: fn()
        except ValueError:return
        raise AssertionError("Accepted invalid chained cache fixture")
    reject(lambda:pack_chain_cache(build,receipt,*parents))
    pinned=json.loads(Path(__file__).with_name("cache-prep-check.json").read_bytes())
    mismatch=dict(meta,execution="stock and guest CUDA kernels on 8c4c",opening_position=1094,cases_per_rank=10,
                  logical_ranks=4,kernels=pinned["kernels"],source_sha256={})
    receipt.write_text(json.dumps(mismatch))
    reject(lambda:pack_chain_cache(build,receipt,*parents))
    key="rows-3/selected-1/rank-2/kv.bin";orig=meta["output_sha256"][key]
    meta["output_sha256"][key]="0"*64
    reject(lambda:append_chain_snapshots(folder,meta,{},bytearray()))
    meta["output_sha256"][key]=orig
    meta["output_sha256"]["extra"]=""
    reject(lambda:append_chain_snapshots(folder,meta,{},bytearray()))
    del meta["output_sha256"]["extra"]
    pages={};table=bytearray()
    append_chain_snapshots(folder,meta,pages,table)
    assert len(table)==56*PAGES*4 and len(pages)<56*PAGES
    (build/"dc-pages.bin").write_bytes(table);(build/"dc-literals.bin").write_bytes(b"".join(pages))
    return defines+'\n%define MP_CHAIN_CACHE 1\n%include "build/bs_launch.inc"\n'


class CacheReplay(AttentionReplay):
    def __init__(self,*args):
        super().__init__(*args)
        (self.save,self.cache_bytes,self.cq,self.ci,self.norm,self.ckv,self.tail,self.pool,self.cqb,self.iq)=(
            (ct.c_uint64*10).in_dll(self.lib,"dc_symbols"))
        self.saved=[bytearray(self.cache_bytes) for _ in range(4)]
        self.phases={};self.open_rows={};self.selected_steps=0

    def region(self,rank,va,n):
        if self.save<=va<self.save+self.cache_bytes:
            assert 0<n<=self.save+self.cache_bytes-va
            return memoryview(self.saved[rank])[va-self.save:va-self.save+n]
        return super().region(rank,va,n)

    def event(self,tag,rank,a,b,c):
        if (self.rows.value,rank,tag)==(2,1,6):
            fault=self.chain_fault
            if ((fault=="cache snapshot save" and a==self.save) or
                    (fault=="cache snapshot restore" and b==self.save) or
                    (fault=="cache position dma" and b==self.state+44) or
                    (fault=="cache selected dma" and b==self.ckv and c==self.cache_bytes
                     and self.phases.get(rank)=="selected")):
                self.injected=True
                return 0
        return super().event(tag,rank,a,b,c)

    def handle(self,tag,rank,a,b,c):
        m=self.rows.value
        if tag!=8 or c not in (TAG+1,TAG+2,TAG+17,TAG+18):
            super().handle(tag,rank,a,b,c)
            if tag==3:
                self.region(rank,self.ci,m*2560)[:]=opening_inputs(m,rank)[1]
            if (m,rank)==(2,1) and tag==6 and a==HOST and b==self.state+44 and self.chain_fault=="cache old position":
                ct.c_int.from_address(self.host).value-=1
                self.injected=True
            return
        assert rank==self.rank
        selected=c>=TAG+16
        self.phases[rank]="selected" if selected else "opening"
        index_op=(c&15)==2
        key=(m,rank)
        row=0 if selected else self.open_rows.get(key,0)
        accepted=struct.unpack_from("<i",self.ctrl[rank],52)[0]
        pos=1095+accepted if selected else 1094+row
        q=(self.aq if selected else self.cq)+row*16384
        i=(self.ai if selected else self.ci)+row*2560
        prep,idx=changes(rank,pos,bytes(self.region(rank,q,16384)),bytes(self.region(rank,i,2560)),row)
        addrs=dict(qb=self.cqb,iq=self.iq,kv=self.ckv,tail=self.tail,pool=self.pool)
        for field,off,raw in (idx if index_op else prep):
            self.region(rank,addrs[field]+off,len(raw))[:]=raw
        if index_op:
            desc=("bs_index.sass",26,640,(1,1,128),"5Q2I",(i,self.norm+1024,self.iq+row*2048,self.tail,self.pool,rank,pos))
            if selected:self.selected_steps+=1
            else:self.open_rows[key]=row+1
            if (m,rank)==(2,1) and (selected or row+1==m):
                faults=({"cache retained row":self.ckv+512,"cache selected tail":self.tail,
                         "cache selected pool":self.pool,"cache inactive query":self.cqb+28672,
                         "cache inactive index":self.iq+2048} if selected else
                        {"cache opening data":self.cqb,"cache opening guard":self.tail-1})
                if self.chain_fault in faults:
                    self.region(rank,faults[self.chain_fault],1)[0]^=1
                    self.injected=True
        else:
            desc=("bs_prep.sass",26,1152,(10,1,256),"4Q2I",(q,self.norm,self.cqb+row*28672,self.ckv,rank,pos))
        self.events.append((m,rank,8,c))
        self.records.append((m,c,*desc))
        self.packets.extend(struct.pack("<II",m,c)+ct.string_at(a,1024)+ct.string_at(b,0x9000))

    def expected_events(self):
        events=[]
        for event in super().expected_events():
            events.append(event)
            m,rank,_,code=event
            if rank==3 and code==0x4d5303:
                events.extend((m,r,8,TAG+i) for r in range(4) for row in range(m) for i in (1,2))
            if code==ATTENTION+5:
                events.extend((m,rank,8,TAG+i) for i in (17,18))
        return events

    def run(self,expect_mismatch=False):
        count=super().run(expect_mismatch)
        if not expect_mismatch:
            assert self.open_rows=={(m,r):m for m in range(1,5) for r in range(4)}
            assert self.selected_steps==self.complete==64
        return count


if __name__=="__main__":
    faults=["cache "+name for name in FAULTS]
    result=check(**arguments(__doc__),replay_type=CacheReplay,prepare=setup,extra_faults=faults)
    result.update(opening_snapshots=16,selected_transitions=64,cache_row_dispatches=208,
                  stock_reference_snapshots=56,rejected_cache_faults=len(faults),rejected_reference_faults=4,
                  cache_oracle="Directed transport fixture; stock numerical and physical UEFI parity pending")
    print(json.dumps(result,indent=2))

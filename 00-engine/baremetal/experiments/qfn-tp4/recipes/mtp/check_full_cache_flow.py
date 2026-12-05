"""Exercise rank-local cache residency, speculative overwrites and prompt resets in native guest code."""
import ctypes as ct
import struct

from check_dense_score_flow import BAD_RANK, score_partials, tagged
from check_full_attention_flow import refresh_projections
from check_full_query_flow import QueryFlow, owner
from check_score_guest import HOST
from stage_dense_score_guest import pack_seeds
from verify_mtp_full_scores import PLANES
from verify_mtp_live_cache import owned_positions, prepare
from trace_mtp_steps import PROMPT


def updated_row(qkv,t,pos):
    start=t*16384+3072*4
    return tagged(1040,"rotated quantized KV",qkv[start:start+4096],struct.pack("<I",pos))


def planes(rows,slots):
    values=[]
    offset=0
    for _,width in PLANES:
        values.extend(row[offset:offset+width] for row in rows)
        values.append(b"\xff"*((slots-len(rows))*width))
        offset+=width
    return b"".join(values)


class CacheFixture:
    def __init__(self,schedule):
        self.schedule=schedule
        self.seeds={}
        self.phase=0
        self.cases=list(schedule)

    def refresh(self,m,ranks,residual,pos):
        phase=self.phase
        self.phase+=1
        case=self.cases[phase//6]
        if phase%6==0:
            self.history=[]
            self.seeds[case]=[]
            self.high=PROMPT
        self.high=max(self.high,pos+m)
        def prepare_queries(pos,m,ranks):
            for rank,entry in enumerate(ranks):
                # The second request crosses two-token stripes and period boundaries.
                stripe=(8,rank*2,2) if phase>=6 else entry["stripe"]
                entry["stripe"]=stripe
                end=max(p+n for _,p,n,_ in self.schedule[case])
                cap=max(1,len(owned_positions(stripe,end)))
                if phase%6==0:
                    history={p:tagged(1040,"prompt row",case.encode(),struct.pack("<I",p))
                             for p in owned_positions(stripe,PROMPT)}
                    self.history.append(history)
                    self.seeds[case].append(planes(history.values(),cap))
                history=self.history[rank]
                qkv=entry["qkv"]
                for t in range(m):
                    p=pos+t
                    if stripe[1]<=p%stripe[0]<stripe[1]+stripe[2]:
                        history[p]=updated_row(qkv,t,p)
                addresses=owned_positions(stripe,self.high)
                rows=[history[p] for p in addresses]
                entry.update(capacity=cap,positions=addresses,cache=planes(rows,cap),
                             compact_cache=planes(rows,max(1,len(rows))),
                             owners=b"".join(owner(qkv,t,rank,pos) for t in range(m)))
            score_partials(pos,m,ranks)
        refresh_projections(m,ranks,residual,pos,prepare_queries)

    def setup(self,fw,root,build):
        for case,calls in self.schedule.items():
            compact=[(tag,pos,m,[dict(entry,cache=entry["compact_cache"]) for entry in ranks])
                     for tag,pos,m,ranks in calls]
            assert prepare(compact)==self.seeds[case]
            for a,b in zip(compact,calls):
                assert all(x["cache"]==y["cache"] for x,y in zip(a[3],b[3]))
        pack_seeds(build,self.seeds)
        for name in ("mtp_cache_launch.inc","mtp_cache_update.sass"):
            (build/name).symlink_to(fw/"build"/name)
        (root/"full_cache_guest.inc").symlink_to(fw/"full_cache_guest.inc")
        return "%define MD_LIVE_CACHE 1"


class CacheFlow(QueryFlow):
    query_tag=0x4d4b01
    cache_faults={"missed KV overwrite":1,"wrong K scale":0,"damaged KV prefix":0,
                  "cache guard write":1,"failed cache readback":1,"stale prompt seed":6}

    def __init__(self,*args):
        super().__init__(*args)
        self.cache_seeds=[]
        self.checks=[]

    def query_descriptor(self,rank,pos,entry,m):
        args=(self.qy_out,self.norm,self.queries,self.cache,rank,pos,*entry["stripe"],entry["capacity"])
        return "mtp_cache_update.sass",26,1152,(10,m,256),"4Q6I",args

    def handle(self,tag,rank,a,b,c):
        p=self.step.value
        def fault(name):
            if rank==BAD_RANK and self.fault==name and p==self.cache_faults[name]:
                self.stop=p,rank
                self.injected=True
                return True
            return False
        if tag==6 and a==self.cache and b==HOST:
            assert p in (0,6) and c==self.calls[p][3][rank]["capacity"]*1040+16
            self.cache_seeds.append((p,rank))
            if fault("stale prompt seed"):
                ct.c_ubyte.from_address(self.host).value^=2
        if tag==6 and a==HOST and b==self.cache:
            assert c==self.calls[p][3][rank]["capacity"]*1040+16
            self.checks.append((p,rank))
            if fault("failed cache readback"):
                return False
        if tag==8 and c==self.query_tag:
            _,pos,m,entries=self.calls[p]
            args=struct.unpack_from("<4Q6I",ct.string_at(a,1024),0x260)
            src,_,_,dest,_,start,period,first,width,slots=args
            assert args==self.query_descriptor(rank,pos,entries[rank],m)[-1]
            qkv=bytes(self.region(rank,src,m*16384))
            for t in range(m):
                rounds,k=divmod(start+t,period)
                if not first<=k<first+width:
                    continue
                local=rounds*width+k-first
                assert local<slots
                if fault("missed KV overwrite"):
                    continue
                row=updated_row(qkv,t,start+t)
                source=0
                for _,n in PLANES:
                    target=dest+source*slots+local*n
                    self.region(rank,target,n)[:]=row[source:source+n]
                    source+=n
            for name,offset in (("wrong K scale",1024*slots),("damaged KV prefix",0),("cache guard write",1040*slots)):
                if fault(name):
                    self.region(rank,dest+offset,1)[0]^=1
        return super().handle(tag,rank,a,b,c)

    def verify_cache(self):
        assert self.cache_seeds==[(p,r) for p in (0,6) for r in range(4)]
        assert self.checks==[(p,r) for p in range(12) for r in range(4)]
        return dict(cache_prefix_uploads=len(self.cache_seeds),cache_updates_checked=len(self.checks))

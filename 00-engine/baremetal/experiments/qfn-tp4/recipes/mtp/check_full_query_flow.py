"""Check the guest's live per-rank query preparation, guarded gather and score consumer."""
import ctypes as ct
import struct

from check_dense_score_flow import BAD_RANK, score_partials, tagged
from check_full_attention_flow import AttentionFlow, refresh_projections
from check_score_guest import HOST, OWN, QROW


def owner(qkv, row, rank, pos):
    offset = row * 16384
    return tagged(OWN, "normalized rotated query", qkv[offset:offset+OWN], struct.pack("<II", rank, pos+row))


def refresh_queries(m, ranks, residual, pos):
    def prepare(pos, m, ranks):
        for rank, entry in enumerate(ranks):
            entry["owners"] = b"".join(owner(entry["qkv"], row, rank, pos) for row in range(m))
        score_partials(pos, m, ranks)
    refresh_projections(m, ranks, residual, pos, prepare)


def setup_queries(fw, root, build):
    source = (fw/"cache_guest.inc").read_text()
    text = source[source.index("mc_load_norm:"):source.index("mc_seed:")]
    text += source[source.index("mc_extent:"):source.index("mc_positions:")]
    text += """
bs_prep: incbin "build/bs_prep.sass"
bs_prep_end:
section .data.rel.ro
global mq_layout
mq_layout: dq MC_NORM,MC_Q,MC_KV,mc_extent
section .text
"""
    with (root/"mo_simulation.inc").open("a") as f:
        f.write(text)
    for name in ("bs_launch.inc","bs_prep.sass"):
        (build/name).symlink_to(fw/"build"/name)
    (root/"full_query_guest.inc").symlink_to(fw/"full_query_guest.inc")
    return '%define MD_QUERY_PREP 1\n%include "build/bs_launch.inc"'


class QueryFlow(AttentionFlow):
    query_faults = {"wrong prepared query":0, "nonowner head written":0, "inactive query row written":1,
                    "failed prepared query readback":1, "stale query position":1}

    def __init__(self, *args):
        super().__init__(*args)
        self.norm, self.queries, self.kv_target, self.norm_table = (ct.c_uint64*4).in_dll(self.lib,"mq_layout")
        self.prepared = []
        self.norm_loads = []

    def query_descriptor(self,rank,pos,entry,m):
        args=self.qy_out,self.norm,self.queries,self.kv_target,rank,pos
        return "bs_prep.sass",26,1152,(6,m,256),"4Q2I",args

    query_tag = 0x4d5101

    def handle(self, tag, rank, a, b, c):
        p, m = self.step.value, self.rows.value
        if tag == 9 and a == self.norm_table:
            assert b-a == 16 and struct.unpack("<IIQ",ct.string_at(a,16))[1:] == (1536,self.norm)
            self.norm_loads.append(rank)
            return
        def fault(name):
            if self.fault == name and rank == BAD_RANK and p == self.query_faults[name]:
                self.injected = True
                self.stop = p,rank
                return True
            return False
        if tag == 6 and a == HOST and b == self.queries and fault("failed prepared query readback"):
            return False
        if tag != 8 or c != self.query_tag:
            return super().handle(tag,rank,a,b,c)
        packet = ct.string_at(a,1024)
        pos = self.calls[p][1]
        desc = self.query_descriptor(rank,pos,self.calls[p][3][rank],m)
        assert struct.unpack_from("<"+desc[-2],packet,0x260) == desc[-1]
        qkv = bytes(self.region(rank,self.qy_out,m*16384))
        if fault("stale query position"):
            pos += 1
        for row in range(m):
            dest = self.queries + row*QROW + rank*OWN
            self.region(rank,dest,OWN)[:] = owner(qkv,row,rank,pos)
        for name, dest in (("wrong prepared query",self.queries+rank*OWN),
                           ("nonowner head written",self.queries+4*OWN),
                           ("inactive query row written",self.queries+m*QROW)):
            if fault(name):
                self.region(rank,dest,1)[0] ^= 1
        if self.fault is None:
            self.records.append((m,c,*desc))
            self.packets.extend(struct.pack("<II",m,c)+packet+ct.string_at(b,0x9000))
        self.prepared.append((p,rank))

    def verify_queries(self):
        assert self.norm_loads == list(range(4))*self.load_batches
        assert self.prepared == [(p,r) for p in range(12) for r in range(4)]
        return dict(query_prep_launches=len(self.prepared),query_exchange="shared guest RAM")

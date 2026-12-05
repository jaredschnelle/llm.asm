"""Exercise the target-output publication, reload and consumption on four independent rank memories."""
import ctypes as ct

from check_dense_score_flow import BAD_RANK
from check_full_cache_flow import CacheFlow
from check_score_guest import HOST
from check_target_layout import FIELDS, read_layout


def setup_handoff(fw,root):
    layout=read_layout(fw/"build/BOOTX64_BATCH.EFI")
    for name in ("target_handoff_layout.inc","target_handoff_guest.inc"):
        (root/name).symlink_to(fw/name)
    return (f'%define HC_R {layout["res"]}\n%define HD_IDS {layout["ids"]}\n'
            f'%define BJ_MAX_GROUPS {layout["group_bytes"]//506880}\n'
            '%define MD_TARGET_HANDOFF 1\n%include "target_handoff_layout.inc"')


class HandoffFlow(CacheFlow):
    load_batches=4
    handoff_faults={"failed residual publication":0,"failed ID publication":3,"stale publication":3,
                    "wrong handoff rank IDs":6,"wrong handoff residual row":9,"failed consume IDs":0,
                    "failed consume residual":3}

    def __init__(self,*args):
        super().__init__(*args)
        table=(ct.c_uint64*17).in_dll(self.lib,"ht_layout")
        layout=dict(zip(FIELDS,table[1:]))
        self.target_r,self.target_ids,self.saved_r,self.saved_ids=(layout[k] for k in ("res","ids","saved_res","saved_ids"))
        assert layout["state"]==self.state and layout["cache"]==self.cache
        for regions in self.extra:
            for addr,n in ((self.target_r,4*40960),(self.target_ids,16),(self.saved_r,4*40960),(self.saved_ids,16)):
                regions[addr]=bytearray(n)
        self.epochs=(ct.c_int32*4).in_dll(self.lib,"ht_epoch")
        self.handoff_events=[]
        self.reload_at=[]

    def handle(self,tag,rank,a,b,c):
        p=self.step.value
        def fault(name,phase=None):
            phase=self.handoff_faults[name] if phase is None else phase
            if self.fault==name and rank==BAD_RANK and p==phase:
                self.injected=True
                self.stop=p,rank
                return True
            return False
        if tag==9 and a==self.projection_extents:
            self.reload_at.append((p,rank))
            assert self.epochs[rank]==p
            if fault("stale publication"):
                self.epochs[rank]-=3
            # Destroy the original producer data as target and draft reuse scratch.
            self.region(rank,self.target_r,4*40960)[:]=b"\xa5"*(4*40960)
            self.region(rank,self.target_ids,16)[:]=b"\xa5"*16
        if tag==6:
            if b==HOST and a in (self.state+16,self.tr):
                raise AssertionError("Unexpected host write to a target-output consumer")
            moves={(self.saved_r,self.target_r):("save residual",4*40960,"failed residual publication"),
                   (self.saved_ids,self.target_ids):("save IDs",16,"failed ID publication"),
                   (self.state+16,self.saved_ids):("consume IDs",16,"failed consume IDs"),
                   (self.tr,self.saved_r):("consume residual",4*40960,"failed consume residual")}
            if (a,b) in moves:
                op,n,fail=moves[a,b]
                assert c==n and p%3==0
                self.handoff_events.append((p,rank,op))
                if fault(fail):
                    return False
                self.region(rank,a,n)[:]=self.region(rank,b,n)
                if op=="consume IDs" and fault("wrong handoff rank IDs"):
                    self.region(rank,a,1)[0]^=1
                if op=="consume residual":
                    if fault("wrong opening input",0) or fault("wrong handoff residual row"):
                        self.region(rank,a+40960,1)[0]^=1
                return
        return super().handle(tag,rank,a,b,c)

    def verify_handoff(self):
        opening=(0,3,6,9)
        order=[]
        for p in opening:
            for ops in (("save residual","save IDs"),("consume IDs","consume residual")):
                for r in range(4):
                    order.extend((p,r,op) for op in ops)
        assert self.handoff_events==order
        assert self.reload_at==[(p,r) for p in opening for r in range(4)]
        assert list(self.epochs)==[-1]*4
        return dict(target_output_copies=len(order),producer="captured target outputs",
                    draft_weight_reload_rounds=len(opening),target_forward="pending")

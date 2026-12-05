"""Model the stock attention launches and exercise their real consumers in the native harness."""
import ctypes as ct
import struct

from check_dense_score_flow import BAD_RANK, projected_outputs, tagged
from check_full_input_flow import InputFlow
from check_score_guest import HOST
from stage_dense_score_guest import pack_attention


def mixer(residual, m):
    return (tagged(m * 5120, "attention x", residual), tagged(m * 5120, "attention xh", residual),
            tagged(m * 16, "attention injection", residual))


def heads(x, m, rank):
    # The first 3,072 float words per row are rank-local, the last 1,024 are shared.
    rows = []
    for i in range(m):
        token = x[i*5120:(i+1)*5120]
        rows.append(tagged(3072*4, "local queries", token, bytes([rank])) + tagged(1024*4, "keys and values", token))
    return b"".join(rows), tagged(m*2560, "attention index", x)


def refresh_projections(m, ranks, residual, pos, prepare=None):
    x, _, gate = mixer(residual, m)
    for rank, entry in enumerate(ranks):
        entry["qkv"], entry["attention_index"] = heads(x, m, rank)
        entry["attention_x"] = x
        entry["attention_gate"] = gate
    if prepare:
        prepare(pos, m, ranks)
    projected_outputs(m, ranks)


def setup_attention(fw, root, build, schedule):
    rows = ((m, ranks[0]["attention_x"], ranks[0]["attention_index"])
            for phases in schedule.values() for _, _, m, ranks in phases)
    pack_attention(build, rows)
    asm = (fw/"attention_guest.inc").read_text()
    text = asm[asm.index("ma_load_weights:"):asm.index("ma_check_rows:")]
    text += asm[asm.index("ma_common:"):asm.index("ma_outputs:")]
    text += """
section .rodata
gate_sass: incbin "build/gate.sass"
gate_sass_end:
section .data.rel.ro
global mo_layout
mo_layout: dq MA_MIX,MA_QW,MA_IW,MA_QY,MA_IY,MA_END,ma_common,ma_ranks
section .text
"""
    (root/"mo_simulation.inc").write_text(text)
    (build/"gate.sass").symlink_to(fw/"build/gate.sass")
    (root/"full_attention_guest.inc").symlink_to(fw/"full_attention_guest.inc")
    return "%define MD_ATTENTION_PROJECTION 1"


class AttentionFlow(InputFlow):
    attention_faults = {"wrong rank QKV": 0, "wrong index projection": 0, "wrong attention input": 0,
                        "wrong attention gate": 1, "stale QKV tail": 1, "stale index tail": 1,
                        "failed attention readback": 1, "failed attention weight load": 0}

    def __init__(self, *args):
        super().__init__(*args)
        (self.mix, self.qw, self.iw, self.qy_out, self.iy, self.ma_end,
         self.shared_table, self.rank_table) = (ct.c_uint64*8).in_dll(self.lib, "mo_layout")
        self.attention_events = []
        self.attention_loads = []

    def handle(self, tag, rank, a, b, c):
        p, m = self.step.value, self.rows.value

        def damage(name, addr):
            if self.fault == name and rank == BAD_RANK and p == self.attention_faults[name]:
                self.region(rank, addr, 1)[0] ^= 1
                self.injected = True
                self.stop = p,rank

        if tag == 9 and a in (self.shared_table, self.rank_table + 16*rank):
            records = list(struct.iter_unpack("<IIQ", ct.string_at(a, b-a)))
            if a == self.shared_table:
                assert b == self.rank_table and [v[2] for v in records] == [self.mix,self.iw]
            else:
                assert len(records) == 1 and records[0][1:] == (4096*2560*65//64, self.qw)
                if rank == BAD_RANK and self.fault == "failed attention weight load":
                    self.injected = True
                    self.stop = 0,rank
                    return False
            self.attention_loads.append((rank,a))
            return
        if tag == 6 and b == HOST:
            if a == self.qy_out or (a == self.gate and c == 16*m):
                raise AssertionError("Reference upload replaced the live QKV or attention gate")
        if tag == 6 and a == HOST and b == self.gate and c == self.ma_end-self.gate:
            if self.fault == "failed attention readback" and p == 1 and rank == BAD_RANK:
                self.injected = True
                self.stop = p,rank
                return False
        if tag != 8 or c >> 8 != 0x4d41:
            return super().handle(tag, rank, a, b, c)

        w, src = self.mix, self.res
        x, xh, gate = mixer(bytes(self.region(rank,src,m*40960)),m)
        op = c & 255
        if op == 1:
            desc = "hc_down.sass",44,1024,(21,10,128),"4QI4x2Q",(w+20480,w+3461120,src,self.partbuf,m,0,0)
        elif op == 2:
            desc = "hc_mid.sass",40,1024,(m,1,512),"12Qi",(self.partbuf,src,self.hh,self.rinv,self.gate,0,0,0,0,0,0,0,-1)
            self.region(rank,self.gate,len(gate))[:] = gate
            damage("wrong attention gate", self.gate)
        elif op == 3:
            desc = "hc_up.sass",62,5376,(80,1,256),"9QI4x3Q",(w+3514880,w+6791680,0,0,src,w,0,self.x,self.xh,m,0,self.hh,self.rinv)
            self.region(rank,self.x,len(x))[:] = x
            self.region(rank,self.xh,len(xh))[:] = xh
            damage("wrong attention input", self.x)
        elif op == 4:
            desc = "mp-gemv.bin",40,4096,(256,1,160),"2QI4xQI4xQ2I",(self.qw,self.qw+4096*2560,2560,self.x,2560,self.qy_out,4096,m)
            result,_ = heads(bytes(self.region(rank,self.x,len(x))),m,rank)
            self.region(rank,self.qy_out,len(result))[:] = result
            damage("wrong rank QKV",self.qy_out)
            damage("stale QKV tail",self.qy_out+len(result))
        else:
            assert op == 5
            desc = "gate.sass",44,4096,(40,1,256),"QI4xQI4xQIIQ",(self.iw,2560,self.x,2560,self.iy,640,m,0)
            _,result = heads(bytes(self.region(rank,self.x,len(x))),m,rank)
            self.region(rank,self.iy,len(result))[:] = result
            damage("wrong index projection",self.iy)
            damage("stale index tail",self.iy+len(result))
        packet = ct.string_at(a,1024)
        assert struct.unpack_from("<"+desc[-2],packet,0x260) == desc[-1]
        if self.fault is None:
            self.records.append((m,c,*desc))
            self.packets.extend(struct.pack("<II",m,c)+packet+ct.string_at(b,0x9000))
        self.attention_events.append((p,rank,op))

    def verify_attention(self):
        assert self.attention_events == [(p,r,k) for p in range(12) for r in range(4) for k in range(1,6)]
        assert self.attention_loads == [(r,table) for r in range(4) for table in (self.shared_table,self.rank_table+16*r)]*self.load_batches
        return dict(attention_launches=len(self.attention_events), qkv_and_gate_reference_uploads=0,
                    attention_checked_fields=48*4)

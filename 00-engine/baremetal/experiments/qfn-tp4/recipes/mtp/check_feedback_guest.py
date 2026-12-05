"""Execute the guest's speculative acceptance, draft selection and carry checks on the CPU."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import shutil
import struct
from tempfile import TemporaryDirectory

from check_draft_head_guest import HeadReplay, archived, samples, setup as setup_head
from check_score_guest import compile_check
from verify_mtp_accept import host_kernel_lib

STRIDE = 40960
TAG = 0x4d5600
SIZES = (1, 4, 5, 6)


def setup(fw, root, build, receipts, layer0, activations, values):
    defines = setup_head(fw, root, build, receipts, layer0, activations, values)
    (root/"feedback_guest.inc").symlink_to((fw/"feedback_guest.inc").resolve(strict=True))
    for file in ("mv-accept.sass", "mv-draft0.sass", "mv-cases.bin", "mv-offsets.bin"):
        (build/file).symlink_to((fw/"build"/file).resolve(strict=True))
    return defines + "\n%define MP_FEEDBACK 1\n"


class FeedbackReplay(HeadReplay):
    def __init__(self, stock, fault, *args):
        super().__init__(*args)
        self.stock = stock
        self.feedback_fault = fault
        self.fault_seen = False
        self.state = ct.c_uint64.in_dll(self.lib, "mv_state_address").value
        self.ctrl = [bytearray(128) for _ in range(4)]
        self.selected = set()

    def region(self, rank, va, n):
        if self.state <= va < self.state+128:
            assert 0 < n <= self.state+128-va
            offset = va-self.state
            return memoryview(self.ctrl[rank])[offset:offset+n]
        return super().region(rank, va, n)

    def handle(self, tag, rank, a, b, c):
        if tag != 8 or not TAG < c <= TAG+3:
            return super().handle(tag, rank, a, b, c)
        m = self.rows.value
        assert self.rank == rank and (m,rank,False) in self.output_ids
        state = self.state
        offset = c-TAG
        def ip(addr):
            return ct.cast(ct.addressof(ct.c_int.from_buffer(self.region(rank,addr,4))),ct.POINTER(ct.c_int))
        def fp(addr):
            return ct.cast(ct.addressof(ct.c_float.from_buffer(self.region(rank,addr,4))),ct.POINTER(ct.c_float))
        def damage(addr):
            self.region(rank,addr,1)[0] ^= 1
            self.fault_seen = True
        if offset == 1:
            name, regs, grid, fmt = "mv-accept.sass",40,(1,1,32),"2QI4x5Q"
            args = (state,state+16,m-1,state+32,state+44,state+52,state+60,state+76)
            self.stock.k_accept(ip(args[0]),ip(args[1]),m-1,*(ip(x) for x in args[3:]))
            if (m,rank) == (2,1) and isinstance(self.feedback_fault,int):
                damage(state+self.feedback_fault)
        elif offset == 2:
            name, regs, grid, fmt = "mv-draft0.sass",10,(1,1,32),"3Q"
            args = (self.ids_va,state+52,state+100)
            self.stock.k_draft0(*(ip(x) for x in args))
            if (m,rank) == (2,1) and self.feedback_fault == "selected token":
                damage(state+100)
        else:
            name, regs, grid, fmt = "mx_copy.sass",10,(20,1,512),"3Qi"
            args = (self.carry,self.res,state+52,m-1)
            row = ip(state+52)[0]
            assert 0 <= row < m
            assert self.region(rank,self.carry,STRIDE+16) == b"\xa5"*(STRIDE+16)
            self.stock.copy_all(fp(self.carry),fp(self.res),ip(state+52),m-1)
            self.selected.add((m,rank,row))
            if (m,rank) == (2,1) and self.feedback_fault in ("carry", "carry guard"):
                damage(self.carry+(STRIDE if self.feedback_fault == "carry guard" else 0))
        packet = ct.string_at(a,1024)
        assert struct.unpack_from("<"+fmt,packet,0x260) == args
        self.records.append((m,c,name,regs,0,grid,fmt,args))
        self.packets.extend(struct.pack("<II",m,c)+packet+ct.string_at(b,0x9000))
        self.events.append((m,rank,8,c))

    def expected_events(self):
        prior = super().expected_events()
        result = []
        for m, count in enumerate(SIZES,1):
            result.extend(event for event in prior if event[0] == m)
            for rank in range(4):
                for _ in range(count):
                    result.extend((m,rank,8,TAG+i) for i in (1,2,3))
        return result


def check(guest, layer0, media, trace, runtime, nasm):
    activations = archived(trace)
    values = samples(media,activations[0])
    layout = json.loads((media/"draft-layout.json").read_bytes())["fields"]
    with TemporaryDirectory() as tmp, (media/"mtp.bin").open("rb") as extent:
        root = Path(tmp)
        stock = host_kernel_lib(runtime/"src/flash/flash_kernels.cuh",root)
        lib,build,_ = compile_check(guest,root,nasm,lambda *args:setup(*args,layer0,activations,values))
        def replay(fault=None):
            return FeedbackReplay(stock,fault,lib,build,layer0,extent,activations,values,layout)
        good = replay()
        descriptors = good.run()
        assert good.selected == {(m,r,t) for m in range(1,5) for r in range(4) for t in range(m)}
        faults = [8,16,32,40,44,52,60,76,80,127,"selected token","carry","carry guard"]
        for fault in faults:
            trial = replay(fault)
            trial.run(expect_mismatch=True)
            assert trial.fault_seen
    return dict(directed_cases_per_rank=sum(SIZES),ranks=4,selected_rows=[0,1,2,3],
                feedback_launches=4*sum(SIZES)*3,total_checked_descriptors=descriptors,
                detected_corruptions=len(faults),carried_bytes_per_case=STRIDE,
                execution="Native guest x86 with host-compiled Chevron scalar kernel bodies and modelled device memory",
                hardware_acceptance_and_carry="pending",chained_draft_forward="pending")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("guest","layer0","media","trace","runtime"):
        p.add_argument(arg,type=Path)
    p.add_argument("--nasm",default=shutil.which("nasm") or "/home/jafa/llm/experiments/dhd-uefi-3090/sysroot/usr/bin/nasm")
    a=p.parse_args()
    print(json.dumps(check(a.guest,a.layer0,a.media,a.trace,a.runtime,a.nasm),indent=2))

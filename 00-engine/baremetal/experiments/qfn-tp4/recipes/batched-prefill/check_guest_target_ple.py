"""Run the assembled four-rank PLE launch sequence with instrumented device calls."""
import ctypes as ct
import json
from pathlib import Path
import re
import struct
from tempfile import TemporaryDirectory

from check_guest_target_dn import SAMPLE_STUB, STUB, image_symbols
from check_prefill_gather import assemble
from check_projection_replay import macro


def check(image,nasm,*,next_opening=False):
    fw=image/"firmware"
    driver=fw/"drivers/nvidia_ga10x"
    flags=json.loads((fw/"build/s2_target_flags.json").read_bytes())
    guest=(driver/"mtp_prefill_target_ple.inc").read_text()
    guest=guest.replace('%include "target_ple_forward.inc"',(fw/"target_ple_forward.inc").read_text())
    macros="".join(macro(driver/file,name) for file,name in (
        ("ga10x_live_ple.inc","lp_projection"),("ga10x_batch_deltanet.inc","bd_copy"),
        ("ga10x_open_sparse.inc","qs_upload"),("mtp_prefill_draft_head.inc","zh_sample")))
    names=set(re.findall(r"\b(?:HC|LP|BL|S2|PW)_[A-Z0-9_]+\b",guest+macros))
    names.discard("S2_NEXT_PLE")
    v=image_symbols(image,{name:name for name in sorted(names)},flags)
    definitions="".join(f"%define {key} {val}\n" for key,val in v.items())
    routine = "s2_apply_target_ple"
    if next_opening:
        assert "S2_NEXT_PLE" in flags
        definitions+="%define S2_NEXT_PLE 1\n"
        routine = "s2_apply_next_ple"
    stub=STUB.replace("call td_run","call "+routine)
    stub=stub.replace("    lea rdi,[packet]\n%endmacro", """    lea rdi,[packet]
    mov dword [rdi],%3
    mov dword [rdi+4],%4
    mov dword [rdi+8],%5
    mov dword [rdi+12],%6
    mov dword [rdi+16],%7
%endmacro""")
    data="""
section .data
global callback,vf_depth,s2_dn_step
s2_dn_step: dd 2,1
callback: dq 0
vf_depth: dd 49
rank: dd 0
hc_step_no: dd 0
lp_weights: incbin "build/ple_weights.bin"
lp_weights_end:
section .bss
packet: resb 1024
rec_zeros: resb 4*HC_ROW
section .note.GNU-stack noalloc noexec nowrite progbits
"""
    with TemporaryDirectory() as tmp:
        lib=assemble(fw,Path(tmp)/"ple",definitions+stub+SAMPLE_STUB+macros+guest+data,nasm)
    row=4*v["LP_RW"]
    weights_size=(fw/"build/ple_weights.bin").stat().st_size
    pack,key,val,gate,conv=range(0x504c01,0x504c06)
    dims={pack:(16,0,40,1,256),key:(60,4096,640,1,128),val:(60,4096,160,1,160),
          gate:(40,1024,4,4,256),conv:(40,0,40,1,256)}
    samples={146:(v["LP_HIST"],9*row),147:(v["HC_R"],4*row),
             148:(v["LP_PEND"],4*row),149:(v["LP_HIST"],9*row)}
    expected=[3,3,2,2,2,146,pack,key,val,gate,conv,147,148,149]
    if next_opening:
        samples={k+118:v for k,v in samples.items() if k!=146}
        expected=[3,2,2,pack,key,val,gate,conv,265,266,267]
    controls=(ct.c_uint32*2).in_dll(lib,"s2_dn_step")
    events=[];errors=[];fail=None
    callback_type=ct.CFUNCTYPE(ct.c_uint64,ct.c_int,ct.c_int,ct.c_uint64,ct.c_uint64,ct.c_uint64)

    @callback_type
    def callback(tag,rank,a,b,n):
        try:
            events.append((rank,tag))
            if tag==3:
                which=sum(r==rank and t==3 for r,t in events)-1
                copies=[(v["LP_HIST"],v["BL_HISTORY"],9*row),(v["HC_X"],v["S2_PLE"],4*v["LP_H"]*2)]
                assert (a,b,n)==copies[which+int(next_opening)]
            elif tag==2:
                if a==v["LP_KQ"]:assert n==weights_size
                elif next_opening:
                    assert (a,n)==(v["LP_COMMIT"],4) and ct.string_at(b,4)==struct.pack("<I",controls[1])
                else:
                    assert (a,n) in ((v["LP_PEND"],4*row),(v["LP_COMMIT"],4))
                    assert ct.string_at(b,n)==bytes(n)
            elif tag in samples:assert (a,n)==samples[tag] and b==v["PW_LENGTH"]
            else:
                assert struct.unpack("<5I",ct.string_at(a,20))==dims[tag]
                def ptr(off):return ct.c_uint64.from_address(a+off).value
                if tag==pack:assert (ptr(0x160),ptr(0x178))==(v["HC_X"],v["HC_XH"])
                if tag in (key,val):
                    pre="LP_K" if tag==key else "LP_V"
                    assert (ptr(0x160),ptr(0x168),ptr(0x178),ptr(0x188))==(v[pre+"Q"],v[pre+"S"],v["HC_XH"],v["LP_KEY" if tag==key else "LP_VAL"])
                if tag==gate:
                    args=("LP_KEY","LP_VAL","HC_R","LP_NK","LP_NQ","LP_NC","LP_GV","LP_GVN")
                    assert tuple(ptr(0x160+8*i) for i in range(8))==tuple(v[arg] for arg in args)
                if tag==conv:
                    args=("LP_GV","LP_GVN","LP_CW","LP_HIST","LP_PEND","LP_COMMIT","HC_R")
                    assert tuple(ptr(0x160+8*i) for i in range(7))==tuple(v[arg] for arg in args)
                    assert ct.c_uint32.from_address(a+0x198).value==4 and ct.c_ubyte.from_address(a+0x19c).value==0
            return int(len(events)!=fail)
        except Exception as exc:
            errors.append((rank,tag,repr(exc)))
            return 0

    ct.c_void_p.in_dll(lib,"callback").value=ct.cast(callback,ct.c_void_p).value
    want=[(r,t) for r in range(4) for t in expected]
    if next_opening:
        for width in range(1,5):
            controls[:]=[2,width]
            events.clear()
            assert lib.run()==1 and not errors and events==want
        for step,width in ((1,2),(3,2),(2,0),(2,5)):
            controls[:]=[step,width]
            events.clear()
            assert lib.run()==0 and not events
        controls[:]=[2,3]
    for fail in range(1,len(want)+1):
        events.clear()
        assert lib.run()==0 and not errors and events==want[:fail],(errors,events)
    fail=None
    events.clear()
    ct.c_uint32.in_dll(lib,"vf_depth").value=24
    assert lib.run()==1 and events==[(r,t) for r,t in want if t not in samples] and not errors
    ct.c_uint32.in_dll(lib,"vf_depth").value=49
    events.clear()
    assert lib.run()==1 and not errors and events==want
    return [(v["PW_LENGTH"],tag,rank) for rank,tag in events if tag in samples]

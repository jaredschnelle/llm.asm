"""Run the assembled sparse index handoff with instrumented uploads and kernel submissions."""
import ctypes as ct
import hashlib
import json
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory

from check_prefill_gather import assemble
from check_projection_replay import macro, QMD_CONTROL

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mtp"))
from check_target_layout import image_symbols


def check(image, nasm):
    fw = image / "firmware"
    driver = fw / "drivers/nvidia_ga10x"
    flags = json.loads((fw / "build/s2_target_flags.json").read_bytes())
    if "S2_TARGET_HISTORY" not in flags:
        raise ValueError("Image does not retain the target sparse history")
    length = json.loads((image / "reload/verification.json").read_bytes())["length"]
    names = "BR_WORK BR_SUM BD_PART BT_W BQH_CACHE_BASE CT_TAIL CT_POOL BT_WEIGHT_BYTES TR_QS_NORM BP_U BP_FX M2_VA_QMD".split()
    trunk="S2_TRUNK_HISTORY" in flags
    if trunk:
        assert "QFN_BATCH_TRUNK" in flags
        names.append("BJ_GROUPS")
    v = image_symbols(image, {n:n for n in names}, flags)
    ring = v["BQH_CACHE_BASE"] + v["CT_TAIL"]
    pool = v["BQH_CACHE_BASE"] + v["CT_POOL"]
    inputs = v["BD_PART"]
    queries = v["BR_WORK"]
    norms = v["BT_W"]
    ranges = sorted([(inputs, inputs+512*640*4), (queries, queries+512*512*4),
                     (norms, norms+528+304), (ring, pool+129*256)])
    assert all(left[1] <= right[0] for left, right in zip(ranges, ranges[1:]))
    tail = 64 if length == 64 else 70
    source = "default rel\n" + "".join(f"%define {n} {x}\n" for n,x in v.items())
    source += f"%define VF_TAIL {tail}\n%define QFN_BATCH_FULL_PROMPTS 1\n"
    for file, names in (("ga10x_dn_rec.inc", ("rec_ptr","rec_launch_shape")),
                        ("ga10x_batch_mixer.inc", ("bp_tail_grid","bp_select")),
                        ("ga10x_batch_sparse_attention.inc", ("bsa_stack","bsa_plan")),
                        ("ga10x_open_sparse.inc", ("qs_upload",))):
        source += "".join(macro(driver / file, name) for name in names)
    if trunk:
        source += "%define S2_TRUNK_HISTORY 1\n%define QFN_BATCH_TRUNK 1\n"
        source += macro(driver / "ga10x_batch_qheads.inc","bqh_cache_ptr")
        layers=(driver/"ga10x_batch_sparse_attention.inc").read_text().split("bsa_follow_layers:",1)[1]
        prefill = (driver/"ga10x_batch_mixer.inc").read_text()
        select = "tt_select_prefill_layer" if "call tt_select_prefill_layer" in prefill else "tr_load"
        assert f"    inc dword [bl_layer]\n    mov edi,[bl_layer]\n    call {select}" in layers
        assert "    and eax,3\n    cmp eax,3\n    jne .deltanet\n    call bp_sparse_entry" in layers
        assert "    call bqh_prepare" in (driver/"ga10x_batch_sparse.inc").read_text().split("bp_sparse_entry:",1)[1]
        assert "bqh_prepare:\n    call s2_retain_index" in (driver/"ga10x_batch_qheads.inc").read_text()
    source += QMD_CONTROL.replace("0x300/8", "0x500/8")
    # Exercise the staged caller too. The first sparse block uses an unrolled
    # transition from layer two, unlike the later sparse blocks.
    caller = (driver / "ga10x_batch_ple_gpu.inc").read_text()
    transition = caller.split(".stream_rank:", 1)[1].split(".sparse_input:", 1)[0]
    before, after = transition.rsplit("    call br_collect\n", 1)
    assert "call bd_forward" in before
    start = "    test eax,eax\n    jz .failed\n"
    assert after.startswith(start) and after.endswith("    xor ebp,ebp\n")
    select_first_sparse = after[len(start):-len("    xor ebp,ebp\n")]
    source += """
%macro gpu_addr 2
    lea %1,[%2]
%endmacro
section .text
global run
run:
    push rbp
    mov ebp,edi
    mov [bl_layer],esi
    mov [bp_position],edx
    mov [bp_short],cl
    mov [cb],r8
    test esi,esi
    jns .dispatch
    mov dword [bl_layer],2
""" + select_first_sparse + """
.dispatch:
    call s2_retain_index
    pop rbp
    ret
.failed:
    xor eax,eax
    pop rbp
    ret
tt_select_prefill_layer:
tr_load:
    mov [loaded_layer],edi
    mov eax,1
    ret
red_upload:
    mov ecx,1
    jmp callback
submit:
    mov ecx,r12d
callback:
    push rbp
    mov rbp,rsp
    and rsp,-16
    call [cb]
    mov rsp,rbp
    pop rbp
    ret
%include "drivers/nvidia_ga10x/mtp_prefill_sparse_history.inc"
section .bss
global descriptor,metadata,code,m2_qmd_buf,bp_position,tr_slab
descriptor: resb 0x500
metadata: resd 3
code: resq 1
m2_qmd_buf: resb 0x1600
bp_position: resd 1
bp_short: resb 1
global loaded_layer
loaded_layer: resd 1
bl_layer: resd 1
cb: resq 1
bp_zeros: resb 16384+129*256
tr_slab: resb TR_QS_NORM+1536
section .note.GNU-stack noalloc noexec nowrite progbits
"""
    with TemporaryDirectory() as tmp:
        lib = assemble(fw, Path(tmp)/"probe", source, nasm)
        addr = lambda n: ct.addressof(ct.c_char.in_dll(lib,n))
        event_type = ct.CFUNCTYPE(ct.c_int,ct.c_uint64,ct.c_uint64,ct.c_uint32,ct.c_uint32)
        lib.run.argtypes = [ct.c_int,ct.c_int,ct.c_int,ct.c_int,event_type]
        rows_code = (fw/"build/target_index_rows.sass").read_bytes()
        tail_code = (fw/"build/target_index_tail.sass").read_bytes()
        literal = (fw/"build/target_index_rows.cb2").read_bytes()
        def run(rank,layer,pos,count,fail=None):
            events = []
            def record(dst,src,size,tag):
                if tag == 1:
                    events.append(("upload",dst,src,ct.string_at(src,size)))
                else:
                    code_size,regs,shared=struct.unpack("<3I",ct.string_at(addr("metadata"),12))
                    code_ptr=ct.c_void_p.in_dll(lib,"code").value
                    events.append((tag,regs,shared,ct.string_at(code_ptr,code_size),
                                   ct.string_at(addr("descriptor"),0x420),ct.string_at(addr("m2_qmd_buf")+0x1400,384)))
                return int(fail != len(events)-1)
            result=lib.run(rank,layer,pos,count!=512,event_type(record))
            assert result == (fail is None)
            return events
        submits=uploads=retries=0
        chunks=[(0,64)] if length==64 else [(0,512),(512,512),(1024,70)]
        for rank in range(4):
            for skipped in ((0,4,6,48,51) if trunk else (7,)):
                assert run(rank,skipped,0,tail)==[]
            for layer in (range(3,48,4) if trunk else (3,)):
                selector=-1 if layer==3 else layer
                ring=v["BQH_CACHE_BASE"]+(layer//4)*0x100000+v["CT_TAIL"]
                pool=ring+16384
                if trunk:assert pool+129*256<=v["BJ_GROUPS"]
                for pos,count in chunks:
                    events=run(rank,selector,pos,count)
                    if layer==3:assert ct.c_uint32.in_dll(lib,"loaded_layer").value == 3
                    assert events, "First sparse weight packet loaded but index history producer skipped"
                    writes=events[:-2]
                    assert len(writes)==3+(pos==0) and all(e[0]=="upload" for e in writes)
                    if pos==0:
                        assert writes[0][1]==ring and writes[0][3]==bytes(16384+129*256)
                    assert writes[-3][1:3]==(norms,addr("tr_slab")+v["TR_QS_NORM"]+1024) and len(writes[-3][3])==512
                    assert writes[-2][1:]==(norms+512,addr("bp_position"),struct.pack("<I",pos))
                    assert writes[-1][1]==norms+528 and writes[-1][3]==(fw/"build/target_index_globals.bin").read_bytes()
                    assert struct.unpack_from("<If",writes[-1][3],144)==(0,1.0) and writes[-1][3][280:]==bytes(24)
                    for event,opcode,code,regs,shared,grid in (
                        (events[-2],0x534901,rows_code,44,1664,count),
                        (events[-1],0x534902,tail_code,24,1024,1)):
                        tag,r,s,actual,desc,cb2=event
                        assert (tag,r,s,actual)==(opcode,regs,shared,code)
                        u=lambda off:struct.unpack_from("<I",desc,off)[0]
                        q=lambda off:struct.unpack_from("<Q",desc,off)[0]
                        assert (u(12*4),u(13*4),u(18*4)>>16)==(grid,1,128)
                        assert (u(0x100),u(0x10c),u(0x110))==(128,grid,1)
                        assert q(0x260)==inputs and u(0x268)==640
                        if tag==0x534901:
                            assert (q(0x270),q(0x278),q(0x280),q(0x288),q(0x290),q(0x298))==(norms,norms+256,norms+512,queries,ring,pool)
                            assert (u(0x2a0),u(0x2a4),u(0x2f8),u(0x2fc),u(0x300),q(0x308))==(rank,4,2048,rank*512,512,0)
                            assert (u(200),q(0x128))==(64,0x1000000)
                            base=v["M2_VA_QMD"]+0x1400
                            assert (u(144),u(148),u(80)&4)==(base&0xffffffff,(base>>32)|(0x10<<19),4)
                            assert cb2[:128]==literal+bytes(8)
                            assert (u(160),u(164),u(80)&16)==((base+256)&0xffffffff,((base+256)>>32)|(0x10<<19),16)
                            assert [struct.unpack_from("<Q",cb2,256+i)[0] for i in (8,16,112)]==[norms+808,norms+672,norms+528]
                        else:
                            assert (q(0x270),q(0x278),u(0x280))==(norms+512,ring,count)
                    for i in range(len(events)):
                        assert len(run(rank,selector,pos,count,i))==i+1
                        retries+=1
                    assert run(rank,selector,pos,count)==events
                    uploads+=len(writes);submits+=2
    return dict(prompt_length=length,kernel_submissions=submits,uploads=uploads,
                injected_failures=retries,kernel_literals_sha256=hashlib.sha256(literal).hexdigest(),
                scopes=["first sparse caller transition","native assembled launch ABI","private GPU scratch ranges"],physical_execution=False)


if __name__=="__main__":
    print(json.dumps(check(Path(sys.argv[1]),Path(sys.argv[2])),indent=2))

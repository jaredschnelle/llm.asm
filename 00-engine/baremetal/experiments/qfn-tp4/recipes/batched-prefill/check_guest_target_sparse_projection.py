"""Exercise the layer-three four-rank projection dispatcher and its failure paths."""
import ctypes as ct
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from check_guest_target_dn import SAMPLE_STUB, STUB, image_symbols
from check_prefill_gather import assemble
from check_projection_replay import macro


def check(image, nasm):
    fw = image / "firmware"
    driver = fw / "drivers/nvidia_ga10x"
    flags = json.loads((fw / "build/s2_target_flags.json").read_bytes())
    names = """HC_W HC_X QS_NORM QSA_QY QSA_IY QSA_QROWS QSA_IROWS QSA_QBYTES
               QSA_SBYTES QFN_K TR_ATTN_MIX TR_QS_QKV TR_QS_INDEX TR_QS_NORM
               TR_BUFFER_SIZE PW_LENGTH""".split()
    v = image_symbols(image, {name: name for name in names}, flags)
    header = "".join(f"%define {name} {value}\n" for name, value in v.items())
    stub = STUB.replace("call td_run", "call s2_project_target_sparse").replace("hc_decode_window:", "hc_decode_mixer:")
    stub = stub.replace("    lea rdi,[packet]\n%endmacro", """    lea rdi,[packet]
    mov dword [rdi],%3
    mov dword [rdi+4],%4
    mov dword [rdi+8],%5
    mov dword [rdi+12],%6
    mov dword [rdi+16],%7
%endmacro""")
    sparse = driver / "ga10x_open_sparse.inc"
    macros = macro(sparse, "qs_upload")+macro(sparse, "qs_submit")+macro(driver / "mtp_prefill_draft_head.inc", "zh_sample")
    data = """
section .data
global callback,fm_desc,rank,vf_depth,tr_slab
callback: dq 0
fm_desc: dd 0
rank: dd 0
vf_depth: dd 49
hc_step_no: dd 0
section .bss
packet: resb 1024
tr_slab: resb TR_BUFFER_SIZE
qs_mixer equ tr_slab+TR_ATTN_MIX
qs_norms equ tr_slab+TR_QS_NORM
section .note.GNU-stack noalloc noexec nowrite progbits
"""
    routine = (driver / "mtp_prefill_target_sparse.inc").read_text()
    with TemporaryDirectory() as tmp:
        lib = assemble(fw, Path(tmp)/"sparse", header+stub+SAMPLE_STUB+macros+routine+data, nasm)
    word = lambda name: ct.c_uint32.in_dll(lib, name)
    slab = ct.addressof(ct.c_ubyte.in_dll(lib, "tr_slab"))
    qkv, index = 0x515301, 0x515302
    span = v["QSA_QBYTES"]+v["QSA_SBYTES"]
    check_calls = []
    def packet(ptr, fields):
        return tuple(t.from_address(ptr+offset).value for offset,t in fields)
    u32,u64 = ct.c_uint32,ct.c_uint64
    q_fields = [(0,u32),(4,u32),(8,u32),(12,u32),(16,u32),(0x160,u64),(0x168,u64),
                (0x170,u32),(0x178,u64),(0x180,u32),(0x188,u64),(0x190,u32),(0x194,u32)]
    i_fields = [(0,u32),(4,u32),(8,u32),(12,u32),(16,u32),(0x160,u64),(0x168,u32),
                (0x170,u64),(0x178,u32),(0x180,u64),(0x188,u32),(0x18c,u32)]
    @ct.CFUNCTYPE(u64,u32,u32,u64,u64,u64)
    def callback(tag, rank, a, b, size):
        if tag == 4:
            event = (tag,a,word("fm_desc").value)
        elif tag == 2:
            event = (tag,rank,a,b-slab,size)
        elif tag in (qkv,index):
            event = (tag,rank,*packet(a,q_fields if tag==qkv else i_fields))
        elif tag in (153,154):
            event = (tag,rank,a,b,size)
        else:
            event = (tag,rank)
        check_calls.append(event)
        return len(check_calls)!=fail_at
    ct.c_void_p.in_dll(lib,"callback").value=ct.cast(callback,ct.c_void_p).value
    w,x,k = v["HC_W"],v["HC_X"],v["QFN_K"]
    expected=[(4,3,3)]
    rows=[]
    for rank in range(4):
        expected.extend([(2,rank,w,v["TR_ATTN_MIX"],6894080),(5,rank),
                         (2,rank,w,v["TR_QS_QKV"]+rank*span,span),
                         (qkv,rank,40,4096,256,1,160,w,w+v["QSA_QBYTES"],k,x,k,v["QSA_QY"],4096,4),
                         (2,rank,w,v["TR_QS_INDEX"],640*k*2),
                         (index,rank,44,4096,40,1,256,w,k,x,k,v["QSA_IY"],640,4),
                         (2,rank,v["QS_NORM"],v["TR_QS_NORM"],1536)])
        for tag,buf,size in [(153,"QSA_QY",65536),(154,"QSA_IY",10240)]:
            expected.append((tag,rank,v[buf],v["PW_LENGTH"],size))
            rows.append((v["PW_LENGTH"],tag,rank))
    def run(depth=49):
        check_calls.clear()
        word("vf_depth").value=depth
        return lib.run()
    fail_at=0
    assert run()==1 and check_calls==expected
    for fail_at in range(1,len(expected)+1):
        assert run()==0 and check_calls==expected[:fail_at]
    fail_at=0
    assert run(24)==1 and check_calls==[e for e in expected if e[0] not in (153,154)]
    assert run()==1 and check_calls==expected
    return rows

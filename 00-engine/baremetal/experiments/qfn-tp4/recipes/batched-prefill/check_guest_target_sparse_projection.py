"""Exercise the layer-three four-rank projection dispatcher and its failure paths."""
import ctypes as ct
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from check_guest_target_dn import SAMPLE_STUB, STUB, image_symbols
from check_prefill_gather import assemble
from check_projection_replay import macro


def check(image, nasm, *, next_width=0):
    fw = image / "firmware"
    driver = fw / "drivers/nvidia_ga10x"
    flags = json.loads((fw / "build/s2_target_flags.json").read_bytes())
    names = """HC_W HC_X QS_NORM QSA_QY QSA_IY QSA_QROWS QSA_IROWS QSA_QBYTES
               QSA_SBYTES QFN_K TR_ATTN_MIX TR_QS_QKV TR_QS_INDEX TR_QS_NORM
               TR_BUFFER_SIZE PW_LENGTH""".split()
    second = bool(next_width)
    if second:
        assert next_width in range(1,5) and "S2_NEXT_SPARSE" in flags
    prepare = "S2_TARGET_SPARSE_PREPARE" in flags
    if prepare:
        names.extend("""S2_DN_STATE OD_STLEN PC_WEIGHT CT_LAYER_BYTES CT_TAIL CT_POOL
                        BQH_CACHE_BASE QS_QB QS_IQ BS_PREP_REGS BS_PREP_SHARED
                        BS_INDEX_REGS BS_INDEX_SHARED""".split())
    persistent="S2_PERSISTENT_TARGET_CACHE" in flags
    if persistent:
        names.extend("M2_VA_SMOKE_VRAM PF_ARENA_MIB ZC_SUM HC_ROW".split())
    v = image_symbols(image, {name: name for name in names}, flags)
    header = "".join(f"%define {name} {value}\n" for name, value in v.items())
    stub = STUB.replace("call td_run", "call s2_project_target_sparse").replace("hc_decode_window:", "hc_decode_mixer:")
    if "S2_NEXT_SPARSE" in flags:
        header+="%define S2_NEXT_SPARSE 1\n"
    next_scores="S2_NEXT_SCORE" in flags
    if next_scores:header+="%define S2_NEXT_SCORE 1\n"
    trunk="S2_TARGET_TRUNK" in flags
    if persistent:header+="%define S2_PERSISTENT_TARGET_CACHE 1\n"
    if trunk:
        header+="%define S2_TARGET_TRUNK 1\n"
        stub=stub.replace("    call s2_project_target_sparse","    test edi,edi\n    jz .first\n    call s2_project_trunk_sparse\n    jmp .end\n.first:\n    call s2_project_target_sparse\n.end:")
    stub = stub.replace("    lea rdi,[packet]\n%endmacro", """    lea rdi,[packet]
    mov dword [rdi],%3
    mov dword [rdi+4],%4
    mov dword [rdi+8],%5
    mov dword [rdi+12],%6
    mov dword [rdi+16],%7
%endmacro""")
    sparse = driver / "ga10x_open_sparse.inc"
    macros = macro(sparse, "qs_upload")+macro(sparse, "qs_submit")+macro(driver / "mtp_prefill_draft_head.inc", "zh_sample")
    exchange = "S2_TARGET_SPARSE_EXCHANGE" in flags
    if exchange:
        header += "%define S2_TARGET_SPARSE_EXCHANGE 1\n%define MS_CPU_SIMULATION 1\n"
        stub += "pm_upload:\n    mov r9d,6\n    jmp event\n"
    if prepare:
        header += "%define S2_TARGET_SPARSE_PREPARE 1\n"
        macros += macro(driver/"ga10x_batch_deltanet.inc","bd_copy")
    data = """
section .data
global callback,fm_desc,rank,vf_depth,tr_slab
callback: dq 0
fm_desc: dd 0
rank: dd 0
vf_depth: dd 49
hc_step_no: dd 0
section .bss
global vf_buffer
vf_buffer: resb 4*28672
packet: resb 1024
tr_slab: resb TR_BUFFER_SIZE
qs_mixer equ tr_slab+TR_ATTN_MIX
qs_norms equ tr_slab+TR_QS_NORM
section .note.GNU-stack noalloc noexec nowrite progbits
"""
    data+=f"\nsection .data\ns2_dn_step: dd {2 if second else 1}, {next_width}\ns2_next_position: dd {v['PW_LENGTH']+next_width}\n"
    routine = (driver / "mtp_prefill_target_sparse.inc").read_text()
    scoring = "S2_TARGET_CAUSAL_SCORE" in flags
    if scoring:
        header += "%define S2_TARGET_CAUSAL_SCORE 1\n"
        cache_read="    mov rdi,[s2_sparse_address]\n" if persistent else ""
        routine = routine.replace('%include "drivers/nvidia_ga10x/mtp_prefill_target_score.inc"',
                                  's2_score_target_rows:\n'+cache_read+'    mov r9d,7\n    jmp event')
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
    launch = [(off,u32) for off in (0,4,8,12,16)]
    prep,index_row=0x515305,0x515306
    packets={qkv:q_fields,index:i_fields,
             prep:launch+[(off,u64) for off in (0x160,0x168,0x170,0x178)]+[(0x180,u32),(0x184,u32)],
             index_row:launch+[(off,u64) for off in (0x160,0x168,0x170,0x178,0x180)]+[(0x188,u32),(0x18c,u32)]}
    if exchange:
        staging = ct.addressof(ct.c_ubyte.in_dll(lib,"vf_buffer"))
        heads = []
        for rank in range(4):
            rows = []
            for row in range(4):
                queries = [bytes([1+rank*4+row if rank==owner else 0xa5])*6144 for owner in range(4)]
                rows.append(b"".join(queries)+bytes([0x60+rank*4+row])*4096)
            heads.append(b"".join(rows))
    @ct.CFUNCTYPE(u64,u32,u32,u64,u64,u64)
    def callback(tag, rank, a, b, size):
        if tag == 4:
            event = (tag,a,word("fm_desc").value)
        elif tag == 2:
            event = (tag,rank,a,b-slab,size)
        elif tag in packets:
            event = (tag,rank,*packet(a,packets[tag]))
        elif tag==7 and persistent:
            event=(tag,rank,a)
        elif tag==6:
            event = (tag,rank,a,ct.string_at(b,size),size)
        elif tag==3 or 153<=tag<=158 or 269<=tag<=274:
            if exchange and tag==3 and a==0x1100000000 and size==4*28672:
                ct.memmove(staging, heads[rank], size)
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
            if second:tag+=116
            expected.append((tag,rank,v[buf],v["PW_LENGTH"],size))
            rows.append((v["PW_LENGTH"],tag,rank))
        if prepare:
            pos=v["PW_LENGTH"]+next_width
            private=(v["S2_DN_STATE"]+2*0x200000+v["OD_STLEN"]+255)&~255
            extent=v["CT_POOL"]+129*256
            if persistent:
                private=v["M2_VA_SMOKE_VRAM"]+(v["PF_ARENA_MIB"]-8)*1024*1024
                stride=(extent+255)&~255
                assert private>=v["ZC_SUM"]+4*v["HC_ROW"] and 12*stride<=8*1024*1024
            else:
                assert private+v["CT_LAYER_BYTES"]<=v["S2_DN_STATE"]+v["PC_WEIGHT"]
            if not second:
                expected.append((3,rank,private,v["BQH_CACHE_BASE"],extent))
            expected.append((prep,rank,26,1152,10,4,256,v["QSA_QY"],v["QS_NORM"],v["QS_QB"],private,rank,pos))
            for row in range(4):
                expected.append((index_row,rank,26,640,1,1,128,v["QSA_IY"]+row*640*4,v["QS_NORM"]+1024,
                                 v["QS_IQ"]+row*512*4,private+v["CT_TAIL"],private+v["CT_POOL"],rank,pos+row))
            for tag,addr,size in [(155,v["QS_QB"],4*28*1024),(156,v["QS_IQ"],8192),(157,private,extent)]:
                if second:tag+=116
                expected.append((tag,rank,addr,v["PW_LENGTH"],size))
                rows.append((v["PW_LENGTH"],tag,rank))
    if exchange and (not second or next_scores):
        size=4*28672
        for rank in range(4):
            expected.append((3,rank,0x1100000000,v["QS_QB"],size))
        for rank in range(4):
            gathered=bytearray()
            for row in range(4):
                for owner in range(4):
                    start=row*28672+owner*6144
                    gathered.extend(heads[owner][start:start+6144])
                end=(row+1)*28672
                gathered.extend(heads[rank][end-4096:end])
            expected.append((6,rank,v["QS_QB"],gathered,size))
            tag=274 if second else 158
            expected.append((tag,rank,v["QS_QB"],v["PW_LENGTH"],size))
            rows.append((v["PW_LENGTH"],tag,rank))
    if scoring and (not second or next_scores):
        expected.append((7,3,private) if persistent else (7,3))
    def run(depth=49,layer=0):
        check_calls.clear()
        word("vf_depth").value=depth
        return lib.run(layer)
    fail_at=0
    assert run()==1 and check_calls==expected
    for fail_at in range(1,len(expected)+1):
        assert run()==0 and check_calls==expected[:fail_at]
    fail_at=0
    assert run(24)==1 and check_calls==[e for e in expected if not (153<=e[0]<=158 or 269<=e[0]<=274)]
    assert run()==1 and check_calls==expected
    if trunk:
        no_samples=[e for e in expected if not (153<=e[0]<=158 or 269<=e[0]<=274)]
        for layer in range(7,48,4):
            later=list(no_samples)
            later[0]=(4,layer,layer)
            for i,e in enumerate(later):
                if e[0]==3 and e[3]==v["BQH_CACHE_BASE"]:
                    dst=e[2]+(layer//4)*stride if persistent else e[2]
                    later[i]=(e[0],e[1],dst,e[3]+(layer//4)*0x100000,e[4])
                elif persistent and e[0]==7:
                    later[i]=(7,e[1],private+(layer//4)*stride)
                elif persistent and e[0] in (prep,index_row):
                    later[i]=tuple(word+(layer//4)*stride if word in (private,private+v["CT_TAIL"],private+v["CT_POOL"]) else word for word in e)
            assert run(49,layer)==1 and check_calls==later
            assert run(24,layer)==1 and check_calls==later
    return rows

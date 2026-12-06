"""Exercise the live DeltaNet opening and its four-rank kernel descriptors on the CPU."""
import ctypes as ct
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

from check_prefill_gather import assemble
from check_projection_replay import macro

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"mtp"))
from check_target_dn_flow import STUB
from check_target_layout import image_symbols


SAMPLE_STUB = """
vf_emit:
    cmp ecx,[rank]
    jne .bad
    cmp r10d,1
    jne .bad
    mov rdi,rsi
    mov esi,r9d
    mov r9d,r8d
    jmp event
.bad:
    xor eax,eax
    ret
"""


def check(image,nasm):
    fw=image/"firmware";driver=fw/"drivers/nvidia_ga10x"
    length=json.loads((image/"reload/verification.json").read_bytes())["length"]
    code=(driver/"mtp_prefill_target_dn.inc").read_text()
    forward=(fw/"target_dn_forward.inc").read_text()
    trunk=(driver/"ga10x_stream_trunk.inc").read_text()
    descriptors=trunk[trunk.index("tr_dn_descriptors:"):trunk.index("opening_dn_layers:")]
    table=trunk[trunk.index("od_desc:"):trunk.index("tr_records:")]
    data="""
section .data
global callback,fm_desc,s2_rows_valid,vf_depth,od_desc
callback: dq 0
fm_desc: dd 919
s2_rows_valid: dd 1
vf_depth: dd 49
rank: dd 0
hc_step_no: dd 0
hc_weights: db 0
hc_weights_end equ hc_weights+6894080
section .bss
packet: resb 1024
rec_zeros: resb REC_MATRIX_BYTES
tr_slab: resb TR_BUFFER_SIZE
section .note.GNU-stack noalloc noexec nowrite progbits
"""
    flags=json.loads((fw/"build/s2_target_flags.json").read_bytes())
    names=set(re.findall(r"\b(?:OD|REC|HC|OUT|DN|QFN|TR|ZC|BD|S2|PC|PW)_[A-Z0-9_]+\b",code+forward+descriptors+table+data))
    names.update(("PW_LENGTH","REC_LOG","REC_PAD"))
    persistent = "S2_NEXT_WINDOW" in flags
    names.discard("S2_NEXT_WINDOW")
    if persistent:
        code = "%define S2_NEXT_WINDOW 1\n" + code
    with_experts="S2_TARGET_LAYER0" in flags
    with_ple="S2_TARGET_PLE" in flags
    with_prefix="S2_TARGET_PREFIX" in flags
    with_history="S2_TARGET_HISTORY" in flags
    with_trunk="S2_TRUNK_HISTORY" in flags
    names.difference_update(("S2_TARGET_HISTORY","S2_TRUNK_HISTORY","S2_TARGET_TRUNK","S2_TARGET_SPARSE_PROJECTION"))
    if with_trunk:
        code="%define S2_TRUNK_HISTORY 1\n"+code
    if with_history:
        names.update(("BQH_CACHE_BASE","CT_TAIL","CT_POOL"))
        code="%define S2_TARGET_HISTORY 1\n"+code
    with_projection="S2_TARGET_SPARSE_PROJECTION" in flags
    if with_projection:
        code="%define S2_TARGET_SPARSE_PROJECTION 1\n"+code.replace(
            '%include "drivers/nvidia_ga10x/mtp_prefill_target_sparse.inc"',
            'section .text\ns2_project_target_sparse:\n    mov r9d,11\n    jmp event\nsection .data')
    layers=range(3 if with_prefix else 1)
    names.difference_update(("S2_TARGET_LAYER0","S2_TARGET_PLE","S2_TARGET_PREFIX"))
    if with_prefix:code="%define S2_TARGET_PREFIX 1\n"+code
    if with_ple:
        code="%define S2_TARGET_PLE 1\n"+code.replace('%include "drivers/nvidia_ga10x/mtp_prefill_target_ple.inc"',
            'section .text\ns2_apply_target_ple:\n    mov r9d,10\n    jmp event\nsection .data')
    if with_experts:
        code="%define S2_TARGET_LAYER0 1\n"+code.replace('%include "target_layer0_guest.inc"',
            'section .text\ntm_layer:\n    mov r9d,9\n    jmp event\nsection .data')
    v=image_symbols(image,{n:n for n in sorted(names)},flags)
    prefix="".join(f"%define {n} {value}\n" for n,value in v.items() if n!="S2_DN_STATE")
    stub=STUB.replace("call td_run","call s2_target_dn")+SAMPLE_STUB
    macros=""
    for file,names in (("ga10x_open_sparse.inc",["qs_upload"]),("ga10x_open_dn.inc",["od_matrix","od_state_ptr","od_issue"]),
                       ("ga10x_batch_deltanet.inc",["bd_copy"]),("mtp_prefill_draft_head.inc",["zh_sample"])):
        for name in names:macros+=macro(driver/file,name)
    code=code.replace('align 8,db 0','section .data\nalign 8,db 0')
    source=prefix+stub+macros+descriptors+code+table+data
    with TemporaryDirectory() as tmp:
        lib=assemble(fw,Path(tmp)/"target-dn",source,nasm)
        word=lambda name:ct.c_int.in_dll(lib,name)
        op=ct.CFUNCTYPE(ct.c_uint64,ct.c_int,ct.c_int,ct.c_uint64,ct.c_uint64,ct.c_uint64)
        retained=v["TR_DN_STATE"]; work=v["S2_DN_STATE"]
        if persistent:
            compact = v["BD_LEN_HIST"] + v["BD_LEN_STATE"]
            assert work == retained + ((compact + 255) & ~255)
            for layer in layers:
                private = work + layer * 0x200000
                assert private + v["OD_STLEN"] <= retained + (layer + 1) * 0x200000
                assert private + v["OD_STLEN"] <= v["ZC_HW"] or private >= v["ZC_HW"] + v["PC_WEIGHT"]
        else:
            assert work == v["ZC_HW"]
        def slots(layer):
            base=work+layer*0x200000
            return tuple(base+v[key] for key in ("OD_HIST","OD_S","OD_PEND","OD_RP"))
        def input_copies(layer):
            hist,state,_,_=slots(layer)
            source=retained+layer*0x200000
            copies=[(hist,source,30720),(state,source+30720,786432)]
            if layer==0:copies.append((v["HC_R"],v["S2_RESIDUAL"],163840))
            return copies
        h0,s0,c0,r0=slots(0)
        readbacks={138:(h0,30720),139:(s0,786432),140:(v["OD_PART"],40960),
                   141:(c0,40960),142:(r0+v["REC_PENDING_BYTES"]//2,49536),150:(v["HC_R"],163840)}
        if with_history:
            readbacks.update({151:(v["BQH_CACHE_BASE"]+v["CT_TAIL"],16384),
                              152:(v["BQH_CACHE_BASE"]+v["CT_POOL"],129*256)})
        if with_trunk:
            for slot in range(1,12):
                readbacks[164+slot]=(v["BQH_CACHE_BASE"]+slot*0x100000+v["CT_TAIL"],16384+129*256)
        trace=[];events=[];errors=[];moves=[];zeros=[];phases=[];failure=None
        samples_enabled=True

        @op
        def callback(tag,rank,a,b,n):
            try:
                events.append((tag,rank))
                if len(events)-1==failure:return 0
                layer=word("fm_desc").value
                assert layer in layers
                hist,state,conv,rp=slots(layer)
                if tag in (4,9,10,11):phases.append((tag,layer))
                if tag==4:
                    assert a==layer
                elif tag==11:
                    assert with_projection and rank==3 and layer==2
                elif tag==10:
                    assert with_ple and events[-2]==(9,3)
                elif tag==9:
                    assert with_experts and a==ct.addressof(word("fm_desc"))
                elif tag==3:
                    if a in (hist,state,v["HC_R"]):
                        moves.append((rank,a,b,n))
                        assert (a,b,n) in input_copies(layer)
                    else:
                        i=(a-v["OD_GATE"])//96
                        assert 0<=i<4 and (a,b,n)==(v["OD_GATE"]+96*i,v["OD_RAW"]+128*i,96)
                elif tag==2 and a in (conv,rp):
                    assert n=={conv:40960,rp:v["REC_PENDING_BYTES"]}[a]
                    zeros.append((rank,a,n))
                    assert ct.string_at(b,n)==bytes(n)
                elif tag==2 and a==v["OD_STEP"]:
                    assert n==8 and ct.string_at(b,n)==bytes([1,0,0,0,0,0,0,0])
                elif tag in readbacks:
                    assert samples_enabled and b==length and (a,n)==readbacks[tag]
                    assert layer==(2 if tag>=150 else 0)
                    trace.append((b,tag,rank))
                elif tag>=0x444e11:
                    q=lambda off:ct.c_uint64.from_address(a+off).value
                    u=lambda off:ct.c_uint32.from_address(a+off).value
                    if tag==0x444e12:
                        assert (q(0x178),q(0x180),q(0x188),u(0x198))==(hist,conv,v["OD_ACCEPT"],4)
                    elif tag==0x444e13:
                        assert (q(0x198),q(0x1a0),q(0x1a8),q(0x1b0),u(0x1c0))==(state,rp,v["OD_ACCEPT"],v["OD_STEP"],4)
                        assert (u(0x174),u(0x178))==(4*rank,12*rank)
                    elif tag==0x444e15:
                        assert q(0x188)==v["OD_PART"] and u(0x194)==4
                    else:assert tag in (0x444e11,0x444e14)
                else:assert tag in (2,5)
                return 1
            except Exception as exc:
                errors.append((tag,rank,str(exc)))
                return 0

        ct.c_void_p.in_dll(lib,"callback").value=ct.cast(callback,ct.c_void_p).value
        def run(fail=None,depth=49,ready=1):
            nonlocal failure,samples_enabled
            trace.clear();events.clear();errors.clear();moves.clear();zeros.clear();phases.clear()
            failure=fail;samples_enabled=depth==49
            word("s2_rows_valid").value=ready;word("vf_depth").value=depth
            assert lib.run()==int(fail is None and ready) and not errors,errors
            assert word("fm_desc").value==919
            if fail is not None:assert len(events)==fail+1
        run()
        expected=[(length,field,rank) for rank in range(4) for field in range(138,143)]
        prefix_fields=list(range(150,153 if with_history else 151))
        if with_trunk:prefix_fields.extend(range(165,176))
        if with_prefix:expected.extend((length,depth,r) for r in range(4) for depth in prefix_fields)
        assert trace==expected
        expected_phases=[(4,0)]
        if with_experts:expected_phases.append((9,0))
        if with_ple:expected_phases.append((10,0))
        if with_prefix:expected_phases.extend(((4,1),(9,1),(4,2),(9,2)))
        if with_projection:expected_phases.append((11,2))
        assert phases==expected_phases
        assert moves==[(rank,*copy) for layer in layers for rank in range(4) for copy in input_copies(layer)]
        assert zeros==[(rank,addr,n) for layer in layers for rank in range(4)
                      for addr,n in zip(slots(layer)[2:],(40960,v["REC_PENDING_BYTES"]))]
        forward=[2,2,2,5,2,2,0x444e11,3,3,3,3,0x444e12,0x444e13,0x444e14,2,2,0x444e15]
        for rank in range(4):
            tags=[t for t,r in events if r==rank and t not in (4,9,10,11)]
            expected_tags=[3,3,2,2,3,138,139]+forward+[140,141,142]
            if with_prefix:expected_tags+=2*([3,3,2,2]+forward)+[150]
            if with_history:expected_tags.extend((151,152))
            if with_trunk:expected_tags.extend(range(165,176))
            assert tags==expected_tags,(rank,tags)
            descriptor=ct.addressof(ct.c_uint8.in_dll(lib,"od_desc"))+rank*v["OD_DESC_BYTES"]
            assert ct.c_uint64.from_address(descriptor+24).value==retained+0x200000*layers[-1]
        steps=len(events)
        for i in range(steps):run(fail=i)
        run(ready=0);assert not events
        run(depth=24);assert not trace
        assert sum(0x444e11<=tag<=0x444e15 for tag,_ in events)==20*len(layers)
        run()
        return trace.copy()

"""Exercise the assembled draft mixer dispatches and compare their output descriptors."""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from check_guest_draft_head import CALL, HOST_CALLS
from check_guest_final_mixer import check_launch
from check_prefill_gather import assemble
from check_projection_replay import macro

WEIGHTS_SHA = "b477b9e60203f6b395978e5773dfcb64c62a171ecac05ab33c344965ed683d9d"
WRAPPER = """
default rel
section .text
%define ZC_EW 0x2100000000
%define ZC_EN (ZC_EW+2*6656000)
%define ZC_SUM 0x2200000000
%define MA_PART 0x2300000000
%define MA_HH (MA_PART+4*10*336*4)
%define MA_RINV ((MA_HH+320*2+255)&~255)
global run
run:
    mov [callback],rdi
    mov [vf_depth],esi
    jmp cm_run
""" + HOST_CALLS + """
%include "build/zm_dispatch.inc"
%include "drivers/nvidia_ga10x/mtp_prefill_chain_mixer.inc"
pm_weights: incbin "build/pm_weights.bin"
hc_down: incbin "build/hc_down.sass"
hc_down_end:
hc_mid: incbin "build/hc_mid.sass"
hc_mid_end:
hc_up: incbin "build/hc_up.sass"
hc_up_end:
section .bss
descriptor: resb 0x300
callback: resq 1
vf_depth: resd 1
vf_buffer: resq 1
section .note.GNU-stack noalloc noexec nowrite progbits
"""


def exercise(image,nasm,wrapper,uploads,kernels,buffers,check_launch,second=False,*,success=1):
    fw=image/"firmware"
    driver=fw/"drivers/nvidia_ga10x"
    length=json.loads((image/"reload/verification.json").read_bytes())["length"]
    source=macro(driver/"ga10x_dn_rec.inc","rec_ptr")+macro(driver/"ga10x_dn_rec.inc","rec_launch_shape")
    token_pos=length+int(second)
    wrapper=wrapper.replace("shl rax,8\n    or rax,r8","shl rax,16\n    or rax,r8")
    source+=macro(driver/"mtp_prefill_draft_head.inc","zh_sample")+f"%define PW_LENGTH {length}\n"+wrapper
    with TemporaryDirectory() as tmp:
        lib=assemble(fw,Path(tmp)/"guest",source,nasm)
        lib.run.argtypes=[CALL,ct.c_int]

        def run(depth,fail=None):
            plan=[]
            for rank in range(4):
                plan.append((0,rank,0))
                plan.extend((2,rank,slot) for slot in range(len(uploads[rank])))
                plan.extend((3,rank,slot) for slot in range(kernels if isinstance(kernels,int) else kernels[rank]))
                if depth==49:
                    plan.extend((4,rank,field) for field in buffers[rank])
            calls=[];samples=[];errors=[]
            @CALL
            def call(event,a,b,c):
                index=len(calls)
                try:
                    kind,rank,field=plan[index]
                    calls.append(event)
                    assert kind==event
                    if kind==0:
                        assert a==rank
                    elif kind==2:
                        addr,size,digest=uploads[rank][field]
                        assert (a,c)==(addr,size)
                        if fail is None:
                            assert hashlib.sha256(ct.string_at(b,c)).hexdigest()==digest
                    elif kind==3:
                        check_launch(rank,field,ct.string_at(a,0x200))
                    elif kind==4:
                        assert (a,b)==buffers[rank][field] and c==(rank<<40|field<<24|token_pos<<8|1)
                        samples.append((token_pos,field,rank))
                    return int(index!=fail)
                except Exception as error:
                    errors.append((index,event,repr(error)))
                    return 0
            outcome=lib.run(call,depth)
            assert not errors,errors
            assert outcome==(success if fail is None else 0) and len(calls)==(len(plan) if fail is None else fail+1)
            return samples,calls

        samples,events=run(49)
        assert not run(24)[0]
        failures=[i for i,kind in enumerate(events) if kind]
        for i in failures:
            run(49,i)
    return samples,dict(rank_weight_uploads=events.count(2),kernel_dispatches=events.count(3),checked_endpoints=len(samples),
                        checked_failures=len(failures),physical_execution=False)


def mixer_storage(fw, wrapper, slot, scratch, digest):
    size = 6894080
    config = json.loads((fw.parent/"reload/verification.json").read_bytes())
    if "draft_mixer_bytes_per_rank" not in config:
        return wrapper, [scratch]*4, [[(scratch, size, digest)] for _ in range(4)]
    # Distinct simulated target-head addresses make a wrong rank or slot observable.
    heads = [(rank+1) << 36 for rank in range(4)]
    head_bytes = 62080*(2560+40+4) + (fw/"build/head_final.bin").stat().st_size
    weights = [head + head_bytes + slot*size for head in heads]
    source = fw/"drivers/nvidia_ga10x/mtp_prefill_mixer.inc"
    definitions = ("%define QFN_RESIDENT_DRAFT_MIXERS 1\n" + f"HT_BYTES equ {head_bytes}\n"
                   + f"DM_BYTES_PER_MIXER equ {size}\n" + macro(source,"dm_bind")
                   + macro(source,"dm_weight_ptr"))
    wrapper += "\nsection .rodata\nalign 8\nht_bound: dq " + ",".join(map(str,heads)) + "\n"
    return definitions + wrapper, weights, [[] for _ in heads]


def check(image,nasm,ffn=False,second=False):
    fw=image/"firmware"
    programs=[(fw/"build"/f"hc_{k}.sass").read_bytes() for k in ("down","mid","up")]
    weight,residual,part=0x2100000000,0x2200000000,0x2300000000
    hh=part+4*10*336*4
    inv=(hh+640+255)&~255
    injection=weight+6894080
    x=injection+256
    xh=x+5120
    depth=105
    pin=WEIGHTS_SHA
    wrapper=WRAPPER
    if second and not ffn:
        wrapper="%define S2_VERIFY_HEADS 1\n"+wrapper.replace("jmp cm_run","jmp c2_mixer")
        wrapper=wrapper.replace("pm_weights: incbin","c2_heads:\n    mov eax,1\n    ret\npm_weights: incbin")
    if ffn:
        from prefill_ffn_replay import WEIGHT_HASH
        depth=119;pin=WEIGHT_HASH
        injection=(xh+5120+255)&~255
        x=injection+256;xh=x+5120
        if second:
            wrapper="%define S2_VERIFY_FFN 1\n"+wrapper
        entry="c2_ffn" if second else "cf_run"
        wrapper=wrapper.replace("jmp cm_run","jmp "+entry).replace("pm_weights: incbin", """
%include "drivers/nvidia_ga10x/mtp_prefill_chain_ffn.inc"
pf_weights: incbin "build/pf_weights.bin"
pm_weights: incbin""")
    buffers={depth:(injection,16),depth+1:(x,5120),depth+2:(xh,5120)}
    wrapper,weights,uploads=mixer_storage(fw,wrapper,int(ffn),weight,pin)
    def launch(rank,slot,desc):
        check_launch(desc,slot,programs,weights[rank],residual,part,hh,inv,injection,x,xh)
    return exercise(image,nasm,wrapper,uploads,3,[buffers]*4,launch,second)


def following_final_layout(image):
    import struct
    from check_guest_target_dn import image_symbols
    fw=image/"firmware/build"
    flags=json.loads((fw/"s2_target_flags.json").read_bytes())
    assert "S2_FOLLOWUP_FINAL_MIXER" in flags
    names="CM_W ZC_SUM EC_CARRY MA_PART MA_HH MA_RINV ZM_X ZM_XH S2_ACCEPT HT_CACHE".split()
    a=image_symbols(image,{k:k for k in names},flags)
    slots=max(v[3] for v in struct.iter_unpack("<4i",(fw/"pp_layout.bin").read_bytes()))
    spans=[(a[key],size) for key,size in (("CM_W",6894080),("ZC_SUM",40960),("EC_CARRY",40960),
           ("MA_PART",4*10*336*4),("MA_HH",640),("MA_RINV",256),("ZM_X",5120),("ZM_XH",5120),
           ("S2_ACCEPT",76),("HT_CACHE",slots*1040))]
    for i,(start,size) in enumerate(spans):
        assert all(start+size<=other or other+width<=start for other,width in spans[i+1:])
    return a


def check_final(image,nasm,second=False,*,following_layout=None):
    fw=image/"firmware"
    programs=[(fw/"build"/f"hc_{k}.sass").read_bytes() for k in ("down","mid","up")]
    weight,residual,part=0x2100000000,0x2200000000,0x2300000000
    hh=part+4*10*336*4
    inv=(hh+640+255)&~255
    x=inv+256
    xh=x+5120
    wrapper=WRAPPER.replace("jmp cm_run","jmp cz_run").replace("pm_weights: incbin", """
%define ZM_X (MA_RINV+256)
%define ZM_XH (ZM_X+5120)
%define EC_CARRY 0x2000000000
%define CZ_VERIFY_CHAIN_FINAL_MIXER 1
%include "drivers/nvidia_ga10x/mtp_prefill_chain_carry.inc"
zm_weights: incbin "build/zm_weights.bin"
pm_weights: incbin""")
    if second:
        wrapper="%define S2_VERIFY_FINAL_MIXER 1\n"+wrapper.replace("jmp cz_run","jmp c2_final_mixer")
    success=1
    if second and json.loads((image/"reload/verification.json").read_bytes())["projection_samples"].get("second_chain_draft_head"):
        wrapper="%define S2_VERIFY_DRAFT_HEAD 1\n"+wrapper.replace("section .bss","c2_draft_head:\n    mov eax,17\n    ret\nsection .bss")
        success=17
    first=128
    if following_layout is not None:
        assert not second
        a=following_layout
        weight,residual,part,hh,inv,x,xh=(a[k] for k in ("CM_W","ZC_SUM","MA_PART","MA_HH","MA_RINV","ZM_X","ZM_XH"))
        wrapper="%define S2_FOLLOWUP_FINAL_MIXER 1\n"+wrapper.replace("jmp cz_run","jmp nx_final_mixer")
        for symbol,old in (("ZC_EW","0x2100000000"),("ZC_SUM","0x2200000000"),("MA_PART","0x2300000000"),
                           ("EC_CARRY","0x2000000000")):
            value={"ZC_EW":weight,"ZC_SUM":residual,"MA_PART":part,"EC_CARRY":a["EC_CARRY"]}[symbol]
            wrapper=wrapper.replace(f"%define {symbol} {old}",f"%define {symbol} {value}")
        flags=json.loads((fw/"build/s2_target_flags.json").read_bytes())
        if "S2_FOLLOWUP_HEAD" in flags:
            successor="nx_select_head" if "S2_LAST_PROPOSAL" in flags else "nx_head"
            flag="S2_LAST_PROPOSAL" if "S2_LAST_PROPOSAL" in flags else "S2_FOLLOWUP_HEAD"
            wrapper=f"%define {flag} 1\n"+wrapper.replace("section .bss",f"{successor}:\n    mov eax,29\n    ret\nsection .bss")
            success=29
        first=243
    pin="6a0c5706a3cb7163e7a04627a111d272b8845292ed5e88c2dabb06b43a73d2aa"
    wrapper,weights,uploads=mixer_storage(fw,wrapper,2,weight,pin)
    def launch(rank,slot,desc):
        check_launch(desc,slot,programs,weights[rank],residual,part,hh,inv,0,x,xh)
    return exercise(image,nasm,wrapper,uploads,3,[{first:(x,5120),first+1:(xh,5120)}]*4,launch,second,success=success)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("image",type=Path);p.add_argument("nasm",type=Path)
    p.add_argument("--ffn",action="store_true")
    p.add_argument("--final",action="store_true")
    p.add_argument("--second",action="store_true")
    a=p.parse_args()
    print(json.dumps((check_final(a.image,a.nasm,a.second) if a.final else check(a.image,a.nasm,a.ffn,a.second))[1]))

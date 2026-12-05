"""Run the assembled guest gather against four distinct CPU memory banks."""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np

from check_projection_replay import macro
from prefill_gather import window_plan

ROWS, H = 512, 2560
ROW_BYTES = 2*H
XH, X, RAM = 0x2200000000, 0x2300000000, 0x1100000000
WRAPPER = """
default rel
%define BP_ROWS 512
%define PC_DMA_BYTES (512*5120)
%define BP_XH 0x2200000000
%define BP_X 0x2300000000
%include "build/bl_recast.inc"
%macro hc_launch 8
    lea rdi,[descriptor]
    xor eax,eax
    mov ecx,0x300/8
    rep stosq
    lea rbx,[descriptor]
    mov dword [rbx+14*4],1
    rec_launch_shape %5,%6,%7
    lea rax,[%1]
    mov [code],rax
    mov dword [meta],%2-%1
    mov dword [meta+4],%3
    mov dword [meta+8],%4
%endmacro
%macro qs_submit 0
    call submit
    test eax,eax
    jz .failed
%endmacro
section .text
global run
run:
    mov [bp_prompt_no],edi
    mov [bp_position],esi
    mov [on_rank],rdx
    mov [on_copy],rcx
    mov [on_kernel],r8
    jmp pg_window
%macro callback 2
%1:
    push rbp
    mov rbp,rsp
    and rsp,-16
    call [%2]
    mov rsp,rbp
    pop rbp
    ret
%endmacro
callback red_select,on_rank
callback m2_dma_copy,on_copy
callback submit,on_kernel
bp_recast: incbin "build/bp_recast.sass"
bp_recast_end:
%include "drivers/nvidia_ga10x/mtp_prefill_gather.inc"
section .bss
global descriptor,code,meta
descriptor: resb 0x300
code: resq 1
meta: resd 3
bp_position: resd 1
bp_prompt_no: resd 1
on_rank: resq 1
on_copy: resq 1
on_kernel: resq 1
section .note.GNU-stack noalloc noexec nowrite progbits
"""

# Include signed zero, subnormals, and nearest-even ties in both directions.
PATTERN = np.array([0,0x8000,1,0x8003,0x1804,0x180c,0x2c03,0x2c04,
                    0x2c05,0x2c0c,0x3ca5,0xbcfa,0x57fe,0xd7fe,0x8448],dtype="<u2")


def reference_word(half):
    value = struct.unpack("<e",struct.pack("<H",half))[0]*16
    bits, = struct.unpack("<I",struct.pack("<f",value))
    high, low = divmod(bits,65536)
    return high + int(low>32768 or (low==32768 and high%2))


def exercise(lib, case, start, owners, failure=None, sources=None, inspect=None):
    # Rank-local inputs differ even for the same token and column. Poison
    # non-owner rows so copying the wrong producer cannot pass by coincidence.
    cols=np.arange(H)
    row_id=np.arange(ROWS)[:,None]
    banks=np.stack([PATTERN[(row_id*3+cols+case+start//512+rank*7)%len(PATTERN)]
                    for rank in range(4)])
    x=np.full_like(banks,0xcafe)
    words=set(map(int,PATTERN))
    if sources:
        for (token,field),raw in sources.items():
            off=token-start
            if not 0<=off<len(owners):
                continue
            owner=owners[off]
            ranks=range(4) if owner is None else [owner]
            row=np.frombuffer(raw,"<u2")
            for rank in ranks:
                (banks if field=="xh" else x)[rank,off]=row
            if field=="xh":
                words.update(map(int,np.unique(row)))
    original=banks.copy()
    expect_h=original.copy()
    expect_x=x.copy()
    col_order=(cols&~63)|(cols&1)|((cols>>2)&14)|((cols&6)<<3)
    inverse=(cols&~63)|(cols&1)|((cols&14)<<2)|((cols&48)>>3)
    decode=np.zeros(65536,dtype="<u2")
    for half in words:
        decode[half]=reference_word(half)
    for row,owner in enumerate(owners):
        if owner is not None:
            expect_h[:,row]=original[owner,row]
            expect_x[:,row]=decode[original[owner,row,col_order]]
    calls=[]
    errors=[]
    current=3
    staged=None
    waiting=set()
    rank_cb=ct.CFUNCTYPE(None,ct.c_uint32)
    copy_cb=ct.CFUNCTYPE(ct.c_int,ct.c_uint64,ct.c_uint64,ct.c_uint32)
    kernel_cb=ct.CFUNCTYPE(ct.c_int)
    lib.run.argtypes=[ct.c_uint32,ct.c_uint32,rank_cb,copy_cb,kernel_cb]

    @rank_cb
    def select(rank):
        nonlocal current
        if rank>3: errors.append(f"Invalid rank {rank}")
        current=rank

    def event(kind,off,n):
        calls.append((kind,current,off,n))
        return len(calls)-1!=failure

    @copy_cb
    def copy(dst,src,size):
        nonlocal staged,waiting
        try:
            assert (dst==RAM) != (src==RAM)
            addr=src if dst==RAM else dst
            off,rem=divmod(addr-XH,ROW_BYTES)
            n,tail=divmod(size,ROW_BYTES)
            assert not rem and not tail and 0<n<=len(owners)-off and off>=0
            if dst==RAM:
                assert not waiting and all(owner==current for owner in owners[off:off+n])
                if not event("read",off,n):return 0
                staged=(off,n,banks[current,off:off+n].copy())
                waiting=set(range(4))-{current}
            else:
                assert current in waiting and (off,n)==staged[:2]
                if not event("write",off,n):return 0
                banks[current,off:off+n]=staged[2]
                waiting.remove(current)
            return 1
        except Exception as err:
            errors.append(repr(err))
            return 0

    @kernel_cb
    def submit():
        try:
            assert not waiting
            buf=bytes((ct.c_ubyte*0x300).in_dll(lib,"descriptor"))
            addr,target,pairs=struct.unpack_from("<3Q",buf,0x260)
            off,rem=divmod(addr-XH,ROW_BYTES)
            n,tail=divmod(pairs,H//2)
            assert not rem and not tail and off>=0 and 0<n<=len(owners)-off
            assert target==X+off*ROW_BYTES and None not in owners[off:off+n]
            assert struct.unpack_from("<3I",buf,48)==(64,1,1)
            assert struct.unpack_from("<6I",buf,256)==(256,1,1,64,1,1)
            size,regs,shared=(ct.c_uint32*3).in_dll(lib,"meta")
            code=ct.string_at(ct.c_void_p.in_dll(lib,"code").value,size)
            assert (regs,shared)==(16,0) and hashlib.sha256(code).hexdigest()=="5f43fe58c0b67c347b501a798116ddad2edb4a3c79f923d9350bf270616b951c"
            if not event("recast",off,n):return 0
            # Emulate only the submitted stock conversion. Compare to the scalar
            # oracle above in logical column order after the guest finishes.
            fp=(banks[current,off:off+n].view("<f2").astype("<f4")*16).view("<u4")
            dst=x[current,off:off+n]
            dst[:,inverse]=(fp+0x7fff+((fp>>16)&1))>>16
            return 1
        except Exception as err:
            errors.append(repr(err))
            return 0

    def run():
        return lib.run(case,start,select,copy,submit)
    if failure is not None:
        assert run()==0 and len(calls)==failure+1 and not errors,(calls,errors)
        # Re-enter with the partially modified banks and a new staging lifetime.
        staged=None
        waiting.clear()
        failure=None
        calls.clear()
    assert run()==1 and current==3 and not waiting and not errors,(calls,errors)
    np.testing.assert_array_equal(banks,expect_h)
    np.testing.assert_array_equal(x,expect_x)
    if inspect:
        inspect(case,start,len(owners),banks,x)
    gathered=sum(owner is not None for owner in owners)
    for kind,mult in (("read",1),("write",3),("recast",4)):
        assert sum(n for op,rank,off,n in calls if op==kind)==gathered*mult
    return calls



def check_planner():
    def tile(pos,n,rank,scope="owned",packed=True):
        fields=["x","xh"] if packed else ["x"]
        return dict(position=pos,rows=n,rank=rank,scope=scope,fields=fields)

    replicated=[tile(4,3,r,"replicated",False) for r in range(4)]
    mixed=[tile(0,1,1),tile(1,2,1),tile(3,1,2),*replicated,tile(7,1,0)]
    assert list(window_plan(mixed,8))==[(0,1,0,3),(0,2,3,1),(0,0,7,1),
                                         (0,4,0,4),(0,4,7,1)]
    invalid=[
        (mixed[:-1],8), (mixed+[mixed[0]],8), (mixed[1:],8),
        (mixed[:-1]+[tile(7,1,4)],8), (mixed[:-1]+[tile(7,1,0,packed=False)],8),
        (mixed[:-2]+mixed[-1:],8), (mixed[:-1]+[tile(7,1,0,"unknown")],8),
        (mixed[:-1]+[tile(6,2,0)],8), ([tile(0,513,0)],513),
        ([tile(0,0,0)],8), ([tile(0,9,0)],8),
        ([tile(0,1,0),tile(0,1,1)],1), ([tile(0,1,0,"replicated")]*4,1),
    ]
    for tiles,length in invalid:
        try:
            list(window_plan(tiles,length))
        except ValueError:
            continue
        raise AssertionError("Invalid gather plan accepted")
    return len(invalid)


def assemble(fw,root,src,nasm):
    root.mkdir()
    (root/"test.asm").write_text(src)
    subprocess.run([nasm,"-Wall","-Werror","-felf64","-I"+str(fw)+"/",root/"test.asm",
                    "-o",root/"test.o"],cwd=root,check=True)
    subprocess.run(["cc","-shared","-Wl,-Bsymbolic",root/"test.o","-o",root/"test.so"],check=True)
    return ct.CDLL(str(root/"test.so"))


def edge_windows(fw,temp,src,nasm):
    # Alternate producer/replica spans within a single window and test the
    # largest permitted single read, using the same assembled guest code.
    plan="".join(f"    dd {case},{start},{owner},{off},{n}\n" for case,start,owner,off,n in [
        (0,0,1,0,3),(0,0,2,3,1),(0,0,0,7,1),(0,0,4,0,4),(0,0,4,7,1),
        (1,0,3,0,512),(1,0,4,0,512)])
    (temp/"edge-plan.inc").write_text(plan)
    driver=fw/"drivers/nvidia_ga10x/mtp_prefill_gather.inc"
    guest=driver.read_text().replace('"build/pg_plan.inc"',f'"{temp}/edge-plan.inc"')
    (temp/"edge.inc").write_text(guest)
    src=src.replace('"drivers/nvidia_ga10x/mtp_prefill_gather.inc"',f'"{temp}/edge.inc"')
    lib=assemble(fw,temp/"edge",src,nasm)
    exercise(lib,0,0,[1,1,1,2,None,None,None,0])
    exercise(lib,1,0,[3]*512)
    exercise(lib,1,512,[None]*70)


def attention_observer(fw,temp,nasm,capture,cases):
    # Run the real post-gather descriptors against the four resulting banks.
    # Only compare to stock where we have an independent producer sample.
    from check_projection_samples import WRAPPER as sample_wrapper
    src="%define PM_REPLAY_MIXER 1\n%define PQ_SAMPLE_INPUTS 1\n"+sample_wrapper
    probe=assemble(fw,temp/"attention",src,nasm).sample_window
    emit_type=ct.CFUNCTYPE(ct.c_int,ct.c_uint64,*([ct.c_uint32]*5))
    probe.argtypes=[ct.c_uint32]*5+[emit_type]
    sources=[]
    expected={}
    counts={"matched_fields":0,"unsampled_producer_fields":0}
    for case,name in enumerate(sorted(cases)):
        src_rows={}
        for section,suffix in (("prefill_mixer","mixer"),("prefill_qsa_inputs","qsa-inputs")):
            folder=capture/(name+"-"+suffix)
            for tile in cases[name][section]["tiles"]:
                pos,n,rank=(tile[k] for k in ("position","rows","rank"))
                for field in tile["fields"]:
                    if field not in ("x","xh"):
                        continue
                    data=(folder/f"r{rank}-p{pos}-{field}").read_bytes()
                    for i,token in enumerate(sorted({pos,pos+n-1})):
                        row=data[i*ROW_BYTES:(i+1)*ROW_BYTES]
                        if section=="prefill_mixer":
                            assert src_rows.setdefault((token,field),row)==row
                        else:
                            expected[case,rank,token,field]=row
        sources.append(src_rows)
    seen=set()
    def inspect(case,start,n,banks,x):
        errors=[]
        @emit_type
        def emit(address,size,rank,depth,token,rows):
            try:
                assert rows==1 and size==ROW_BYTES and depth in (58,59)
                field="x" if depth==58 else "xh"
                base=0x2600000000 if field=="x" else 0x2700000000
                offset,rem=divmod(address-base,ROW_BYTES)
                assert rem==0 and offset==token-start and 0<=offset<n
                key=case,rank,token,field
                assert key in expected and key not in seen
                seen.add(key)
                if (token,field) in sources[case]:
                    bank=x if field=="x" else banks
                    assert bank[rank,offset].tobytes()==expected[key],key
                    counts["matched_fields"]+=1
                else:
                    counts["unsampled_producer_fields"]+=1
                return 1
            except Exception as error:
                errors.append(repr(error))
                return 0
        assert probe(case,start,n,4,49,emit)==1 and not errors,errors
    return sources,inspect,counts,seen,expected


def check(image,capture,nasm):
    fw=image/"firmware"
    config=json.loads((image/"reload/verification.json").read_bytes())
    assert config["mtp_gather_transport"]=="shared guest RAM"
    cases=json.loads((capture/"manifest.json").read_bytes())["cases"]
    driver=fw/"drivers/nvidia_ga10x"
    src=macro(driver/"ga10x_dn_rec.inc","rec_launch_shape")+WRAPPER
    length=config["length"]
    counts={"read":0,"write":0,"recast":0}
    gathered=0
    failures=0
    attention_counts={}
    with tempfile.TemporaryDirectory() as directory:
        temp=Path(directory)
        lib=assemble(fw,temp/"captured",src,nasm)
        edge_windows(fw,temp,src,nasm)
        sources=[None]*len(cases)
        inspect=None
        if "qsa_file" in config["projection_samples"]:
            sources,inspect,attention_counts,seen,expected=attention_observer(fw,temp,nasm,capture,cases)
        fault_job=None
        for case,name in enumerate(sorted(cases)):
            owners=[None]*length
            for t in cases[name]["prefill_mixer"]["tiles"]:
                if t["scope"]=="owned":
                    n,pos=t["rows"],t["position"]
                    owners[pos:pos+n]=[t["rank"]]*n
            gathered+=sum(owner is not None for owner in owners)
            for start in range(0,length,512):
                window=owners[start:start+512]
                ops=exercise(lib,case,start,window,sources=sources[case],inspect=inspect)
                if ops and fault_job is None:fault_job=(case,start,window,ops)
                for op,_,_,_ in ops:counts[op]+=1
        if inspect:
            assert seen==set(expected)
        if fault_job:
            case,start,window,ops=fault_job
            for kind in ("read","write","recast"):
                # Fail late to exercise retries after earlier destinations completed.
                idx=max(i for i,op in enumerate(ops) if op[0]==kind)
                exercise(lib,case,start,window,idx)
                failures+=1
    return dict(length=length,owned_rows=gathered,replicated_rows=2*length-gathered,
                submissions=counts,retried_failures=failures,rejected_plans=check_planner(),
                directed_windows=3,physical_execution=False,**attention_counts)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("image","capture","nasm"):p.add_argument(key,type=Path)
    a=p.parse_args()
    print(json.dumps(check(a.image.resolve(),a.capture.resolve(),a.nasm),indent=2))

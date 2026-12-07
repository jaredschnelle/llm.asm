"""Exercise assembled balanced-head I/O, kernel descriptors, winner collection and failures."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

from check_prefill_gather import assemble
from check_projection_replay import macro

CALL = ct.CFUNCTYPE(ct.c_uint64,ct.c_uint64,ct.c_uint64,ct.c_uint64,ct.c_uint64)
BASE = 0x2100000000
RAM = 0x1100000000
HOST_CALLS = """
red_select:
    mov esi,edi
    xor edi,edi
    jmp dispatch
vb_read:
    mov esi,eax
    mov edi,1
    jmp dispatch
pm_upload:
    mov rcx,rdx
    mov rdx,rsi
    mov rsi,rdi
    mov edi,2
    jmp dispatch
submit:
    mov rsi,rdi
    mov edi,3
    jmp dispatch
vf_emit:
    ; Pack the rank, depth, position and row count for the checking callback.
    mov eax,ecx
    shl rax,8
    or rax,r8
    shl rax,16
    or rax,r9
    shl rax,8
    or rax,r10
    mov rcx,rax
    mov edi,4
    jmp dispatch
m2_dma_copy:
    mov rax,0x1100000000
    cmp rdi,rax
    jne .bad
    lea rcx,[vf_buffer]
    mov edi,5
    jmp dispatch
.bad:
    xor eax,eax
    ret
dispatch:
    push rbp
    mov rbp,rsp
    and rsp,-16
    call [callback]
    mov rsp,rbp
    pop rbp
    ret
%macro hc_launch 8
    lea rdi,[descriptor]
    xor eax,eax
    mov ecx,0x300/8
    rep stosq
    lea rbx,[descriptor]
    rec_launch_shape %5,%6,%7
    lea rax,[%1]
    mov [rdi+0x30],rax
    mov dword [rdi+0x38],%2-%1
    mov dword [rdi+0x3c],%3
    mov dword [rdi+0x40],%4
%endmacro
%macro qs_submit 0
    call submit
    test eax,eax
    jz .failed
%endmacro
"""
WRAPPER = """
default rel
section .text
%define ZM_X 0x2100000000
%define ZM_XH (ZM_X+5120)
%define M2_VA_SMOKE_VRAM ZM_X
%define PF_ARENA_MIB 48
global run
run:
    mov [callback],rdi
    mov [vf_depth],esi
    jmp zh_run
""" + HOST_CALLS + """
hd_local: incbin "build/head_local.sass"
hd_local_end:
hd_final: incbin "build/head_final.sass"
hd_final_end:
section .bss
descriptor: resb 0x300
callback: resq 1
vf_depth: resd 1
vf_buffer: resq 1
section .text
"""


def preload_heads(lib, build, spans, sentinel):
    """Check the real combined allocation walk with modeled expert and head transfers."""
    table = struct.unpack_from("<200I", (build/"re_preload.bin").read_bytes())
    head_bound = (ct.c_uint64 * 4).in_dll(lib, "zh_bound")
    expert_bound = (ct.c_uint64 * 4).in_dll(lib, "re_bound")
    callback = ct.c_void_p.in_dll(lib, "callback")
    lib.re_preload_rank.argtypes = [ct.c_uint, ct.c_uint64, ct.c_uint64]
    addresses, total_chunks = [], 0
    for rank, (sector, weights, _, mapping) in enumerate(spans):
        base = (rank + 1) << 36
        expert_bytes = (table[rank*50+49] - table[rank*50]) * 506880
        head = base + expert_bytes
        capacity = expert_bytes + weights + mapping
        plan = [(0, rank, 0, 0)]
        for offset in range(0, weights+mapping, 262144):
            size = min(262144, weights+mapping-offset)
            plan.extend([(1, sector+offset//512, size, 0),
                         (2, head+offset, ct.addressof(sentinel), size)])
        events = []
        failure = None

        @CALL
        def event(kind, a, b, c):
            if kind == 0:
                events.append((0, a, 0, 0))
            elif kind == 1:
                events.append((1, a, b, 0))
            else:
                events.append((kind, a, b, c))
            if len(events) == failure:
                return 0
            return ct.addressof(sentinel) if kind == 1 else 1

        callback.value = ct.cast(event, ct.c_void_p).value
        assert lib.re_preload_rank(rank, base, capacity-1) == 0 and not events
        for failure in (2, len(plan)):
            events.clear()
            assert lib.re_preload_rank(rank, base, capacity) == 0
            assert events == plan[:failure] and head_bound[rank] == expert_bound[rank] == 0
        failure = None
        events.clear()
        assert lib.re_preload_rank(rank, base, capacity) == 1
        assert events == plan and head_bound[rank] == head and expert_bound[rank] == base
        events.clear()
        assert lib.re_preload_rank(rank, base, capacity) == 1 and not events
        assert lib.re_preload_rank(rank, base+256, capacity) == 0 and not events
        addresses.append(head)
        total_chunks += (len(plan)-1)//2
    return addresses, total_chunks


def check(image,nasm,chained=False,*,second=False,accepted=False,following=False,last=False):
    fw=image/"firmware"
    build=fw/"build"
    config=json.loads((image/"reload/verification.json").read_bytes())
    flag_file=build/"s2_target_flags.json"
    resident_head=flag_file.exists() and "QFN_RESIDENT_DRAFT_HEAD" in json.loads(flag_file.read_bytes())
    length=config["length"]
    resident=config["projection_samples"].get("second_chain_draft_head",False)
    if second and not (chained and resident):
        raise ValueError("The third head needs a staged three-proposal image")
    # Independent pinned-media layout and kernel ABI, as consumed by stock Chevron.
    spans=list(struct.iter_unpack("<4I",(build/"zh_extents.bin").read_bytes()))
    assert len(spans)==4 and all(w==42598400 and m==65536 and b==a+w//512 for a,w,b,m in spans)
    weight=BASE+10240
    mapping=weight+42598400
    logits=mapping+65536
    pair=logits+65536
    table=pair+256
    token=table+256
    first_token=token
    if resident and chained:
        token+=8 if second else 4
    field=130 if chained else 92
    pos=length+int(second) if chained else length-1
    buffers={field:(logits,65536),field+1:(pair,8),field+2:(table,32),field+3:(token,4)}
    if second:
        buffers[134]=(first_token,12)
    programs=[(build/n).read_bytes() for n in ("zh_gemv.sass","head_local.sass","head_final.sass")]
    shapes=[(64,1,1,1024,1,1),(1024,1,1,1,1,1),(32,1,1,1,1,1)]
    regs=[(40,4096),(13,256),(30,0)]
    pointers=[{0x160:weight,0x168:weight+16384*2560,0x178:BASE,0x188:logits},
              {0x160:logits,0x170:pair,0x178:mapping},{0x160:table,0x170:token}]
    ints=[{0x170:2560,0x180:2560,0x190:16384,0x194:1},{0x168:16384,0x16c:0},{0x168:4,0x16c:1}]
    pairs=[struct.pack("<fI",rank+.25,324-rank) for rank in range(4)]
    local_fields = (field, field+1)
    merged_fields = range(field+2,field+4+int(second))
    wrapper=WRAPPER
    if accepted:
        import hashlib
        from check_guest_target_dn import image_symbols
        from prefill_draft_head import GEMV, ARGMAX

        assert not chained and not second
        flags=json.loads((build/"s2_target_flags.json").read_bytes())
        assert "S2_ACCEPTED_HEAD" in flags
        names="ZM_X ZM_XH ZH_W ZH_MAP ZH_ID AH_LOG AH_PAIR AH_ALL AH_IDS AH_NEXT AA_X EC_CARRY HT_CACHE AP_SUM S2_ACCEPT TR_QS_STATE M2_VA_SMOKE_VRAM PF_ARENA_MIB".split()
        v=image_symbols(image,{n:n for n in names},flags)
        weight,mapping,logits,pair,table,token=(v[n] for n in ("ZH_W","ZH_MAP","AH_LOG","AH_PAIR","AH_ALL","AH_IDS"))
        assert (mapping,logits,pair,table,token)==(weight+42598400,v["ZH_ID"]+256,logits+4*65536,pair+256,table+256)
        assert v["AH_NEXT"]==v["S2_ACCEPT"]+64 and v["AH_NEXT"]+12<=v["TR_QS_STATE"]
        slots=max(row[3] for row in struct.iter_unpack("<4i",(build/"pp_layout.bin").read_bytes()))
        active=[(weight,42598400+65536),(v["ZH_ID"],12),(logits,token+16-logits),(v["AA_X"],20480),
                (v["HT_CACHE"],slots*1040),(v["EC_CARRY"],40960),(v["AP_SUM"],163840),(v["S2_ACCEPT"],76)]
        for index,(start,size) in enumerate(active):
            assert all(start+size<=other or other+length<=start for other,length in active[index+1:])
        pos=length
        local_fields=(210,)
        merged_fields=(211,212,213)
        buffers={210:(pair,32),211:(table,128),212:(token,16),213:(v["AH_NEXT"],4)}
        programs.append((build/"ah_select.sass").read_bytes())
        selector=json.loads((Path(__file__).resolve().parents[1]/"mtp/accept-check.json").read_bytes())["kernels"]["draft0"]
        assert [hashlib.sha256(code).hexdigest() for code in programs]==[GEMV,ARGMAX["head_local.sass"],ARGMAX["head_final.sass"],selector["sha256"]]
        shapes[1]=(1024,1,1,4,1,1)
        shapes.append((32,1,1,1,1,1))
        regs.append((10,0))
        pointers=[{0x160:weight,0x168:weight+16384*2560,0x178:v["AA_X"],0x188:logits},
                  {0x160:logits,0x170:pair,0x178:mapping},{0x160:table,0x170:token},
                  {0x160:token,0x168:v["S2_ACCEPT"]+28,0x170:v["AH_NEXT"]}]
        ints[0][0x194]=4
        ints[2][0x16c]=4
        ints.append({})
        pairs=[b"".join(struct.pack("<fi",rank+row/4,1000+rank*4+row) for row in range(4)) for rank in range(4)]
        wrapper=wrapper.replace("jmp zh_run","jmp s2_accepted_draft_head").replace("vf_buffer: resq 1","vf_buffer: resq 4")
        for name in ("ZM_X","ZM_XH","M2_VA_SMOKE_VRAM","PF_ARENA_MIB"):
            wrapper="\n".join(f"%define {name} {v[name]}" if line.startswith(f"%define {name} ") else line for line in wrapper.split("\n"))
        wrapper+="".join(f"%define {n} {v[n]}\n" for n in ("AA_X","S2_ACCEPT","TR_QS_STATE"))
    assert not last or following
    if following:
        import hashlib
        from check_guest_target_dn import image_symbols
        from prefill_draft_head import GEMV, ARGMAX

        assert not (accepted or second or chained)
        flags=json.loads((build/"s2_target_flags.json").read_bytes())
        assert "S2_FOLLOWUP_HEAD" in flags
        names=("ZM_X ZM_XH ZH_W ZH_MAP ZH_LOG ZH_PAIR ZH_ALL ZH_ID AH_NEXT AA_X "
               "S2_ACCEPT TR_QS_STATE HT_CACHE EC_CARRY M2_VA_SMOKE_VRAM PF_ARENA_MIB").split()
        v=image_symbols(image,{name:name for name in names},flags)
        weight,mapping,logits,pair,table,token=(v[n] for n in ("ZH_W","ZH_MAP","ZH_LOG","ZH_PAIR","ZH_ALL","AH_NEXT"))
        assert v["AH_NEXT"]==v["S2_ACCEPT"]+64 and token+12<=v["TR_QS_STATE"]
        slots=max(row[3] for row in struct.iter_unpack("<4i",(build/"pp_layout.bin").read_bytes()))
        spans_in_use=[(weight,42598400),(mapping,65536),(logits,65536),(pair,8),(table,32),
                      (v["ZH_ID"],12),(v["ZM_X"],5120),(v["ZM_XH"],5120),(v["HT_CACHE"],slots*1040),
                      (v["EC_CARRY"],40960),(v["S2_ACCEPT"],64),(token,4),(token+4,4),(token+8,4)]
        for i,(start,size) in enumerate(spans_in_use):
            assert all(start+size<=other or other+n<=start for other,n in spans_in_use[i+1:])
        assert [hashlib.sha256(code).hexdigest() for code in programs]==[GEMV,ARGMAX["head_local.sass"],ARGMAX["head_final.sass"]]
        token+=4*int(last)
        pos=length
        local_fields,merged_fields=(245,),(246,247,248)
        buffers={245:(pair,8),246:(table,32),247:(token+4,4),248:(token,8)}
        pointers=[{0x160:weight,0x168:weight+16384*2560,0x178:v["ZM_X"],0x188:logits},
                  {0x160:logits,0x170:pair,0x178:mapping},{0x160:table,0x170:token+4}]
        wrapper="%define S2_FOLLOWUP_HEAD 1\n"+wrapper.replace("jmp zh_run","jmp nx_head")
        for name in ("ZM_X","ZM_XH","M2_VA_SMOKE_VRAM","PF_ARENA_MIB"):
            wrapper="\n".join(f"%define {name} {v[name]}" if line.startswith(f"%define {name} ") else line for line in wrapper.split("\n"))
        wrapper+="".join(f"%define {n} {v[n]}\n" for n in ("AA_X","S2_ACCEPT","TR_QS_STATE"))
    sentinel=ct.create_string_buffer(8)
    source=macro(fw/"drivers/nvidia_ga10x/ga10x_dn_rec.inc","rec_ptr")
    source+=macro(fw/"drivers/nvidia_ga10x/ga10x_dn_rec.inc","rec_launch_shape")
    if chained:
        wrapper="%define CH_VERIFY_CHAIN_DRAFT_HEAD 1\n"+wrapper.replace("jmp zh_run","jmp ch_run")
    if resident:
        wrapper="%define S2_VERIFY_DRAFT_HEAD 1\n"+wrapper
    if second:
        wrapper=wrapper.replace("jmp ch_run","jmp c2_draft_head")
    source+=f"%define PW_LENGTH {length}\n"+wrapper
    guest=(fw/"drivers/nvidia_ga10x/mtp_prefill_draft_head.inc").read_text()
    with_window=second and "opening_windows" in config["projection_samples"]
    if with_window:
        source="%define S2_TARGET_WINDOW 1\n"+source
        guest=guest.replace('%include "drivers/nvidia_ga10x/mtp_prefill_target_window.inc"',
                            's2_bind_window:\n    mov eax,17\n    ret')
    source+=guest.replace("zh_pairs: times 4 dq 0","section .bss\nzh_pairs: resq 4\nsection .text")+"\nsection .note.GNU-stack noalloc noexec nowrite progbits\n"
    if accepted or following:
        source += '\nsection .text\n%define MS_CPU_SIMULATION 1\n%include "drivers/nvidia_ga10x/mtp_prefill_accepted_head.inc"\n'
    if following and "S2_LAST_PROPOSAL" in flags:
        driver=fw/"drivers/nvidia_ga10x"
        body=(driver/"mtp_prefill_accepted_head.inc").read_text()
        line,=[s for s in (driver/"mtp_prefill_last_proposal.inc").read_text().splitlines() if s.startswith("balanced_head nx_last_head,")]
        body=body.replace('%include "drivers/nvidia_ga10x/mtp_prefill_last_proposal.inc"',line+"\nnx_last_project:\n    mov eax,31\n    ret")
        source="%define S2_LAST_PROPOSAL 1\n"+source.replace('%include "drivers/nvidia_ga10x/mtp_prefill_accepted_head.inc"',body)
        if last:
            source=source.replace("jmp nx_head","jmp nx_last_head")
    followup=accepted and "S2_FOLLOWUP_PROJECTION" in flags
    if followup:
        driver=fw/"drivers/nvidia_ga10x"
        body=(driver/"mtp_prefill_accepted_head.inc").read_text().rsplit("%ifdef S2_FOLLOWUP_PROJECTION",1)[0]
        body+="s2_project_next_draft:\n    mov eax,23\n    ret\n"
        source="%define S2_FOLLOWUP_PROJECTION 1\n"+source.replace('%include "drivers/nvidia_ga10x/mtp_prefill_accepted_head.inc"',body)
    if resident_head:
        pair_source=(fw/"drivers/nvidia_ga10x/ga10x_pair.inc").read_text()
        loader=pair_source[pair_source.index("re_preload_rank:"):pair_source.index("re_upload_group:")]
        source="%define QFN_RESIDENT_DRAFT_HEAD 1\n"+source+"""
section .bss
global zh_bound,re_bound,callback
zh_bound: resq 4
re_bound: resq 4
section .text
global re_preload_rank
%define VB_GROUP_BYTES 506880
%define VB_GROUPS 2565
vb_group:
re_upload_group:
    mov eax,1
    ret
""" + loader
    with TemporaryDirectory() as tmp:
        lib=assemble(fw,Path(tmp)/"head",source,nasm)
        lib.run.argtypes=[CALL,ct.c_int]
        addresses, preload_chunks = preload_heads(lib, build, spans, sentinel) if resident_head else ([], 0)
        if resident_head:
            bound=(ct.c_uint64*4).in_dll(lib,"zh_bound")
            bound[0]=0
            reached=[]
            record=CALL(lambda tag,a,b,c: reached.append((tag,a)) or 1)
            assert lib.run(record,49)==0 and reached==[(0,0)]
            bound[0]=addresses[0]
        def run(failure=None,depth=49):
            calls=[];samples=[];errors=[]
            plan=[]
            for rank,(sector,w,_,m) in enumerate(spans):
                plan.append((0,rank,0,0))
                for off in range(0,0 if resident_head else w+m,262144):
                    size=min(w+m-off,262144)
                    plan.extend([(1,rank,sector+off//512,size),(2,rank,weight+off,size)])
                plan.extend([(3,rank,0,0),(3,rank,1,0)])
                if depth==49:plan.extend([(4,rank,d,0) for d in local_fields])
                plan.append((5,rank,0,0))
            for rank in range(4):
                plan.extend([(0,rank,0,0),(2,rank,table,4*len(pairs[0])),(3,rank,2,0)])
                if accepted:plan.append((3,rank,3,0))
                if depth==49:
                    plan.extend((4,rank,d,0) for d in merged_fields)
            @CALL
            def call(event,a,b,c):
                try:
                    index=len(calls)
                    kind,rank,target,size=plan[index]
                    calls.append(kind)
                    assert event==kind,(event,kind,a,b,c)
                    if kind==0: assert a==rank
                    elif kind==1: assert (a,b)==(target,size)
                    elif kind==2:
                        assert (a,c)==(target,size)
                        if target==table: assert ct.string_at(b,size)==b"".join(pairs)
                        else: assert b==ct.addressof(sentinel)
                    elif kind==3:
                        desc=ct.string_at(a,0x200)
                        ptr,n,reg,shared=struct.unpack_from("<QIII",desc,0x30)
                        assert struct.unpack_from("<6I",desc)==shapes[target] and (reg,shared)==regs[target]
                        assert ct.string_at(ptr,n)==programs[target]
                        expected_ptrs=pointers[target].copy()
                        if resident_head and target==0:
                            expected_ptrs.update({0x160:addresses[rank],0x168:addresses[rank]+16384*2560})
                        if resident_head and target==1:
                            expected_ptrs[0x178]=addresses[rank]+42598400
                        assert all(struct.unpack_from("<Q",desc,k)[0]==v for k,v in expected_ptrs.items())
                        assert all(struct.unpack_from("<I",desc,k)[0]==v for k,v in ints[target].items())
                    elif kind==4:
                        assert (a,b)==buffers[target] and c==((rank<<32)|(target<<24)|(pos<<8)|1)
                        samples.append((pos,target,rank))
                    elif kind==5:
                        assert (a,b)==(pair,len(pairs[rank])),(a,b,pair,len(pairs[rank]))
                        ct.memmove(c,pairs[rank],b)
                    if index==failure:return 0
                    return ct.addressof(sentinel) if kind==1 else 1
                except Exception as error:
                    errors.append((index,kind,repr(error)));return 0
            outcome=lib.run(call,depth)
            assert not errors,errors
            expected_return=(23 if followup else 17 if with_window else 31 if following and not last and "S2_LAST_PROPOSAL" in flags else 1) if failure is None else 0
            assert outcome==expected_return and len(calls)==(len(plan) if failure is None else failure+1)
            return plan,samples
        plan,samples=run()
        assert not run(depth=24)[1]
        # Cover first and last disk chunk per rank, every compute and transfer phase.
        failed=[]
        for rank in range(4):
            for kind in range(1,6):
                ix=[i for i,x in enumerate(plan) if x[:2]==(kind,rank)]
                if kind in (1,2) and ix:
                    failed.extend(sorted(set(ix[:1]+ix[-2:])))
                else:
                    failed.extend(ix)
        for i in failed:run(i)
    return samples,dict(rank_disk_bytes=sum(p[3] for p in plan if p[:2]==(1,0)),
                        weight_upload_bytes=sum(p[3] for p in plan if p[0]==2 and p[2]!=table),
                        preload_head_chunks=preload_chunks,disk_reads=sum(p[0]==1 for p in plan),dispatches=4*len(programs),
                        gathered_pairs=sum(map(len,pairs))//8,checked_failures=len(failed),physical_execution=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("image",type=Path);p.add_argument("nasm",type=Path)
    p.add_argument("--chained",action="store_true")
    p.add_argument("--second",action="store_true")
    a=p.parse_args()
    print(json.dumps(check(a.image.resolve(),a.nasm.resolve(),a.chained,second=a.second)[1]))

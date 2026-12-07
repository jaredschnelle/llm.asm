"""Check the assembled first chained projection against the stock one-row ABI."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

from check_guest_draft_head import CALL, HOST_CALLS
from check_prefill_gather import assemble
from check_projection_replay import fc_fixture_args, fc_fixture_source, macro

BASE=0x2100000000
CARRY=0x2000000000
WRAPPER="""
default rel
section .text
%define ZH_ID 0x2100000000
%define EC_CARRY 0x2000000000
%define M2_VA_SMOKE_VRAM ZH_ID
%define PF_ARENA_MIB 16
%define PC_QBYTES (2560*2560)
%define PC_WEIGHT (PC_QBYTES+PC_QBYTES/64)
global run
run:
    mov [callback],rdi
    mov [vf_depth],esi
    jmp zc_project
qfn_text_embedding:
    mov esi,edi
    mov edi,6
    jmp dispatch
""" + HOST_CALLS + """
%include "drivers/nvidia_ga10x/mtp_prefill_chain_projection.inc"
pw_config: incbin "build/pw_norms.bin"
    dd 0,1
pc_weights: incbin "build/pw_fc_weights.bin"
pw_code: incbin "build/pw_prep.sass"
pw_code_end:
zh_gemv: incbin "build/zh_gemv.sass"
zh_gemv_end:
mp_combine: incbin "build/pw_fc_combine.sass"
mp_combine_end:
section .bss
descriptor: resb 0x300
callback: resq 1
vf_depth: resd 1
vf_buffer: resq 1
section .note.GNU-stack noalloc noexec nowrite progbits
"""


def check(image,capture,nasm,second=False,*,followup=False,last=False,rolling=False):
    fw=image/"firmware"
    build=fw/"build"
    config=json.loads((image/"reload/verification.json").read_bytes())
    length=config["length"]
    resident=config["projection_samples"].get("second_chain_draft_head",False)
    receipt=json.loads((capture/"manifest.json").read_bytes())
    driver=fw/"drivers/nvidia_ga10x"
    source=macro(driver/"ga10x_dn_rec.inc","rec_ptr")+macro(driver/"ga10x_dn_rec.inc","rec_launch_shape")
    source+=macro(driver/"projection_ops.inc","mp_merge")+macro(driver/"mtp_prefill_draft_head.inc","zh_sample")
    resident_fc="draft_fc_bytes_per_rank" in config
    if resident_fc:
        source+=fc_fixture_source(driver)
    wrapper=WRAPPER
    if second:
        wrapper="%define S2_VERIFY_HEADS 1\n"+wrapper.replace("jmp zc_project","jmp z2_project")
        wrapper=wrapper.replace("qfn_text_embedding:", """global run_sequence
run_sequence:
    mov [callback],rdi
    mov [vf_depth],esi
    jmp zc_sequence
qfn_text_embedding:""")
        wrapper=wrapper.replace("pw_config: incbin","c2_mixer:\n    mov eax,1\n    ret\npw_config: incbin")
    if resident:
        wrapper="%define S2_VERIFY_DRAFT_HEAD 1\n"+wrapper
    base=BASE
    carry=CARRY
    assert not last or followup
    first_field=249 if last else 214
    read_position = False
    if followup:
        from check_guest_target_dn import image_symbols
        assert not second
        flags=json.loads((build/"s2_target_flags.json").read_bytes())
        names="ZH_ID ZC_EM ZC_EN ZC_SUM EC_CARRY S2_ACCEPT AH_NEXT ZC_POS HT_CACHE AP_SUM M2_VA_SMOKE_VRAM PF_ARENA_MIB".split()
        v=image_symbols(image,dict(zip(names,names)),flags)
        base,carry=v["ZH_ID"],v["EC_CARRY"]
        wrapper=wrapper.replace("jmp zc_project","jmp s2_project_next_draft")
        wrapper=wrapper.replace("0x2100000000",hex(base)).replace("0x2000000000",hex(carry))
        wrapper=wrapper.replace("M2_VA_SMOKE_VRAM ZH_ID","M2_VA_SMOKE_VRAM "+hex(v["M2_VA_SMOKE_VRAM"])).replace("PF_ARENA_MIB 16","PF_ARENA_MIB "+str(v["PF_ARENA_MIB"]))
        wrapper=("%define S2_FOLLOWUP_PROJECTION 1\n"+f'%define AH_NEXT {v["AH_NEXT"]}\n%define S2_ACCEPT {v["S2_ACCEPT"]}\n'+wrapper)
        wrapper=wrapper.replace("pw_config: incbin","s2_next_draft_attention:\n    mov eax,19\n    ret\npw_config: incbin")
        proposal=2 if last else 1
        tokens=[int.from_bytes((capture/f"rank-{case}"/f"s0-r0-p{proposal}-tokens").read_bytes(),"little") for case in range(2)]
        read_position = "S2_FOLLOWUP_PREPARED" in flags
        if read_position:
            positions = [struct.unpack("<I",(capture/f"rank-{case}"/"s0-r0-p1-pos").read_bytes())[0] for case in range(2)]
            wrapper = "%define S2_FOLLOWUP_PREPARED 1\n%define MS_CPU_SIMULATION 1\n"+wrapper
            wrapper = wrapper.replace("vf_buffer: resq 1","vf_buffer: resq 8")
            wrapper = wrapper.replace("s2_next_draft_attention:\n", "global s2_followup_position\ns2_next_draft_attention:\n")
        # Distinct lookup rows expose an incorrect token or source pointer in the upload.
        embeddings=[struct.pack("<I",t)*1280 for t in tokens]
        instantiation=(driver/"mtp_prefill_accepted_head.inc").read_text().split("%ifdef S2_FOLLOWUP_PROJECTION")[-1]
        if last:
            assert "S2_LAST_PROPOSAL" in flags
            line,=[s for s in (driver/"mtp_prefill_last_proposal.inc").read_text().splitlines() if s.startswith("chained_projection nx_last_project,")]
            instantiation+="\n"+line+"\nnx_last_attention:\n    mov eax,19\n    ret\n"
            wrapper=wrapper.replace("jmp s2_project_next_draft","jmp nx_last_project")
        wrapper=wrapper.replace('pw_config: incbin', '%ifdef S2_FOLLOWUP_PROJECTION'+instantiation+'\npw_config: incbin')
    input_id=v["AH_NEXT"]+4*int(last) if followup else base+4*int(second and resident)
    token_pos=length+int(second)
    if rolling:
        assert followup and read_position and "S2_ACCEPT_STREAM" in flags
        source="%define S2_ACCEPT_STREAM 1\n"+source
        wrapper+="\nsection .data\nglobal as_position\nas_position: dd 0\n"
    source+=f"%define PW_LENGTH {length}\n"+wrapper
    em=(base+12+255)&~255
    we=em+5120
    wh=we+5120
    ids=wh+20480
    pos=ids+8
    ew=(pos+8+255)&~255
    q=2560*2560
    hw=ew+q+q//64
    en=hw+q+q//64
    hn=en+5120
    fe=hn+20480
    fh=fe+10240
    combined=fh+40960
    fields=[(input_id,4),(pos,4),(em,5120),(carry,40960),(en,5120),(hn,20480),
            (fe,10240),(fh,40960),(combined,40960)]
    shapes=[(256,1,1,1,5,1),(160,1,1,160,1,1),(160,1,1,160,1,1),(512,1,1,1,1,1)]
    regs=[(32,128),(40,4096),(40,4096),(22,0)]
    programs=[(build/k).read_bytes() for k in ("pw_prep.sass","zh_gemv.sass","zh_gemv.sass","pw_fc_combine.sass")]
    ptrs=[{0x160:em,0x168:ids,0x170:carry,0x178:we,0x180:wh,0x188:en,0x190:hn},
          {0x160:ew,0x168:ew+q,0x178:en,0x188:fe},
          {0x160:hw,0x168:hw+q,0x178:hn,0x188:fh},
          {0x160:fe,0x168:fh,0x170:combined}]
    if followup:
        import hashlib
        assert (em,en,combined,pos)==(v["ZC_EM"],v["ZC_EN"],v["ZC_SUM"],v["ZC_POS"])
        assert input_id==v["S2_ACCEPT"]+64+4*int(last)
        slots=max(row[3] for row in struct.iter_unpack("<4i",(build/"pp_layout.bin").read_bytes()))
        spans=[(em,combined+40960-em),(carry,40960),(v["S2_ACCEPT"],76),(v["AP_SUM"],163840),(v["HT_CACHE"],slots*1040)]
        for idx,(start,size) in enumerate(spans):
            assert all(start+size<=other or other+n<=start for other,n in spans[idx+1:])
        code=(build/"zc_setpos.sass").read_bytes()
        pin=json.loads((Path(__file__).resolve().parents[1]/"mtp/accept-check.json").read_bytes())["kernels"]["setpos"]
        assert hashlib.sha256(code).hexdigest()==pin["sha256"]
        programs.append(code);shapes.append((1,1,1,1,1,1));regs.append((10,0))
        ptrs.append({0x160:pos,0x168:v["S2_ACCEPT"]+16})
    norms=(build/"pw_norms.bin").read_bytes()+struct.pack("<2I",0,1)
    weights=(build/"pw_fc_weights.bin").read_bytes()
    failure_count=0
    with TemporaryDirectory() as tmp:
        lib=assemble(fw,Path(tmp)/"chain",source,nasm)
        lib.run.argtypes=[CALL,ct.c_int]
        def run(case,depth=49,fail=None,wrong_rank=None,invalid=False,bad_position=None,offset=0):
            if rolling:
                ct.c_uint32.in_dll(lib,"as_position").value=positions[case]+offset
            name=f"rank-{case}"
            if followup:
                token,emb=tokens[case],embeddings[case]
            else:
                token=receipt["cases"][name]["prefill_chain_projection"]["tokens"][int(second)]
                emb=(capture/(name+"-prefill-chain-projection")/f"r0-p{token_pos}-embedding").read_bytes()
            buf=ct.create_string_buffer(emb)
            expected=[]
            for rank in range(4):
                position_event=(3,4) if followup else (2,2)
                expected.extend((rank,event,slot) for event,slot in
                                [(0,0),(5,0),(6,0),(2,0)]+([position_event] if resident_fc else [(2,1),position_event,(2,3)])+[(3,i) for i in range(4)])
                if depth==49:
                    expected.extend((rank,4,d) for d in (range(first_field,first_field+4) if followup else range(96,105)))
            seen=[];samples=[];errors=[]
            @CALL
            def call(kind,a,b,c):
                try:
                    index=len(seen);rank,event,slot=expected[index];seen.append(kind)
                    assert kind==event
                    if kind==0: assert a==rank
                    elif kind==5:
                        assert (a,b)==((v["S2_ACCEPT"]+16,52+4*int(last)) if read_position else (input_id,4))
                        raw=struct.pack("<I",248320 if invalid else token+(rank==wrong_rank))
                        if read_position:
                            value=bad_position[1] if bad_position and rank==bad_position[0] else positions[case]+offset
                            raw=struct.pack("<I",value)+bytes([0xa5])*(44+4*int(last))+raw
                        ct.memmove(c,raw,len(raw))
                    elif kind==6: assert a==(248320 if invalid else token)
                    elif kind==2:
                        target,size=((em,5120),(we,25608),(pos,8),(ew,len(weights)))[slot]
                        assert (a,c)==(target,size)
                        if fail is None and not invalid and wrong_rank is None:
                            if slot==0:assert b==ct.addressof(buf) and ct.string_at(b,c)==emb
                            elif slot==1:assert ct.string_at(b,c)==norms
                            elif slot==2:assert ct.string_at(b,c)==struct.pack("<2I",token_pos,0)
                            elif rank==0:assert ct.string_at(b,c)==weights
                    elif kind==3:
                        d=ct.string_at(a,0x200)
                        ptr,n,reg,shared=struct.unpack_from("<QIII",d,0x30)
                        assert (reg,shared)==regs[slot] and struct.unpack_from("<6I",d)==shapes[slot]
                        assert n==len(programs[slot]) and ct.string_at(ptr,n)==programs[slot]
                        replacements = dict(zip((ew,ew+q,hw,hw+q,we,wh,ids),fc_fixture_args(rank))) if resident_fc else {}
                        assert all(struct.unpack_from("<Q",d,off)[0]==replacements.get(value,value)
                                   for off,value in ptrs[slot].items())
                        if slot==4:assert struct.unpack_from("<i",d,0x170)[0]==int(last)
                        if slot in (1,2):
                            assert all(struct.unpack_from("<I",d,off)[0]==2560 for off in (0x170,0x180,0x190))
                            assert struct.unpack_from("<I",d,0x194)[0]==(1 if slot==1 else 4)
                    elif kind==4:
                        field=(fields[0],fields[1],fields[3],fields[8])[slot-first_field] if followup else fields[slot-96]
                        assert (a,b)==field and c==(rank<<32|slot<<24|token_pos<<8|1)
                        samples.append((token_pos,slot,rank))
                    if fail==index or (kind==6 and invalid):return 0
                    return ct.addressof(buf) if kind==6 else 1
                except Exception as error:
                    errors.append((index,kind,repr(error)));return 0
            status=lib.run(call,depth)
            assert not errors,errors
            if bad_position is not None:
                limit=expected.index((bad_position[0],5,0))+1
                assert status==0 and len(seen)==limit
                return expected,samples
            if read_position and status:
                assert ct.c_uint32.in_dll(lib,"s2_followup_position").value==positions[case]+offset+int(last)
            if wrong_rank is not None:
                limit=expected.index((wrong_rank,5,0))+1
            elif invalid:
                limit=3
            elif fail is not None:
                limit=fail+1
            else:limit=len(expected)
            assert len(seen)==limit and status==((19 if followup else 1) if not invalid and wrong_rank is None and fail is None else 0)
            return expected,samples
        traces=[]
        for case in range(2):
            plan,samples=run(case);traces.append(samples)
            assert not run(case,depth=24)[1]
        for i,(_,kind,_) in enumerate(plan):
            if kind:
                run(0,fail=i);failure_count+=1
        for rank in (1,2,3):run(1,wrong_rank=rank)
        run(1,invalid=True)
        if rolling:
            run(0,offset=237)
            run(1,offset=502)
            run(1,offset=237,bad_position=(0,positions[1]))
        if read_position:
            alternate=length+1 if positions[1]!=length+1 else length+2
            for rank in (1,2,3):run(1,bad_position=(rank,alternate))
            for position in (length,length+5):run(1,bad_position=(0,position))
        if second:
            lib.run_sequence.argtypes=[CALL,ct.c_int]
            def sequence(case,fail_round=None):
                ranks=[];lookups=[];positions=[];errors=[]
                name=f"rank-{case}"
                ids=[(capture/(name+"-prefill-final-head")/f"r{r}-id").read_bytes() for r in range(4)]
                ids.extend((capture/(name+"-prefill-chain-draft-head")/f"r{r}-p{length}-id").read_bytes() for r in range(4))
                assert len(ids)==8 and all(len(t)==4 for t in ids)
                @CALL
                def step(kind,a,b,c):
                    try:
                        if kind==0:
                            assert len(ranks)<8 and a==len(ranks)%4
                            ranks.append(a)
                        i=len(ranks)-1
                        if kind==5:
                            assert (a,b)==(BASE+(4*(i//4) if resident else 0),4)
                            ct.memmove(c,ids[i],4)
                        if kind==6:
                            assert struct.pack("<I",a)==ids[i]
                            lookups.append(a)
                            if fail_round==i//4 and ranks[-1]==3:return 0
                            return ct.addressof(stub)
                        if kind==2 and a==pos:
                            assert c==8
                            positions.append(struct.unpack("<2I",ct.string_at(b,c)))
                        return 1
                    except Exception as error:
                        errors.append(repr(error));return 0
                stub=ct.create_string_buffer(5120)
                ok=lib.run_sequence(step,24)
                expected=8 if fail_round is None else 4*(fail_round+1)
                assert not errors and ok==int(fail_round is None),errors
                assert ranks==list(range(4))*(expected//4) and len(lookups)==expected
                assert positions==[(length+i//4,0) for i in range(expected-int(fail_round is not None))]
            for case in range(2):
                for failure in (0,1,None):
                    sequence(case,failure)
    stats = dict(rank_seed_reads=4,rank_embeddings=4,kernel_dispatches=20 if followup else 16,samples_per_case=len(traces[0]),
                       checked_sequences=6 if second else 0,failure_cases=failure_count,rank_disagreements=3,invalid_id_cases=1,physical_execution=False)
    if read_position:
        stats.update(seed_read_bytes=52+4*int(last),position_disagreements=3,invalid_positions=2)
    return traces,stats


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("image","capture","nasm"):p.add_argument(name,type=Path)
    p.add_argument("--second",action="store_true")
    a=p.parse_args()
    print(json.dumps(check(a.image.resolve(),a.capture.resolve(),a.nasm.resolve(),a.second)[1]))

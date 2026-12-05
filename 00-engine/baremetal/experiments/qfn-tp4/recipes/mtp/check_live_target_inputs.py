"""Compare live target windows with checkpoint embeddings and Chevron's n-gram gather."""
import ctypes as ct
import hashlib
import struct
import subprocess

import numpy as np

from target_input_references import GATHER_SHA256
from verify_mtp_accept import host_kernel_lib, ints


def check_windows(lib, fw, model, runtime, gather, scratch, embedding):
    if hashlib.sha256(gather.read_bytes()).hexdigest()!=GATHER_SHA256:
        raise ValueError("Unexpected stock n-gram gather")
    scalar=host_kernel_lib(runtime/"src/flash/flash_kernels.cuh",scratch)
    def word(name):
        return ct.c_int.in_dll(lib,name)
    def address(name):
        return ct.addressof(ct.c_ubyte.in_dll(lib,name))
    def put(name,value):
        word(name).value=value

    device=address("devices")
    state=address("tw_state")
    host_output=(ct.c_int*512).in_dll(lib,"as_output")
    fields=(fw/"build/md_feedback.bin").read_bytes()
    ct.memset(address("tw_reference"),0xDA,(fw/"build/tw_inputs.bin").stat().st_size)
    put("fail_state_rank",-1)
    put("md_case",9999)
    observed=set()
    windows=gathers=rows_checked=failures=0
    first_epoch=17
    def snapshot():
        return [lib.snapshot(rank) for rank in range(4)]
    def distribute(values):
        raw=struct.pack("<32i",*values)
        for rank in range(4):
            ct.memmove(device+rank*128,raw,128)
    def cursor(opening,position,words):
        put("as_steps",opening)
        put("as_position",position)
        put("as_length",words)
    layers=(ct.c_int*9)(*([-1]*9))
    lib.tw_begin_layer.argtypes=[ct.POINTER(ct.c_int)]
    def begin(slot):
        return lib.tw_begin_layer(ct.cast(ct.byref(layers,4*slot),ct.POINTER(ct.c_int)))

    continued=None
    for request in range(2):
        put("rs_request",request)
        live=list(struct.unpack_from("<32i",fields,request*6*384))
        position=live[8]
        emitted=1
        opening=0
        host_output[0]=live[0]
        while emitted<512:
            put("rs_epoch",first_epoch+opening)
            put("rs_opening",opening)
            cursor(opening,position,emitted)
            if opening:
                distribute(live)
            if request==1 and opening==1:
                continued=(live[:],position,emitted,host_output[emitted-1])
            assert snapshot()==[1]*4
            assert ct.string_at(state,128)==struct.pack("<32i",*live)
            assert lib.tw_prepare()==1
            assert (word("tw_position").value,word("tw_step").value)==(position,opening+1)
            assert word("tw_commit").value==(live[9] if opening else 0)
            for slot in range(len(layers)):
                assert begin(slot)==1 and layers[slot]==-1
                layers[slot]=first_epoch+opening
            tokens=live[15:17]+live[:4]
            assert list((ct.c_int*6).in_dll(lib,"tw_tokens"))==tokens
            # Independent bit conversion and lane broadcast of checkpoint BF16 rows.
            for idx,token in enumerate(tokens[2:]):
                row=np.frombuffer(ct.string_at(embedding+token*5120,5120),dtype="<u2")
                expected=(row.astype("<u4")<<16).tobytes()*4
                assert ct.string_at(address("tw_residual")+idx*40960,40960)==expected
                rows_checked+=1
            if opening<4 or opening%32==0 or emitted>=508:
                token_file=scratch/"live-tokens.bin"
                token_file.write_bytes(struct.pack("<6i",*tokens))
                out=scratch/f"gather-{request}-{opening}"
                subprocess.run([gather,model,out,token_file],stdout=subprocess.DEVNULL,check=True)
                assert ct.string_at(address("tw_ple"),4*5120)==(out/"ple_expected.bin").read_bytes()[2*5120:]
                gathers+=1
            # Chevron's original scalar feedback kernels choose the prefix and next four IDs.
            accepted=(opening+request)%4
            observed.add(accepted+1)
            verify=ints(live[:4])
            proposed=[*live[1:4],(70000+opening*59+request)%248320]
            if accepted<3:
                proposed[accepted]=(proposed[accepted]+1)%248320
            targets=ints(proposed)
            pos=ints(live[8:10])
            hist=ints(live[15:17])
            acc,mpos,out=ints([-1]),ints([-1]),ints([-1]*6)
            scalar.k_accept(verify,targets,3,pos,mpos,acc,hist,out)
            assert acc[0]==accepted and pos[1]==accepted+1
            drafts=ints([(9000+opening*37+idx*3001+request)%248320 for idx in range(3)])
            scalar.k_next(verify,targets,acc,drafts,3,out)
            count=min(pos[1],512-emitted)
            host_output[emitted:emitted+count]=list(out)[1:1+count]
            emitted+=count
            live[:4],live[8:10],live[15:17]=list(verify),list(pos),list(hist)
            position=pos[0]
            windows+=1
            opening+=1
        first_epoch+=opening

    # Reuse the second request at a new epoch. Test failures independently.
    def reset():
        put("rs_request",1)
        put("rs_opening",0)
        put("rs_epoch",first_epoch)
        initial=struct.unpack_from("<32i",fields,6*384)
        cursor(0,initial[8],1)
        host_output[0]=initial[0]
        assert snapshot()==[1]*4
    for field,value in (("rs_opening",3),("as_position",70),("as_length",0),("as_length",513)):
        reset()
        put(field,value)
        assert lib.tw_prepare()==0 and word("tw_epoch").value==-1
        failures+=1
    for index in (0,1,15,16):
        reset()
        ct.c_int.from_address(state+4*index).value=248320
        assert lib.tw_prepare()==0
        failures+=1
    reset()
    word("fail_state_rank").value=2
    assert lib.snapshot(2)==0
    put("fail_state_rank",-1)
    put("rs_opening",1)
    ct.c_int.from_address(device+3*128).value^=7
    assert lib.snapshot(3)==0
    failures+=2
    reset()
    assert lib.tw_prepare()==1
    put("rs_opening",1)
    for previous,commit in ((-1,1),(first_epoch-1,0),(first_epoch-1,5)):
        layers[0]=previous
        put("tw_commit",commit)
        assert begin(0)==0 and layers[0]==-1
        failures+=1
    # Exercise a valid continuation against damaged cursor, history, count,
    # final output word, epoch and disk length one at a time.
    live,position,emitted,last=continued
    disk_bytes=ct.c_uint64.in_dll(lib,"disk_bytes")
    original_bytes=disk_bytes.value
    for damaged in ("history","commit zero","commit five","wrong position","stale epoch","host word","disk"):
        reset()
        assert lib.tw_prepare()==1
        put("rs_opening",1)
        put("rs_epoch",first_epoch+1)
        cursor(1,position,emitted)
        host_output[emitted-1]=last
        distribute(live)
        assert snapshot()==[1]*4
        if damaged=="history":ct.c_uint32.from_address(state+60).value^=1
        elif damaged=="commit zero":ct.c_int.from_address(state+36).value=0
        elif damaged=="commit five":ct.c_int.from_address(state+36).value=5
        elif damaged=="wrong position":
            ct.c_int.from_address(state+32).value+=1
            put("as_position",position+1)
        elif damaged=="stale epoch":put("tw_epoch",-1)
        elif damaged=="host word":host_output[emitted-1]^=1
        else:disk_bytes.value=0
        assert lib.tw_prepare()==0 and word("tw_epoch").value==-1
        disk_bytes.value=original_bytes
        failures+=1
    reset()
    put("rs_request",2)
    assert lib.snapshot(0)==0
    failures+=1
    return dict(control_inputs="two archived seeds followed by generated draft IDs and acceptance cases",
                execution="assembled x86 target input and checkpoint reads; stock scalar accept/next and n-gram reference",
                requests=2,output_budget=512,openings=windows,checkpoint_rows=rows_checked,
                stock_ngram_rows=gathers*4,commit_widths=sorted(observed),rejected_faults=failures)

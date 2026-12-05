"""Drive the real two-request adapter using paired Linux IDs and stock scalar feedback."""
import ctypes as ct
import hashlib
import json
import re
from pathlib import Path

from check_accepted_stream import Block, build_report
from full_reply_reference import PINS


def exercise(lib,stock,archive,paired):
    def word(name):
        return ct.c_uint32.in_dll(lib,name).value
    streams=[]
    oracle=(ct.c_uint32*1024).in_dll(lib,"rr_expected")
    pins=json.loads(PINS.read_bytes())
    for request in range(2):
        key=f"rank-{request}"
        raw=(archive/f"{key}-output.i32").read_bytes()
        assert hashlib.sha256(raw).hexdigest()==pins["prompts"][request]["output_ids_le_i32_sha256"]
        assert ct.string_at(ct.addressof(oracle)+2048*request,2048)==raw
        line,=re.findall(r"^generated: ([\d ]+)$",(paired/f"{key}-k3-trial0.log").read_text(),re.M)
        stream=list(map(int,line.split()))
        assert stream[:512]==oracle[512*request:512*(request+1)]
        assert 512<=len(stream)<=515
        streams.append(stream)

    output=(ct.c_int32*512).in_dll(lib,"as_output")
    state=Block.in_dll(lib,"tw_state")
    lib.as_offer.argtypes=[ct.c_int,ct.POINTER(ct.c_int32)]
    snapshots=[]
    windows=[]
    errors=[]
    fault=None
    @ct.CFUNCTYPE(ct.c_int,ct.c_int,ct.c_int)
    def callback(tag,rank):
        try:
            req,phase=word("rs_request"),word("mb_phase")
            assert word("md_case")==0xffffffff
            stream=streams[req]
            if tag==0 and rank==0 and word("rs_opening")==0:
                state[0]=stream[0]
                state[8]=1094
                snapshots.append(req)
            if tag==3 and rank==0:
                assert word("mp_rows")==((4,1,1)[phase])
                windows.append((req,word("rs_opening"),phase))
            if tag!=4 or phase!=2:
                return 1
            n=word("as_length")
            assert word("rr_checked")==n
            width=min(1+word("rs_opening")%4,511-n) if n<511 else len(stream)-n
            assert 1<=width<=4
            words=stream[n:n+width]
            if fault=="device output" and n>=25:
                words=[words[0]^1,*words[1:]]
            report=build_report(stock,word("as_position"),words,output[n-1])
            if fault=="rank disagreement" and rank==3:
                report[20]^=1
            if fault=="earlier corruption" and req==1 and n==511 and rank==3:
                output[8]^=1
            return lib.as_offer(rank,report)
        except Exception as exc:
            errors.append(repr(exc))
            return 0
    ct.c_void_p.in_dll(lib,"callback").value=ct.cast(callback,ct.c_void_p).value
    def run(ok):
        snapshots.clear()
        windows.clear()
        assert lib.md_run()==ok and not errors,(errors,word("rs_request"),word("rr_checked"))
    run(1)
    assert snapshots==[0,1] and word("rr_checked")==512 and list(output)==streams[1][:512]
    for request in range(2):
        phases=[(opening,phase) for req,opening,phase in windows if req==request]
        count=len(phases)//3
        assert count>2 and phases==[(i,j) for i in range(count) for j in range(3)]
    calls=len(windows)
    for req,index in ((0,0),(0,1),(0,277),(0,511),(1,0),(1,277),(1,511)):
        offset=512*req+index
        oracle[offset]^=1
        run(0)
        assert word("rs_request")==req and word("rr_index")==index
        assert word("rr_want")==oracle[offset] and word("rr_got")==streams[req][index]
        oracle[offset]^=1
    for fault in ("device output","rank disagreement","earlier corruption"):
        run(0)
        if fault=="device output":assert word("rr_index")>=25
        if fault=="rank disagreement":assert word("as_length")==1 and word("as_rank")==0
        if fault=="earlier corruption":assert word("rr_index")==8 and word("rs_request")==1
    fault=None
    run(1)
    return dict(execution="assembled full-reply adapter and stock scalar feedback with paired Linux word sequences",
                requests=2,verified_words=1024,phase_callbacks=calls,simulated_openings=calls//3,
                returned_paired_words=[len(s) for s in streams],damaged_expectations_rejected=7,
                device_or_history_faults_rejected=3,clean_retry=True)


def check_serial():
    """Use the real two-boot parser with complete, truncated and corrupted transcripts."""
    from tempfile import TemporaryDirectory, TemporaryFile
    from pexpect.fdpexpect import fdspawn
    from dense_score_boot import (BOUND, LIVE_TARGET_SPARSE_PASS, MISMATCH, REPLY_BEGIN, REPLY_FAIL,
                                  REPLY_PASS, REPLY_PROGRESS, verify_projection)

    def hexword(n):
        return f"{n:016X}".encode()
    header=[b"ExitBootServices OK",b"QFN MTP EMBEDDINGS PASS 4 resident rows",BOUND]
    for rank in range(4):
        header.extend((f"PAIR rank={rank:016X} guest BDF={(rank+5)*8:016X}".encode(),b"*** M2 PASS: 256/256"))
    boot=list(header)
    for req in range(2):
        boot.append(REPLY_BEGIN+hexword(req)+b" cursor="+hexword(1094))
        steps=range(1,129)
        for step in steps:
            count=min(512,1+4*step)
            boot.append(REPLY_PROGRESS+hexword(count)+b" cursor="+hexword(1094+4*step))
        boot.append(REPLY_PASS+hexword(req))
    boot.append(b"m0> ")
    start=len(header)
    last=len(boot)-1
    errors=((start,REPLY_BEGIN+hexword(1)+b" cursor="+hexword(1094)),
            (start+1,REPLY_PROGRESS+hexword(1)+b" cursor="+hexword(1094)),
            (start+1,REPLY_PROGRESS+hexword(5)+b" cursor="+hexword(1100)),
            (start+1,REPLY_PROGRESS+b"broken"),
            (start+1,MISMATCH+hexword(2)+b" expected="+hexword(7)+b" actual="+hexword(8)),
            (start+1,REPLY_FAIL+hexword(0)+b" opening="+hexword(0)+b" phase="+hexword(2)),
            (start+1,LIVE_TARGET_SPARSE_PASS+hexword(0)),
            (start+1,REPLY_PASS+hexword(0)),
            (start+129,REPLY_PASS+hexword(1)),
            (last,REPLY_PROGRESS+hexword(512)+b" cursor="+hexword(1606)),
            (len(boot)+start+1,b""))
    with TemporaryDirectory() as work:
        for trial,edit in enumerate((None,*errors)):
            tape=boot*2
            if edit:
                idx,replacement=edit
                if replacement:tape[idx]=replacement
                else:tape=tape[:idx]
            path=Path(work)/f"receipt-{trial}.json"
            with TemporaryFile() as source:
                source.write(b"\r\n".join(tape)+b"\r\n")
                source.seek(0)
                guest=fdspawn(source,timeout=1)
                commands=[]
                guest.send=commands.append
                try:
                    verify_projection(guest,reply_receipt=path)
                except RuntimeError:
                    assert edit
                else:
                    assert edit is None
            receipt=json.loads(path.read_bytes())
            if edit:
                assert receipt["error"] and not receipt["boots"][-1]["complete"]
                if edit[1].startswith(MISMATCH):assert "Reply word 2 differs" in receipt["error"]
            else:
                assert commands==[b"reboot\r"] and "error" not in receipt
                assert [b["boot"] for b in receipt["boots"]]==[1,2]
                for b in receipt["boots"]:
                    assert b["complete"] and [p["request"] for p in b["requests"]]==[0,1]
                    for req in b["requests"]:
                        assert req["complete"] and req["verified_words"]==512
                        assert req["cursor"]==1606 and req["openings"]==128
                        assert req["post_seed_wall_s"]>0
    return dict(verified_serial_boots=2,verified_serial_requests=4,invalid_transcripts_rejected=len(errors))

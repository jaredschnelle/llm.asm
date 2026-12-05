"""Validate the staged MTP verification mode on each physical guest boot."""
import json
from time import monotonic
from pexpect import EOF

BOUND = b"QFN MTP FULL CACHE BOUNDS PASS 48 rank calls"
PASS = b"QFN MTP FULL CACHE SCORES PASS call="
FFN_PASS = b"QFN MTP FULL CACHE FFN PASS call="
ROUTE_PASS = b"QFN MTP FULL CACHE ROUTER PASS call="
EXPERT_PASS = b"QFN MTP FULL CACHE EXPERTS PASS call="
OUTPUT_PASS = b"QFN MTP FULL CACHE DRAFT OUTPUT PASS call="
FEEDBACK_PASS = b"QFN MTP FULL CACHE FEEDBACK PASS call="
INPUT_PASS = b"QFN MTP FULL CACHE INPUT PROJECTION PASS call="
ATTENTION_PASS = b"QFN MTP FULL CACHE ATTENTION PROJECTION PASS call="
QUERY_PASS = b"QFN MTP FULL CACHE QUERY PREPARATION PASS call="
CACHE_PASS = b"QFN MTP FULL CACHE LIVE KV PASS call="
HANDOFF_PASS = b"QFN MTP TARGET HANDOFF CONTROL PASS call="
HEAD_PASS = b"QFN MTP TARGET HEAD PASS call="
TARGET_INPUT_PASS = b"QFN MTP TARGET INPUTS PASS call="
TARGET_DN_PASS = b"QFN MTP TARGET DELTANET PASS call="
LIVE_TARGET_SPARSE_PASS = b"QFN MTP LIVE TARGET SPARSE PASS call="
LIVE_TARGET_INPUT_PASS = b"QFN MTP LIVE TARGET INPUTS PASS call="
LIVE_FFN_PASS = b"QFN MTP LIVE DRAFT FFN PASS call="
LIVE_ATTENTION_PASS = b"QFN MTP LIVE DRAFT ATTENTION PASS call="
TARGET_TRUNK_PASS = b"QFN MTP LIVE TARGET TRUNK PASS call="
TARGET_LAYER3_PASS = b"QFN MTP TARGET LAYERS ZERO TO THREE PASS call="
TARGET_ATTENTION_OUT_PASS = b"QFN MTP TARGET LAYER THREE OUTPUT PASS call="
TARGET_SCORES_PASS = b"QFN MTP TARGET LAYER THREE SCORES PASS call="
TARGET_INDEX_PASS = b"QFN MTP TARGET LAYER THREE INDEX PASS call="
TARGET_SPARSE_PASS = b"QFN MTP TARGET LAYER THREE KV PASS call="
TARGET_PREFIX_PASS = b"QFN MTP TARGET LAYERS ZERO TO TWO PASS call="
TARGET_PLE_PASS = b"QFN MTP TARGET PLE PASS call="
TARGET_LAYER0_PASS = b"QFN MTP TARGET LAYER ZERO PASS call="
ERRORS = [b"QFN MTP FULL CACHE BOUNDS FAILED", b"QFN MTP FULL CACHE SCORES FAILED",
          b"PAIR FAILED", b"QFN MTP EMBEDDINGS FAILED"]


REPLY_BEGIN=b"QFN MTP FULL REPLY BEGIN request="
REPLY_PROGRESS=b"QFN MTP VERIFIED words="
REPLY_PASS=b"QFN MTP FULL REPLY PASS request="
REPLY_FAIL=b"QFN MTP FULL REPLY FAILED request="
MISMATCH=b"QFN MTP REPLY MISMATCH word="
REPLY_MARKERS=(REPLY_BEGIN,REPLY_PROGRESS,REPLY_PASS,REPLY_FAIL,MISMATCH)
CALL_MARKERS=(PASS,FFN_PASS,ROUTE_PASS,EXPERT_PASS,OUTPUT_PASS,FEEDBACK_PASS,INPUT_PASS,ATTENTION_PASS,QUERY_PASS,CACHE_PASS,HANDOFF_PASS,HEAD_PASS,TARGET_INPUT_PASS,TARGET_DN_PASS,TARGET_LAYER0_PASS,TARGET_PLE_PASS,TARGET_PREFIX_PASS,TARGET_SPARSE_PASS,TARGET_INDEX_PASS,TARGET_SCORES_PASS,TARGET_ATTENTION_OUT_PASS,TARGET_LAYER3_PASS,TARGET_TRUNK_PASS,LIVE_ATTENTION_PASS,LIVE_FFN_PASS,LIVE_TARGET_INPUT_PASS,LIVE_TARGET_SPARSE_PASS)


def boot_header(expect):
    expect(b"ExitBootServices OK")
    expect(b"QFN MTP EMBEDDINGS PASS 4 resident rows")
    expect(BOUND)
    for rank in range(4):
        expect(f"PAIR rank={rank:016X} guest BDF={(rank+5)*8:016X}".encode())
        expect(b"*** M2 PASS: 256/256")


def check(guest,ffn=False,router=False,experts=False,draft_output=False,feedback=False,input_projection=False,attention_projection=False,prepare_queries=False,live_cache=False,target_handoff=False,target_head=False,target_inputs=False,target_dn=False,target_layer0=False,target_ple=False,target_prefix=False,target_sparse=False,target_index=False,target_scores=False,target_output=False,target_layer3=False,target_trunk=False,live_draft_attention=False,live_draft_ffn=False,live_target_inputs=False,live_target_sparse=False):
    marker=LIVE_TARGET_SPARSE_PASS if live_target_sparse else LIVE_TARGET_INPUT_PASS if live_target_inputs else LIVE_FFN_PASS if live_draft_ffn else LIVE_ATTENTION_PASS if live_draft_attention else TARGET_TRUNK_PASS if target_trunk else TARGET_LAYER3_PASS if target_layer3 else TARGET_ATTENTION_OUT_PASS if target_output else TARGET_SCORES_PASS if target_scores else TARGET_INDEX_PASS if target_index else TARGET_SPARSE_PASS if target_sparse else TARGET_PREFIX_PASS if target_prefix else TARGET_PLE_PASS if target_ple else TARGET_LAYER0_PASS if target_layer0 else TARGET_DN_PASS if target_dn else TARGET_INPUT_PASS if target_inputs else HEAD_PASS if target_head else HANDOFF_PASS if target_handoff else CACHE_PASS if live_cache else QUERY_PASS if prepare_queries else ATTENTION_PASS if attention_projection else INPUT_PASS if input_projection else FEEDBACK_PASS if feedback else OUTPUT_PASS if draft_output else EXPERT_PASS if experts else ROUTE_PASS if router else FFN_PASS if ffn else PASS
    wrong=[item for item in CALL_MARKERS if item!=marker]+list(REPLY_MARKERS)
    failures=[*ERRORS,*wrong,b"m0> ",EOF]
    def expect(item):
        if guest.expect_exact([item,*failures])!=0:
            raise RuntimeError(f"Missing dense guest marker {item!r}")
    boot_header(expect)
    for index in range(12):
        expect(marker)
        if guest.expect([rb"^([0-9A-F]{16})\r?\n",*failures])!=0 or int(guest.match.group(1),16)!=index:
            raise RuntimeError("Missing or out-of-order full-cache call")
    if guest.expect_exact([b"m0> ",marker,*wrong,*ERRORS,EOF])!=0:
        raise RuntimeError("Unexpected full-cache verification result")


def verify_full_replies(guest,path):
    """Record validated progress per boot; elapsed time starts after the seed."""
    record=dict(mode="MTP3 from archived post-prefill state",prompt_tokens=1094,
                output_words=512,boots=[])
    def save():
        tmp=path.with_name(path.name+".tmp")
        tmp.write_text(json.dumps(record,indent=2)+"\n")
        tmp.replace(path)
    def fields(pattern):
        if guest.expect([pattern,rb"^[^\r\n]*\r?\n",EOF],timeout=10)!=0:
            raise RuntimeError("Malformed full-reply report")
        return tuple(int(v,16) for v in guest.match.groups())
    def expect(item):
        stops=[entry for entry in (*REPLY_MARKERS,*CALL_MARKERS,*ERRORS,b"m0> ",EOF) if entry!=item]
        index=guest.expect_exact([item,*stops],timeout=3600)
        if index:
            reason=stops[index-1]
            if reason==MISMATCH:
                word,want,got=fields(rb"^([0-9A-F]{16}) expected=([0-9A-F]{16}) actual=([0-9A-F]{16})\r?\n")
                raise RuntimeError(f"Reply word {word} differs: expected {want}, received {got}")
            if reason==REPLY_FAIL:
                request,opening,phase=fields(rb"^([0-9A-F]{16}) opening=([0-9A-F]{16}) phase=([0-9A-F]{16})")
                raise RuntimeError(f"Request {request} failed at opening {opening}, phase {phase}")
            raise RuntimeError(f"Expected {item!r}, received {reason!r}")
    # The serial log is created exclusively by the launcher. Reserve its receipt too.
    with path.open("x") as receipt:
        json.dump(record,receipt)
    try:
        for number in (1,2):
            boot=dict(boot=number,requests=[],complete=False)
            record["boots"].append(boot)
            save()
            boot_header(expect)
            for request in range(2):
                expect(REPLY_BEGIN)
                actual,position=fields(rb"^([0-9A-F]{16}) cursor=([0-9A-F]{16})\r?\n")
                if (actual,position)!=(request,1094):
                    raise RuntimeError("Unexpected request or post-prefill cursor")
                start=monotonic()
                words=1
                result=dict(request=request,verified_words=words,cursor=position,openings=0,complete=False)
                boot["requests"].append(result)
                save()
                while words<512:
                    expect(REPLY_PROGRESS)
                    count,cursor=fields(rb"^([0-9A-F]{16}) cursor=([0-9A-F]{16})\r?\n")
                    advance=cursor-position
                    if not 1<=advance<=4 or count!=min(512,words+advance):
                        raise RuntimeError(f"Invalid committed range {words}/{position} to {count}/{cursor}")
                    words,position=count,cursor
                    result.update(verified_words=words,cursor=position,openings=result["openings"]+1)
                    save()
                expect(REPLY_PASS)
                if fields(rb"^([0-9A-F]{16})\r?\n")!=(request,):
                    raise RuntimeError("Unexpected completed request")
                elapsed=monotonic()-start
                result.update(complete=True,post_seed_wall_s=elapsed,
                              published_decode_words_per_wall_s=511/elapsed)
                save()
            expect(b"m0> ")
            boot["complete"]=True
            save()
            if number==1:
                guest.send(b"reboot\r")
    except Exception as exc:
        record["error"]=str(exc)
        save()
        raise


def verify_projection(guest,ffn=False,router=False,experts=False,draft_output=False,feedback=False,input_projection=False,attention_projection=False,prepare_queries=False,live_cache=False,target_handoff=False,target_head=False,target_inputs=False,target_dn=False,target_layer0=False,target_ple=False,target_prefix=False,target_sparse=False,target_index=False,target_scores=False,target_output=False,target_layer3=False,target_trunk=False,live_draft_attention=False,live_draft_ffn=False,live_target_inputs=False,live_target_sparse=False,reply_receipt=None):
    if reply_receipt is not None:
        return verify_full_replies(guest,reply_receipt)
    check(guest,ffn,router,experts,draft_output,feedback,input_projection,attention_projection,prepare_queries,live_cache,target_handoff,target_head,target_inputs,target_dn,target_layer0,target_ple,target_prefix,target_sparse,target_index,target_scores,target_output,target_layer3,target_trunk,live_draft_attention,live_draft_ffn,live_target_inputs,live_target_sparse)
    guest.send(b"reboot\r")
    check(guest,ffn,router,experts,draft_output,feedback,input_projection,attention_projection,prepare_queries,live_cache,target_handoff,target_head,target_inputs,target_dn,target_layer0,target_ple,target_prefix,target_sparse,target_index,target_scores,target_output,target_layer3,target_trunk,live_draft_attention,live_draft_ffn,live_target_inputs,live_target_sparse)

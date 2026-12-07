"""Coordinate the four fenced DMA readbacks and compare against an independent stock capture."""
import array
from collections import Counter
import hashlib
import json
import math
import mmap
from pathlib import Path
import re
import statistics
import struct
import sys
import time
import zlib

CAPACITY=512*5120
SHARD=62080
SAMPLE_STAGE = {**dict.fromkeys(range(50,55),"projection"), **dict.fromkeys(range(55,58),"mixer"),
                58:"attention_input", 59:"attention_input", 60:"qkv", 61:"index", 62:"prepared_heads", 63:"prepared_heads", 64:"prefill_cache", **dict.fromkeys(range(65,69),"query_receive"),69:"attention_partial",70:"attention_combine",71:"attention_projection",72:"attention_residual", **dict.fromkeys(range(73,76),"ffn_mixer"), **dict.fromkeys(range(76,81),"draft_router"), **dict.fromkeys(range(81,84),"expert_quant"), **dict.fromkeys(range(84,87),"expert_jobs"),87:"expert_down",88:"expert_residual",89:"draft_carry",90:"draft_carry",91:"final_mixer", **dict.fromkeys(range(92,96),"draft_head"), **dict.fromkeys(range(96,105),"chain_projection"), **dict.fromkeys(range(105,108),"chain_mixer"), **dict.fromkeys((108,109),"chain_heads"), **dict.fromkeys(range(110,113),"chain_prepared"),113:"chain_exchange",114:"chain_score",115:"chain_combine",116:"chain_output",117:"chain_residual",118:"chain_residual",**dict.fromkeys(range(119,122),"chain_ffn"),122:"chain_router",123:"chain_experts",124:"chain_experts",125:"chain_expert_residual",126:"chain_expert_residual",127:"chain_carry",128:"chain_final_mixer",129:"chain_final_mixer",**dict.fromkeys(range(130,135),"chain_draft_head"),135:"target_window",136:"target_inputs",137:"target_inputs",**dict.fromkeys(range(138,143),"target_dn"),**dict.fromkeys(range(143,146),"target_layer0"),**dict.fromkeys(range(146,150),"target_ple"),150:"target_prefix",151:"target_history",152:"target_history",153:"target_sparse_projection",154:"target_sparse_projection",**dict.fromkeys(range(155,158),"target_sparse_prepare"),158:"target_query_exchange",159:"target_causal_score",160:"target_attention_output",161:"target_attention_output",**dict.fromkeys(range(162,165),"target_layer3"),**dict.fromkeys(range(165,176),"trunk_history"),176:"target_trunk_logits",177:"target_trunk_ids",178:"opening_accept",179:"accepted_projection",**dict.fromkeys(range(180,184),"accepted_attention"),**dict.fromkeys(range(184,193),"accepted_prepared"),193:"accepted_exchange",194:"accepted_score",195:"accepted_output",196:"accepted_projection_partial",197:"accepted_attention_sum",198:"accepted_residual",**dict.fromkeys(range(199,202),"accepted_ffn"),202:"accepted_router",203:"accepted_expert_gate",204:"accepted_expert_down",205:"accepted_expert_sum",206:"accepted_expert_residual",207:"accepted_carry",208:"accepted_final_mixer",209:"accepted_final_mixer",210:"accepted_head_local",211:"accepted_head_gather",212:"accepted_head_ids",213:"accepted_proposal",**dict.fromkeys(range(214,218),"followup_projection"),**dict.fromkeys(range(218,222),"followup_attention"),**dict.fromkeys(range(222,228),"followup_prepared"),228:"followup_exchange",229:"followup_score",230:"followup_gated_output",231:"followup_output_projection",232:"followup_attention_sum",233:"followup_residual",**dict.fromkeys(range(234,237),"followup_ffn"),237:"followup_router",238:"followup_expert_gate",239:"followup_expert_down",240:"followup_expert_sum",241:"followup_expert_residual",242:"followup_carry",243:"followup_final_mixer",244:"followup_final_mixer",**dict.fromkeys(range(245,249),"followup_head"),**dict.fromkeys(range(249,256),"last_proposal"),256:"next_window",257:"next_target_inputs",258:"next_target_inputs",**dict.fromkeys(range(259,262),"next_target_dn"),**dict.fromkeys(range(262,265),"next_target_experts"),**dict.fromkeys(range(265,268),"next_target_ple"),268:"next_target_prefix",**dict.fromkeys(range(269,274),"next_target_sparse"),274:"next_target_exchange",275:"next_target_score",276:"next_target_output",277:"next_target_output",**dict.fromkeys(range(278,281),"next_target_layer3"),281:"next_target_logits",282:"next_target_ids",283:"next_accept"}
HEX=rb"([0-9a-fA-F]{16})"
REPLY=rb"QFN MTP REPLY prompt="+HEX+rb" index="+HEX+rb" token="+HEX
PREFILL_PASS=(rb"QFN MTP PREFILL prompt="+HEX+rb" rep="+HEX+rb" ticks="+HEX+rb" seed="+HEX+
              rb" first="+HEX+rb" second="+HEX+rb" third="+HEX)
PHASE=(rb"QFN MTP PHASE prompt="+HEX+rb" prefill="+HEX+rb" warm="+HEX+rb" end="+HEX+
       rb" skipped="+HEX+rb" openings="+HEX+rb" extra="+HEX)
READY=rb"VERIFY READY gpa="+HEX
CAL=rb"FOUR calibration cycles="+HEX+rb" pm_ticks="+HEX
DATA=rb"VERIFY DATA prompt="+HEX+rb" pos="+HEX+rb" depth="+HEX+rb" rank="+HEX+rb" rows="+HEX+rb" bytes="+HEX+rb" ticks="+HEX
TRANSFER=rb"VERIFY TRANSFERS prompt="+HEX+rb" host_upload_bytes="+HEX
REJECT=rb"VERIFY REJECT (immutable pool copy or invalid range|immutable scratch upload) bytes="+HEX
TIME=rb"VERIFY TIME prompt="+HEX+rb" ticks="+HEX
STOP=rb"VERIFY DIAGNOSTIC STOP prompt="+HEX+rb" ticks="+HEX
FAIL=rb"(?:QFN PMA FAILED|QFN BATCH FAILED|PAIR FAILED|REDUCE FAILED|m0> )"
CONFIG_KEYS=("length","outputs")
FINISH=b"VERIFY COMPLETE"
PREFILL_INPUTS=rb"MTP PREFILL INPUTS prompt="+HEX+rb" pos="+HEX+rb" rows="+HEX
PREFILL_FC=rb"MTP PREFILL W8A8 FC prompt="+HEX+rb" pos="+HEX+rb" rows="+HEX
PREFILL_REPLAY=rb"MTP PREFILL REPLAY FC prompt="+HEX+rb" pos="+HEX+rb" rows="+HEX

class ProjectionMismatch(ValueError):
    def __init__(self,case,rank,pos,field,error,timing,stage="projection"):
        self.details=dict(case=case,rank=rank,position=pos,field=field,error=error,timing=dict(timing))
        self.stage=stage
        position=f"after prefill through token {pos}" if stage=="prefill_cache" else f"token {pos}"
        super().__init__(f"Draft {stage} mismatch at prompt {case}, rank {rank}, {position}, {field}, {error}")

class GuestMemory:
    def __init__(self, directory):
        self.file=(directory/"guest.ram").open("rb")
        self.mapping=None
        self.base=None
    def tensor(self,gpa,size):
        # Q35 is explicitly configured with 2 GiB of low RAM. This part of
        # the memory backend has a 1:1 guest-physical to file-offset mapping.
        if gpa%4096 or gpa<1<<20 or gpa+CAPACITY>2<<30 or not 0<size<=CAPACITY:
            raise ValueError("Verification buffer outside ordinary low guest RAM")
        if self.base!=gpa:
            if self.mapping is not None: self.mapping.close()
            self.mapping=mmap.mmap(self.file.fileno(),CAPACITY,access=mmap.ACCESS_READ,offset=gpa)
            self.base=gpa
        return memoryview(self.mapping)[:size]
    def close(self):
        if self.mapping is not None: self.mapping.close()
        self.file.close()

def expected_keys(length,outputs,depth):
    windows=([(p,1) for p in range(length-1,length-1+outputs)] if depth>=48 else
             [(p,min(512,length-p)) for p in range(0,length,512)]+[(p,1) for p in range(length,length+outputs-1)])
    return {(case,pos,rank,rows) for case in range(2) for pos,rows in windows for rank in range(4)}

def compare_logits(actual,reference,atol,rtol):
    if len(actual)!=SHARD*4 or len(reference)!=len(actual): raise ValueError("Incorrect logit shard size")
    if not all(math.isfinite(x) and x>=0 for x in (atol,rtol)): raise ValueError("Invalid tolerance")
    if sys.byteorder=="little":
        got=memoryview(actual).cast("f")
        want=memoryview(reference).cast("f")
    else:
        got=array.array("f"); want=array.array("f")
        got.frombytes(actual); want.frombytes(reference)
        got.byteswap(); want.byteswap()
    identical=actual==reference
    if identical and all(map(math.isfinite,want)):
        return dict(mismatches=0,max_abs=0.0,bit_identical=True,first=None)
    first=None
    maximum=0.0
    bad=0
    for i,(x,y) in enumerate(zip(got,want)):
        finite=math.isfinite(x) and math.isfinite(y)
        error=abs(x-y) if finite else None
        if finite: maximum=max(maximum,error)
        if not finite or error>atol+rtol*abs(y):
            bad+=1
            if first is None:
                first=dict(index=i,actual=x if math.isfinite(x) else str(x),expected=y if math.isfinite(y) else str(y))
    return dict(mismatches=bad,max_abs=maximum,bit_identical=identical,first=first)

def compare_rows(actual,reference,rows):
    if len(actual)!=rows*5120 or len(reference)!=rows*4: raise ValueError("Invalid BF16 checkpoint")
    view=memoryview(actual)
    bad=[i for i,(crc,) in enumerate(struct.iter_unpack("<I",reference))
         if zlib.crc32(view[i*5120:(i+1)*5120])!=crc]
    return dict(mismatches=len(bad),first=bad[0] if bad else None)

class References:
    def __init__(self,config):
        self.root=Path(config["reference"])
        self.manifest=json.loads((self.root/"manifest.json").read_text())
        if self.manifest["version"]!=1 or self.manifest["shard"]!=SHARD or any(self.manifest[k]!=config[k] for k in CONFIG_KEYS):
            raise ValueError("Reference geometry differs from the compiled image")
        if (self.manifest["library_sha256"]!=config["library_sha256"] or
            [p["ids_sha256"] for p in self.manifest["prompts"]]!=config["prompt_sha256"] or
            [u[-4:] for u in self.manifest["rank_order"]]!=["8bb7","8c4c","c77d","d09c"]):
            raise ValueError("Wrong reference prompts, stock library, or physical rank order")
    def read(self,case,pos,rank,rows,depth):
        suffix=f"r{rank}.f32" if depth==49 else f"n{rows}-l{depth}-r{rank}.crc"
        name=f"rank-{case}/p{pos}-{suffix}"
        ref=(self.root/name).read_bytes()
        if hashlib.sha256(ref).hexdigest()!=self.manifest["files"][name]: raise ValueError(f"Corrupt reference {name}")
        return ref

    def check_winners(self,head_map):
        """Verify the independently reported Chevron tokens against the captured logits."""
        ids=array.array("i")
        ids.frombytes(Path(head_map).read_bytes())
        if sys.byteorder!="little": ids.byteswap()
        if len(ids)!=4*SHARD or set(ids)!=set(range(len(ids))):
            raise ValueError("Invalid vocabulary permutation")
        start=self.manifest["length"]-1
        for case,prompt in enumerate(self.manifest["prompts"]):
            if len(prompt["tokens"])!=self.manifest["outputs"]:
                raise ValueError("Wrong stock token count")
            for pos,token in enumerate(prompt["tokens"],start):
                best=-math.inf
                winning=None
                for rank in range(4):
                    data=self.read(case,pos,rank,1,49)
                    shard=array.array("f")
                    shard.frombytes(data)
                    if sys.byteorder!="little": shard.byteswap()
                    if len(shard)!=SHARD or not all(map(math.isfinite,shard)):
                        raise ValueError("Invalid stock logits")
                    for i,value in enumerate(shard):
                        if value>=best:
                            candidate=ids[rank*SHARD+i]
                            if value>best or candidate==token:
                                best,winning=value,candidate
                if winning!=token: raise ValueError(f"Stock logits disagree with token {token} at prompt {case}, position {pos}")

class ResidencyViolation(ValueError):
    """The guest attempted a weight write or read model storage after preload."""


def fields(guest):
    return tuple(int(v,16) for v in guest.match.groups())

def model_reads(directory):
    from hold_guest import qmp_commands
    with qmp_commands(directory/"monitor.sock") as execute:
        stats = execute("query-blockstats")
    devices = {}
    for item in stats:
        device = item.get("device")
        if device in ("model", "experts"):
            if device in devices:
                raise ValueError(f"Duplicate QMP block statistics for {device}")
            devices[device] = {key: item["stats"][key] for key in ("rd_bytes", "rd_operations")}
    if set(devices) != {"model", "experts"}:
        raise ValueError("Missing QMP statistics for a guest model device")
    return devices


def run_boot(guest,ram,config,refs,depth,events,target=None,on_prompt=None,on_output=None,on_ready=None):
    need=expected_keys(config["length"],config["outputs"],depth)
    if (depth!=49)!=(target is not None):
        raise ValueError("A diagnostic replay requires the failing prompt and position")
    if target is not None:
        need={key for key in need if key[0]==target[0] and key[1]<=target[1]}
        if not need: raise ValueError("Empty diagnostic range")
    samples=iter(())
    timed_reply = depth == 49 and config.get("mtp_reply_timing", False)
    repetitions = config.get("mtp_prefill_repetitions", 1) if timed_reply else 1
    if repetitions not in (1, 4) or (repetitions == 4 and not config.get("mtp_prefill_inputs")):
        raise ValueError("Invalid timed prefill repetition configuration")
    if timed_reply and not (config.get("mtp_accepted_stream") and "mtp_reply_reference" in config):
        raise ValueError("Timed verification requires two full archived replies")
    if depth==49 and not timed_reply and config.get("projection_samples"):
        from projection_samples import references, difference
        samples=references(config["projection_samples"])
    sample=next(samples,None)
    # The calibration immediately before READY applies to this guest TSC.
    pattern=[CAL,READY,FAIL]
    hz=None
    while True:
        hit=guest.expect(pattern,timeout=900)
        if hit==2: raise RuntimeError("Guest failed to initialize the verifier")
        if hit==1: break
        cycles,ticks=fields(guest)
        if min(cycles,ticks)<=0: raise ValueError("Invalid TSC calibration")
        hz=cycles*3579545/ticks
    if hz is None: raise RuntimeError("Missing calibrated clock")
    gpa,=fields(guest)
    if gpa%4096 or not 2**20<=gpa<=2**31-CAPACITY: raise ValueError("Invalid coherent RAM address")
    if on_ready is not None:
        on_ready()
    guest.send(bytes([65+depth])+(str(target[0]).encode() if target is not None else b""))
    totals=[Counter(),Counter()]
    done=set()
    watch_inputs = config.get("mtp_prefill_inputs", False) and depth==49
    input_cursor = [0, 0]
    def sample_window(pos, depth):
        last = config["length"]-1 if SAMPLE_STAGE.get(depth) in ("ffn_mixer","draft_router","expert_quant","expert_jobs","expert_down","expert_residual","draft_carry","final_mixer","draft_head","chain_projection","chain_mixer","chain_heads","chain_prepared","chain_exchange","chain_score","chain_combine","chain_output","chain_residual","chain_ffn","chain_router","chain_experts","chain_expert_residual","chain_carry","chain_final_mixer","chain_draft_head","target_window","target_inputs","target_dn","target_layer0","target_ple","target_prefix","target_history","target_sparse_projection","target_sparse_prepare","target_query_exchange","target_causal_score","target_attention_output","target_layer3","trunk_history","target_trunk_logits","target_trunk_ids","opening_accept","accepted_projection","accepted_attention","accepted_prepared","accepted_exchange","accepted_score","accepted_output","accepted_projection_partial","accepted_attention_sum","accepted_residual","accepted_ffn","accepted_router","accepted_expert_gate","accepted_expert_down","accepted_expert_sum","accepted_expert_residual","accepted_carry","accepted_final_mixer","accepted_head_local","accepted_head_gather","accepted_head_ids","accepted_proposal","followup_projection","followup_attention","followup_prepared","followup_exchange","followup_score","followup_gated_output","followup_output_projection","followup_attention_sum","followup_residual","followup_ffn","followup_router","followup_expert_gate","followup_expert_down","followup_expert_sum","followup_expert_residual","followup_carry","followup_final_mixer","followup_head","last_proposal","next_window","next_target_inputs","next_target_dn","next_target_experts","next_target_ple","next_target_prefix","next_target_sparse","next_target_exchange","next_target_score","next_target_output","next_target_layer3","next_target_logits","next_target_ids","next_accept") else pos
        return last//512*512
    marker = PREFILL_FC if config.get("mtp_prefill_fc") else PREFILL_INPUTS
    if config.get("mtp_replay_fc"):
        marker=PREFILL_REPLAY
    markers = [DATA,TIME,FINISH,FAIL]+([marker] if watch_inputs else [])
    reply_tokens=config.get("mtp_reply_tokens", 512)
    if not 16 <= reply_tokens <= 512 or (reply_tokens != 512 and "mtp_reply_reference" not in config):
        raise ValueError("Invalid archived reply length")
    warmup = min(32, reply_tokens//4)
    decode_tokens = reply_tokens-1
    watch_reply=depth==49 and config.get("mtp_accepted_stream",False)
    if watch_reply:
        from prefill_target_trunk import accepted_reply_prefixes
        expected_reply=accepted_reply_prefixes(config["projection_samples"])
        if "mtp_reply_reference" in config:
            streams = config["mtp_reply_reference"]
            if (len(streams) != 2 or any(len(ids) != 512 or ids[:len(prefix)] != prefix
                                          for ids, prefix in zip(streams, expected_reply))):
                raise ValueError("Archived reply disagrees with the two captured openings")
            expected_reply = [ids[:reply_tokens] for ids in streams]
        reply=[[],[]]
        accepted_cases=set()
        reply_marker=len(markers)
        markers.append(REPLY)
    if timed_reply:
        phase_marker = len(markers)
        markers.append(PHASE)
    if repetitions == 4:
        prefill_marker = len(markers)
        markers.append(PREFILL_PASS)
        prefill_ticks = [[], []]
        expected_openings = config["projection_samples"]["opening_windows"]
    audit = config.get("resident_transfer_audit", False)
    if audit:
        transfer_marker = len(markers)
        markers += [TRANSFER,REJECT]
    while True:
        hit=guest.expect(markers,timeout=1200)
        if audit and hit == transfer_marker + 1:
            kind, count = guest.match.groups()
            raise ResidencyViolation(f"Guest rejected {kind.decode()} of {int(count,16)} bytes after preload")
        if audit and hit == transfer_marker:
            case, count = fields(guest)
            if case not in (0,1) or case != len(done) or "host_upload_bytes" in totals[case]:
                raise ValueError("Duplicate or out-of-order transfer report")
            # This also counts activations and zeros from host RAM. It is an upper
            # bound on weight bytes sent through red_upload and pm_upload.
            totals[case]["host_upload_bytes"] = count
            continue
        if repetitions == 4 and hit == prefill_marker:
            case, rep, ticks, *tokens = fields(guest)
            tail = (config["length"]-1) // 512 * 512
            if (case not in (0,1) or case != len(done) or rep != len(prefill_ticks[case])
                    or rep >= repetitions or input_cursor[case] != rep * config["length"] + tail
                    or ticks <= 0 or tokens != expected_openings[case][2:]):
                raise ValueError("Invalid timed prefill repetition, seed or draft tokens")
            prefill_ticks[case].append(ticks)
            continue
        if timed_reply and hit == phase_marker:
            case, prefill, warm, end, skipped, openings, extra = fields(guest)
            if (case != len(done) or case not in (0, 1) or len(reply[case]) != reply_tokens
                    or "mtp_phase" in totals[case] or not 0 < prefill < warm < end
                    or not warmup <= skipped <= warmup+3 or not 0 <= extra <= 3
                    or not 1 <= openings <= decode_tokens or not openings <= decode_tokens + extra <= 4 * openings):
                raise ValueError("Invalid MTP phase timing or incomplete reply")
            if repetitions == 4 and (len(prefill_ticks[case]) != 4 or prefill != prefill_ticks[case][-1]):
                raise ValueError("MTP phase timing disagrees with the fourth prefill")
            totals[case]["mtp_phase"] = dict(
                tsc_hz=hz, prefill_ticks=prefill, warm_start_ticks=warm, reply_end_ticks=end,
                prefill_s=prefill/hz, decode_s=(end-prefill)/hz, warm_decode_s=(end-warm)/hz,
                prompt_tokens=config["length"], decode_tokens=decode_tokens, warm_decode_tokens=decode_tokens-skipped,
                decode_tps=decode_tokens*hz/(end-prefill), warm_decode_tps=(decode_tokens-skipped)*hz/(end-warm),
                openings=openings, extra_final_step_tokens=extra)
            if repetitions == 4:
                samples = [ticks/hz for ticks in prefill_ticks[case]]
                totals[case]["mtp_phase"].update(prefill_seconds=samples, first_prefill_s=samples[0],
                    warm_prefill_tps=config["length"]/statistics.median(samples[1:]))
            continue
        if watch_reply and hit==reply_marker:
            case,index,token=fields(guest)
            if (not timed_reply and case == len(done) and case not in accepted_cases
                    and sample is not None and sample[0][0] == case):
                raise ValueError(f"Missing {sample[1]} sample {sample[0]} before committed reply")
            if repetitions == 4 and case in (0,1) and len(prefill_ticks[case]) != 4:
                raise ValueError("MTP reply preceded the fourth prefill")
            if (case not in (0,1) or (not timed_reply and case not in accepted_cases)
                    or case!=len(done) or index!=len(reply[case]) or
                    index>=len(expected_reply[case]) or token!=expected_reply[case][index]):
                raise ValueError(f"Invalid committed reply at prompt {case}, index {index}, token {token}")
            reply[case].append(token)
            continue
        if hit==4:
            case,pos,rows=fields(guest)
            if (case!=len(done) or case not in (0,1) or input_cursor[case]>=repetitions*config["length"]
                or pos!=input_cursor[case]%config["length"] or
                pos>=config["length"] or rows!=min(512, config["length"]-pos)):
                raise ValueError("Missing, duplicated or out-of-order MTP prefill window")
            if sample is not None and sample[0][0]==case and sample_window(sample[0][1],sample[0][2])<pos+rows:
                raise ValueError(f"Missing {sample[1]} sample {sample[0]}")
            if repetitions == 4 and pos+rows == config["length"]:
                if len(prefill_ticks[case]) != 1+input_cursor[case]//config["length"]:
                    raise ValueError("Missing timed prefill repetition at the final window")
            input_cursor[case]+=rows
            totals[case]["mtp_prepared_rows"]=input_cursor[case]
            if marker==PREFILL_REPLAY:
                totals[case]["mtp_replay_window_rows"]=input_cursor[case]
            if marker==PREFILL_FC:
                totals[case]["mtp_w8a8_fc_rows"]=input_cursor[case]
            continue
        if hit==3: raise RuntimeError("Guest stopped before completing verification")
        if hit==2: break
        if hit==1:
            case,ticks=fields(guest)
            if case not in (0,1) or case in done or any(k[0]==case for k in need):
                raise ValueError("Premature or duplicate prompt completion")
            if audit and "host_upload_bytes" not in totals[case]:
                raise ValueError("Missing resident transfer report")
            if watch_inputs and input_cursor[case]!=repetitions*config["length"]:
                raise ValueError("Incomplete MTP prefill input coverage")
            if sample is not None and sample[0][0]<=case:
                raise ValueError(f"Missing {sample[1]} sample {sample[0]}")
            if watch_reply:
                if reply[case]!=expected_reply[case]:
                    raise ValueError(f"Incomplete committed reply for prompt {case}")
                totals[case]["mtp_reply_ids"]=reply[case].copy()
            if timed_reply and ("mtp_phase" not in totals[case] or
                                totals[case]["mtp_phase"]["reply_end_ticks"] > ticks):
                raise ValueError("Missing MTP phase timing or reply exceeds forward duration")
            done.add(case)
            totals[case]["forward_s"]=ticks/hz
            if on_prompt is not None:
                on_prompt(case,dict(totals[case]))
            continue
        case,pos,actual_depth,rank,rows,size,ticks=fields(guest)
        if actual_depth in SAMPLE_STAGE:
            stage = SAMPLE_STAGE[actual_depth]
            header=(case,pos,actual_depth,rank,rows,size)
            if (sample is None or sample[0]!=header or case!=len(done) or case not in (0,1)
                    or (watch_inputs and sample_window(pos,actual_depth)!=input_cursor[case])):
                raise ValueError(f"Unexpected {stage} sample {header}")
            _,field,item,reference=sample
            begin=time.perf_counter_ns()
            data=ram.tensor(gpa,size)
            try:
                error=difference(data,reference,item)
            finally:
                if isinstance(data,memoryview): data.release()
            timer=totals[case]
            timer[f"{stage}_compare_s"]+=(time.perf_counter_ns()-begin)/1e9
            timer[f"{stage}_dma_s"]+=ticks/hz
            timer[f"{stage}_dma_bytes"]+=size
            timer[f"{stage}_dma_submissions"]+=1
            if error:
                guest.send(b"!")
                if guest.expect([STOP,FAIL],timeout=15)!=0 or fields(guest)[0]!=case:
                    raise RuntimeError(f"Guest failed to stop after a {stage} mismatch")
                guest.expect_exact(b"m0> ",timeout=60)
                raise ProjectionMismatch(case,rank,pos,field,error,timer,stage)
            if watch_reply and actual_depth==283 and rank==3:
                accepted_cases.add(case)
            guest.send(b"+")
            sample=next(samples,None)
            continue
        if repetitions == 4 and (case not in (0,1) or len(prefill_ticks[case]) < 3):
            raise ValueError("Final logits arrived before the fourth prefill")
        key=case,pos,rank,rows
        if key not in need or actual_depth!=depth or size!=(SHARD*4 if depth==49 else rows*5120):
            raise ValueError(f"Unexpected verification tensor {key} at depth {actual_depth}")
        need.remove(key)
        load_started=time.perf_counter_ns()
        ref=refs.read(*key,depth)
        start=time.perf_counter_ns()
        data=ram.tensor(gpa,size)
        copied=time.perf_counter_ns()
        try:
            diff=(compare_logits(data,ref,config["atol"],config["rtol"]) if depth==49 else compare_rows(data,ref,rows))
        finally:
            if isinstance(data,memoryview): data.release()
        end=time.perf_counter_ns()
        events.append(dict(case=case,pos=pos,rank=rank,rows=rows,depth=depth,**diff))
        t=totals[case]
        t["dma_s"]+=ticks/hz
        t["reference_load_s"]+=(start-load_started)/1e9
        t["host_view_s"]+=(copied-start)/1e9
        t["host_compare_s"]+=(end-copied)/1e9
        t["dma_submissions"]+=1
        t["dma_bytes"]+=size
        if depth==49:
            t["max_logit_abs_error"]=max(t["max_logit_abs_error"],diff["max_abs"])
            t["bit_identical_shards"]+=int(diff["bit_identical"])
            if on_output is not None and all((case,pos,r,1) not in need for r in range(4)):
                on_output(case,pos,t["bit_identical_shards"])
            stop=diff["mismatches"] and config.get("stop_on_logit_mismatch",False)
        else:
            stop=diff["mismatches"] or not need
        if stop:
            guest.send(b"!")
            if guest.expect([STOP,FAIL],timeout=15)!=0: raise RuntimeError("Guest failed to stop the diagnostic")
            stopped,cycles=fields(guest)
            if stopped!=case: raise ValueError("Diagnostic stop for wrong prompt")
            t["forward_s"]=cycles/hz
            guest.expect_exact(b"m0> ",timeout=60)
            return [dict(t)]
        guest.send(b"+")
    if sample is not None:
        raise ValueError(f"Incomplete projection verification at {sample[0]}")
    if need or done!={0,1}: raise ValueError(f"Incomplete verification, missing {len(need)} tensors")
    guest.expect_exact(b"m0> ",timeout=60)
    return [dict(t) for t in totals]

def bisect_depth(mismatch):
    if mismatch(0): return {"first_bad_boundary":0,"last_matching_boundary":None}
    if not mismatch(48): return {"last_matching_boundary":48,"first_bad_boundary":"logits"}
    low,high=0,48
    while high-low>1:
        mid=(low+high)//2
        if mismatch(mid): high=mid
        else: low=mid
    return {"last_matching_boundary":low,"first_bad_boundary":high}

def verify(guest,directory,serial,configuration):
    config_bytes=configuration.read_bytes()
    cfg=json.loads(config_bytes)
    ram=None
    result=dict(status="running",length=cfg["length"],outputs=cfg["outputs"],atol=cfg["atol"],rtol=cfg["rtol"],boots=[],diagnostics=[])
    if cfg.get("mtp_reply_timing"):
        result["verification_config_sha256"]=hashlib.sha256(config_bytes).hexdigest()
    if cfg.get("mtp_gather_transport"):
        result["mtp_gather_transport"]=cfg["mtp_gather_transport"]
    if cfg.get("projection_samples"):
        result["projection_policy"]="captured" if cfg.get("mtp_replay_fc") else "uniform W8A8"
        result["projection_reference"]={k:v for k,v in cfg["projection_samples"].items() if k not in ("file","mixer_file","qsa_file","qkv_file","index_file","prepared_file","cache_file","query_file","partial_file")}
    path=serial.with_suffix(".verification.json")
    def save():
        tmp=path.with_suffix(".partial")
        tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
        tmp.replace(path)
    try:
        refs=References(cfg)
        ram=GuestMemory(directory)
        for boot in (1,2):
            if boot==2: guest.send(b"reboot\r")
            events=[]
            current=dict(boot=boot,status="running",prompts=[],shards=0,failures=[])
            result["boots"].append(current)
            save()
            def completed_prompt(case,timing):
                current["prompts"].append(dict(case=case,**timing))
                current["shards"]=len(events)
                current["failures"]=[e for e in events if e["mismatches"]]
                save()
            def completed_output(case,pos,identical):
                current["last_output"]=dict(case=case,pos=pos,prompt_bit_identical_shards=identical)
                current["shards"]=len(events)
                save()
            def start_model_reads():
                current["model_read_start"] = model_reads(directory)
                save()
            try:
                timing=run_boot(guest,ram,cfg,refs,49,events,on_prompt=completed_prompt,on_output=completed_output,
                                on_ready=start_model_reads if cfg.get("require_preloaded_experts") or cfg.get("mtp_reply_tokens", 512) < 512 else None)
            finally:
                if "model_read_start" in current:
                    end_reads = model_reads(directory)
                    delta = {dev: {key: count-current["model_read_start"][dev][key] for key, count in stats.items()}
                             for dev, stats in end_reads.items()}
                    if any(n < 0 for stats in delta.values() for n in stats.values()):
                        raise ValueError("Guest model device counters decreased during the boot")
                    current["model_read_delta"] = delta
                    save()
            if cfg.get("require_preloaded_experts"):
                if any(n for stats in current["model_read_delta"].values() for n in stats.values()):
                    raise ResidencyViolation(f"Guest read model storage after preload: {current['model_read_delta']}")
                current["model_storage_reads_verified_zero"] = True
                # Numeric parity, protected pool destinations, and complete
                # identification of weight transfers are independent claims.
                current["all_immutable_weight_transfers_verified_zero"] = None
            failures=[event for event in events if event["mismatches"]]
            current.update(shards=len(events),failures=failures)
            if failures and len(current["prompts"])<2:
                current["partial_prompt"]=dict(case=events[-1]["case"],**timing[-1])
            current["status"]="failed" if failures else "pass"
            save()
            if failures:
                first=min(failures,key=lambda e:(e["case"],e["pos"],e["rank"]))
                def fails(depth):
                    guest.send(b"reboot\r")
                    records=[]
                    diag=run_boot(guest,ram,cfg,refs,depth,records,target=(first["case"],first["pos"]))
                    affected=[e for e in records if e["case"]==first["case"] and e["pos"]<=first["pos"] and e["mismatches"]]
                    result["diagnostics"].append(dict(depth=depth,first=affected[:1],timings=diag))
                    save()
                    return bool(affected)
                result["divergence_interval"]=bisect_depth(fails)
                raise ValueError(f"Final logits differ on prompt {first['case']}, position {first['pos']}, rank {first['rank']}")
        result["status"]="pass"
        print("PASS full-vocabulary logits on both guest boots",flush=True)
    except BaseException as exc:
        if isinstance(exc,ProjectionMismatch):
            result["boots"][-1].update(status="failed")
            result["boots"][-1][exc.stage+"_failure"]=exc.details
        elif isinstance(exc, ResidencyViolation):
            result["boots"][-1].update(status="failed",residency_error=str(exc))
        elif result["boots"] and result["boots"][-1]["status"]=="running":
            result["boots"][-1]["status"]="interrupted"
        result.update(status="failed",error=str(exc))
        raise
    finally:
        save()
        if ram is not None: ram.close()

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description="Check stock logits against the image's vocabulary map before assigning GPUs")
    parser.add_argument("config",type=Path)
    parser.add_argument("head_map",type=Path)
    args=parser.parse_args()
    References(json.loads(args.config.read_text())).check_winners(args.head_map)
    print("PASS stock logits, rank permutation, prompt hashes and independent greedy token IDs")

"""Capture and independently check two consecutive MTP3 steps on the matched Chevron runtime."""
import argparse
from array import array
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import subprocess
from tempfile import mkdtemp


from trace_full_prompt_decode import checked_prompt, idle, sha, stock_environment

PROMPT = 1094
FIRST = PROMPT-4
LIMIT = PROMPT+12
ROW = 40960
TAIL_ROWS = 32
TAIL_ROW = 512
KV_ROW = 1040
HOOKS = ("_ZN5flash6Worker9spec_bodyEibi", "_ZN5flash6Worker8mtp_coreEibPKiPiS2_",
         "_ZN5flash6Worker7hc_readERKNS_3HcWEib", "_ZN5flash6Worker3qsaERNS_5LayerEiii",
         "_ZN5flash6Worker3moeERNS_5LayerEi")


class Record:
    def __init__(self, folder):
        self.folder=folder
        self.hashes={}
        self.common={}
        self.prefix=""

    def bytes(self, name, size, common=True):
        path=self.folder/(self.prefix+name)
        raw=path.read_bytes()
        if len(raw)!=size:
            raise ValueError(f"Wrong size for {path.name}")
        h=hashlib.sha256(raw).hexdigest()
        self.hashes[path.name]=h
        if common:
            label=re.sub(r"-r[0-3]-","-",path.name)
            if self.common.setdefault(label,h)!=h:
                raise ValueError(f"Rank disagreement in {path.name}")
        return raw

    def ints(self, name, count, common=True):
        return list(struct.unpack(f"<{count}i",self.bytes(name,count*4,common)))

    def tensor(self,name,rows):
        raw=self.bytes(name,ROW*rows)
        if not all(map(math.isfinite,array("f",raw))):
            raise ValueError(f"Nonfinite {self.prefix}{name}")
        return raw


def same(value, expected, name):
    if value!=expected:
        raise ValueError(f"MTP trace mismatch in {name}")


def owned(plan,pos):
    period, start, count, _ = plan
    return start<=pos%period<start+count


def prefix_cache(record,plan,overlap):
    import numpy as np
    positions=[p for p in range(PROMPT) if owned(plan,p)]
    count=len(positions)
    fields={}
    for key,stride in (("k",512),("v",512),("ks",8),("vs",8)):
        raw=record.bytes("prefix-"+key,count*stride,False)
        if stride==8:
            values=np.frombuffer(raw,"<f4")
            valid=np.isfinite(values)&(values>0)
        else:
            valid=(np.frombuffer(raw,"u1")&127)!=127
        if not valid.all():
            raise ValueError("Invalid prompt cache plane "+key)
        fields[key]=(raw,stride)
    raw=record.bytes("prefix-pool",sum(p%4==3 for p in positions)*256,False)
    if ((np.frombuffer(raw,"<u2")&0x7f80)==0x7f80).any():
        raise ValueError("Nonfinite pooled prompt index")
    for row,p in enumerate(positions):
        if p in overlap:
            value=b"".join(raw[row*stride:(row+1)*stride] for raw,stride in fields.values())
            same(value,overlap[p],"full prompt cache and observed boundary")


def check_cache(record, label, plan, pos, width, high, previous, history):
    after=max(high,pos+width)
    changed=set(range(pos,pos+width))
    snapshots=[]
    for tag,end in (("in",high),("out",after)):
        addrs=[p for p in range(FIRST,end) if owned(plan,p)]
        raw=record.bytes(label+"kv-"+tag,len(addrs)*KV_ROW,False)
        kv={p:raw[i*KV_ROW:(i+1)*KV_ROW] for i,p in enumerate(addrs)}
        tail=record.bytes(label+"tail-"+tag,TAIL_ROWS*TAIL_ROW,False)
        snapshots.append((kv,tail))
    (before,t0),(now,t1)=snapshots
    if previous is None and history:
        prefix_cache(record,plan,before)
    if previous is not None:
        same(snapshots[0],previous,"cache continuity between calls")
    for p,row in now.items():
        if p not in changed:
            same(row,before[p],"unwritten KV row")
        scales=struct.unpack_from("<4f",row,1024)
        if not all(0<v<float("inf") for v in scales):
            raise ValueError("Invalid key/value scale")
    # Compare the bytes the stock kernels wrote with the data they prepared for cache storage.
    import numpy as np
    from verify_mtp_cache import encode_fp8, update_tail
    index=record.bytes(label+"index-projection",width*640*4,False)
    same(t1,update_tail(t0,index,pos),"index tail reconstructed from projected keys")
    if history:
        qkv=record.bytes(label+"qkv-projection",width*16384,False)
        ab=record.bytes(label+"attention-output",width*3072,False)
        partial=record.bytes(label+"output-partial",width*10240,False)
        if (not np.isfinite(np.frombuffer(qkv,"<f4")).all() or
                not np.isfinite(np.frombuffer(partial,"<f4")).all() or
                ((np.frombuffer(ab,"<u2")&0x7f80)==0x7f80).any()):
            raise ValueError("Nonfinite stock attention output")
    for offset in range(width):
        raw=record.bytes(label+f"prepared-kv-{offset}",4096,False)
        if history:
            query=record.bytes(label+f"prepared-q-{offset}",6*256*4,False)
            if not np.isfinite(np.frombuffer(query,"<f4")).all():
                raise ValueError("Nonfinite prepared owner query")
            same(qkv[offset*16384+3584*4:(offset+1)*16384],raw[2048:],"projected and prepared V")
        if owned(plan,pos+offset):
            heads=np.frombuffer(raw,"<f4").reshape(1,4,256)
            codes,scales=encode_fp8(heads)
            same(now[pos+offset],codes.tobytes()+scales.tobytes(),"FP8 keys, values and scales")
    touched={p%TAIL_ROWS for p in changed}
    for slot in range(TAIL_ROWS):
        if slot not in touched:
            lo=slot*TAIL_ROW
            same(t1[lo:lo+TAIL_ROW],t0[lo:lo+TAIL_ROW],"unwritten index tail slot")
    return after,snapshots[1]


def check_partials(record,label,plan,rank,pos,m):
    import numpy as np
    q0,q1,splits,selection,all_queries,decode,prefill=record.ints(label+"score-layout",7,False)
    if ((q0,q1)!=(rank*6,(rank+1)*6) or not 1<=splits<=8 or
            (selection,all_queries,decode,prefill)!=(0,0,1,0)):
        raise ValueError("Unexpected full-prompt decode attention path")
    raw=record.bytes(label+"softmax-part",m*24*258*4,False)
    values=np.frombuffer(raw,"<f4").reshape(m,24,258)
    for t,partial in enumerate(values):
        count=sum(owned(plan,p) for p in range(pos+t+1))
        if count:
            if not np.isfinite(partial).all() or np.any(partial[:,257]<1-1e-5) or np.any(partial[:,257]>count+1e-3):
                raise ValueError("Invalid causal rank partial")
        elif (np.any(partial[:,:256]!=0) or np.any(partial[:,256]!=-np.inf) or np.any(partial[:,257]!=0)):
            raise ValueError("Empty cache rank contributed attention")


def check_ffn(record,label,m):
    import numpy as np
    for name,width in (("attention-sum",10240),("ffn-residual",40960),("ffn-inject",16),
                       ("ffn-x",5120),("ffn-xh",5120),("expert-part",10240),("head-x",5120)):
        raw=record.bytes(label+name,m*width,common=name!="expert-part")
        if name in ("ffn-x","head-x"):
            valid=(np.frombuffer(raw,"<u2")&0x7f80)!=0x7f80
        else:
            valid=np.isfinite(np.frombuffer(raw,"<f2" if name=="ffn-xh" else "<f4"))
        if not valid.all():
            raise ValueError(f"Nonfinite MTP3 tensor {label}{name}")


def check_routes(record,label,m,rank,activations):
    import numpy as np
    from verify_mtp_router import job_rows, routing
    logits=record.bytes(label+"route-logits",m*528*4)
    ids=record.bytes(label+"route-ids",m*10*4)
    weights=record.bytes(label+"route-weights",m*10*4)
    shared=record.bytes(label+"route-shared",m*4)
    routing(np.frombuffer(logits,"<f4").reshape(m,528),ids,weights,shared)
    keys,_,expected=job_rows(rank,ids,weights,shared)
    count,=record.ints(label+"job-count",1,common=False)
    same(count,len(keys),"rank-local expert job count")
    raw=record.bytes(label+"job-weights",count*m*4,common=False)
    same(raw,expected.tobytes(),"rank-local expert job weights")
    if activations:
        data=record.bytes(label+"expert-act",count*m*256,common=False)
        act=np.frombuffer(data,"<f2").reshape(count,m,128)
        if not np.isfinite(act).all() or act[expected==0].any():
            raise ValueError("Invalid live or inactive expert activation")


def validate(folder, log, archived, prompt, *, require_history=False, require_partials=False, require_ffn=False,require_routes=False,require_experts=False,require_output=False,require_target_dn=False,require_target_layer0=False,require_target_ple=False,require_target_prefix=False,require_target_sparse=False,require_target_index=False,require_target_layer3=False,require_target_trunk=False):
    target_trunk=require_target_trunk or (folder/"s0-r0-qsa7-layout").is_file()
    target_layer3=target_trunk or require_target_layer3 or (folder/"s0-r0-layer3-exit").is_file()
    target_index=target_layer3 or require_target_index or (folder/"s0-r0-qsa3-pool-in").is_file()
    target_sparse=target_index or require_target_sparse or (folder/"s0-r0-qsa3-layout").is_file()
    target_prefix=target_sparse or require_target_prefix or (folder/"s0-r0-prefix2-exit").is_file()
    target_ple=target_prefix or require_target_ple or (folder/"s0-r0-ple1-seed").is_file()
    target_layer0=target_ple or require_target_layer0 or (folder/"s0-r0-layer0-exit").is_file()
    target_dn=target_layer0 or require_target_dn or (folder/"s0-r0-dn0-partial").is_file()
    output_fields=require_output or (folder/"s0-r0-p0-head-pair").is_file()
    rank_pairs={}
    expert_fields=output_fields or require_experts or (folder/"s0-r0-p0-expert-act").is_file()
    route_fields=expert_fields or require_routes or (folder/"s0-r0-p0-route-ids").is_file()
    ffn_fields=route_fields or require_ffn or (folder/"s0-r0-p0-ffn-residual").is_file()
    score_fields=ffn_fields or require_partials or (folder/"s0-r0-p0-score-layout").is_file()
    history_fields=score_fields or require_history or (folder/"s0-r0-prefix-k").is_file()
    lines=re.findall(r"^generated: ([0-9 ]+)$",log,re.M)
    if len(lines)!=1:
        raise ValueError("Missing unique generated token stream")
    generated=list(map(int,lines[0].split()))
    if not 9<=len(generated)<=12:
        raise ValueError("Unexpected number of emitted tokens")
    same(generated,archived[:len(generated)],"archived greedy output")
    record=Record(folder)
    results=[];plans=[]
    for rank in range(4):
        target_high=PROMPT;target_state=None;target_plan=None;index_state=None
        next_v=None;history=prompt[-2:];pos=PROMPT;high=PROMPT;cache=None;previous_commit=None
        for step in range(2):
            record.prefix=f"s{step}-r{rank}-"
            if target_sparse:
                record.prefix+="qsa3-"
                observed=record.ints("layout",4,False)
                same(observed[:3],[2048,rank*512,512],"target cache ownership")
                if observed[3] not in (0,1):raise ValueError("Unexpected target cache backing")
                if target_plan is not None:same(observed,target_plan,"target cache layout across openings")
                target_plan=observed
                same(record.ints("position",1),[pos],"target sparse position")
                record.bytes("p0-attention-input",4*5120)
                injections=record.bytes("p0-attention-inject",4*16)
                if not all(map(math.isfinite,array("f",injections))):raise ValueError("Nonfinite target injection")
                if target_index:
                    from target_sparse_index import checked_opening
                    def read_index(field,size):
                        return record.bytes(field,size,common=field=="index-query")
                    _,index_state,_=checked_opening(read_index,observed,pos,target_high,folder.name,index_state)
                target_high,target_state=check_cache(record,"p0-",observed,pos,4,target_high,target_state,True)
                check_partials(record,"p0-",observed,rank,pos,4)
                record.prefix=f"s{step}-r{rank}-"
            if target_trunk:
                from target_trunk_cache import validate_rank
                validate_rank(record,step,rank)
            if target_prefix:
                residual=record.bytes("prefix2-exit",4*ROW)
                if not all(map(math.isfinite,array("f",residual))):
                    raise ValueError("Nonfinite two-layer target exit")
                if step==0:
                    for layer in (1,2):
                        for field,size in (("history",3*2560*4),("state",12*128*128*4)):
                            seed=record.bytes(f"dn{layer}-{field}-in",size,False)
                            if not all(map(math.isfinite,array("f",seed))):
                                raise ValueError("Nonfinite target prefix seed")
            for layer in ((0,3) if target_layer3 else (0,) if target_layer0 else ()):
                ids=record.ints(f"layer{layer}-route",40)
                if any(not 0<=i<512 for i in ids) or any(len(set(ids[i:i+10]))!=10 for i in range(0,40,10)):
                    raise ValueError(f"Invalid layer {layer} route")
                for field,n,common in ((f"layer{layer}-exit",4*ROW,True),(f"layer{layer}-partial",4*2560*4,False)):
                    if not all(map(math.isfinite,array("f",record.bytes(field,n,common)))):
                        raise ValueError("Nonfinite "+field)
            if target_dn:
                fields = [("dn0-partial",4*2560),("dn0-conv-pending",4*2560),("dn0-rec-pending",4*12*258)]
                if step == 0:
                    fields.extend([("dn0-history-in",3*2560),("dn0-state-in",12*128*128)])
                for name,words in fields:
                    values=array("f",record.bytes(name,words*4,False))
                    if not all(map(math.isfinite,values)):
                        raise ValueError("Nonfinite target DeltaNet capture "+name)
            plan=record.ints("layout",4,False)
            period,start,count,storage=plan
            if not 0<=start<start+count<=period or storage not in (0,1):
                raise ValueError("Invalid capture layout")
            if step==0:plans.append(plan)
            else:same(plan,plans[rank],"KV layout across steps")
            before=record.ints("pre-pos",2)
            if target_ple:
                if step==0:
                    ple_history=record.bytes("ple1-seed",9*ROW)
                    same(before[1],0,"first deferred PLE commit after prefill")
                ple_exit=record.bytes("ple1-exit",4*ROW)
                pending=record.bytes("ple1-pending",4*ROW)
                history_after=record.bytes("ple1-history",9*ROW)
                if not all(math.isfinite(value) for buf in (ple_exit,pending,history_after) for value in array("f",buf)):
                    raise ValueError("Nonfinite layer-one PLE output")
                if step:
                    if not 1<=before[1]<=4:raise ValueError("Invalid PLE commit")
                    offset=before[1]*ROW
                    ple_history=ple_history[offset:]+previous_pending[:offset]
                same(history_after==ple_history,True,"committed PLE history")
                previous_pending=pending
            same(before[0],pos,"entry position")
            if previous_commit is not None:same(before[1],previous_commit,"prior committed span")
            v=record.ints("pre-v",4)
            if next_v is not None:same(v,next_v,"previous next verification input")
            same(v[0],archived[pos-PROMPT],"pending token")
            same(record.ints("pre-history",2),history,"entry token history")
            targets=record.ints("p0-tokens",4)
            accepted=next((i for i in range(3) if v[i+1]!=targets[i] or targets[i] in (248044,248046)),3)
            same(record.ints("accepted",1),[accepted],"accepted prefix")
            n=accepted+1
            same(record.ints("emitted",n+1),[n,*targets[:n]],"emitted span")
            same(targets[:n],archived[pos-PROMPT+1:pos-PROMPT+1+n],"archived emissions")
            history=(history+v[:n])[-2:]
            same(record.ints("post-history",2),history,"advanced token history")
            new=pos+n
            same(record.ints("post-pos",2),[new,n],"advanced position")
            drafts=[];carry=None
            for j,(p,m) in enumerate(((pos,4),(new,1),(new+1,1))):
                label=f"p{j}-"
                same(record.ints(label+"pos",1),[p],"draft position")
                ids=record.ints(label+"ids",m)
                if any(t<0 or t>=248320 for t in [*v,*targets,*ids]):
                    raise ValueError("Invalid token in trace")
                incoming=record.tensor(label+"input",m)
                if j:
                    same(record.ints(label+"tokens",1),[drafts[-1]],"chained token input")
                    same(incoming,carry,"carried residual input")
                record.tensor(label+"combined",m)
                record.bytes(label+"attention-input",m*5120)
                record.bytes(label+"attention-inject",m*16)
                final=record.tensor(label+"final",m)
                select=0 if j else accepted
                carry=record.tensor(label+"carry",1)
                same(carry,final[select*ROW:(select+1)*ROW],"selected final residual")
                drafts.append(ids[select])
                if output_fields:
                    import numpy as np
                    from verify_mtp_head import global_ids
                    xh=record.bytes(label+"head-xh",m*5120)
                    pair=record.bytes(label+"head-pair",m*8,common=False)
                    if (not np.isfinite(np.frombuffer(xh,"<f2")).all() or
                            any(not math.isfinite(v) or not 0<=token<248320 for v,token in struct.iter_unpack("<fi",pair))):
                        raise ValueError("Invalid draft-head observation")
                    parts=rank_pairs.setdefault((step,j),[]);parts.append(pair)
                    if rank==3:same(global_ids(parts),struct.pack(f"<{m}i",*ids),"distributed draft argmax")
                if ffn_fields:
                    check_ffn(record,label,m)
                if route_fields:
                    check_routes(record,label,m,rank,expert_fields)
                if score_fields:
                    check_partials(record,label,plan,rank,p,m)
                high,cache=check_cache(record,label,plan,p,m,high,cache,history_fields)
            next_v=[targets[accepted],*drafts]
            same(record.ints("post-v",4),next_v,"next verification batch")
            if rank==0:
                results.append(dict(position=pos,accepted=accepted,emitted=n,
                               draft_positions=[pos,new,new+1],next_inputs=next_v))
            pos=new;previous_commit=n
    if any(sum(owned(plan,p) for plan in plans)!=1 for p in range(LIMIT)):
        raise ValueError("Incomplete or overlapping KV ownership")
    same(set(record.hashes),{p.name for p in folder.iterdir()},"trace file set")
    return dict(full_prompt_cache=history_fields,score_partials=score_fields,ffn_fields=ffn_fields,route_fields=route_fields,expert_fields=expert_fields,output_fields=output_fields,steps=results,generated_tokens=len(generated),layouts=plans,
                kv_observation=["mapped host mirror" if p[3] else "rank-local KV allocation" for p in plans],
                file_sha256=record.hashes)


def build(runtime, output, target_dn=False, target_layer0=False,target_ple=False,target_prefix=False,target_sparse=False,target_index=False,target_layer3=False,target_trunk=False,prefill_handoff=False,prefill_projections=False,prefill_qkv=False,prefill_attention_output=False,prefill_attention_residual=False,prefill_ffn_mixer=False,prefill_router=False,prefill_jobs=False,prefill_expert_partials=False):
    prefill_jobs |= prefill_expert_partials
    prefill_router |= prefill_jobs
    prefill_ffn_mixer |= prefill_router
    prefill_attention_residual |= prefill_ffn_mixer
    prefill_attention_output |= prefill_attention_residual
    prefill_qkv=prefill_qkv or prefill_attention_output
    prefill_projections = prefill_projections or prefill_qkv
    prefill_handoff = prefill_handoff or prefill_projections
    target_layer3=target_layer3 or target_trunk
    target_index=target_index or target_layer3
    target_sparse=target_sparse or target_index
    target_prefix=target_prefix or target_sparse
    target_ple=target_ple or target_prefix
    target_layer0=target_layer0 or target_ple
    target_dn=target_dn or target_layer0
    source=Path(__file__).resolve().with_suffix(".cpp")
    src=runtime/"src/flash";library=runtime/"build/libqflash.so"
    same(sha(src/"flash.h"),"f53a8881229293babe1c51edb8a70cd3f013fa33a7b0d72efa40b36c975bb165","stock Worker header")
    if output.exists():raise FileExistsError(output)
    projection_flags = ["-DQFN_PREFILL_PROJECTIONS",source.with_name("prefill_projection_trace.cpp"),
                        "-L/usr/local/cuda/lib64","-lcupti"] if prefill_projections else []
    if prefill_expert_partials:
        projection_flags.append("-DQFN_CAPTURE_EXPERT_PARTIALS")
    if prefill_jobs:
        projection_flags.append("-DQFN_CAPTURE_JOBS")
    if prefill_router:
        projection_flags.append("-DQFN_CAPTURE_ROUTER")
    if prefill_ffn_mixer:
        projection_flags.append("-DQFN_CAPTURE_FFN_MIXER")
    if prefill_attention_residual:
        projection_flags.append("-DQFN_CAPTURE_ATTENTION_RESIDUAL")
    if prefill_attention_output:
        projection_flags.append("-DQFN_CAPTURE_ATTENTION_OUTPUT")
    if prefill_qkv:
        projection_flags.append("-DQFN_PREFILL_QKV")
    subprocess.run(["c++","-O2","-shared","-fPIC","-std=gnu++20","-Wall","-I"+str(src),"-I"+str(src.parent),
                    "-isystem","/usr/local/cuda/include",*(["-DQFN_TARGET_DN"] if target_dn else []),*(["-DQFN_TARGET_LAYER0"] if target_layer0 else []),*(["-DQFN_TARGET_PLE"] if target_ple else []),*(["-DQFN_TARGET_PREFIX"] if target_prefix else []),*(["-DQFN_TARGET_SPARSE"] if target_sparse else []),*(["-DQFN_TARGET_INDEX"] if target_index else []),*(["-DQFN_TARGET_LAYER3"] if target_layer3 else []),*(["-DQFN_TARGET_TRUNK"] if target_trunk else []),*projection_flags,source,*([source.with_name("trace_mtp_prefill.cpp")] if prefill_handoff else []),"-L/usr/local/cuda/lib64","-lcudart","-ldl","-L"+str(library.parent),"-Wl,-rpath,"+str(library.parent),
                    "-Wl,-z,defs","-lqflash","-o",output],check=True)
    symbols=subprocess.check_output(["nm","-D","--defined-only",output],text=True)
    slots=subprocess.check_output(["objdump","-R",library],text=True)
    gdn="_ZN5flash6Worker3gdnERNS_5LayerEiii"
    ple="_ZN5flash6Worker3pleERNS_5LayerEiiPK13__nv_bfloat16"
    flush="_ZN5flash6Worker7flush_yEi"
    hc_rows = "_ZN5flash6Worker7hc_rowsERKNS_3HcWEPfS4_P13__nv_bfloat16P6__halfiP11CUstream_st"
    rows8 = "_ZN5flash6Worker5rows8ERK2W8PK13__nv_bfloat16iPfiiP11CUstream_st"
    back="_ZN5flash6Worker8qsa_backEi"
    if prefill_attention_output:
        back_asm=subprocess.check_output(["objdump","-d","--disassemble="+back,library],text=True)
        if "<"+rows8+"@plt>" not in back_asm:
            raise ValueError("Missing stock deferred QSA call to rows8")
    if prefill_qkv:
        asm=subprocess.check_output(["objdump","-d","--disassemble="+HOOKS[3],library],text=True)
        if "<"+rows8+"@plt>" not in asm:
            raise ValueError("Missing stock QSA call to rows8")
    collective="_Z16allreduce_add_hcPfPKfS1_iiRK4CommiRK12CommCountersP11CUstream_stib"
    if prefill_attention_residual:
        for caller in ("_ZZN5flash6Worker14trunk_batch_spEijENKUliP10CUevent_stbPKNS_3HcWEiiPKNS_5LayerEE_clEiS2_bS5_iiS8_",
                       "_ZZN5flash6Worker11trunk_batchEijENKUliP10CUevent_stbiE_clEiS2_bi"):
            asm=subprocess.check_output(["objdump","-d","--disassemble="+caller,library],text=True)
            if "<"+collective+"@plt>" not in asm:
                raise ValueError("Missing stock prefilling collective in "+caller)
    if prefill_ffn_mixer:
        # The eager replicated trunk calls hc_read directly, while its SP unit
        # mixer calls hc_rows after the reduction and stream dependency.
        for caller,callee in (("_ZN5flash6Worker11trunk_batchEij",HOOKS[2]),
                              ("_ZZN5flash6Worker14trunk_batch_spEijENKUliP10CUevent_stbPKNS_3HcWEiiPKNS_5LayerEE_clEiS2_bS5_iiS8_",hc_rows)):
            body=subprocess.check_output(["objdump","-d","--disassemble="+caller,library],text=True)
            if "<"+callee+"@plt>" not in body:
                raise ValueError("Missing stock prefill FFN mixer call in "+caller)
    if prefill_router:
        moe="_ZN5flash6Worker3moeERNS_5LayerEi"
        for caller,callee in ((moe,rows8),("_ZN5flash6Worker11trunk_batchEij",moe),("_ZN5flash6Worker14trunk_batch_spEij",moe)):
            body=subprocess.check_output(["objdump","-d","--disassemble="+caller,library],text=True)
            if "<"+callee+"@plt>" not in body:
                raise ValueError("Missing stock prefill router call in "+caller)
    if prefill_expert_partials:
        mtp_core="_ZN5flash6Worker8mtp_coreEibPKiPiS2_"
        body=subprocess.check_output(["objdump","-d","--disassemble="+mtp_core,library],text=True)
        if "<"+flush+"@plt>" not in body or body.count("<_ZN5flash6Worker8hc_writeEi@plt>")<2:
            raise ValueError("Missing explicit flush or chained collectives in stock mtp_core")
        for caller in ("_ZN5flash6Worker14trunk_batch_spEij","_ZN5flash6Worker11trunk_batchEij"):
            body=subprocess.check_output(["objdump","-d","--disassemble="+caller,library],text=True)
            if any("<"+name+"@plt>" not in body for name in (HOOKS[2],"_ZN5flash6Worker4headEiPib")):
                raise ValueError("Missing stock prefill final mixer or head call in "+caller)
    for symbol in HOOKS + (("_ZN5flash6Worker4headEiPib",) if prefill_expert_partials else ()) + ((collective,) if prefill_attention_residual else ()) + ((rows8,) if prefill_qkv else ()) + ((back,) if prefill_attention_output else ()) + ((hc_rows,) if prefill_projections else ()) + ((gdn,) if target_dn else ()) + ((ple,flush) if target_layer0 else ()):
        if not re.search(r" T "+re.escape(symbol)+r"$",symbols,re.M) or not re.search(
                r"JUMP_SLOT\s+"+re.escape(symbol)+r"(?:@|$)",slots,re.M):
            raise ValueError("Missing stock trace entry point "+symbol)
    if target_dn:
        asm=subprocess.check_output(["objdump","-d","--disassemble=_ZN5flash6Worker5trunkEiPKib",library],text=True)
        if "<"+gdn+"@plt>" not in asm:raise ValueError("Missing target trunk to gdn call")
    if target_layer0:
        for caller,callee in (("_ZN5flash6Worker5trunkEiPKib",ple),(ple,flush)):
            asm=subprocess.check_output(["objdump","-d","--disassemble="+caller,library],text=True)
            if "<"+callee+"@plt>" not in asm:raise ValueError("Missing layer-zero residual boundary")
    if target_prefix:
        asm=subprocess.check_output(["objdump","-d","--disassemble=_ZN5flash6Worker5trunkEiPKib",library],text=True)
        if "<"+HOOKS[2]+"@plt>" not in asm:raise ValueError("Missing target trunk to attention-mixer call")
    if target_sparse:
        asm=subprocess.check_output(["objdump","-d","--disassemble=_ZN5flash6Worker5trunkEiPKib",library],text=True)
        if "<"+HOOKS[3]+"@plt>" not in asm:raise ValueError("Missing target trunk to QSA call")
    if target_layer3 and "<"+HOOKS[4]+"@plt>" not in asm:
        raise ValueError("Missing target trunk to expert call")
    # Symbols alone do not prove that the compiled eager path calls through them.
    for caller, callees in (("_ZN5flash6Worker11spec_launchEib",HOOKS[:1]),
                            (HOOKS[0],HOOKS[1:2]),(HOOKS[1],HOOKS[2:])):
        asm=subprocess.check_output(["objdump","-d","--disassemble="+caller,library],text=True)
        if any("<"+callee+"@plt>" not in asm for callee in callees):
            raise ValueError("Expected stock call site missing in "+caller)


def capture(args):
    idle()
    if args.output.exists():raise FileExistsError(args.output)
    base,archive,lib,cli,cards,env=stock_environment(args.runtime,args.reference,args.launch,args.baseline,3)
    if [v[-4:] for v in cards]!=["8bb7","8c4c","c77d","d09c"]:
        raise ValueError("Capture requires the matched headless ranks in benchmark order")
    if sha(lib)!=base["library_sha256"] or args.model.name!=base["model"]:
        raise ValueError("Mismatched checkpoint or runtime")
    env.update(FLASH_LOOKUP="0",FLASH_BATCH_LOOKUP="0",QE_LOOKUP="0")
    root=Path(mkdtemp(prefix=args.output.name+".partial-",dir=args.output.parent))
    print("Stock trace working directory",root,flush=True)
    build(args.runtime,root/"capture.so",args.target_dn,args.target_layer0,args.target_ple,args.target_prefix,args.target_sparse,args.target_index,args.target_layer3,args.target_trunk,args.prefill_handoff,args.prefill_projections,args.prefill_qkv,args.prefill_attention_output,args.prefill_attention_residual,args.prefill_ffn_mixer,args.prefill_router,args.prefill_jobs,args.prefill_expert_partials)
    if args.prefill_handoff or args.prefill_projections:
        from mtp_prefill_handoff import check_link, validate as validate_prefill
        check_link(cli, root/"capture.so")
    cases={}
    handoff_errors = {}
    mixer_errors = {}
    qsa_errors = {}
    qkv_errors = {}
    index_errors = {}
    prepared_errors = {}
    receive_errors = {}
    partial_errors = {}
    output_errors = {}
    residual_errors = {}
    router_errors = {}
    job_errors = {}
    expert_errors = {}
    expert_residual_errors = {}
    carry_errors = {}
    final_head_errors = {}
    chain_projection_errors = {}
    chain_mixer_errors = {}
    chain_heads_errors = {}
    chain_prepared_errors = {}
    chain_receive_errors = {}
    chain_score_errors = {}
    chain_draft_head_errors = {}
    chain_final_mixer_errors = {}
    chain_carry_errors = {}
    chain_expert_residual_errors = {}
    chain_expert_errors = {}
    chain_router_errors = {}
    chain_ffn_errors = {}
    chain_residual_errors = {}
    chain_output_errors = {}
    chain_combine_errors = {}
    ffn_mixer_errors = {}
    for case in ("rank-0","rank-1"):
        idle()
        folder=root/case;folder.mkdir()
        prompt=checked_prompt(case,args.reference,base,archive)
        log=root/(case+".log")
        capture_env = dict(env, LD_PRELOAD=str(root/"capture.so"), QFN_MTP_TRACE=str(folder))
        if args.prefill_handoff or args.prefill_projections:
            handoff = root/(case+"-prefill")
            handoff.mkdir()
            capture_env["QFN_PREFILL_HANDOFF"] = str(handoff)
        if args.prefill_projections:
            projections=root/(case+"-projections")
            projections.mkdir()
            capture_env["QFN_PREFILL_PROJECTIONS"]=str(projections)
            if args.prefill_mixer:
                mixer=root/(case+"-mixer")
                mixer.mkdir()
                capture_env["QFN_PREFILL_MIXER"]=str(mixer)
                if args.prefill_qsa_inputs:
                    qsa_inputs=root/(case+"-qsa-inputs")
                    qsa_inputs.mkdir()
                    capture_env["QFN_PREFILL_QSA_INPUTS"]=str(qsa_inputs)
                    if args.prefill_qkv:
                        qkv=root/(case+"-prefill-qkv")
                        qkv.mkdir()
                        capture_env["QFN_PREFILL_QKV"]=str(qkv)
                        if args.prefill_index:
                            index=root/(case+"-prefill-index")
                            index.mkdir()
                            capture_env["QFN_PREFILL_INDEX"]=str(index)
                        if args.prefill_prepared:
                            prepared=root/(case+"-prefill-prepared")
                            prepared.mkdir()
                            capture_env["QFN_PREFILL_PREPARED"]=str(prepared)
                            if args.prefill_query_receive:
                                received=root/(case+"-prefill-query-receive")
                                received.mkdir()
                                capture_env["QFN_PREFILL_QUERY_RECEIVE"]=str(received)
                                if args.prefill_attention_partials:
                                    partials=root/(case+"-prefill-attention-partials")
                                    partials.mkdir()
                                    capture_env["QFN_PREFILL_ATTENTION_PARTIALS"]=str(partials)
                                    if args.prefill_attention_output:
                                        attn_out=root/(case+"-prefill-attention-output")
                                        attn_out.mkdir()
                                        capture_env["QFN_PREFILL_ATTENTION_OUTPUT"]=str(attn_out)
                                        if args.prefill_attention_residual:
                                            residual=root/(case+"-prefill-attention-residual")
                                            residual.mkdir()
                                            capture_env["QFN_PREFILL_ATTENTION_RESIDUAL"]=str(residual)
                                            if args.prefill_ffn_mixer:
                                                ffn_mixer=root/(case+"-prefill-ffn-mixer")
                                                ffn_mixer.mkdir()
                                                capture_env["QFN_PREFILL_FFN_MIXER"]=str(ffn_mixer)
                                                if args.prefill_router:
                                                    router=root/(case+"-prefill-router")
                                                    router.mkdir()
                                                    capture_env["QFN_PREFILL_ROUTER"]=str(router)
                                                    if args.prefill_jobs:
                                                        jobs=root/(case+"-prefill-jobs")
                                                        jobs.mkdir()
                                                        capture_env["QFN_PREFILL_JOBS"]=str(jobs)
                                                        if args.prefill_expert_partials:
                                                            experts=root/(case+"-prefill-expert-partials")
                                                            experts.mkdir()
                                                            capture_env["QFN_PREFILL_EXPERT_PARTIALS"]=str(experts)
                                                            if args.prefill_expert_residual:
                                                                expert_residual=root/(case+"-prefill-expert-residual")
                                                                expert_residual.mkdir()
                                                                capture_env["QFN_PREFILL_EXPERT_RESIDUAL"]=str(expert_residual)
                                                                if args.prefill_final_head:
                                                                    final_head=root/(case+"-prefill-final-head")
                                                                    final_head.mkdir()
                                                                    capture_env["QFN_PREFILL_FINAL_HEAD"]=str(final_head)
        if args.prefill_chain_projection:
            chain_folder=root/(case+"-prefill-chain-projection")
            chain_folder.mkdir()
            capture_env["QFN_PREFILL_CHAIN_PROJECTION"]=str(chain_folder)
        if args.prefill_chain_mixer:
            mixer_folder=root/(case+"-prefill-chain-mixer")
            mixer_folder.mkdir()
            capture_env["QFN_PREFILL_CHAIN_MIXER"]=str(mixer_folder)
        if args.prefill_chain_heads:
            heads_folder=root/(case+"-prefill-chain-heads")
            heads_folder.mkdir()
            capture_env["QFN_PREFILL_CHAIN_HEADS"]=str(heads_folder)
        if args.prefill_chain_draft_head:
            chain_head_folder=root/(case+"-prefill-chain-draft-head")
            chain_head_folder.mkdir()
            capture_env["QFN_PREFILL_CHAIN_DRAFT_HEAD"]=str(chain_head_folder)
        if args.prefill_chain_final_mixer:
            chain_final_folder=root/(case+"-prefill-chain-final-mixer")
            chain_final_folder.mkdir()
            capture_env["QFN_PREFILL_CHAIN_FINAL_MIXER"]=str(chain_final_folder)
        if args.prefill_chain_carry:
            ck_folder=root/(case+"-prefill-chain-carry")
            ck_folder.mkdir()
            capture_env["QFN_PREFILL_CHAIN_CARRY"]=str(ck_folder)
        if args.prefill_chain_expert_residual:
            expert_residual_folder=root/(case+"-prefill-chain-expert-residual")
            expert_residual_folder.mkdir()
            capture_env["QFN_PREFILL_CHAIN_EXPERT_RESIDUAL"]=str(expert_residual_folder)
        if args.prefill_chain_experts:
            ce_folder=root/(case+"-prefill-chain-experts")
            ce_folder.mkdir()
            capture_env["QFN_PREFILL_CHAIN_EXPERTS"]=str(ce_folder)
        if args.prefill_chain_router:
            ct_folder=root/(case+"-prefill-chain-router")
            ct_folder.mkdir()
            capture_env["QFN_PREFILL_CHAIN_ROUTER"]=str(ct_folder)
        if args.prefill_chain_ffn:
            cf_folder=root/(case+"-prefill-chain-ffn")
            cf_folder.mkdir()
            capture_env["QFN_PREFILL_CHAIN_FFN"]=str(cf_folder)
        if args.prefill_chain_residual:
            cr_folder=root/(case+"-prefill-chain-residual")
            cr_folder.mkdir()
            capture_env["QFN_PREFILL_CHAIN_RESIDUAL"]=str(cr_folder)
        if args.prefill_chain_output:
            co_folder=root/(case+"-prefill-chain-output")
            co_folder.mkdir()
            capture_env["QFN_PREFILL_CHAIN_OUTPUT"]=str(co_folder)
        if args.prefill_chain_combine:
            cb_folder=root/(case+"-prefill-chain-combine")
            cb_folder.mkdir()
            capture_env["QFN_PREFILL_CHAIN_COMBINE"]=str(cb_folder)
        if args.prefill_chain_score:
            score_folder=root/(case+"-prefill-chain-score")
            score_folder.mkdir()
            capture_env["QFN_PREFILL_CHAIN_SCORE"]=str(score_folder)
        if args.prefill_chain_receive:
            query_receive_folder=root/(case+"-prefill-chain-receive")
            query_receive_folder.mkdir()
            capture_env["QFN_PREFILL_CHAIN_RECEIVE"]=str(query_receive_folder)
        if args.prefill_chain_prepared:
            cp_folder=root/(case+"-prefill-chain-prepared")
            cp_folder.mkdir()
            capture_env["QFN_PREFILL_CHAIN_PREPARED"]=str(cp_folder)
        with log.open("x") as stream:
            subprocess.run([cli,"--model",args.model,"--dev","0,1,2,3","--ctx","262144",
                            "--ids","@"+str(prompt),"--k","3","--gen","9"],
                           env=capture_env,
                           cwd=root,stdout=stream,stderr=subprocess.STDOUT,check=True)
        archived=list(struct.unpack("<512i",(args.reference/(case+"-output.i32")).read_bytes()))
        cases[case]=validate(folder,log.read_text(),archived,list(map(int,prompt.read_text().strip().split(","))),require_history=True,require_partials=True,require_ffn=True,require_routes=True,require_experts=True,require_output=True,require_target_dn=args.target_dn,require_target_layer0=args.target_layer0,require_target_ple=args.target_ple,require_target_prefix=args.target_prefix,require_target_sparse=args.target_sparse,require_target_index=args.target_index,require_target_layer3=args.target_layer3,require_target_trunk=args.target_trunk)
        if args.prefill_handoff or args.prefill_projections:
            try:
                cases[case]["prefill_handoff"] = validate_prefill(
                    handoff, folder, list(map(int,prompt.read_text().strip().split(","))), archived[0])
                if args.prefill_projections:
                    from check_prefill_projections import validate_projections
                    ids=list(map(int,prompt.read_text().strip().split(",")))
                    cases[case]["prefill_projections"]=validate_projections(projections,ids,archived[0])
            except (ValueError, OSError) as error:
                # Preserve independently verified decode evidence if the prefill observer disagrees.
                handoff_errors[case] = str(error)
            if args.prefill_mixer and case not in handoff_errors:
                from check_prefill_mixer import validate_mixer
                try:
                    cases[case]["prefill_mixer"]=validate_mixer(mixer,cases[case]["prefill_projections"])
                except (ValueError,OSError) as error:
                    mixer_errors[case]=str(error)
                if args.prefill_qsa_inputs and case not in mixer_errors:
                    from check_prefill_qsa_inputs import validate_qsa_inputs
                    try:
                        cases[case]["prefill_qsa_inputs"]=validate_qsa_inputs(
                            qsa_inputs,mixer,cases[case]["prefill_mixer"],len(ids))
                    except (ValueError,OSError) as error:
                        qsa_errors[case]=str(error)
                    if args.prefill_qkv and case not in qsa_errors:
                        from check_prefill_qkv import validate_qkv
                        try:
                            cases[case]["prefill_qkv"]=validate_qkv(qkv,cases[case]["prefill_qsa_inputs"])
                        except (ValueError,OSError) as error:
                            qkv_errors[case]=str(error)
                        if args.prefill_index:
                            from check_prefill_index import validate_index
                            try:
                                cases[case]["prefill_index"]=validate_index(index,cases[case]["prefill_qsa_inputs"])
                            except (OSError,ValueError) as error:
                                index_errors[case]=str(error)
                        if args.prefill_prepared and case not in qkv_errors:
                            from check_prefill_prepared import validate_prepared
                            try:
                                cases[case]["prefill_prepared"]=validate_prepared(prepared,qkv,cases[case]["prefill_qkv"])
                            except (OSError,ValueError) as error:
                                prepared_errors[case]=str(error)
                            if args.prefill_query_receive and case not in prepared_errors:
                                from check_prefill_query_receive import validate_received
                                try:
                                    cases[case]["prefill_query_receive"]=validate_received(
                                        received,prepared,cases[case]["prefill_prepared"])
                                except (OSError,ValueError) as error:
                                    receive_errors[case]=str(error)
                                if args.prefill_attention_partials and case not in receive_errors:
                                    from check_prefill_attention_partials import validate_partials
                                    try:
                                        cases[case]["prefill_attention_partials"]=validate_partials(
                                            partials,cases[case]["prefill_query_receive"],cases[case]["layouts"])
                                    except (OSError,ValueError) as error:
                                        partial_errors[case]=str(error)
                                    if args.prefill_attention_output and case not in partial_errors:
                                        from check_prefill_attention_output import validate_output
                                        try:
                                            cases[case]["prefill_attention_output"]=validate_output(
                                                attn_out,cases[case]["prefill_attention_partials"])
                                        except (OSError,ValueError) as error:
                                            output_errors[case]=str(error)
                                        if args.prefill_attention_residual and case not in output_errors:
                                            from tempfile import TemporaryDirectory
                                            from check_prefill_attention_residual import compile_reducer, validate as replay
                                            try:
                                                with TemporaryDirectory(dir=root) as tmp:
                                                    scratch=Path(tmp)
                                                    cases[case]["prefill_attention_residual"]=replay(
                                                        residual,attn_out,cases[case]["prefill_attention_output"],
                                                        PROMPT,compile_reducer(scratch),scratch)
                                            except (OSError,ValueError,subprocess.CalledProcessError) as error:
                                                residual_errors[case]=str(error)
                                            if args.prefill_ffn_mixer and case not in residual_errors:
                                                from check_prefill_ffn_mixer import validate as validate_ffn
                                                try:
                                                    cases[case]["prefill_ffn_mixer"]=validate_ffn(
                                                        ffn_mixer,residual,cases[case]["prefill_attention_residual"])
                                                except (OSError,ValueError) as error:
                                                    ffn_mixer_errors[case]=str(error)
                                                if args.prefill_router and case not in ffn_mixer_errors:
                                                    from check_prefill_router import validate as validate_router
                                                    try:
                                                        cases[case]["prefill_router"]=validate_router(
                                                            router,ffn_mixer,cases[case]["prefill_ffn_mixer"],PROMPT)
                                                    except (OSError,ValueError) as error:
                                                        router_errors[case]=str(error)
                                                    if args.prefill_jobs and case not in router_errors:
                                                        from check_prefill_jobs import validate as validate_jobs
                                                        try:
                                                            cases[case]["prefill_jobs"]=validate_jobs(jobs,router,cases[case]["prefill_router"])
                                                        except (OSError,ValueError) as error:
                                                            job_errors[case]=str(error)
                                                        if args.prefill_expert_partials and case not in job_errors:
                                                            from check_prefill_expert_partials import validate as validate_experts
                                                            state=cases[case]
                                                            try:
                                                                state["prefill_expert_partials"]=validate_experts(
                                                                    experts,ffn_mixer,state["prefill_ffn_mixer"],
                                                                    state["prefill_router"],state["prefill_jobs"])
                                                            except (OSError,ValueError) as error:
                                                                expert_errors[case]=str(error)
                                                            if args.prefill_expert_residual and case not in expert_errors:
                                                                from check_prefill_expert_residual import validate as verify_expert_residual
                                                                try:
                                                                    with TemporaryDirectory() as tmp:
                                                                        scratch=Path(tmp)
                                                                        state["prefill_expert_residual"]=verify_expert_residual(
                                                                            expert_residual,experts,state["prefill_expert_partials"],
                                                                            ffn_mixer,state["prefill_ffn_mixer"],PROMPT,
                                                                            compile_reducer(scratch),scratch)
                                                                except (OSError,ValueError) as error:
                                                                    expert_residual_errors[case]=str(error)
                                                                if case not in expert_residual_errors:
                                                                    from check_prefill_draft_carry import validate as verify_carry
                                                                    try:
                                                                        state["prefill_draft_carry"]=verify_carry(
                                                                            expert_residual,state["prefill_expert_residual"],
                                                                            handoff,state["prefill_handoff"],PROMPT)
                                                                    except (OSError,ValueError) as error:
                                                                        carry_errors[case]=str(error)
                                                                    if args.prefill_final_head and case not in carry_errors:
                                                                        from check_prefill_final_head import validate as verify_head
                                                                        try:
                                                                            state["prefill_final_head"]=verify_head(
                                                                                final_head,state["prefill_draft_carry"],
                                                                                state["prefill_handoff"],args.prefill_final_head)
                                                                        except (OSError,ValueError) as error:
                                                                            final_head_errors[case]=str(error)
        if args.prefill_chain_projection and "prefill_final_head" in cases[case]:
            from check_prefill_chain_projection import validate as verify_chain
            state=cases[case]
            try:
                state["prefill_chain_projection"]=verify_chain(chain_folder,handoff,state["prefill_handoff"],
                                                               state["prefill_final_head"],args.model)
            except (ValueError,OSError) as error:
                chain_projection_errors[case]=str(error)
            if args.prefill_chain_mixer and case not in chain_projection_errors:
                from check_prefill_chain_mixer import validate as verify_chain_mixer
                try:
                    state["prefill_chain_mixer"]=verify_chain_mixer(mixer_folder,chain_folder,state["prefill_chain_projection"])
                except (ValueError,OSError) as error:
                    chain_mixer_errors[case]=str(error)
                if args.prefill_chain_heads and case not in chain_mixer_errors:
                    from check_prefill_chain_heads import validate as verify_chain_heads
                    try:
                        state["prefill_chain_heads"]=verify_chain_heads(heads_folder,mixer_folder,state["prefill_chain_mixer"])
                    except (ValueError,OSError) as error:
                        chain_heads_errors[case]=str(error)
                    if args.prefill_chain_prepared and case not in chain_heads_errors:
                        from check_prefill_chain_prepared import validate as verify_chain_prepared
                        try:
                            state["prefill_chain_prepared"]=verify_chain_prepared(cp_folder,heads_folder,
                                state["prefill_chain_heads"],state["layouts"])
                        except (ValueError,OSError) as error:
                            chain_prepared_errors[case]=str(error)
                        if args.prefill_chain_receive and case not in chain_prepared_errors:
                            from check_prefill_chain_receive import validate as verify_receive
                            try:
                                state["prefill_chain_receive"]=verify_receive(query_receive_folder,cp_folder,state["prefill_chain_prepared"])
                            except (ValueError,OSError) as error:
                                chain_receive_errors[case]=str(error)
                            if args.prefill_chain_score and case not in chain_receive_errors:
                                from check_prefill_chain_score import validate as verify_score
                                try:
                                    state["prefill_chain_score"]=verify_score(score_folder,query_receive_folder,
                                        state["prefill_chain_receive"],state["layouts"])
                                except (ValueError,OSError) as error:
                                    chain_score_errors[case]=str(error)
                                if args.prefill_chain_combine and case not in chain_score_errors:
                                    from check_prefill_chain_combine import validate as verify_combine
                                    try:
                                        state["prefill_chain_combine"]=verify_combine(cb_folder,score_folder,heads_folder,
                                            state["prefill_chain_score"],state["prefill_chain_heads"])
                                    except (ValueError,OSError) as error:
                                        chain_combine_errors[case]=str(error)
                                    if args.prefill_chain_output and case not in chain_combine_errors:
                                        from check_prefill_chain_output import validate as verify_output
                                        try:
                                            state["prefill_chain_output"]=verify_output(co_folder,cb_folder,state["prefill_chain_combine"])
                                        except (ValueError,OSError) as error:
                                            chain_output_errors[case]=str(error)
                                        if args.prefill_chain_residual and case not in chain_output_errors:
                                            from check_prefill_chain_residual import validate as verify_residual
                                            try:
                                                state["prefill_chain_residual"]=verify_residual(cr_folder,co_folder,
                                                    root/(case+"-prefill-chain-mixer"),state["prefill_chain_output"],
                                                    state["prefill_chain_mixer"])
                                            except (ValueError,OSError) as error:
                                                chain_residual_errors[case]=str(error)
                                            if args.prefill_chain_ffn and case not in chain_residual_errors:
                                                from check_prefill_chain_ffn import validate as verify_chain_ffn
                                                try:
                                                    state["prefill_chain_ffn"]=verify_chain_ffn(cf_folder,cr_folder,state["prefill_chain_residual"])
                                                except (ValueError,OSError) as error:
                                                    chain_ffn_errors[case]=str(error)
                                                if args.prefill_chain_router and case not in chain_ffn_errors:
                                                    from check_prefill_chain_router import validate as verify_chain_router
                                                    try:
                                                        state["prefill_chain_router"]=verify_chain_router(ct_folder,cf_folder,
                                                            state["prefill_chain_ffn"],args.prefill_chain_router.read_bytes())
                                                    except (ValueError,OSError) as error:
                                                        chain_router_errors[case]=str(error)
                                                    if args.prefill_chain_experts and case not in chain_router_errors:
                                                        from check_prefill_chain_experts import validate as verify_experts
                                                        try:
                                                            state["prefill_chain_experts"]=verify_experts(ce_folder,ct_folder,
                                                                state["prefill_chain_router"],cf_folder,state["prefill_chain_ffn"],
                                                                args.prefill_chain_experts)
                                                        except (ValueError,OSError) as error:
                                                            chain_expert_errors[case]=str(error)
                                                        if args.prefill_chain_expert_residual and case not in chain_expert_errors:
                                                            try:
                                                                state["prefill_chain_expert_residual"]=verify_residual(
                                                                    expert_residual_folder,ce_folder,cf_folder,state["prefill_chain_experts"],
                                                                    state["prefill_chain_ffn"],previous=state["prefill_chain_residual"])
                                                            except (ValueError,OSError) as error:
                                                                chain_expert_residual_errors[case]=str(error)
                                                            if args.prefill_chain_carry and case not in chain_expert_residual_errors:
                                                                from check_prefill_chain_carry import validate as verify_carry_row
                                                                try:
                                                                    state["prefill_chain_carry"]=verify_carry_row(ck_folder,expert_residual_folder,
                                                                        state["prefill_chain_expert_residual"],handoff,state["prefill_handoff"])
                                                                except (ValueError,OSError) as error:
                                                                    chain_carry_errors[case]=str(error)
                                                                if args.prefill_chain_final_mixer and case not in chain_carry_errors:
                                                                    from check_prefill_chain_final_mixer import validate as check_mixer
                                                                    try:
                                                                        state["prefill_chain_final_mixer"]=check_mixer(
                                                                            chain_final_folder,ck_folder,state["prefill_chain_carry"])
                                                                    except (OSError,ValueError) as error:
                                                                        chain_final_mixer_errors[case]=str(error)
        if args.prefill_chain_draft_head and "prefill_chain_final_mixer" in cases[case]:
            state=cases[case]
            from check_prefill_chain_draft_head import validate as check_chain_head
            try:
                state["prefill_chain_draft_head"]=check_chain_head(chain_head_folder,chain_final_folder,
                    state["prefill_chain_final_mixer"],handoff,state["prefill_handoff"],args.prefill_final_head)
            except (OSError,ValueError) as error:
                chain_draft_head_errors[case]=str(error)
    if args.target_sparse or args.target_index or args.target_layer3 or args.target_trunk:
        from target_sparse_references import captured_seeds
        captured_seeds(root,cases)
    report=dict(environment="stock Linux eager MTP3",library_sha256=sha(lib),cli_sha256=sha(cli),ranks=cards,
                baseline_sha256=sha(args.baseline),launch_sha256=sha(args.launch),trace_sha256=sha(root/"capture.so"),
                reference_sha256=sha(args.reference/"november-reference.json"),cases=cases)
    if chain_draft_head_errors:
        report["prefill_chain_draft_head_errors"]=chain_draft_head_errors
    if chain_final_mixer_errors:
        report["prefill_chain_final_mixer_errors"]=chain_final_mixer_errors
    if chain_carry_errors:
        report["prefill_chain_carry_errors"]=chain_carry_errors
    if chain_expert_residual_errors:
        report["prefill_chain_expert_residual_errors"]=chain_expert_residual_errors
    if chain_expert_errors:
        report["prefill_chain_expert_errors"]=chain_expert_errors
    if chain_router_errors:
        report["prefill_chain_router_errors"]=chain_router_errors
    if chain_ffn_errors:
        report["prefill_chain_ffn_errors"]=chain_ffn_errors
    if chain_residual_errors:
        report["prefill_chain_residual_errors"]=chain_residual_errors
    if chain_output_errors:
        report["prefill_chain_output_errors"]=chain_output_errors
    if chain_combine_errors:
        report["prefill_chain_combine_errors"]=chain_combine_errors
    if chain_score_errors:
        report["prefill_chain_score_errors"]=chain_score_errors
    if chain_receive_errors:
        report["prefill_chain_receive_errors"]=chain_receive_errors
    if chain_prepared_errors:
        report["prefill_chain_prepared_errors"]=chain_prepared_errors
    if chain_heads_errors:
        report["prefill_chain_heads_errors"]=chain_heads_errors
    if chain_mixer_errors:
        report["prefill_chain_mixer_errors"]=chain_mixer_errors
    if chain_projection_errors:
        report["prefill_chain_projection_errors"]=chain_projection_errors
    if final_head_errors:
        report["prefill_final_head_errors"]=final_head_errors
    if carry_errors:
        report["prefill_draft_carry_errors"]=carry_errors
    if expert_residual_errors:
        report["prefill_expert_residual_errors"]=expert_residual_errors
    if expert_errors:
        report["prefill_expert_partial_errors"]=expert_errors
    if job_errors:
        report["prefill_job_errors"]=job_errors
    if router_errors:
        report["prefill_router_errors"]=router_errors
    if ffn_mixer_errors:
        report["prefill_ffn_mixer_errors"]=ffn_mixer_errors
    if residual_errors:
        report["prefill_attention_residual_errors"]=residual_errors
    if output_errors:
        report["prefill_attention_output_errors"]=output_errors
    if partial_errors:
        report["prefill_attention_partial_errors"]=partial_errors
    if receive_errors:
        report["prefill_query_receive_errors"]=receive_errors
    if prepared_errors:
        report["prefill_prepared_errors"]=prepared_errors
    if index_errors:
        report["prefill_index_errors"]=index_errors
    if qkv_errors:
        report["prefill_qkv_errors"]=qkv_errors
    if qsa_errors:
        report["prefill_qsa_input_errors"]=qsa_errors
    if mixer_errors:
        report["prefill_mixer_errors"]=mixer_errors
    if handoff_errors:
        report["prefill_handoff_errors"] = handoff_errors
    (root/"manifest.json").write_text(json.dumps(report,indent=2)+"\n")
    root.rename(args.output)
    if handoff_errors:
        raise ValueError(f"Decode trace verified. Prefill handoff failed: {handoff_errors}")
    if mixer_errors:
        raise ValueError(f"Prefill projections verified. Mixer observation failed: {mixer_errors}")
    if qsa_errors:
        raise ValueError(f"Prefill mixer verified. QSA input verification failed: {qsa_errors}")
    if qkv_errors:
        raise ValueError(f"Draft attention inputs verified. QKV observation failed: {qkv_errors}")

    if index_errors:
        raise ValueError(f"Draft index verification failed: {index_errors}")
    if prepared_errors:
        raise ValueError(f"Prepared draft attention heads failed verification: {prepared_errors}")
    if receive_errors:
        raise ValueError(f"Draft query receive verification failed: {receive_errors}")
    if partial_errors:
        raise ValueError(f"Draft TC2 partial verification failed: {partial_errors}")
    if output_errors:
        raise ValueError(f"Draft attention output capture failed: {output_errors}")
    if residual_errors:
        raise ValueError(f"Draft attention residual capture failed: {residual_errors}")
    if ffn_mixer_errors:
        raise ValueError(f"Draft FFN mixer capture failed: {ffn_mixer_errors}")
    if expert_errors:
        raise ValueError(f"Draft expert input or partial capture failed: {expert_errors}")
    if expert_residual_errors:
        raise ValueError(f"Draft expert residual capture failed: {expert_residual_errors}")
    if chain_projection_errors:
        raise ValueError(f"Stock chained draft projection validation failed: {chain_projection_errors}")
    if chain_draft_head_errors:
        raise ValueError(f"Stock chained draft head failed: {chain_draft_head_errors}")
    if chain_final_mixer_errors:
        raise ValueError(f"Stock chained final mixer failed: {chain_final_mixer_errors}")
    if chain_carry_errors:
        raise ValueError(f"Stock chained carry failed: {chain_carry_errors}")
    if chain_expert_residual_errors:
        raise ValueError(f"Stock chained expert reduction failed: {chain_expert_residual_errors}")
    if chain_expert_errors:
        raise ValueError(f"Stock chained draft experts failed: {chain_expert_errors}")
    if chain_router_errors:
        raise ValueError(f"Stock chained fused router failed: {chain_router_errors}")
    if chain_ffn_errors:
        raise ValueError(f"Stock chained FFN mixer failed: {chain_ffn_errors}")
    if chain_residual_errors:
        raise ValueError(f"Stock chained attention residual failed: {chain_residual_errors}")
    if chain_output_errors:
        raise ValueError(f"Stock chained output projection failed: {chain_output_errors}")
    if chain_combine_errors:
        raise ValueError(f"Stock chained attention combine failed: {chain_combine_errors}")
    if chain_score_errors:
        raise ValueError(f"Stock chained score validation failed: {chain_score_errors}")
    if chain_receive_errors:
        raise ValueError(f"Stock chained query receive validation failed: {chain_receive_errors}")
    if chain_prepared_errors:
        raise ValueError(f"Stock chained query or cache validation failed: {chain_prepared_errors}")
    if chain_heads_errors:
        raise ValueError(f"Stock chained QKV and index capture failed: {chain_heads_errors}")
    if chain_mixer_errors:
        raise ValueError(f"Stock chained attention mixer validation failed: {chain_mixer_errors}")
    if final_head_errors:
        raise ValueError(f"Final draft head capture failed: {final_head_errors}")
    if carry_errors:
        raise ValueError(f"Draft prefill carry check failed: {carry_errors}")
    if job_errors:
        raise ValueError(f"Draft prefill jobs failed: {job_errors}")
    if router_errors:
        raise ValueError(f"Draft prefill routing capture failed: {router_errors}")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    modes=p.add_subparsers(dest="mode",required=True)
    for mode,args in (("build",("runtime","output")),("capture",("runtime","launch","reference","baseline","model","output"))):
        sub=modes.add_parser(mode)
        sub.add_argument("--prefill-chain-draft-head",action="store_true",help="capture both chained balanced draft heads and replay their logits from the pinned weights")
        sub.add_argument("--prefill-chain-final-mixer",action="store_true",help="trace the mixer from the copied carry through the chained draft-head input")
        sub.add_argument("--prefill-chain-carry",action="store_true",help="bind the explicit carry copy to the expert residual and next draft input")
        sub.add_argument("--prefill-chain-expert-residual",action="store_true",
                         help="verify the next LL16 collective and explicit draft expert residual update")
        sub.add_argument("--prefill-chain-experts",type=lambda path:Path(path).resolve(),metavar="MTP_EXPERT_EXTENT",
                         help="capture the short-row gate/up and DN32 outputs and replay the selected W4 groups")
        sub.add_argument("--prefill-chain-router",type=lambda path:Path(path).resolve(),metavar="MTP_ROUTER_WEIGHTS",help="verify the fused one-row router, top ten experts and local job list")
        sub.add_argument("--prefill-chain-ffn",action="store_true",help="capture chained FFN activations at the MoE input")
        sub.add_argument("--prefill-chain-residual",action="store_true",help="verify both chained LL16 attention sums and consumed residuals")
        sub.add_argument("--prefill-chain-output",action="store_true",help="capture both one-row W8 output projections on every rank")
        sub.add_argument("--prefill-chain-combine",action="store_true",help="capture the FP32 partial exchange and gated BF16 row on both draft chains")
        sub.add_argument("--prefill-chain-score",action="store_true",help="capture rank-local softmax results after the observed attention split merge")
        sub.add_argument("--prefill-chain-receive",action="store_true",help="compare all receiver slots from the two chained rows with the originating stock heads")
        sub.add_argument("--prefill-chain-prepared",action="store_true",help="capture prepared Q/K/V and the newly written owner cache slot on both chains")
        sub.add_argument("--prefill-chain-heads",action="store_true",help="capture QKV and index outputs from both completed post-prefill draft attention calls")
        sub.add_argument("--prefill-chain-mixer",action="store_true",help="capture the mixed activations at both post-prefill draft attention calls")
        sub.add_argument("--prefill-chain-projection",action="store_true",help="capture both post-prefill draft projection rows at the attention mixer")
        sub.add_argument("--prefill-final-head",type=lambda s:Path(s).resolve(),metavar="DRAFT_MEDIA",help="verify the final prefill mixer input and the balanced draft head score shards")
        sub.add_argument("--prefill-expert-residual",action="store_true",help="observe and replay the fused collective after draft expert down")
        sub.add_argument("--prefill-expert-partials",action="store_true",help="capture packed expert inputs, in-place quantization and rank-local down outputs")
        sub.add_argument("--prefill-jobs",action="store_true",help="verify the draft expert jobs against every routed row and weight")
        sub.add_argument("--prefill-router",action="store_true",help="verify draft prefill router inputs, top-10 routes and gates")
        sub.add_argument("--prefill-ffn-mixer",action="store_true",help="observe the draft FFN mixer consuming the accepted prefill attention residuals")
        sub.add_argument("--prefill-attention-residual",action="store_true",help="observe fused draft attention collectives and replay the owned residual endpoints")
        sub.add_argument("--prefill-attention-output",action="store_true",help="capture each draft attention combine and rank-local output projection at their shared buffer")
        sub.add_argument("--prefill-attention-partials",action="store_true",help="capture the first and last rank-local TC2 softmax partials of each draft prefill chunk")
        sub.add_argument("--prefill-query-receive",action="store_true",help="compare stock four-rank TC2 query receive slots with prepared owner heads")
        sub.add_argument("--prefill-prepared",action="store_true",help="also sample the prepared owner query and key/value heads of each draft prefill chunk")
        sub.add_argument("--prefill-index",action="store_true",help="capture replicated draft W16 index projections and their stock dispatch")
        sub.add_argument("--prefill-qkv",action="store_true",help="capture rank-local draft QKV rows and their stock kernel dispatch")
        sub.add_argument("--prefill-qsa-inputs",action="store_true",help="capture the draft attention inputs on all four ranks after the mixer and any packed-row gather")
        sub.add_argument("--prefill-mixer",action="store_true",help="Include FC samples, then capture draft mixer launches and outputs on their producer stream")
        sub.add_argument("--prefill-projections",action="store_true",help="Capture sampled draft prefill FC outputs and the stock kernel geometry")
        sub.add_argument("--prefill-handoff",action="store_true",help="Record the prompt, prefill prediction, and two draft calls feeding the first opening")
        sub.add_argument("--target-trunk",action="store_true",help="Capture post-prefill state and score geometry for the complete four-row target trunk")
        sub.add_argument("--target-layer3",action="store_true",help="Also capture the four-row layer-three expert output and exit residual")
        sub.add_argument("--target-index",action="store_true",help="Also verify target index queries, pooled keys and ring continuity")
        sub.add_argument("--target-sparse",action="store_true",help="Capture and validate four-row target layer-three attention")
        sub.add_argument("--target-prefix",action="store_true",help="Capture the layer-two exit and both additional DeltaNet seeds")
        sub.add_argument("--target-ple",action="store_true",help="Include the layer-one PLE residual, pending rows and committed history")
        sub.add_argument("--target-layer0",action="store_true",help="Include four-row layer-zero routes, expert partials and the residual before layer-one PLE")
        sub.add_argument("--target-dn",action="store_true",help="Capture the first four-row target DeltaNet partial and its pending recurrence")
        for name in args:sub.add_argument(name,type=lambda s:Path(s).resolve())
    a=p.parse_args()
    a.prefill_chain_final_mixer |= a.prefill_chain_draft_head
    a.prefill_chain_carry |= a.prefill_chain_final_mixer
    a.prefill_chain_expert_residual |= a.prefill_chain_carry
    if a.prefill_chain_expert_residual and not a.prefill_chain_experts:
        p.error("--prefill-chain-expert-residual requires --prefill-chain-experts with its matched expert extent")
    if a.prefill_chain_experts and not a.prefill_chain_router:
        p.error("--prefill-chain-experts requires --prefill-chain-router with its matched router weights")
    a.prefill_chain_ffn |= a.prefill_chain_router is not None
    a.prefill_chain_residual |= a.prefill_chain_ffn
    a.prefill_chain_output |= a.prefill_chain_residual
    a.prefill_chain_combine |= a.prefill_chain_output
    a.prefill_chain_score |= a.prefill_chain_combine
    a.prefill_chain_receive |= a.prefill_chain_score
    a.prefill_chain_prepared |= a.prefill_chain_receive
    a.prefill_chain_heads |= a.prefill_chain_prepared
    a.prefill_chain_mixer |= a.prefill_chain_heads
    a.prefill_chain_projection |= a.prefill_chain_mixer
    if a.prefill_chain_projection and not a.prefill_final_head:
        p.error("--prefill-chain-projection requires --prefill-final-head")
    a.prefill_expert_residual |= bool(a.prefill_final_head)
    a.prefill_expert_partials |= a.prefill_expert_residual
    a.prefill_jobs |= a.prefill_expert_partials
    a.prefill_router |= a.prefill_jobs
    a.prefill_ffn_mixer |= a.prefill_router
    a.prefill_attention_residual |= a.prefill_ffn_mixer
    a.prefill_attention_output |= a.prefill_attention_residual
    a.prefill_attention_partials |= a.prefill_attention_output
    a.prefill_query_receive |= a.prefill_attention_partials
    a.prefill_prepared |= a.prefill_query_receive
    a.prefill_index |= a.prefill_prepared
    a.prefill_qkv |= a.prefill_index
    a.prefill_qsa_inputs |= a.prefill_qkv
    a.prefill_mixer |= a.prefill_qsa_inputs
    a.prefill_projections |= a.prefill_mixer
    if a.mode=="build":build(a.runtime,a.output,a.target_dn,a.target_layer0,a.target_ple,a.target_prefix,a.target_sparse,a.target_index,a.target_layer3,a.target_trunk,a.prefill_handoff,a.prefill_projections,a.prefill_qkv,a.prefill_attention_output,a.prefill_attention_residual,a.prefill_ffn_mixer,a.prefill_router,a.prefill_jobs,a.prefill_expert_partials)
    else:capture(a)

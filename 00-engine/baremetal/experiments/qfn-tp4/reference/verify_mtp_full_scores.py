"""Replay observed MTP3 attention over the complete, causally visible prompt cache."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

from prompt_schedule_reference import idle, sha
from trace_mtp_steps import FIRST, LIMIT, PROMPT, owned
from verify_mtp_cache import GUARD, RECIPES, equal
from verify_mtp_scores import COMBINED, PART, QB, RANKS, SHARED, OpeningReplay, check_output_projection
from verify_sparse_attention import plan

PLANES=(("k",512),("v",512),("ks",8),("vs",8))
GEMV="1b2a617d9de50b1a597032a33e29961d8f0f2da5a10ad802592cbeee79bcf3ee"


def source(folder,hashes,key,size):
    raw=(folder/key).read_bytes()
    if len(raw)!=size or hashlib.sha256(raw).hexdigest()!=hashes[key]:
        raise ValueError(f"Unexpected full-prompt input {key}")
    return raw


def local_cache(prefix, boundary, stripe, high):
    # The trace stores the prefix by plane and the post-call boundary interleaved by owned row.
    positions=[p for p in range(high) if owned(stripe,p)]
    slots=max(1,len(positions))
    history=sum(p<PROMPT for p in positions)
    boundary_start=sum(p<FIRST for p in positions)
    if len(boundary)!=(len(positions)-boundary_start)*1040:
        raise ValueError("Wrong cache boundary length")
    planes=[];record_offset=0
    for name,stride in PLANES:
        data=bytearray(b"\xff"*(slots*stride))
        raw=prefix[name]
        if len(raw)!=history*stride:
            raise ValueError("Wrong cache prefix length")
        data[:len(raw)]=raw
        for local in range(boundary_start,len(positions)):
            start=(local-boundary_start)*1040+record_offset
            row=boundary[start:start+stride]
            offset=local*stride
            if positions[local]<PROMPT:
                equal(row,data[offset:offset+stride],"unchanged prompt boundary")
            data[offset:offset+stride]=row
        record_offset+=stride
        planes.append(data)
    return b"".join(planes),positions


def poison_future(cache, positions, last):
    slots=max(1,len(positions));keep=sum(pos<=last for pos in positions)
    buf=bytearray(cache)
    offset=0
    for _,width in PLANES:
        buf[offset+keep*width:offset+slots*width]=b"\xff"*((slots-keep)*width)
        offset+=slots*width
    return bytes(buf)


def phases(folder,case):
    if not case.get("full_prompt_cache") or not case.get("score_partials"):
        raise ValueError("Matched full-prompt trace and rank partials are required")
    layouts=case["layouts"]
    if len(layouts)!=4 or len(case["steps"])!=2:
        raise ValueError("Expected four cache owners and two speculative steps")
    for period,start,count,storage in layouts:
        if not 0<=start<start+count<=period or period>2**31-1 or storage not in (0,1):
            raise ValueError("Invalid rank layout")
    if any(sum(owned(layout,i) for layout in layouts)!=1 for i in range(LIMIT)):
        raise ValueError("Missing or overlapping cache ownership")
    def read(key,n):
        return source(folder,case["file_sha256"],key,n)
    prefixes=[]
    for r,layout in enumerate(layouts):
        n=sum(owned(layout,p) for p in range(PROMPT))
        prefixes.append({field:read(f"s0-r{r}-prefix-{field}",n*stride) for field,stride in PLANES})
    high=PROMPT
    for step,entry in enumerate(case["steps"]):
        for r,layout in enumerate(layouts):
            if list(struct.unpack("<4i",read(f"s{step}-r{r}-layout",16)))!=layout:
                raise ValueError("Receipt layout differs from observed rank layout")
        positions=entry["draft_positions"]
        if not 0<=entry["accepted"]<=3 or entry["emitted"]!=entry["accepted"]+1:
            raise ValueError("Invalid accepted prefix in trace receipt")
        opening=PROMPT if step==0 else case["steps"][0]["draft_positions"][1]
        next_pos=opening+entry["emitted"]
        if positions!=[opening,next_pos,next_pos+1] or entry["position"]!=opening:
            raise ValueError("Expected matched opening and chained draft positions")
        for j,(pos,m) in enumerate(zip(positions,(4,1,1))):
            if pos<PROMPT or pos+m>LIMIT:
                raise ValueError("Position outside observed trace")
            high=max(high,pos+m)
            ranks=[]
            for r,layout in enumerate(layouts):
                tag=f"s{step}-r{r}-p{j}-"
                if struct.unpack("<i",read(tag+"pos",4))!=(pos,):
                    raise ValueError("Receipt position differs from recorded input")
                q0,q1,splits,*flags=struct.unpack("<7i",read(tag+"score-layout",28))
                if (q0,q1)!=(r*6,r*6+6) or not 1<=splits<=8 or flags!=[0,0,1,0]:
                    raise ValueError("Unsupported attention launch geometry")
                size=1040*sum(owned(layout,p) for p in range(FIRST,high))
                cache,addresses=local_cache(prefixes[r],read(tag+"kv-out",size),layout,high)
                owners=b"".join(read(tag+f"prepared-q-{t}",6144) for t in range(m))
                query=bytearray(b"\xff"*(m*QB))
                for t in range(m):
                    offset=t*QB+r*6144
                    query[offset:offset+6144]=owners[t*6144:(t+1)*6144]
                ranks.append(dict(cache=cache,positions=addresses,owners=owners,query=bytes(query),
                                  splits=splits,stripe=layout[:3],qkv=read(tag+"qkv-projection",m*16384),
                                  partial=read(tag+"softmax-part",m*PART),combined=read(tag+"attention-output",m*COMBINED),
                                  output=read(tag+"output-partial",m*10240)))
            yield f"s{step}-p{j}",pos,m,ranks


class FullReplay(OpeningReplay):
    def __init__(self,device,weights):
        super().__init__(device,cache_bytes=LIMIT*1040)
        device.alloc("output",4*10240+len(GUARD))
        for rank,weight in enumerate(weights):device.put(f"weight-{rank}",weight)

    def run_phase(self,pos,m,ranks):
        d=self.d
        owners=[entry["owners"] for entry in ranks]
        partials=[]
        for r,entry in enumerate(ranks):
            layout=plan(r,entry["stripe"])
            d.put("pos",struct.pack("<i",pos))
            partial=self.stock_partial(entry["query"],entry["cache"],owners,m,entry["splits"],layout)
            equal(partial,entry["partial"],f"rank {r} softmax at position {pos}")
            partials.append(partial)
            # Independently replay each query with every later local KV row poisoned.
            for t in range(m):
                d.put("pos",struct.pack("<i",pos+t))
                masked=poison_future(entry["cache"],entry["positions"],pos+t)
                slices=[q[t*6144:(t+1)*6144] for q in owners]
                actual=self.stock_partial(entry["query"][t*QB:(t+1)*QB],masked,slices,1,entry["splits"],layout)
                equal(actual,partial[t*PART:(t+1)*PART],f"rank {r} causal row {pos+t}")
        for r,entry in enumerate(ranks):
            merged=self.stock_combined(partials,entry["qkv"],m,r,plan(r,entry["stripe"]))
            equal(merged,entry["combined"]+GUARD,f"rank {r} gated BF16 at {pos}")
            check_output_projection(d,r,m,entry["output"],f"rank {r} W8 output at {pos}")


def weights_for(packed):
    fields=json.loads((RECIPES/"mtp/attention-weights.json").read_bytes())
    result=[]
    for r in RANKS:
        key=f"MTP-r{r}-out.bin";entry=fields[key]
        if (entry["rows"],entry["columns"],entry["format"])!=(2560,1536,"W8"):
            raise ValueError("Invalid output projection metadata")
        result.append(source(packed,{key:entry["sha256"]},key,2560*1536*65//64))
    return result


def verify_trace_binary(trace,meta,require_ffn=False,require_routes=False,require_experts=False,require_output=False,require_target_dn=False,require_target_layer0=False,require_target_ple=False,require_target_prefix=False,require_target_sparse=False,require_target_index=False,require_target_layer3=False,require_target_trunk=False):
    require_target_layer3=require_target_layer3 or require_target_trunk
    require_target_index=require_target_index or require_target_layer3
    require_target_sparse=require_target_sparse or require_target_index
    require_target_prefix=require_target_prefix or require_target_sparse
    require_target_ple=require_target_ple or require_target_prefix
    require_target_layer0=require_target_layer0 or require_target_ple
    require_target_dn=require_target_dn or require_target_layer0
    pins=json.loads((RECIPES/"mtp/step-trace-check.json").read_bytes())
    allowed=[pins["trace_library_sha256"],pins["target_dn_trace_sha256"],pins["target_layer0_trace_sha256"],pins["target_ple_trace_sha256"],pins["target_prefix_trace_sha256"],pins["target_sparse_trace_sha256"]]
    if not require_output:allowed.extend(pins.get("compatible_expert_trace_sha256",[]))
    if require_experts or require_output or require_target_dn:
        if meta.get("launch_sha256")!=pins["matched_dn32_launch_sha256"]:
            raise ValueError("Expert trace requires the matched November DN32 launch")
    else:
        allowed.extend(pins.get("compatible_route_trace_sha256",[]))
        if not require_routes:
            allowed.extend(pins.get("compatible_ffn_trace_sha256",[]))
            if not require_ffn:allowed.extend(pins.get("compatible_score_trace_sha256",[]))
    if require_target_dn:
        allowed=[pins["target_dn_trace_sha256"],pins["target_layer0_trace_sha256"],pins["target_ple_trace_sha256"],pins["target_prefix_trace_sha256"],pins["target_sparse_trace_sha256"]]
    if require_target_layer0:allowed=[pins["target_layer0_trace_sha256"],pins["target_ple_trace_sha256"],pins["target_prefix_trace_sha256"],pins["target_sparse_trace_sha256"]]
    if require_target_ple:allowed=[pins["target_ple_trace_sha256"],pins["target_prefix_trace_sha256"],pins["target_sparse_trace_sha256"]]
    if require_target_prefix:allowed=[pins["target_prefix_trace_sha256"],pins["target_sparse_trace_sha256"]]
    if require_target_sparse:allowed=[pins["target_sparse_trace_sha256"]]
    allowed.append(pins["target_index_trace_sha256"])
    if require_target_index:allowed=[pins["target_index_trace_sha256"]]
    allowed.append(pins["target_layer3_trace_sha256"])
    if require_target_layer3:allowed=[pins["target_layer3_trace_sha256"]]
    allowed.append(pins["target_trunk_trace_sha256"])
    if require_target_trunk:allowed=[pins["target_trunk_trace_sha256"]]
    if meta["trace_sha256"] not in allowed or sha(trace/"capture.so")!=meta["trace_sha256"]:
        raise ValueError("Unmatched MTP3 trace binary")


def capture(args):
    from verify_boundary import Device,call
    manifest=args.trace/"manifest.json"
    digest=sha(manifest);meta=json.loads(manifest.read_bytes())
    pinned=json.loads((RECIPES/"mtp/score-check.json").read_bytes())["kernels"]["stock"]
    target_scores=args.target_scores or args.target_output is not None
    if target_scores and not args.guest_kernels:
        raise ValueError("Target scores require the guest dense kernels")
    verify_trace_binary(args.trace,meta,require_target_index=target_scores)
    if (meta["library_sha256"]!="32f03d3f29b273acafa904a7473b4c90a0eab4a35d8ed21dc4444b8ddd5a54ae" or
            meta["environment"]!="stock Linux eager MTP3" or set(meta["cases"])!={"rank-0","rank-1"} or
            [v[-4:] for v in meta["ranks"]]!=["8bb7","8c4c","c77d","d09c"] or
            sha(args.stock)!=pinned or sha(args.gemv)!=GEMV):
        raise ValueError("Unmatched MTP3 capture or CUDA module")
    if args.output.exists():raise FileExistsError(args.output)
    weights=weights_for(args.weights)
    # Validate the complete input before requesting the reference GPU.
    work={case:list(phases(args.trace/case,meta["cases"][case])) for case in meta["cases"]}
    target_outputs=None
    if args.target_output is not None:
        from target_sparse_output import weights as output_weights, openings
        target_weights=output_weights(args.target_output)
        target_outputs=openings(args.trace,meta["cases"])
    if target_scores:
        from target_sparse_references import score_inputs,replay_scores
        target_inputs=list(score_inputs(args.trace,meta["cases"]))
    idle();call("cuInit",0);device=Device("0000:81:00.0")
    device.load(args.stock,{"decode":"k_qsa_decE","merge":"k_attn_mergeE","combine":"k_qsa_comb2E"})
    device.load(args.gemv,{"oproject":"14gemv_w8_kernelE"})
    call("cuFuncSetAttribute",device.ops["decode"],8,SHARED)
    replay=FullReplay(device,weights);results={}
    dense=None
    if args.guest_kernels:
        from verify_mtp_dense_scores import DenseReplay
        dense=DenseReplay(device,*args.guest_kernels)
    for case,calls in work.items():
        results[case]=[]
        for tag,pos,m,ranks in calls:
            replay.run_phase(pos,m,ranks)
            if dense is not None:
                dense.run_phase(pos,m,ranks)
            results[case].append(dict(label=tag,position=pos,rows=m,splits=[v["splits"] for v in ranks],
                                      owned_rows=[len(v["positions"]) for v in ranks]))
    record=dict(execution="stock CUDA replay on 8c4c",trace_sha256=digest,stock_sha256=pinned,
                gemv_sha256=GEMV,cases=results,physical_uefi_comparison="pending")
    if dense is not None:
        record["guest_kernel_comparison"]=dict(execution="CUDA on 8c4c",dense_sha256=sha(args.guest_kernels[0]),
                                               combine_sha256=sha(args.guest_kernels[1]),compared=["partials","masked causal rows","BF16 combine","FP32 output"])
    if target_scores:
        if target_outputs is not None:
            for rank,weight in enumerate(target_weights):
                device.put(f"weight-{rank}",weight)
        record["target_score_comparison"]=replay_scores(dense,target_inputs,target_outputs)
        if target_outputs is not None:
            record["target_output_comparison"]=dict(layer=3,rank_outputs=16,gated_bf16_words=98304,projected_fp32_words=163840)
    if sha(manifest)!=digest:raise ValueError("Trace manifest changed during score replay")
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        path=Path(tmp)/"scores.json";path.write_text(json.dumps(record,indent=2)+"\n");path.rename(args.output)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("trace","weights","stock","gemv","output"):p.add_argument(key,type=Path)
    p.add_argument("--target-output",type=Path,metavar="VMDK",help="Replay the target gated heads and verify all four output weight packets")
    p.add_argument("--target-scores",action="store_true",help="Replay gathered target queries with all four causal rows and masked future keys")
    p.add_argument("--guest-kernels",nargs=2,type=Path,metavar=("DENSE_CUBIN","COMBINE_CUBIN"))
    capture(p.parse_args())

"""Build a four-rank UEFI replay of two traced MTP3 steps for each benchmark prompt."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct
import sys
from tempfile import TemporaryDirectory

from stage_draft_probe import DRIVER, HERE, assemble, once, overlay, write
from stage_projection_guest import install_window
sys.path.insert(0,str(HERE.parents[1]/"reference"))
from verify_mtp_full_scores import GEMV, phases, verify_trace_binary
from verify_mtp_live_cache import prepare as prepare_cache, reply_horizon
from verify_mtp_full_attention import attention_calls
from verify_mtp_full_projection import inputs as projection_inputs
from verify_mtp_dense_scores import tile_bounds
from trace_mtp_steps import LIMIT, validate
from full_residual_references import pack_full_residual
from full_route_references import pack_routes
from full_expert_references import pack_expert_calls
from full_output_references import pack_output
from full_feedback_references import install_feedback_kernels, pack_feedback
from verify_mtp_router_projection import capture as router_projection


def sha(data):
    return hashlib.sha256(data).hexdigest()


def control_inputs(reference,work,ffn=False,router=False,experts=False,draft_output=False):
    from check_mtp_step_trace import write_case
    records={}
    for case in ("rank-0","rank-1"):
        folder=work/case;folder.mkdir()
        ids=list(struct.unpack("<512i",(reference/(case+"-output.i32")).read_bytes()))
        prompt=list(map(int,(reference/(case+".ids")).read_text().strip().split(",")))
        write_case(folder,ids,prompt,ffn=ffn,routes=router,experts=experts,output=draft_output)
        log="generated: "+" ".join(map(str,ids[:9]))+"\n"
        records[case]=validate(folder,log,ids,prompt,require_history=True,require_partials=True,require_ffn=ffn,require_routes=router,require_experts=experts,require_output=draft_output)
    return records


def pack_seeds(build,seeds):
    offsets=bytearray()
    payload=bytearray()
    for case in ("rank-0","rank-1"):
        for data in seeds[case]:
            offsets.extend(struct.pack("<I",len(payload)))
            payload.extend(data)
            payload.extend(b"\xa5"*16)
    if len(offsets)!=32:raise ValueError("Expected one cache seed per rank and prompt")
    (build/"mk_offsets.bin").write_bytes(offsets)
    (build/"mk_seeds.bin").write_bytes(payload)
    return dict(prefix_uploads=8,seed_sha256=sha(payload),offsets_sha256=sha(offsets))


def pack(build,folder,cases,proof=None,live_cache=False,output_budget=None):
    schedule={case:phases(folder/case,cases[case]) for case in ("rank-0","rank-1")}
    if live_cache:
        schedule={case:list(calls) for case,calls in schedule.items()}
        seeds={case:prepare_cache(calls,output_budget) for case,calls in schedule.items()}
        result = dict(**pack_calls(build,schedule,proof),live_cache=pack_seeds(build,seeds))
        if output_budget is not None:
            # dec_split_ and stripe ownership are fixed worker properties in Chevron.
            shapes = [[(entry["splits"], entry["capacity"], *entry["stripe"]) for entry in ranks]
                      for calls in schedule.values() for _, _, _, ranks in calls]
            if any(shape != shapes[0] for shape in shapes):
                raise ValueError("Draft rank geometry changed between captured calls")
            prompt = schedule["rank-0"][0][1]
            if schedule["rank-1"][0][1] != prompt:
                raise ValueError("Draft requests have different prompt lengths")
            horizon = reply_horizon(prompt,output_budget)
            layout = struct.pack("<3I",output_budget,prompt,horizon)
            layout += b"".join(struct.pack("<5I",*rank) for rank in shapes[0])
            (build/"dw_plan.bin").write_bytes(layout)
            result["draft_window"] = dict(output_budget=output_budget, rank_shapes=shapes[0], sha256=sha(layout))
        return result
    return pack_calls(build,schedule,proof)


def pack_calls(build,schedule,proof=None):
    table=bytearray();payload=bytearray();offsets={};shapes={}
    def put(data):
        digest=sha(data)
        if digest not in offsets:
            offsets[digest]=len(payload);payload.extend(data)
        return offsets[digest]
    for case in ("rank-0","rank-1"):
        shapes[case]=[]
        for label,pos,m,ranks in schedule[case]:
            table.extend(struct.pack("<2I",pos,m))
            shapes[case].append(dict(label=label,position=pos,rows=m,splits=[e["splits"] for e in ranks],
                                     owned_rows=[len(e["positions"]) for e in ranks]))
            for entry in ranks:
                n=len(entry["positions"]);slots=entry.get("capacity",max(1,n));splits=entry["splits"]
                if not max(1,n)<=slots<=LIMIT or len(entry["cache"])!=slots*1040:raise ValueError("Cache exceeds rank workspace")
                stripe=entry["stripe"]
                bounds=struct.pack("<3i",*stripe)+tile_bounds(stripe,pos,m,splits,slots)
                data=[entry["cache"],bounds,entry["owners"],entry["qkv"],entry["partial"],entry["combined"],entry["output"]]
                table.extend(struct.pack("<9I",splits,slots,*map(put,data)))
    if len(table)!=12*(8+4*36) or proof is not None and proof!=shapes:
        raise ValueError("Stock replay call counts, layouts or positions differ")
    (build/"md_calls.bin").write_bytes(table);(build/"md_blob.bin").write_bytes(payload)
    return dict(table_sha256=sha(table),blob_sha256=sha(payload),unique_tensors=len(offsets),
                fixture_bytes=len(payload),cases=shapes)


def pack_attention(build,fields):
    offsets=bytearray()
    payload=bytearray()
    for m,x,index in fields:
        if m not in (1,4) or len(x)!=5120*m or len(index)!=2560*m:
            raise ValueError("Invalid attention width or reference tensor")
        offsets.extend(struct.pack("<II",len(payload),len(payload)+len(x)))
        payload.extend(x)
        payload.extend(index)
    if len(offsets)!=12*8 or len(payload)!=24*(5120+2560):
        raise ValueError("Incomplete attention schedule")
    (build/"mo_offsets.bin").write_bytes(offsets)
    (build/"mo_blob.bin").write_bytes(payload)
    return dict(calls=12,rows=24,offsets_sha256=sha(offsets),payload_sha256=sha(payload))


def stage(parent,kernels,output,*,reference=None,trace=None,score=None,media=None,ffn=False,residual=None,router=False,router_weights=None,experts=False,draft_output=False,feedback_kernels=None,input_projection=False,attention_projection=False,prepare_queries=False,cache_kernels=None,target_handoff=False,target_head=False,target_inputs=None,ple_reference=None,target_dn=None,target_layer0=None,target_ple=False,target_prefix=None,target_sparse=None,target_index=False,target_scores=False,target_output=False,target_layer3=False,target_trunk=False,live_draft_attention=False,live_draft_ffn=False,live_target_inputs=False,live_target_sparse=False,full_reply=None):
    live_target_sparse=live_target_sparse or full_reply is not None
    live_target_inputs=live_target_inputs or live_target_sparse
    live_draft_ffn=live_draft_ffn or live_target_inputs
    live_draft_attention=live_draft_attention or live_draft_ffn
    target_trunk=target_trunk or live_draft_attention
    target_layer3=target_layer3 or target_trunk
    target_output=target_output or target_layer3
    if target_output and not target_scores:raise ValueError("Target attention output requires four live score contributions")
    if target_scores and not target_index:raise ValueError("Layer-three scores require the target index and prepared queries")
    if target_index and not target_sparse:raise ValueError("Target index requires the four-row projections and KV cache")
    if target_sparse and not target_prefix:raise ValueError("Layer-three attention requires the preceding target layers")
    target_ple=target_ple or target_prefix is not None
    if target_ple and not target_layer0:raise ValueError('Layer-one PLE requires --target-layer0 DISK')
    if target_layer0:
        if target_dn and target_dn.resolve()!=target_layer0.resolve():raise ValueError("Layer zero requires one model disk")
        target_dn=target_layer0
    if target_dn and (not target_inputs or (media and target_dn.resolve()!=media.resolve())):raise ValueError("Layer-zero verification needs target inputs and the matched model disk")
    if (target_inputs is None)!=(ple_reference is None):raise ValueError("Target input verification needs both the model and stock PLE reference tool")
    target_head=target_head or target_inputs is not None
    target_handoff=target_handoff or target_head
    live_cache=cache_kernels is not None
    if target_handoff and not live_cache:raise ValueError("Target handoff control requires persistent cache kernels")
    prepare_queries=prepare_queries or live_cache
    attention_projection=attention_projection or prepare_queries
    input_projection=input_projection or attention_projection
    feedback=feedback_kernels is not None
    if input_projection and not feedback:raise ValueError("Live projection requires feedback kernels")
    draft_output=draft_output or feedback
    hw=trace is not None
    experts=experts or draft_output
    router=router or experts
    ffn=ffn or router
    if (hw and router)!=(router_weights is not None):
        raise ValueError("A physical router build requires the matched router weights")
    if hw!=(score is not None) or hw!=(media is not None) or hw==(reference is not None):
        raise ValueError("Choose archived prompt controls or a matched trace, replay receipt and disk")
    if (hw and ffn)!=(residual is not None):
        raise ValueError("A physical FFN build requires the matched stock mixer receipt")
    pin=json.loads((HERE/"full-score-kernels.json").read_bytes())
    if json.loads((kernels/"manifest.json").read_bytes())!=pin:
        raise ValueError("Wrong guest kernel manifest")
    combine=json.loads((HERE/"score-check.json").read_bytes())["kernels"]
    with TemporaryDirectory(dir=output.parent) as temp:
        base=Path(temp);root=base/"guest";root.mkdir();fw=root/"firmware"
        skip={"drivers","build","dense_score_guest.inc"}
        if target_trunk:skip.update(("target_trunk_guest.inc","accepted_stream_guest.inc","request_schedule_guest.inc"))
        if live_draft_attention:skip.update(("attention_guest.inc","projection_guest.inc"))
        if target_output:skip.add("target_output_guest.inc")
        if target_scores:skip.update(("target_score_guest.inc","live_target_queries.inc"))
        if target_index:skip.add("target_index_guest.inc")
        if target_sparse:skip.update(("target_sparse_guest.inc","target_sparse_forward.inc"))
        if target_prefix:skip.add("target_prefix_guest.inc")
        if target_ple:skip.update(("target_ple_guest.inc","target_ple_forward.inc"))
        if target_layer0:skip.update(("target_layer0_guest.inc","target_layer0_forward.inc"))
        if target_dn:skip.update(("target_dn_guest.inc","target_dn_forward.inc"))
        if target_inputs:skip.add("target_input_guest.inc")
        if target_head:skip.add("target_head_guest.inc")
        if target_handoff:skip.update(("feedback_guest.inc","chain_projection_guest.inc","target_handoff_layout.inc","target_handoff_guest.inc"))
        if live_cache:skip.add("full_cache_guest.inc")
        if prepare_queries:skip.add("full_query_guest.inc")
        if attention_projection:skip.add("full_attention_guest.inc")
        if feedback:skip.add("full_feedback_guest.inc")
        if input_projection:skip.add("full_input_guest.inc")
        if ffn:skip.add("residual_guest.inc")
        if router:skip.add("router_guest.inc")
        if experts:skip.add("expert_guest.inc")
        if draft_output:skip.update(("final_mixer_guest.inc","draft_head_guest.inc"))
        overlay(parent/"firmware",fw,skip)
        overlay(parent/"firmware/drivers",fw/"drivers",{"nvidia_ga10x"})
        overlay(parent/"firmware"/DRIVER,fw/DRIVER)
        build=fw/"build"
        generated={"BOOTX64_BATCH.EFI","mtp_dense_launch.inc","md_calls.bin","md_blob.bin",
                   "md_res_calls.bin","md_res_blob.bin",*(name+".sass" for name in pin["kernels"])}
        generated.update(("md_route_refs.inc","md_expert_refs.bin","md_output_calls.bin","md_output_blob.bin"))
        generated.update(p.name for p in (parent/"firmware/build").glob("md_route_*.bin"))
        if target_trunk:generated.update(("tt_seeds.bin","tt_logits.bin","dw_plan.bin"))
        if target_layer3:generated.add("t3_refs.bin")
        if target_output:generated.add("to_refs.bin")
        if full_reply is not None:generated.add("rr_expected.bin")
        if live_target_sparse:generated.add("ts_policy.bin")
        if target_scores:generated.update(("ts_shapes.bin","ts_partials.bin"))
        if target_index:generated.update(("ti_seeds.bin","ti_refs.bin"))
        if target_sparse:generated.update(("tq_seeds.bin","tq_refs.bin","tq_positions.bin"))
        if target_prefix:generated.update(("tz_seeds.bin","tz_exits.bin"))
        if target_ple:generated.update(("tp_refs.bin","tp_sectors.inc"))
        if target_layer0:generated.add("tm_refs.bin")
        if target_dn:generated.update(("td_sectors.inc","td_refs.bin"))
        if target_inputs:generated.add("tw_inputs.bin")
        if feedback:generated.update(("mv-next.sass","md_feedback.bin"))
        if input_projection:generated.add("mi_opening.bin")
        if attention_projection:generated.update(("mo_offsets.bin","mo_blob.bin"))
        if live_cache:generated.update(("mk_offsets.bin","mk_seeds.bin","mtp_cache_update.sass","mtp_cache_launch.inc"))
        overlay(parent/"firmware/build",build,generated)
        gemv=json.loads((HERE/"attention-guest-check.json").read_bytes())["verified_stock_kernel_sha256"]["mp-gemv.bin"]
        if sha((build/"mp-gemv.bin").read_bytes())!=gemv:raise ValueError("Mismatched W8 projection kernel")
        if sha((build/"qs_combine.sass").read_bytes())!=combine["qs_combine"]:
            raise ValueError("Mismatched combine kernel")
        # Generate the NASM constants from the verified manifest.
        inc=[]
        for name,v in pin["kernels"].items():
            data=(kernels/(name+".sass")).read_bytes()
            if len(data)!=v["code_bytes"] or sha(data)!=v["sha256"]:raise ValueError(name)
            (build/(name+".sass")).write_bytes(data)
            inc.extend([f"%define {name.upper()}_REGS {v['registers']}",f"%define {name.upper()}_SHARED {v['shared_bytes']}"])
        (build/"mtp_dense_launch.inc").write_text("\n".join(inc)+"\n")
        record=dict(hardware_compare=hw,kernels=pin["cubin_sha256"])
        if feedback:
            install_feedback_kernels(build,feedback_kernels)
        if hw:
            raw=(trace/"manifest.json").read_bytes();meta=json.loads(raw);replay=json.loads(score.read_bytes())
            verify_trace_binary(trace,meta,require_ffn=ffn,require_routes=router,require_experts=experts,require_output=draft_output,require_target_dn=bool(target_dn),require_target_layer0=bool(target_layer0),require_target_ple=target_ple,require_target_prefix=bool(target_prefix),require_target_sparse=bool(target_sparse),require_target_index=target_index,require_target_layer3=target_layer3,require_target_trunk=target_trunk)
            if target_output and replay.get("target_output_comparison")!=dict(layer=3,rank_outputs=16,gated_bf16_words=98304,projected_fp32_words=163840):
                raise ValueError("Missing numerical target output replay")
            if target_scores and replay.get("target_score_comparison")!=dict(layer=3,rank_openings=16,masked_rows=64,local_capacity=516):
                raise ValueError("Missing numerical replay of the four-row target scores")
            guest=replay["guest_kernel_comparison"]
            if (meta["environment"]!="stock Linux eager MTP3" or
                    [u[-4:] for u in meta["ranks"]]!=["8bb7","8c4c","c77d","d09c"] or
                    replay["trace_sha256"]!=sha(raw) or replay["stock_sha256"]!=combine["stock"] or
                    replay["gemv_sha256"]!=GEMV or guest["dense_sha256"]!=pin["cubin_sha256"] or
                    guest["combine_sha256"]!=combine["candidate"] or
                    guest["compared"]!=["partials","masked causal rows","BF16 combine","FP32 output"]):
                raise ValueError("Unmatched physical trace or numerical replay")
            record.update(trace_sha256=sha(raw),score_sha256=sha(score.read_bytes()))
            record.update(pack(build,trace,meta["cases"],replay["cases"],live_cache,512 if target_trunk else None))
            if router:
                record["router_projection"]=router_projection(trace,router_weights)
                record["router"]=pack_routes(build,trace,meta["cases"])
            if experts:
                record["experts"]=pack_expert_calls(build,trace,meta["cases"],record["router"]["jobs"],media.parent/"mtp.bin")
            if ffn:record["ffn"]=pack_full_residual(build,trace,meta["cases"],sha(raw),residual)
            if draft_output:record["output"]=pack_output(build,trace,meta["cases"],residual)
        else:
            fixture=base/"fixture";fixture.mkdir()
            cases=control_inputs(reference,fixture,ffn,router,experts,draft_output)
            record.update(pack(build,fixture,cases,live_cache=live_cache,output_budget=512 if target_trunk else None))
            if ffn:record["ffn"]=pack_full_residual(build,fixture,cases)
            if router:record["router"]=pack_routes(build,fixture,cases)
            if experts:record["experts"]=pack_expert_calls(build,fixture,cases,record["router"]["jobs"])
            if draft_output:record["output"]=pack_output(build,fixture,cases)
        if feedback:
            record["feedback"]=pack_feedback(build,trace if hw else fixture,meta["cases"] if hw else cases)
            shutil.copyfile(HERE/"full_feedback_guest.inc",fw/"full_feedback_guest.inc")
        if input_projection:
            pins=json.loads((HERE/"projection-guest-check.json").read_bytes())["kernels"]
            for name,digest in pins.items():
                if sha((build/f"mp-{name}.bin").read_bytes())!=digest:raise ValueError("Wrong input projection kernel "+name)
            calls=projection_inputs(trace if hw else fixture,meta["cases"] if hw else cases)
            opening=b"".join(res for _,ids,res,_ in calls if len(ids)==4)
            if len(opening)!=4*4*40960:raise ValueError("Expected four opening target residual batches")
            (build/"mi_opening.bin").write_bytes(opening)
            record["input_projection"]=dict(opening_batches=4,chained_calls=8,opening_sha256=sha(opening))
            shutil.copyfile(HERE/"full_input_guest.inc",fw/"full_input_guest.inc")
        if attention_projection:
            pins=json.loads((HERE/"attention-guest-check.json").read_bytes())["verified_stock_kernel_sha256"]
            for name,digest in pins.items():
                if sha((build/name).read_bytes())!=digest:raise ValueError("Wrong attention projection kernel "+name)
            calls=attention_calls(trace,meta) if hw else attention_calls(fixture,{"cases":cases})
            record["attention_projection"]=pack_attention(build,((m,fields["mixed/x.bf16"],fields["attention/MTP-r0-index.f32"]) for _,m,fields in calls))
            shutil.copyfile(HERE/"full_attention_guest.inc",fw/"full_attention_guest.inc")
        if prepare_queries:
            pin=json.loads((HERE/"cache-prep-check.json").read_bytes())["kernels"]["bs_prep"]
            if sha((build/"bs_prep.sass").read_bytes())!=pin:raise ValueError("Wrong query preparation kernel")
            shutil.copyfile(HERE/"full_query_guest.inc",fw/"full_query_guest.inc")
            record["prepared_queries"]=dict(source="computed rank-local QKV",heads_per_rank=6,kv_source="matched trace")
        if live_cache:
            cache_pin=json.loads((HERE/"full-cache-kernel.json").read_bytes())
            op=cache_pin["kernels"]["mtp_cache_update"]
            code=(cache_kernels/"mtp_cache_update.sass").read_bytes()
            if sha(code)!=op["sha256"] or json.loads((cache_kernels/"manifest.json").read_bytes())!=cache_pin:
                raise ValueError("Unexpected persistent cache kernel")
            (build/"mtp_cache_update.sass").write_bytes(code)
            (build/"mtp_cache_launch.inc").write_text(f"%define MTP_CACHE_UPDATE_REGS {op['registers']}\n%define MTP_CACHE_UPDATE_SHARED {op['shared_bytes']}\n")
            shutil.copyfile(HERE/"full_cache_guest.inc",fw/"full_cache_guest.inc")
            record["prepared_queries"]["kv_source"]="computed rank-local updates after prompt prefix load"
            record["live_cache"]["kernel_sha256"]=sha(code)
        # Historical guest descriptor checks read the self-contained staged assembly.
        source=(HERE/"dense_score_guest.inc").read_text().replace('%include "dense_score_dispatch.inc"\n',
                                                                 (HERE/"dense_score_dispatch.inc").read_text())
        source=source.replace('%include "dense_tile_bounds.inc"\n',(HERE/"dense_tile_bounds.inc").read_text())
        (fw/"dense_score_guest.inc").write_text(source)
        pair=fw/DRIVER/"ga10x_pair.inc"
        s=once(pair.read_text(),"    call mtp_projection_test\n","    call md_run\n")
        s=once(s,".projection_embeddings_ready:\n", """.projection_embeddings_ready:
    call md_preflight
    test eax,eax
    jnz .dense_ready
    say pair_fail
    ret
.dense_ready:
""")
        if hw:
            s=once(s,"    cmp dword [ga102_count],0\n    je .no_gpu","""    cmp dword [ga102_count],GA10X_RANKS
    je .no_gpu
    cmp dword [ga102_count],0
    je .no_gpu""")
        if ffn:
            shutil.copyfile(HERE/"residual_guest.inc",fw/"residual_guest.inc")
            s="%define MD_FULL_RESIDUAL 1\n"+s
        if router:
            shutil.copyfile(HERE/"router_guest.inc",fw/"router_guest.inc")
            s="%define MD_FULL_ROUTE 1\n"+s
        if experts:
            shutil.copyfile(HERE/"expert_guest.inc",fw/"expert_guest.inc")
            s="%define MD_FULL_EXPERT 1\n"+s
        if draft_output:
            for name in ("final_mixer_guest.inc","draft_head_guest.inc"):shutil.copyfile(HERE/name,fw/name)
            s="%define MD_FULL_OUTPUT 1\n"+s
        if feedback:s="%define MD_FULL_FEEDBACK 1\n"+s
        if input_projection:s="%define MD_INPUT_PROJECTION 1\n"+s
        if attention_projection:s="%define MD_ATTENTION_PROJECTION 1\n"+s
        if prepare_queries:s="%define MD_QUERY_PREP 1\n"+s
        if target_handoff:
            for name in ("feedback_guest.inc","chain_projection_guest.inc","target_handoff_layout.inc","target_handoff_guest.inc"):
                shutil.copyfile(HERE/name,fw/name)
            s='%define MD_TARGET_HANDOFF 1\n%include "target_handoff_layout.inc"\n'+s
            record["target_handoff"]=dict(producer="captured target outputs",rows=4,openings=4,
                                          transport="rank-local DMA",target_forward="pending")
        if target_head:
            from target_head_guest import install
            record["target_head"]=install(fw,live_trunk=target_trunk,full_reply=full_reply is not None)
            record["target_handoff"]["producer"]=record["target_head"]["producer"]
            s="%define MD_TARGET_HEAD 1\n"+s
        if target_inputs:
            from target_input_references import pack as pack_target_inputs
            record["target_inputs"]=pack_target_inputs(build,target_inputs,ple_reference)
            shutil.copyfile(HERE/"target_input_guest.inc",fw/"target_input_guest.inc")
            s="%define MD_TARGET_INPUTS 1\n"+s
        if target_dn:
            from target_dn_references import pack as pack_target_dn
            record["target_deltanet"]=pack_target_dn(fw,target_dn,trace,meta["cases"] if hw else None)
            shutil.copyfile(HERE/"target_dn_guest.inc",fw/"target_dn_guest.inc")
            s="%define MD_TARGET_DN 1\n"+s
        if target_layer0:
            from target_layer0_references import install as install_target_layer0
            record["target_layer0"]=install_target_layer0(fw,trace,meta["cases"] if hw else None)
            shutil.copyfile(HERE/"target_layer0_guest.inc",fw/"target_layer0_guest.inc")
            s="%define MD_TARGET_LAYER0 1\n"+s
        if target_ple:
            from target_ple_references import install as install_target_ple
            record["target_ple"]=install_target_ple(fw,target_layer0,trace,meta["cases"] if hw else None)
            shutil.copyfile(HERE/"target_ple_guest.inc",fw/"target_ple_guest.inc")
            s="%define MD_TARGET_PLE 1\n"+s
        if target_prefix:
            from prepare_target_dn_seeds import install as install_target_prefix
            record["target_prefix"]=install_target_prefix(root,target_layer0,target_prefix,trace,meta["cases"] if hw else None)
            shutil.copyfile(HERE/"target_prefix_guest.inc",fw/"target_prefix_guest.inc")
            s="%define MD_TARGET_PREFIX 1\n"+s
        if target_sparse:
            from target_sparse_references import install as install_target_sparse
            record["target_sparse"]=install_target_sparse(fw,target_sparse,trace,meta["cases"] if hw else None)
            shutil.copyfile(HERE/"target_sparse_guest.inc",fw/"target_sparse_guest.inc")
            s="%define MD_TARGET_SPARSE 1\n"+s
        if target_index:
            from target_sparse_index import install as install_index
            record["target_index"]=install_index(fw,trace,meta["cases"] if hw else None)
            shutil.copyfile(HERE/"target_index_guest.inc",fw/"target_index_guest.inc")
            s="%define MD_TARGET_INDEX 1\n"+s
        if target_scores:
            from target_sparse_references import install_scores
            record["target_scores"]=install_scores(build,trace,meta["cases"] if hw else None)
            shutil.copyfile(HERE/"target_score_guest.inc",fw/"target_score_guest.inc")
            shutil.copyfile(HERE/"live_target_queries.inc",fw/"live_target_queries.inc")
            s="%define MD_TARGET_SCORES 1\n"+s
        if target_output:
            from target_sparse_output import install as install_output
            record["target_attention_output"]=install_output(fw,target_layer0,trace,meta["cases"] if hw else None)
            source = (HERE/"target_output_guest.inc").read_text().replace(
                '%include "target_output_kernels.inc"', (HERE/"target_output_kernels.inc").read_text())
            (fw/"target_output_guest.inc").write_text(source)
            s="%define MD_TARGET_OUT 1\n"+s
        if target_layer3:
            from target_layer0_references import pack_references
            refs=pack_references(trace,meta["cases"] if hw else None,3)
            (fw/"build/t3_refs.bin").write_bytes(refs)
            record["target_layer3"]=dict(reference="matched stock MTP3" if hw else "absent-device control",
                                         reference_bytes=len(refs),reference_sha256=hashlib.sha256(refs).hexdigest())
            s="%define MD_TARGET_LAYER3 1\n"+s
        if target_trunk:
            record["target_handoff"]["target_forward"]="48 live layers; physical verification pending"
            from target_trunk_cache import install as install_trunk_state
            record["target_trunk"]=install_trunk_state(build,trace,meta["cases"] if hw else None)
            for name in ("target_trunk_guest.inc","accepted_stream_guest.inc","request_schedule_guest.inc"):
                shutil.copyfile(HERE/name,fw/name)
            s="%define MD_TARGET_TRUNK 1\n"+s
        if live_draft_attention:
            for name in ("attention_guest.inc","projection_guest.inc"):
                shutil.copyfile(HERE/name,fw/name)
            s="%define MD_STREAM_ATTENTION 1\n"+s
            record["live_draft_attention"]=dict(transport="shared guest RAM",verification_openings=2,
                                               positions="live four-rank feedback")
        if live_draft_ffn:
            s="%define MD_STREAM_FFN 1\n"+s
            record["live_draft_ffn"]=dict(router="device-selected expert extents",
                                          expert_exchange="active FP32 rows in shared guest RAM",
                                          head_exchange="eight bytes per active row and rank")
        if live_target_inputs:
            s="%define MD_STREAM_TARGET_INPUTS 1\n"+s
            record["live_target_inputs"]=dict(seed="archived prefill state per request",
                                              inputs="replicated live tokens and accepted history",
                                              recurrence="live commit count and opening epoch")
        if live_target_sparse:
            from target_sparse_references import stream_score_policy
            policy=stream_score_policy((build/"ts_shapes.bin").read_bytes())
            (build/"ts_policy.bin").write_bytes(policy)
            s="%define MD_STREAM_TARGET_SPARSE 1\n"+s
            record["live_target_sparse"]=dict(layers=12,local_slots=516,
                                              rank_splits=[row[0] for row in struct.iter_unpack("<4I",policy)])
        if full_reply is not None:
            from full_reply_reference import pack as pack_reply
            record["full_reply"]=pack_reply(build,full_reply)
            shutil.copyfile(HERE/"full_reply_guest.inc",fw/"full_reply_guest.inc")
            s="%define MD_FULL_REPLY 1\n"+s
        if live_cache:s="%define MD_LIVE_CACHE 1\n"+s
        write(pair,s+'\n%include "dense_score_guest.inc"\n')
        runner=(parent/"pair_3090.py").read_text()
        after_embed='        raise RuntimeError("Resident embedding verification failed")'
        runner=once(runner,after_embed,after_embed+"""
    if dn_conv and guest.expect_exact([b"QFN MTP FULL CACHE BOUNDS PASS 48 rank calls",
            b"QFN MTP FULL CACHE BOUNDS FAILED",*failures])!=0:
        raise RuntimeError("Dense score preflight failed")""")
        flags=next(line for line in runner.splitlines() if line.strip().startswith("verify_projection(guest,"))
        mode=",live_target_sparse=True" if live_target_sparse else ",live_target_inputs=True" if live_target_inputs else ",live_draft_ffn=True" if live_draft_ffn else ",live_draft_attention=True" if live_draft_attention else ",target_trunk=True" if target_trunk else ",target_layer3=True" if target_layer3 else ",target_output=True" if target_output else ",target_scores=True" if target_scores else ",target_index=True" if target_index else ",target_sparse=True" if target_sparse else ",target_prefix=True" if target_prefix else ",target_ple=True" if target_ple else ",target_layer0=True" if target_layer0 else ",target_dn=True" if target_dn else ",target_inputs=True" if target_inputs else ",target_head=True" if target_head else ",target_handoff=True" if target_handoff else ",live_cache=True" if live_cache else ",prepare_queries=True" if prepare_queries else ",attention_projection=True" if attention_projection else ",input_projection=True" if input_projection else ",feedback=True" if feedback else ",draft_output=True" if draft_output else ",experts=True" if experts else ",router=True" if router else ",ffn=True" if ffn else ""
        if full_reply is not None:
            runner=once(runner,flags,"                verify_projection(guest,reply_receipt=args.log.with_name(args.log.name+'.mtp-reply.json'))")
        else:
            runner=once(runner,flags,f"                verify_projection(guest{mode})")
        if hw:
            runner=once(runner,'    if args.gpus:\n        parser.error("Build with stock projection references before a physical run")\n','')
        (root/"pair_3090.py").write_text(runner)
        shutil.copyfile(HERE/"dense_score_boot.py",root/"projection_boot.py")
        assemble(fw,root/"draft-projection.iso")
        if hw:install_window(root,media,record)
        else:(root/"projection-build.json").write_text(json.dumps(record,indent=2)+"\n")
        if output.exists():raise FileExistsError(output)
        root.rename(output)
    return record


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("parent","kernels","output"):p.add_argument(n,type=Path)
    for n in ("reference","trace","score","media","residual"):p.add_argument("--"+n,type=Path)
    p.add_argument("--ffn",action="store_true",help="Verify the four-rank reduction and feed-forward mixer after projection")
    p.add_argument("--router",action="store_true",help="Run the expert router on the computed FFN output")
    p.add_argument("--router-weights",type=Path,help="Packed matched W8 weights for the independent physical trace replay")
    p.add_argument("--experts",action="store_true",help="Run the selected expert groups and compare their activations and DN32 output")
    p.add_argument("--draft-output",action="store_true",help="Check the selected residual, final mixer, rank winners and distributed draft token IDs")
    p.add_argument("--feedback-kernels",type=Path,help="Verify two consecutive acceptance and proposal updates using the pinned stock next.sass")
    p.add_argument("--input-projection",action="store_true",help="Compute opening and chained projections from live token IDs and selected carries")
    p.add_argument("--attention-projection",action="store_true",help="Compute attention mixer, QKV and index projections from the live draft residual")
    p.add_argument("--prepare-queries",action="store_true",help="Normalize and rotate live QKV and gather six computed query heads per rank")
    p.add_argument("--cache-kernels",type=Path,help="Keep the prompt KV prefix resident and compute each speculative cache update")
    p.add_argument("--target-handoff-control",action="store_true",help="Pass captured target outputs through the rank-local handoff before reloading draft weights")
    p.add_argument("--target-head",action="store_true",help="Run the full four-rank target vocabulary head on the captured trunk rows before each draft step")
    p.add_argument("--target-inputs",type=Path,metavar="MODEL",help="Prepare four target embedding and n-gram rows from live proposals and history")
    p.add_argument("--ple-reference",type=Path,help="Matched stock host n-gram gather executable")
    p.add_argument("--target-dn",type=Path,metavar="DISK",help="Run four-row target layer zero using the committed prefill state on the model disk")
    p.add_argument("--full-reply",type=Path,metavar="REFERENCE",
                   help="Verify both complete 512-word MTP3 replies from archived prefill state")
    p.add_argument("--live-target-sparse",action="store_true",
                   help="Use the current opening position and stock rank policy for all target sparse layers")
    p.add_argument("--live-target-inputs",action="store_true",
                   help="Use live token history and recurrent state for target input and prefix layers")
    p.add_argument("--live-draft-ffn",action="store_true",
                   help="Use live draft attention, routed experts, final mixer and vocabulary head")
    p.add_argument("--live-draft-attention",action="store_true",
                   help="Use live query, partial and projection exchanges for both verified target openings")
    p.add_argument("--target-trunk",action="store_true",help="Run all 48 target layers and publish the live four-row vocabulary result")
    p.add_argument("--target-layer3",action="store_true",help="Run the target expert block on live attention outputs and check the exit residual")
    p.add_argument("--target-output",action="store_true",help="Verify layer-three gated heads and rank-local output projections")
    p.add_argument("--target-scores",action="store_true",help="Exchange live target queries and compare four causal partials per rank")
    p.add_argument("--target-index",action="store_true",help="Run all four sparse index updates and compare the full ring and pool")
    p.add_argument("--target-sparse",type=Path,metavar="CACHE",help="Run layer-three mixer, projections and live KV update for four target rows")
    p.add_argument("--target-prefix",type=Path,metavar="MANIFEST",help="Run target layers 1 and 2 after PLE using matched post-prefill seeds")
    p.add_argument("--target-ple",action="store_true",help="Apply layer-one PLE to the live target residual and retain its pending and committed rows")
    p.add_argument("--target-layer0",type=Path,metavar="DISK",help="Run and check the complete four-row target layer zero before the captured trunk handoff")
    a=p.parse_args()
    result=stage(a.parent.resolve(),a.kernels.resolve(),a.output.resolve(),reference=a.reference,trace=a.trace,score=a.score,media=a.media,ffn=a.ffn,residual=a.residual,router=a.router,router_weights=a.router_weights,experts=a.experts,draft_output=a.draft_output,feedback_kernels=a.feedback_kernels,input_projection=a.input_projection,attention_projection=a.attention_projection,prepare_queries=a.prepare_queries,cache_kernels=a.cache_kernels,target_handoff=a.target_handoff_control,target_head=a.target_head,target_inputs=a.target_inputs,ple_reference=a.ple_reference,target_dn=a.target_dn,target_layer0=a.target_layer0,target_ple=a.target_ple,target_prefix=a.target_prefix,target_sparse=a.target_sparse,target_index=a.target_index,target_scores=a.target_scores,target_output=a.target_output,target_layer3=a.target_layer3,target_trunk=a.target_trunk,live_draft_attention=a.live_draft_attention,live_draft_ffn=a.live_draft_ffn,live_target_inputs=a.live_target_inputs,live_target_sparse=a.live_target_sparse,full_reply=a.full_reply)
    print(f"Built 12 full-cache calls; {result['fixture_bytes']} unique tensor bytes.")

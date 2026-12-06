"""Pack and compare sampled draft projection, mixer and attention inputs from stock Chevron."""
import hashlib
import heapq
import json
from pathlib import Path
import struct
import sys

# Serial depth, stock field, rank-local guest VA, element size, elements per token.
FIELDS = (
    (50,"en","PW_EN",2,2560), (51,"hn","PW_HN",2,10240),
    (52,"fe","PC_EMBED_FC",4,2560), (53,"fh","PC_HIDDEN_FC",4,10240),
    (54,"combined","PC_COMBINED",4,10240),
)

MIXER_FIELDS = (
    (55,"inj","BP_INJ",4,4), (56,"x","BP_X",2,2560), (57,"xh","BP_XH",2,2560),
)


QSA_FIELDS = (
    (58,"x","BP_X",2,2560), (59,"xh","BP_XH",2,2560),
)


QKV_FIELDS = ((60,"qkv","BG_OUTPUT",4,4096),)
INDEX_FIELDS = ((61,"index","PI_OUTPUT",4,640),)
PREPARED_FIELDS = ((62,"prepared-q","PP_HEADS",4,1536),(63,"prepared-kv","PP_HEADS",4,1024))


def sampled_rows(folder, report, fields, case):
    samples = {}
    for tile in report["tiles"]:
        rank, pos, n = tile["rank"], tile["position"], tile["rows"]
        points = [pos] if n == 1 else [pos, pos+n-1]
        rows = [bytearray() for _ in points]
        mask = 0
        for bit, (_, field, _, item, width) in enumerate(fields):
            if "fields" in tile and field not in tile["fields"]:
                continue
            filename = f"r{rank}-p{pos}-{field}"
            data = (folder/filename).read_bytes()
            size = item*width
            if (len(data) != len(points)*size or
                    hashlib.sha256(data).hexdigest() != report["file_sha256"][filename]):
                raise ValueError(f"Changed stock sample at {filename}")
            mask |= 1 << bit
            for i, row in enumerate(rows):
                row.extend(data[i*size:(i+1)*size])
        for token, row in zip(points, rows):
            key = (case, rank, token)
            if key in samples:
                raise ValueError(f"Duplicate stock sample at {key}")
            samples[key] = (mask, row)
    return samples


def write_masked_samples(path, ordered, samples):
    digest = hashlib.sha256()
    with path.open("wb") as output:
        for key in ordered:
            mask,row = samples[key]
            record = struct.pack("<4I",*key,mask) + row
            output.write(record)
            digest.update(record)
    return str(path.resolve()),digest.hexdigest()


def pack(capture, fw, refs, length, replay_library=None, mixer_weights=None, gather=False, verify_qsa=False, qkv_weights=None, replay_index=False, prepared=None, outputs=None, verify_cache=False, query_kernels=None, partial_kernels=None, combine_programs=None, verify_attention_projection=False, verify_attention_residual=False, ffn_weights=None, router_weights=None, expert_quant=False, expert_jobs=False, expert_gate=False, expert_down=None, expert_residual=False, draft_carry=False, final_mixer=None, draft_head=None, chain_projection=None, chain_mixer=False, chain_heads=False, chain_prepared=False, chain_exchange=False, chain_score=None, chain_combine=False, chain_output=False, chain_residual=False, chain_ffn=False, chain_router=False, chain_experts=None, chain_expert_residual=False, chain_carry=False, chain_final_mixer=False, chain_draft_head=False, second_chain_heads=False, second_chain_prepared=False, second_chain_exchange=False, second_chain_score=False, second_chain_combine=False, second_chain_output=False, second_chain_residual=False, second_chain_ffn=False, second_chain_router=False, second_chain_experts=False, second_chain_final_mixer=False, second_chain_draft_head=False, target_window=False, target_rows=None, target_dn=False, target_layer0=False, target_ple=False, target_prefix=False, target_history=False, target_sparse_projection=False, target_sparse_prepare=False, target_sparse_exchange=False, target_causal_score=False, target_attention_output=False, target_layer3=False, target_trunk_history=False, target_trunk=False, target_accept=False, accepted_projection=False, accepted_attention=False, accepted_prepared=False, accepted_exchange=False, accepted_score=False, accepted_output=False, accepted_residual=False, accepted_ffn=False, accepted_router=False, accepted_experts=False, accepted_expert_residual=False, accepted_final_mixer=False, accepted_head=False, followup_projection=False, followup_prepared=False, followup_exchange=False, followup_score=False, followup_output=False, followup_ffn=False, followup_router=False, followup_experts=False, followup_expert_residual=False, followup_final_mixer=False, followup_head=False, last_proposal=False, next_window=False, next_dn=False, next_layer0=False, next_ple=False, next_prefix=False, next_sparse=False, next_score=False, next_output=False, next_layer3=False, next_trunk=False, next_accept=False, reply_budget=None):
    # The independent stock validator uses NumPy only while staging the image.
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"reference"))
    from check_prefill_projections import validate_projections

    receipt=(capture/"manifest.json").read_bytes()
    stock=json.loads(receipt)
    logits=json.loads((refs/"manifest.json").read_bytes())
    if (len(logits["prompts"])!=2 or stock["library_sha256"]!=logits["library_sha256"] or stock["ranks"]!=logits["rank_order"]
            or stock.get("prefill_handoff_errors") or logits["length"]!=length):
        raise ValueError("Projection reference differs from the logit capture or failed stock validation")
    tokens=(fw/"build/bp_ids.bin").read_bytes()
    samples={}
    reports=[]
    for case,reference in enumerate(logits["prompts"]):
        name=f"rank-{case}"
        raw=tokens[case*1536*4:case*1536*4+length*4]
        if hashlib.sha256(raw).hexdigest()!=reference["ids_sha256"]:
            raise ValueError("Prefill projection reference uses different prompt tokens")
        ids=list(struct.unpack(f"<{length}i",raw))
        folder=capture/(name+"-projections")
        checked=validate_projections(folder,ids,reference["tokens"][0])
        if checked!=stock["cases"][name]["prefill_projections"]:
            raise ValueError(f"Changed projection trace for {name}")
        reports.append(checked)
        samples.update(sampled_rows(folder, checked, FIELDS, case))
    if replay_library:
        from projection_replay import install
        install(fw/"build",replay_library,reports)
    # Firmware visits the FC rows and then the mixer rows for each rank/window.
    ordered = sorted(samples, key=lambda k: (k[0],k[2]//512,k[1],k[2]))
    extra = {}
    mixer = {}
    if mixer_weights:
        from prefill_mixer_replay import install as install_mixer
        install_mixer(fw/"build",mixer_weights,capture,stock,reports,gather)
        for case in range(len(reports)):
            name = f"rank-{case}"
            mixer.update(sampled_rows(capture/(name+"-mixer"),
                                      stock["cases"][name]["prefill_mixer"], MIXER_FIELDS, case))
        if mixer.keys() != samples.keys():
            raise ValueError("The mixer and projection sample positions differ")
        extra["mixer_file"],extra["mixer_sha256"] = write_masked_samples(
            fw/"build/pm_samples.ref",ordered,mixer)
    if verify_qsa:
        from check_prefill_qsa_inputs import validate_qsa_inputs
        if not gather or stock.get("prefill_qsa_input_errors"):
            raise ValueError("Gather verification requires a validated stock attention trace")
        consumers = {}
        for case in range(len(reports)):
            name = f"rank-{case}"
            folder = capture/(name+"-qsa-inputs")
            report = stock["cases"][name]
            checked = validate_qsa_inputs(folder,capture/(name+"-mixer"),report["prefill_mixer"],length)
            if checked != report.get("prefill_qsa_inputs"):
                raise ValueError(f"Attention input observation changed for {name}")
            consumers.update(sampled_rows(folder,checked,QSA_FIELDS,case))
        consumer_order = sorted(consumers, key=lambda k: (k[0],k[2]//512,k[1],k[2]))
        plan = ["    dd " + ",".join(map(str,(*key,consumers[key][0]))) for key in consumer_order]
        (fw/"build/pq_sample_plan.inc").write_text("\n".join(plan)+"\n")
        extra["qsa_file"],extra["qsa_sha256"] = write_masked_samples(
            fw/"build/pq_samples.ref",consumer_order,consumers)
    if prepared and (not replay_index or stock.get("prefill_prepared_errors")):
        raise ValueError("Draft preparation requires the index replay and a validated prepared-head trace")
    if replay_index and (not qkv_weights or stock.get("prefill_index_errors")):
        raise ValueError("Draft index replay requires a validated index capture and QKV weights")
    if qkv_weights:
        from check_prefill_qkv import validate_qkv
        from prefill_qkv_replay import install as install_qkv
        if not verify_qsa or stock.get("prefill_qkv_errors"):
            raise ValueError("Draft QKV replay requires a validated input and projection capture")
        qkv_samples={}
        qkv_reports=[]
        index_reports=[]
        index_samples={}
        head_samples={}
        for case in range(len(reports)):
            name=f"rank-{case}"
            folder=capture/(name+"-prefill-qkv")
            report=stock["cases"][name]
            checked=validate_qkv(folder,report["prefill_qsa_inputs"])
            if checked!=report.get("prefill_qkv"):
                raise ValueError(f"Draft QKV observation changed for {name}")
            qkv_reports.append(checked)
            qkv_samples.update(sampled_rows(folder,checked,QKV_FIELDS,case))
            if replay_index:
                from check_prefill_index import validate_index
                index_folder=capture/(name+"-prefill-index")
                checked_index=validate_index(index_folder,report["prefill_qsa_inputs"])
                if checked_index!=report.get("prefill_index"):
                    raise ValueError(f"Draft index observation changed for {name}")
                index_reports.append(checked_index)
                index_samples.update(sampled_rows(index_folder,checked_index,INDEX_FIELDS,case))
            if prepared:
                from check_prefill_prepared import validate_prepared
                folder_heads=capture/(name+"-prefill-prepared")
                heads=validate_prepared(folder_heads,folder,checked)
                if heads!=report.get("prefill_prepared"):
                    raise ValueError(f"Prepared draft observations changed for {name}")
                head_samples.update(sampled_rows(folder_heads,heads,PREPARED_FIELDS,case))
        if prepared:
            from prefill_prepared_replay import install as install_prepared
            if head_samples.keys()!=consumers.keys():
                raise ValueError("Prepared head samples differ from the QKV positions")
            cache_budget = outputs if reply_budget is None else reply_budget
            install_prepared(fw/"build",prepared,stock,capture,length,cache_budget)
            extra["prepared_file"],extra["prepared_sha256"]=write_masked_samples(
                fw/"build/pp_samples.ref",consumer_order,head_samples)
            if query_kernels:
                from prefill_query_exchange import install
                extra["query_file"],extra["query_sha256"]=install(fw/"build",query_kernels,capture,stock,length)
            if partial_kernels:
                from prefill_attention_partials import install as install_partials
                extra["partial_file"],extra["partial_sha256"]=install_partials(fw/"build",partial_kernels,capture,stock)
            if combine_programs:
                from prefill_attention_combine import install as install_combine
                extra["attention_combine_file"],extra["attention_combine_sha256"] = install_combine(fw/"build",combine_programs,capture,stock,length)
            if verify_attention_residual:
                from prefill_attention_residual import install as install_residual
                extra["attention_residual_file"],extra["attention_residual_sha256"] = install_residual(fw/"build",capture,stock,length)
            if ffn_weights:
                from prefill_ffn_replay import install as install_ffn
                extra["ffn_mixer_file"],extra["ffn_mixer_sha256"]=install_ffn(fw/"build",capture,stock,length,ffn_weights)
                extra["ffn_length"]=length
                if router_weights:
                    from prefill_router_replay import install as install_router
                    extra["router_file"],extra["router_sha256"]=install_router(fw/"build",capture,stock,length,router_weights)
                    if expert_quant:
                        from prefill_expert_quant import install as install_quant
                        extra["expert_quant_file"],extra["expert_quant_sha256"]=install_quant(fw/"build",capture,stock,length)
                        if expert_jobs:
                            from prefill_expert_jobs import install as install_jobs
                            extra.update(install_jobs(fw/"build",capture,stock,expert_gate,expert_down))
                            if expert_residual:
                                from prefill_expert_reduce import install as install_expert_residual
                                extra["expert_residual_file"],extra["expert_residual_sha256"]=install_expert_residual(
                                    fw/"build",capture,stock,length)
                                if draft_carry:
                                    from prefill_draft_carry import install as install_carry
                                    extra["draft_carry_file"],extra["draft_carry_sha256"]=install_carry(
                                        fw/"build",capture,stock,length)
                                    if final_mixer:
                                        from prefill_final_mixer import install as install_final
                                        extra["final_mixer_file"],extra["final_mixer_sha256"]=install_final(
                                            fw/"build",capture,stock,final_mixer,length)
                                        if draft_head:
                                            from prefill_draft_head import install as install_head
                                            extra["draft_head_file"],extra["draft_head_sha256"]=install_head(
                                                fw/"build",capture,stock,final_mixer,draft_head,length)
                                            if chain_projection:
                                                from prefill_chain_projection import install as install_chain
                                                extra["chain_projection_file"],extra["chain_projection_sha256"]=install_chain(
                                                    fw/"build",capture,stock,length,chain_projection,second_chain_heads)
                                                if chain_mixer:
                                                    from prefill_chain_mixer import install as install_mixer
                                                    extra["chain_mixer_file"],extra["chain_mixer_sha256"]=install_mixer(
                                                        fw/"build",capture,stock,length,second_chain_heads)
                                                    if chain_heads:
                                                        from prefill_chain_mixer import install_heads
                                                        extra["chain_heads_file"],extra["chain_heads_sha256"]=install_heads(
                                                            fw/"build",capture,stock,length,second_chain_heads)
            if verify_attention_projection:
                from prefill_attention_combine import install_projection
                extra["attention_projection_file"],extra["attention_projection_sha256"] = install_projection(fw/"build",qkv_weights,capture,stock)
            if verify_cache:
                from prefill_cache_reference import pack_cache
                from verify_mtp_live_cache import reply_horizon
                build=fw/"build"
                extra["cache_file"],extra["cache_sha256"]=pack_cache(
                    build/"pp_cache.ref",stock,capture,build/"pp_layout.bin",length,cache_budget)
                extra.update(cache_length=length,cache_horizon=reply_horizon(length,cache_budget))
                if second_chain_heads:
                    extra["second_chain_heads"]=True
                if chain_draft_head:
                    from prefill_draft_head import install_chained
                    extra["chain_draft_head_file"],extra["chain_draft_head_sha256"]=install_chained(build,capture,stock,final_mixer,length,second=second_chain_draft_head)
                    if second_chain_draft_head:
                        extra["second_chain_draft_head"]=True
                    if target_window:
                        from prefill_draft_head import target_windows
                        extra["opening_windows"]=target_windows(capture,stock,logits,tokens,length)
                        if target_rows:
                            sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"mtp"))
                            from target_input_references import input_rows
                            tensors=input_rows(extra["opening_windows"],chain_projection,target_rows)
                            data=b"".join(field for rows in tensors for field in rows)
                            path=build/"s2_target_rows.ref"
                            path.write_bytes(data)
                            extra.update(target_rows_file=str(path.resolve()),target_rows_sha256=hashlib.sha256(data).hexdigest())
                            if target_dn:
                                from prefill_target_dn import install
                                extra["target_dn_file"],extra["target_dn_sha256"]=install(build,capture,stock)
                                if target_layer0:
                                    extra["target_layer0_file"],extra["target_layer0_sha256"]=install(build,capture,stock,layer0=True)
                                    if target_ple:
                                        extra["target_ple_file"],extra["target_ple_sha256"]=install(build,capture,stock,ple=True)
                                        if target_prefix:
                                            extra["target_prefix_file"],extra["target_prefix_sha256"]=install(build,capture,stock,stage="prefix2")
                                            if target_history:
                                                from sparse_prefill_history import install_reference
                                                extra["target_history_file"],extra["target_history_sha256"]=install_reference(build,capture,stock,length)
                                            if target_sparse_projection:
                                                extra["target_sparse_projection_file"],extra["target_sparse_projection_sha256"]=install(build,capture,stock,stage="qsa3")
                                                if target_sparse_prepare:
                                                    from prefill_target_sparse_prepare import install as install_prepared
                                                    extra["target_sparse_prepare_file"],extra["target_sparse_prepare_sha256"]=install_prepared(build,capture,stock,length)
                                                    if target_sparse_exchange:
                                                        extra["target_sparse_exchange"]=True
                                                        if target_causal_score:
                                                            from prefill_target_score import install as install_score
                                                            extra["target_score_file"],extra["target_score_sha256"]=install_score(build,capture,stock,length)
                                                            if target_attention_output:
                                                                from prefill_target_score import install_output
                                                                extra["target_output_file"],extra["target_output_sha256"]=install_output(build,capture,stock,length)
                if target_trunk:
                    from prefill_target_trunk import install as install_trunk
                    extra["target_trunk_file"],extra["target_trunk_sha256"]=install_trunk(build,capture,stock)
                    if target_accept:
                        from prefill_target_trunk import install_accept_reference
                        extra["opening_accept_file"],extra["opening_accept_sha256"]=install_accept_reference(
                            build,capture,stock,length,extra["opening_windows"],dict(extra,ffn_length=length))
                        if accepted_projection:
                            from prefill_target_trunk import install_draft_projection
                            extra["accepted_projection_file"],extra["accepted_projection_sha256"]=install_draft_projection(build,capture,stock)
                            if accepted_attention:
                                from prefill_target_trunk import install_draft_attention
                                extra["accepted_attention_file"],extra["accepted_attention_sha256"]=install_draft_attention(build,capture,stock)


                if target_trunk_history:
                    from sparse_prefill_history import install_reference
                    extra["trunk_history_file"], extra["trunk_history_sha256"] = install_reference(build, capture, stock, length, trunk=True)
                if target_layer3:
                    from prefill_target_dn import install as install_target
                    extra["target_layer3_file"],extra["target_layer3_sha256"]=install_target(build,capture,stock,stage="layer3")
                if chain_final_mixer:
                    from prefill_chain_final_mixer import install as install_chain_final
                    extra["chain_final_mixer_file"],extra["chain_final_mixer_sha256"]=install_chain_final(build,capture,stock,length,second=second_chain_final_mixer)
                    if second_chain_final_mixer:
                        extra["second_chain_final_mixer"]=True
                if chain_carry:
                    from prefill_chain_carry import install as install_chain_carry
                    extra["chain_carry_file"],extra["chain_carry_sha256"]=install_chain_carry(build,capture,stock,length,second=second_chain_final_mixer)
                if chain_expert_residual:
                    from prefill_chain_residual import install as install_expert_sum
                    extra["chain_expert_residual_file"],extra["chain_expert_residual_sha256"]=install_expert_sum(build,capture,stock,length,expert=True,second=second_chain_experts)
                if chain_experts:
                    from prefill_chain_experts import install as install_chain_experts
                    extra["chain_experts_file"],extra["chain_experts_sha256"]=install_chain_experts(build,capture,stock,length,chain_experts,second=second_chain_experts)
                    if second_chain_experts:
                        extra["second_chain_experts"]=True
                if chain_router:
                    from prefill_chain_router import install as install_chain_router
                    extra["chain_router_file"],extra["chain_router_sha256"]=install_chain_router(build,capture,stock,length,second=second_chain_router)
                    if second_chain_router:
                        extra["second_chain_router"]=True
                if chain_ffn:
                    from prefill_chain_mixer import install_ffn as install_chain_ffn
                    extra["chain_ffn_file"],extra["chain_ffn_sha256"]=install_chain_ffn(build,capture,stock,length,second=second_chain_ffn)
                    if second_chain_ffn:
                        extra["second_chain_ffn"]=True
                if chain_residual:
                    from prefill_chain_residual import install as install_chain_residual
                    extra["chain_residual_file"],extra["chain_residual_sha256"]=install_chain_residual(build,capture,stock,length,second=second_chain_residual)
                    if second_chain_residual:
                        extra["second_chain_residual"]=True
                if chain_output:
                    from prefill_chain_output import install as install_chain_output
                    extra["chain_output_file"],extra["chain_output_sha256"]=install_chain_output(build,capture,stock,length,second_chain_output)
                    if second_chain_output:
                        extra["second_chain_output"]=True
                if chain_combine:
                    from prefill_chain_combine import install as install_chain_combine
                    extra["chain_combine_file"],extra["chain_combine_sha256"]=install_chain_combine(build,capture,stock,length,second_chain_combine)
                    if second_chain_combine:
                        extra["second_chain_combine"]=True
                if chain_score:
                    from prefill_chain_score import install as install_chain_score
                    extra["chain_score_file"],extra["chain_score_sha256"]=install_chain_score(build,chain_score,capture,stock,length,second_chain_score)
                    if second_chain_score:
                        extra["second_chain_score"]=True
                if chain_exchange:
                    extra["chain_exchange"]=True
                    if second_chain_exchange:
                        extra["second_chain_exchange"]=True
                if chain_prepared:
                    from prefill_chain_prepared import install as install_chain_prepared
                    extra["chain_prepared_file"],extra["chain_prepared_sha256"]=install_chain_prepared(build,capture,stock,length)
                    if second_chain_prepared:
                        extra["second_prepared_file"],extra["second_prepared_sha256"]=install_chain_prepared(
                            build,capture,stock,length,second=True)
        if replay_index and index_samples.keys()!=consumers.keys():
            raise ValueError("Draft index samples differ from the observed input rows")
        if qkv_samples.keys()!=consumers.keys():
            raise ValueError("Draft QKV samples differ from the observed input rows")
        install_qkv(fw/"build",qkv_weights,qkv_reports,index_reports if replay_index else None)
        if replay_index:
            extra["index_file"],extra["index_sha256"] = write_masked_samples(
                fw/"build/pi_samples.ref",consumer_order,index_samples)
        extra["qkv_file"],extra["qkv_sha256"] = write_masked_samples(
            fw/"build/pv_samples.ref",consumer_order,qkv_samples)
    plan = "".join(f"    dd {case},{rank},{pos}" +
                   (f",{mixer[case,rank,pos][0]}" if mixer_weights else "") + "\n"
                   for case,rank,pos in ordered)
    (fw/"build/pc_sample_plan.inc").write_text(plan)
    (fw/"build/pc_sample_fields.inc").write_text("".join(
        f"    pc_emit_field {depth},{base},{item*width}\n" for depth,_,base,item,width in FIELDS))
    packed=b"".join(struct.pack("<III",*key)+samples[key][1] for key in ordered)
    path=fw/"build/pc_samples.ref"
    path.write_bytes(packed)
    if next_accept and not next_trunk:
        raise ValueError("Second acceptance requires the second target head")
    if next_layer3:
        if not next_output:
            raise ValueError("Second-opening layer three requires its attention projection")
        from prefill_target_dn import install as install_target
        extra["next_layer3_file"],extra["next_layer3_sha256"]=install_target(build,capture,stock,stage="next_layer3")
    if next_output:
        if not next_score:
            raise ValueError("Second-window output requires the gathered causal scores")
        from prefill_target_score import install_output
        extra["next_output_file"],extra["next_output_sha256"]=install_output(build,capture,stock,length,second=True)
    if next_score:
        if not next_sparse:
            raise ValueError("Second score requires prepared target heads")
        from prefill_target_score import install as install_score
        extra["next_score_file"],extra["next_score_sha256"]=install_score(build,capture,stock,length,second=True)
    if next_trunk:
        if not next_layer3:
            raise ValueError("The second target trunk requires the second layer-three exit")
        from prefill_target_trunk import install as install_trunk
        extra["next_trunk_file"],extra["next_trunk_sha256"]=install_trunk(build,capture,stock,second=True)
    if next_sparse:
        if not next_prefix:
            raise ValueError("Second sparse opening requires the second target prefix")
        from prefill_target_sparse_prepare import install_next
        extra.update(install_next(build,capture,stock,length))
    if next_prefix and not next_ple:
        raise ValueError("Second target prefix requires the second PLE opening")
    if next_layer0 or next_ple:
        if not next_dn or (next_ple and not next_layer0):
            raise ValueError("Missing predecessor for the second layer-zero expert or PLE stage")
        from prefill_target_dn import install as install_target
        for enabled,key,stage in ((next_layer0,"next_layer0","next_layer0"),(next_ple,"next_ple","next_ple1"),(next_prefix,"next_prefix","next_prefix2")):
            if enabled:
                extra[key+"_file"],extra[key+"_sha256"]=install_target(build,capture,stock,stage=stage)
    if next_dn:
        if not next_window:
            raise ValueError("Missing second target window")
        from prefill_target_dn import install as install_dn
        extra["next_dn_file"],extra["next_dn_sha256"]=install_dn(build,capture,stock,stage="next_dn0")
    if next_window:
        if not last_proposal:
            raise ValueError("Missing three proposals for the next target window")
        from prefill_target_trunk import install_next_window
        extra["next_window_file"],extra["next_window_sha256"]=install_next_window(build,capture,stock,length,chain_projection,target_rows)
    if next_accept:
        from prefill_target_trunk import install_accept_reference, next_window_references
        cfg=dict(extra,ffn_length=length)
        windows=[struct.unpack("<6i",raw) for key,_,_,raw in next_window_references(cfg) if key[2:4]==(256,0)]
        extra["next_accept_file"],extra["next_accept_sha256"]=install_accept_reference(
            build,capture,stock,length,windows,cfg,second=True)
    if last_proposal:
        if not followup_head:
            raise ValueError("Missing second proposal for the last draft call")
        from prefill_draft_head import install_last
        extra["last_proposal_file"],extra["last_proposal_sha256"]=install_last(build,capture,stock,length)
    if followup_head:
        if not followup_final_mixer:
            raise ValueError("The following head requires the final mixer")
        from prefill_draft_head import install_followup
        extra["followup_head_file"],extra["followup_head_sha256"]=install_followup(build,capture,stock,length)
    if followup_final_mixer:
        if not followup_expert_residual:
            raise ValueError("Following final mixer requires the updated residual")
        from prefill_final_mixer import install_accepted
        extra["followup_final_mixer_file"],extra["followup_final_mixer_sha256"]=install_accepted(build,capture,stock,length,followup=True)
    if followup_expert_residual:
        if not followup_experts:
            raise ValueError("Following draft residual requires expert partials")
        from prefill_chain_residual import install_accepted_experts
        extra["followup_expert_residual_file"],extra["followup_expert_residual_sha256"]=install_accepted_experts(build,capture,stock,length,followup=True)
    if followup_experts:
        if not followup_router:
            raise ValueError("Following draft experts require fused routing")
        from prefill_chain_experts import install_accepted
        extra["followup_experts_file"],extra["followup_experts_sha256"]=install_accepted(build,capture,stock,length,followup=True)
    if followup_router:
        if not followup_ffn:
            raise ValueError("Next draft router requires FFN input")
        from prefill_chain_router import install_accepted
        extra["followup_router_file"],extra["followup_router_sha256"]=install_accepted(build,capture,stock,length,followup=True)
    if followup_ffn:
        if not followup_output:
            raise ValueError("Next draft FFN requires attention output")
        from prefill_chain_residual import install_accepted
        extra["followup_ffn_file"],extra["followup_ffn_sha256"]=install_accepted(build,capture,stock,length,followup=True)
    if followup_output:
        if not followup_score:
            raise ValueError("Next draft attention output requires causal scores")
        from prefill_target_score import install_followup_output
        extra["followup_output_file"],extra["followup_output_sha256"]=install_followup_output(build,capture,stock,length)
    if followup_score:
        if not followup_exchange:
            raise ValueError("Next draft causal scoring requires the gathered query")
        from prefill_target_score import install_draft_score
        extra["followup_score_file"],extra["followup_score_sha256"]=install_draft_score(build,capture,stock,length,followup=True)
    if followup_exchange:
        if not followup_prepared:
            raise ValueError("Next draft query exchange requires prepared queries")
        extra["followup_exchange"] = True
    if followup_prepared:
        if not followup_projection:
            raise ValueError("Followup preparation requires the next draft projection")
        from prefill_accepted_prepared import install_followup_prepared
        extra["followup_prepared_file"], extra["followup_prepared_sha256"] = install_followup_prepared(build,capture,stock,length)
    if followup_projection:
        if not accepted_head:
            raise ValueError("The next draft projection requires the live selected proposal")
        from prefill_chain_projection import install_followup
        extra["followup_projection_file"], extra["followup_projection_sha256"] = install_followup(build,capture,stock,length)
    if accepted_head:
        if not accepted_final_mixer:
            raise ValueError("The post-acceptance head requires the four-row final mixer")
        from prefill_draft_head import install_accepted
        extra["accepted_head_file"], extra["accepted_head_sha256"] = install_accepted(build,capture,stock,length)
    if accepted_final_mixer:
        if not accepted_expert_residual:
            raise ValueError("Four-row final mixer requires the post-expert residual")
        from prefill_final_mixer import install_accepted
        extra["accepted_final_mixer_file"], extra["accepted_final_mixer_sha256"] = install_accepted(build,capture,stock,length)
    if accepted_expert_residual:
        if not accepted_experts:
            raise ValueError("Four-row expert reduction requires the rank-local expert partials")
        from prefill_chain_residual import install_accepted_experts
        extra["accepted_expert_residual_file"],extra["accepted_expert_residual_sha256"] = install_accepted_experts(build,capture,stock,length)
    if accepted_experts:
        if not accepted_router:
            raise ValueError("Four-row draft experts require the fused router")
        from prefill_chain_experts import install_accepted
        extra["accepted_experts_file"], extra["accepted_experts_sha256"] = install_accepted(build, capture, stock, length)
    if accepted_router:
        if not accepted_ffn:
            raise ValueError("Four-row draft routing requires the FFN mixer")
        from prefill_chain_router import install_accepted
        extra["accepted_router_file"],extra["accepted_router_sha256"]=install_accepted(build,capture,stock,length)
    if accepted_ffn:
        if not accepted_residual:
            raise ValueError("Four-row draft FFN requires the attention residual")
        from prefill_chain_residual import install_accepted
        extra["accepted_ffn_file"],extra["accepted_ffn_sha256"]=install_accepted(build,capture,stock,length,ffn=True)
    if accepted_residual:
        if not accepted_output:
            raise ValueError("Four-row draft reduction requires the output projection")
        from prefill_chain_residual import install_accepted
        extra["accepted_residual_file"],extra["accepted_residual_sha256"]=install_accepted(build,capture,stock,length)
    if accepted_output:
        if not accepted_score:
            raise ValueError("Four-row draft output requires the causal scores")
        from prefill_target_score import install_draft_output
        extra["accepted_output_file"],extra["accepted_output_sha256"]=install_draft_output(build,capture,stock,length)
    if accepted_score:
        if not accepted_exchange:
            raise ValueError("Four-row draft scoring requires all four gathered queries")
        from prefill_target_score import install_draft_score
        extra["accepted_score_file"],extra["accepted_score_sha256"]=install_draft_score(build,capture,stock,length)
    if accepted_exchange:
        extra["accepted_exchange"]=True
    if accepted_prepared:
        from prefill_accepted_prepared import install as install_prepared_rows
        extra["accepted_prepared_file"],extra["accepted_prepared_sha256"]=install_prepared_rows(build,capture,stock,extra)
    return dict(file=str(path.resolve()),sha256=hashlib.sha256(packed).hexdigest(),
                source=stock["environment"],stock_manifest_sha256=hashlib.sha256(receipt).hexdigest(),**extra)


def _references(path, digest, fields, required_bit):
    blob = Path(path).read_bytes()
    if not blob or hashlib.sha256(blob).hexdigest() != digest:
        raise ValueError("Corrupt staged projection or mixer sample reference")
    view = memoryview(blob)
    header = struct.Struct("<4I" if required_bit else "<3I")
    offset = 0
    while offset < len(blob):
        if len(blob)-offset < header.size:
            raise ValueError("Short staged sample header")
        case, rank, pos, *mask_word = header.unpack_from(blob, offset)
        offset += header.size
        mask = mask_word[0] if required_bit else (1 << len(fields))-1
        if required_bit and (mask >> len(fields) or (mask & required_bit)!=required_bit):
            raise ValueError("Invalid sample output mask")
        for bit, (depth, field, _, item, width) in enumerate(fields):
            if not mask & (1 << bit):
                continue
            size = item*width
            if offset+size > len(blob):
                raise ValueError("Short staged sample payload")
            yield (case,pos,depth,rank,1,size),field,item,view[offset:offset+size]
            offset += size


def references(config):
    fc = _references(config["file"],config["sha256"],FIELDS,0)
    for key,prior in (("next_accept_file","next_trunk_file"),("next_trunk_file","next_layer3_file"),("next_layer3_file","next_output_file"),("next_output_file","next_score_file"),("next_score_file","next_sparse_file"),("next_sparse_file","next_prefix_file"),("next_prefix_file","next_ple_file"),("next_ple_file","next_layer0_file"),("next_layer0_file","next_dn_file")):
        if key in config and prior not in config:
            raise ValueError(f"{key} requires {prior}")
    if "next_dn_file" in config and "next_window_file" not in config:
        raise ValueError("Missing second target inputs for DeltaNet")
    if "next_window_file" in config and "last_proposal_file" not in config:
        raise ValueError("Missing last proposal for the next target window")
    if "last_proposal_file" in config and "followup_head_file" not in config:
        raise ValueError("Missing second proposal for final draft call")
    if "followup_head_file" in config and "followup_final_mixer_file" not in config:
        raise ValueError("Missing final mixer input for following vocabulary head")
    if "followup_final_mixer_file" in config and "followup_expert_residual_file" not in config:
        raise ValueError("Missing following residual for final mixer")
    if "followup_expert_residual_file" in config and "followup_experts_file" not in config:
        raise ValueError("Missing expert partials for following draft reduction")
    if "followup_experts_file" in config and "followup_router_file" not in config:
        raise ValueError("Missing router jobs for following draft experts")
    if "followup_router_file" in config and "followup_ffn_file" not in config:
        raise ValueError("Missing FFN input for following draft router")
    if "followup_ffn_file" in config and "followup_output_file" not in config:
        raise ValueError("Missing attention projection for next draft FFN")
    if "followup_output_file" in config and "followup_score_file" not in config:
        raise ValueError("Missing score partials for the next draft output")
    if "followup_score_file" in config and not config.get("followup_exchange"):
        raise ValueError("Missing gathered query for next draft score")
    if config.get("followup_exchange") and "followup_prepared_file" not in config:
        raise ValueError("Next draft query exchange requires prepared queries")
    if "followup_prepared_file" in config and "followup_projection_file" not in config:
        raise ValueError("Missing following projection for draft preparation")
    if "followup_projection_file" in config and "accepted_head_file" not in config:
        raise ValueError("Next draft projection samples require a selected proposal")
    if "accepted_head_file" in config and "accepted_final_mixer_file" not in config:
        raise ValueError("The post-acceptance head requires the final mixer references")
    if "accepted_final_mixer_file" in config and "accepted_expert_residual_file" not in config:
        raise ValueError("Four-row final mixer requires post-expert residual references")
    if "accepted_expert_residual_file" in config and "accepted_experts_file" not in config:
        raise ValueError("Four-row expert reduction references require the DN32 partials")
    if "accepted_experts_file" in config and "accepted_router_file" not in config:
        raise ValueError("Four-row draft expert references require the fused router")
    if "accepted_router_file" in config and "accepted_ffn_file" not in config:
        raise ValueError("Four-row draft router references require the FFN mixer")
    if "accepted_ffn_file" in config and "accepted_residual_file" not in config:
        raise ValueError("Four-row draft FFN references require the attention residual")
    if "accepted_residual_file" in config and "accepted_output_file" not in config:
        raise ValueError("Draft attention reduction requires the four output partials")
    if "accepted_output_file" in config and "accepted_score_file" not in config:
        raise ValueError("Draft attention output requires its causal scores")
    if "accepted_score_file" in config and not config.get("accepted_exchange"):
        raise ValueError("Four-row draft score reference requires gathered queries")
    if config.get("accepted_exchange") and "accepted_prepared_file" not in config:
        raise ValueError("Four-row query exchange requires prepared queries")
    if "accepted_prepared_file" in config and "accepted_attention_file" not in config:
        raise ValueError("Four-row draft preparation requires the live QKV projection")
    if "accepted_attention_file" in config and "accepted_projection_file" not in config:
        raise ValueError("Four-row draft attention requires the post-acceptance FC reference")
    if "accepted_projection_file" in config and "opening_accept_file" not in config:
        raise ValueError("The draft projection requires an acceptance reference")
    if "opening_accept_file" in config and "target_trunk_file" not in config:
        raise ValueError("Opening acceptance requires target trunk references")
    if "target_trunk_file" in config and not ("trunk_history_file" in config and "target_layer3_file" in config):
        raise ValueError("Full target trunk requires live layer three and all sparse index slots")
    if "trunk_history_file" in config and "target_history_file" not in config:
        raise ValueError("Trunk history requires the sparse prefill index kernels")
    if "target_layer3_file" in config and "target_output_file" not in config:
        raise ValueError("Layer three requires attention output references")
    if "target_output_file" in config and "target_score_file" not in config:
        raise ValueError("Target attention output requires score references")
    if "target_score_file" in config and not config.get("target_sparse_exchange"):
        raise ValueError("Causal target scores require the four gathered query rows")
    if config.get("target_sparse_exchange") and "target_sparse_prepare_file" not in config:
        raise ValueError("Target query exchange requires prepared target heads")
    if "target_sparse_prepare_file" in config and not ("target_sparse_projection_file" in config and "target_history_file" in config):
        raise ValueError("Target sparse preparation requires projection and retained index references")
    if "target_sparse_projection_file" in config and "target_prefix_file" not in config:
        raise ValueError("Target sparse projection requires the live layer-two output")
    if "target_history_file" in config and "target_prefix_file" not in config:
        raise ValueError("Sparse prefill history requires the target prefix")
    if "target_prefix_file" in config and "target_ple_file" not in config:
        raise ValueError("Target prefix requires the layer-one PLE residual")
    if "target_ple_file" in config and "target_layer0_file" not in config:
        raise ValueError("Target PLE requires the layer-zero exit residual")
    if "target_layer0_file" in config and "target_dn_file" not in config:
        raise ValueError("Layer zero requires DeltaNet output partials")
    if "target_dn_file" in config and "target_rows_file" not in config:
        raise ValueError("First target DeltaNet requires live target rows")
    if "target_rows_file" in config and "opening_windows" not in config:
        raise ValueError("Target input rows require the live target window")
    if "opening_windows" in config and not config.get("second_chain_draft_head"):
        raise ValueError("The target window requires the three-proposal head")
    if config.get("second_chain_draft_head") and not (config.get("second_chain_final_mixer") and "chain_draft_head_file" in config):
        raise ValueError("The third proposal requires the second final mixer and balanced head")
    if config.get("second_chain_final_mixer") and not (config.get("second_chain_experts") and "chain_final_mixer_file" in config and "chain_carry_file" in config):
        raise ValueError("The second final mixer requires the expert outputs, carry and mixer references")
    if config.get("second_chain_experts") and not (config.get("second_chain_router") and "chain_experts_file" in config and "chain_expert_residual_file" in config):
        raise ValueError("Second draft experts require the second router, expert outputs and expert residual references")
    if config.get("second_chain_router") and not (config.get("second_chain_ffn") and "chain_router_file" in config):
        raise ValueError("Second draft router requires second-row FFN and router references")
    if config.get("second_chain_ffn") and not (config.get("second_chain_residual") and "chain_ffn_file" in config):
        raise ValueError("Second draft FFN mixer requires second-row residual and mixer references")
    if config.get("second_chain_residual") and not (config.get("second_chain_output") and "chain_residual_file" in config):
        raise ValueError("Second draft residual requires second-row output and residual references")
    if config.get("second_chain_output") and not (config.get("second_chain_combine") and "chain_output_file" in config):
        raise ValueError("Second draft output projection requires the second combine and the output references")
    if config.get("second_chain_combine") and not (config.get("second_chain_score") and "chain_combine_file" in config):
        raise ValueError("Second draft combine requires four scored partials and the combine reference")
    if config.get("second_chain_score") and not (config.get("second_chain_exchange") and "chain_score_file" in config):
        raise ValueError("Second draft score requires second query exchange and first draft score")
    if config.get("second_chain_exchange") and not (config.get("chain_exchange") and "second_prepared_file" in config):
        raise ValueError("Second query exchange requires second-row preparation and the first exchange")
    if "second_prepared_file" in config and not (config.get("second_chain_heads") and "chain_prepared_file" in config):
        raise ValueError("Second cache append requires the first append and second chained projections")
    if config.get("second_chain_heads") and "chain_draft_head_file" not in config:
        raise ValueError("Second chained row requires the first chained draft head")
    if "chain_draft_head_file" in config and "chain_final_mixer_file" not in config:
        raise ValueError("Chained draft head requires the final activation")
    if "chain_final_mixer_file" in config and "chain_carry_file" not in config:
        raise ValueError("Chained final mixer requires the copied expert residual")
    if "chain_carry_file" in config and "chain_expert_residual_file" not in config:
        raise ValueError("Chained carry requires the flushed expert residual")
    if "chain_expert_residual_file" in config and "chain_experts_file" not in config:
        raise ValueError("Chained expert reduction requires the live DN32 partials")
    if "chain_experts_file" in config and "chain_router_file" not in config:
        raise ValueError("Chained experts require the live short-row router")
    if "chain_router_file" in config and "chain_ffn_file" not in config:
        raise ValueError("Chained router requires the live FFN activation")
    if "chain_ffn_file" in config and "chain_residual_file" not in config:
        raise ValueError("Chained FFN mixer requires the updated attention residual")
    if "chain_residual_file" in config and "chain_output_file" not in config:
        raise ValueError("Chained reduction requires all projected partials")
    if "chain_output_file" in config and "chain_combine_file" not in config:
        raise ValueError("Chained W8 output requires a combined row")
    if "chain_combine_file" in config and "chain_score_file" not in config:
        raise ValueError("Chained attention combine requires active score partials")
    if "chain_score_file" in config and not config.get("chain_exchange"):
        raise ValueError("Chained score requires the gathered query row")
    if config.get("chain_exchange") and "chain_prepared_file" not in config:
        raise ValueError("Chained query exchange requires prepared producer queries")
    if "chain_prepared_file" in config and not {"chain_heads_file","cache_file"}<=config.keys():
        raise ValueError("Chained preparation requires QKV and the committed cache prefix")
    if "chain_heads_file" in config and "chain_mixer_file" not in config:
        raise ValueError("Chained QKV and index require the preceding mixer")
    if "chain_mixer_file" in config and "chain_projection_file" not in config:
        raise ValueError("Chained attention mixer requires the first chained projection")
    if "chain_projection_file" in config and "draft_head_file" not in config:
        raise ValueError("Chained draft projection requires the live balanced head")
    if "draft_head_file" in config and "final_mixer_file" not in config:
        raise ValueError("Balanced draft head requires the final mixer")
    if "final_mixer_file" in config and "draft_carry_file" not in config:
        raise ValueError("Final mixer requires the replicated draft carry")
    if "draft_carry_file" in config and "expert_residual_file" not in config:
        raise ValueError("Draft carry requires the post-expert residual")
    if "expert_residual_file" in config and not config.get("expert_down"):
        raise ValueError("Expert residual replay requires all rank partials")
    if config.get("expert_down") and ("expert_jobs_file" not in config or not config.get("expert_gate")):
        raise ValueError("Draft expert partials require routed gate/up activations")
    if "expert_jobs_file" in config and "expert_quant_file" not in config:
        raise ValueError("Draft expert jobs require quantized expert inputs")
    if "expert_quant_file" in config and "router_file" not in config:
        raise ValueError("Draft expert quantization requires routing")
    if "router_file" in config and "ffn_mixer_file" not in config:
        raise ValueError("Draft routing requires the FFN mixer outputs")
    if "ffn_mixer_file" in config and "attention_residual_file" not in config:
        raise ValueError("Draft FFN verification requires the post-attention residual")
    if "attention_residual_file" in config and "attention_projection_file" not in config:
        raise ValueError("Draft residual verification requires rank projections")
    if "attention_projection_file" in config and "attention_combine_file" not in config:
        raise ValueError("Attention projection requires combined attention")
    if "attention_combine_file" in config and "partial_file" not in config:
        raise ValueError("Combined attention requires score partials")
    if "partial_file" in config and "query_file" not in config:
        raise ValueError("TC2 partial verification requires query receive verification")
    if "query_file" in config and "prepared_file" not in config:
        raise ValueError("Query receive verification requires prepared heads")
    if "cache_file" in config and "prepared_file" not in config:
        raise ValueError("Prefill cache verification requires prepared heads")
    if "prepared_file" in config and "index_file" not in config:
        raise ValueError("Prepared head references require index references")
    if "index_file" in config and "qkv_file" not in config:
        raise ValueError("Draft index references require QKV references")
    if "qkv_file" in config and "qsa_file" not in config:
        raise ValueError("Draft QKV references require attention input references")
    if "mixer_file" not in config:
        if "qsa_file" in config:
            raise ValueError("Attention input references require mixer references")
        yield from fc
        return
    mixer = _references(config["mixer_file"],config["mixer_sha256"],MIXER_FIELDS,2)

    def order(sample):
        case,pos,depth,rank,_,_ = sample[0]
        if depth==283:
            return (case,config["ffn_length"],2,58,rank,pos,depth)
        if depth in (281,282):
            return (case,config["ffn_length"],2,56+(depth==282),rank,pos,depth)
        if 278 <= depth <= 280:
            return (case,config["ffn_length"],2,55,rank,pos,depth)
        if depth in (276,277):
            return (case,config["ffn_length"],2,54,rank,pos,depth)
        if depth in (274,275):
            return (case,config["ffn_length"],2,52+(depth==275),rank,pos,depth)
        if 269 <= depth <= 273:
            return (case,config["ffn_length"],2,51,rank,pos,depth)
        if depth == 268:
            return (case,config["ffn_length"],2,50,rank,pos,depth)
        if 262 <= depth <= 267:
            return (case,config["ffn_length"],2,48 if depth<=264 else 49,rank,pos,depth)
        if 259 <= depth <= 261:
            return (case,config["ffn_length"],2,47,rank,pos,depth)
        if 256 <= depth <= 258:
            return (case,config["ffn_length"],2,45 if depth==256 else 46,rank,pos,depth)
        if 249 <= depth <= 255:
            return (case,config["ffn_length"],2,43 if depth<=252 else 44,rank,pos,depth)
        if 245 <= depth <= 248:
            return (case,config["ffn_length"],2,41 if depth==245 else 42,rank,pos,depth)
        if 242 <= depth <= 244:
            return (case,config["ffn_length"],2,39 if depth==242 else 40,rank,pos,depth)
        if depth in (240,241):
            return (case,config["ffn_length"],2,38,rank,pos,depth)
        if depth in (238,239):
            return (case,config["ffn_length"],2,37,rank,pos,depth)
        if depth == 237:
            return (case,config["ffn_length"],2,36,rank,pos,depth)
        if 232 <= depth <= 236:
            return (case,config["ffn_length"],2,34 if depth<=233 else 35,rank,pos,depth)
        if 230 <= depth <= 231:
            return (case,config["ffn_length"],2,33,rank,pos,depth)
        if depth == 229:
            return (case,config["ffn_length"],2,32,rank,pos,depth)
        if depth == 228:
            return (case,config["ffn_length"],2,31,rank,pos,depth)
        if 222 <= depth <= 227:
            return (case,config["ffn_length"],2,30,rank,pos,depth)
        if 214 <= depth <= 221:
            return (case,config["ffn_length"],2,28 if depth<=217 else 29,rank,pos,depth)
        if 210 <= depth <= 213:
            return (case,config["ffn_length"],2,26 if depth==210 else 27,rank,pos,depth)
        if depth in (207,208,209):
            return (case,config["ffn_length"],2,25,rank,pos,depth)
        if depth in (205,206):
            return (case,config["ffn_length"],2,24,rank,pos,depth)
        if depth in (203,204):
            return (case,config["ffn_length"],2,23,rank,pos,depth)
        if depth==202:
            return (case,config["ffn_length"],2,22,rank,pos,depth)
        if 199<=depth<=201:
            return (case,config["ffn_length"],2,21,rank,pos,depth)
        if depth in (197,198):
            return (case,config["ffn_length"],2,20,rank,pos,depth)
        if depth in (195,196):
            return (case,config["ffn_length"],2,19,rank,pos,depth)
        if depth==194:
            return (case,config["ffn_length"],2,18,rank,pos,depth)
        if depth==193:
            return (case,config["ffn_length"],2,17,rank,pos,depth)
        if 184<=depth<=192:
            return (case,config["ffn_length"],2,16,rank,pos,depth)
        if 180<=depth<=183:
            return (case,config["ffn_length"],2,15,rank,pos,depth)
        if depth==179:
            return (case,config["ffn_length"],2,14,rank,pos,depth)
        if depth==178:
            return (case,config["ffn_length"],2,13,rank,pos,depth)
        if depth in (176,177):
            return (case,config["ffn_length"],2,11+(depth==177),rank,pos,depth)
        if 165<=depth<=175:
            # The guest samples the later index slots immediately after layer
            # three’s ring and pool on this rank, before advancing the rank.
            return (case,config["ffn_length"],2,5,rank,pos,depth)
        if 135<=depth<=164:
            return (case,config["ffn_length"],2,(depth>135)+(depth>=138)+(depth>=143)+(depth>=146)+(depth>=150)+(depth>=153)+(depth>=158)+(depth>=159)+(depth>=160)+(depth>=162),rank,pos,depth)
        if depth>=73:
            return (case,config["ffn_length"],depth>=96 and pos>config["ffn_length"],(depth>=76)+(depth>=81)+(depth>=82)+(depth>=84)+(depth>=88)+(depth>=89)+(depth>=91)+(depth>=92)+(depth>=94)+(depth>=96)+(depth>=105)+(depth>=108)+(depth>=110)+(depth>=113)+(depth>=114)+(depth>=115)+(depth>=116)+(depth>=117)+(depth>=119)+(depth>=122)+(depth>=123)+(depth>=125)+(depth>=127)+(depth>=128)+(depth>=130)+(depth>=132),rank,pos,depth)
        return (case,pos//512,depth>=58,depth>=60,depth>=61,depth>=62,depth>=64,depth>=65,depth>=69,depth>=70,depth>=71,depth>=72,rank,depth>=55,pos,depth)

    streams = [fc,mixer]
    if "qsa_file" in config:
        streams.append(_references(config["qsa_file"],config["qsa_sha256"],QSA_FIELDS,1))
    if "qkv_file" in config:
        streams.append(_references(config["qkv_file"],config["qkv_sha256"],QKV_FIELDS,1))
    if "index_file" in config:
        streams.append(_references(config["index_file"],config["index_sha256"],INDEX_FIELDS,1))
    if "prepared_file" in config:
        streams.append(_references(config["prepared_file"],config["prepared_sha256"],PREPARED_FIELDS,3))
    if "cache_file" in config:
        from prefill_cache_reference import cache_references
        streams.append(cache_references(config))
    if "query_file" in config:
        from prefill_query_exchange import references as query_references
        streams.append(query_references(config))
    if "partial_file" in config:
        from prefill_attention_partials import references as partial_references
        streams.append(partial_references(config))
    if "attention_combine_file" in config:
        from prefill_attention_combine import references as combine_references
        streams.append(combine_references(config))
    if "attention_projection_file" in config:
        from prefill_attention_combine import projection_references
        streams.append(projection_references(config))
    if "attention_residual_file" in config:
        from prefill_attention_residual import references as residual_references
        streams.append(residual_references(config))
    if "ffn_mixer_file" in config:
        from prefill_ffn_replay import references as ffn_references
        streams.append(ffn_references(config))
    if "router_file" in config:
        from prefill_router_replay import references as route_references
        streams.append(route_references(config))
    if "expert_quant_file" in config:
        from prefill_expert_quant import references as quant_references
        streams.append(quant_references(config))
    if "expert_jobs_file" in config:
        from prefill_expert_jobs import references as job_references
        streams.append(job_references(config))
    if "expert_residual_file" in config:
        from prefill_expert_reduce import references as expert_residual_references
        streams.append(expert_residual_references(config))
    if "draft_carry_file" in config:
        from prefill_draft_carry import references as carry_references
        streams.append(carry_references(config))
    if "final_mixer_file" in config:
        from prefill_final_mixer import references as mixer_final_references
        streams.append(mixer_final_references(config))
    if "draft_head_file" in config:
        from prefill_draft_head import references as head_references
        streams.append(head_references(config))
    if "chain_projection_file" in config:
        from prefill_chain_projection import references as chain_references
        streams.append(chain_references(config))
    if "chain_mixer_file" in config:
        from prefill_chain_mixer import references as chain_mixer_references
        streams.append(chain_mixer_references(config))
    if "chain_heads_file" in config:
        from prefill_chain_mixer import head_references
        streams.append(head_references(config))
    if "chain_prepared_file" in config:
        from prefill_chain_prepared import references as prepared_chain_references
        streams.append(prepared_chain_references(config))
        if "second_prepared_file" in config:
            streams.append(prepared_chain_references(config,second=True))
    if config.get("chain_exchange"):
        from prefill_chain_prepared import exchange_references
        streams.append(exchange_references(config))
        if config.get("second_chain_exchange"):
            streams.append(exchange_references(config,second=True))
    if "chain_score_file" in config:
        from prefill_chain_score import references as score_references
        streams.append(score_references(config))
    if "chain_combine_file" in config:
        from prefill_chain_combine import references as combine_references
        streams.append(combine_references(config))
    if "chain_output_file" in config:
        from prefill_chain_output import references as output_references
        streams.append(output_references(config))
    if "chain_residual_file" in config:
        from prefill_chain_residual import references as residual_references
        streams.append(residual_references(config))
    if "chain_ffn_file" in config:
        from prefill_chain_mixer import ffn_references as chained_ffn_references
        streams.append(chained_ffn_references(config))
    if "chain_router_file" in config:
        from prefill_chain_router import references as chained_router_references
        streams.append(chained_router_references(config))
    if "chain_experts_file" in config:
        from prefill_chain_experts import references as expert_references
        streams.append(expert_references(config))
    if "chain_expert_residual_file" in config:
        from prefill_chain_residual import expert_references as expert_sum_references
        streams.append(expert_sum_references(config))
    if "chain_carry_file" in config:
        from prefill_chain_carry import references as carry_references
        streams.append(carry_references(config))
    if "chain_final_mixer_file" in config:
        from prefill_chain_final_mixer import references as final_mixer_references
        streams.append(final_mixer_references(config))
    if "chain_draft_head_file" in config:
        from prefill_draft_head import chained_references
        streams.append(chained_references(config))
    if "opening_windows" in config:
        from prefill_draft_head import window_references
        streams.append(window_references(config))
    if "target_rows_file" in config:
        from prefill_draft_head import target_row_references
        streams.append(target_row_references(config))
    if "target_dn_file" in config:
        from prefill_target_dn import references as target_dn_references
        streams.append(target_dn_references(config))
        if "target_layer0_file" in config:
            streams.append(target_dn_references(config,layer0=True))
            if "target_ple_file" in config:
                streams.append(target_dn_references(config,ple=True))
                if "target_prefix_file" in config:
                    streams.append(target_dn_references(config,stage="prefix2"))
                    if "target_history_file" in config:
                        streams.append(target_dn_references(config,stage="index3"))
                    if "target_sparse_projection_file" in config:
                        streams.append(target_dn_references(config,stage="qsa3"))
                        if "target_sparse_prepare_file" in config:
                            from prefill_target_sparse_prepare import references as prepared_references
                            streams.append(prepared_references(config))
                            if config.get("target_sparse_exchange"):
                                from prefill_target_sparse_prepare import gathered_references
                                streams.append(gathered_references(config))
                                if "target_score_file" in config:
                                    from prefill_target_score import references as score_references
                                    streams.append(score_references(config))
                                    if "target_output_file" in config:
                                        from prefill_target_score import output_references
                                        streams.append(output_references(config))
    if "target_layer3_file" in config:
        streams.append(target_dn_references(config,stage="layer3"))
    if "trunk_history_file" in config:
        streams.append(target_dn_references(config,stage="trunk_index"))
    if "target_trunk_file" in config:
        from prefill_target_trunk import references as trunk_references
        streams.append(trunk_references(config))
    if "opening_accept_file" in config:
        from prefill_target_trunk import accept_references
        streams.append(accept_references(config))
    if "accepted_projection_file" in config:
        from prefill_target_trunk import draft_projection_references
        streams.append(draft_projection_references(config))
    if "accepted_attention_file" in config:
        from prefill_target_trunk import draft_attention_references
        streams.append(draft_attention_references(config))
    if "accepted_prepared_file" in config:
        from prefill_accepted_prepared import references as accepted_prepared_references
        streams.append(accepted_prepared_references(config))
    if config.get("accepted_exchange"):
        from prefill_accepted_prepared import gathered_references
        streams.append(gathered_references(config))
    if "accepted_score_file" in config:
        from prefill_target_score import draft_score_references
        streams.append(draft_score_references(config))
    if "accepted_output_file" in config:
        from prefill_target_score import draft_output_references
        streams.append(draft_output_references(config))
    if "accepted_residual_file" in config:
        from prefill_chain_residual import accepted_references
        streams.append(accepted_references(config))
    if "accepted_ffn_file" in config:
        from prefill_chain_residual import accepted_references
        streams.append(accepted_references(config,ffn=True))
    if "accepted_router_file" in config:
        from prefill_chain_router import accepted_references
        streams.append(accepted_references(config))
    if "accepted_experts_file" in config:
        from prefill_chain_experts import accepted_references
        streams.append(accepted_references(config))
    if "accepted_expert_residual_file" in config:
        from prefill_chain_residual import accepted_expert_references
        streams.append(accepted_expert_references(config))
    if "accepted_final_mixer_file" in config:
        from prefill_final_mixer import accepted_references
        streams.append(accepted_references(config))
    if "accepted_head_file" in config:
        from prefill_draft_head import accepted_references
        streams.append(accepted_references(config))
    if "followup_projection_file" in config:
        from prefill_chain_projection import followup_references
        streams.append(followup_references(config))
    if "followup_prepared_file" in config:
        from prefill_accepted_prepared import followup_prepared_references
        streams.append(followup_prepared_references(config))
    if config.get("followup_exchange"):
        from prefill_accepted_prepared import followup_exchange_references
        streams.append(followup_exchange_references(config))
    if "followup_score_file" in config:
        from prefill_target_score import followup_score_references
        streams.append(followup_score_references(config))
    if "followup_output_file" in config:
        from prefill_target_score import followup_output_references
        streams.append(followup_output_references(config))
    if "followup_ffn_file" in config:
        from prefill_chain_residual import accepted_references
        streams.append(accepted_references(config,followup=True))
    if "followup_router_file" in config:
        from prefill_chain_router import followup_references
        streams.append(followup_references(config))
    if "followup_experts_file" in config:
        from prefill_chain_experts import followup_references
        streams.append(followup_references(config))
    if "followup_expert_residual_file" in config:
        from prefill_chain_residual import followup_expert_references
        streams.append(followup_expert_references(config))
    if "followup_final_mixer_file" in config:
        from prefill_final_mixer import followup_references
        streams.append(followup_references(config))
    if "followup_head_file" in config:
        from prefill_draft_head import followup_references
        streams.append(followup_references(config))
    if "last_proposal_file" in config:
        from prefill_draft_head import last_references
        streams.append(last_references(config))
    if "next_window_file" in config:
        from prefill_target_trunk import next_window_references
        streams.append(next_window_references(config))
    if "next_dn_file" in config:
        from prefill_target_dn import references as dn_references
        streams.append(dn_references(config,stage="next_dn0"))
    for key,stage in (("next_layer0_file","next_layer0"),("next_ple_file","next_ple1"),("next_prefix_file","next_prefix2")):
        if key in config:
            streams.append(dn_references(config,stage=stage))
    if "next_sparse_file" in config:
        from prefill_target_sparse_prepare import next_references
        streams.append(next_references(config))
    if "next_score_file" in config:
        from prefill_target_sparse_prepare import gathered_references
        from prefill_target_score import next_score_references
        streams.extend((gathered_references(config,second=True),next_score_references(config)))
    if "next_output_file" in config:
        from prefill_target_score import next_output_references
        streams.append(next_output_references(config))
    if "next_layer3_file" in config:
        streams.append(dn_references(config,stage="next_layer3"))
    if "next_trunk_file" in config:
        streams.append(trunk_references(config,second=True))
    if "next_accept_file" in config:
        streams.append(accept_references(config,second=True))
    yield from heapq.merge(*streams,key=order)


def difference(actual, expected, item):
    if len(actual)!=len(expected):
        raise ValueError("Verification sample has the wrong size")
    if actual==expected:
        return None
    if hasattr(item,"compare"):
        return item.compare(actual,expected)
    byte=next(i for i,(x,y) in enumerate(zip(actual,expected)) if x!=y)
    if not isinstance(item,int):
        return item.describe(byte,actual[byte],expected[byte])
    start=byte-byte%item
    want=int.from_bytes(expected[start:start+item],"little")
    got=int.from_bytes(actual[start:start+item],"little")
    return f"element {start//item}, expected 0x{want:0{2*item}x}, got 0x{got:0{2*item}x}"

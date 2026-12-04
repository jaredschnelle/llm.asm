"""Build the native first batched mixer for the two historical prompt openings."""
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def overlay(src, dest, exclude):
    dest.mkdir()
    for entry in src.iterdir():
        if entry.name not in exclude:
            (dest/entry.name).symlink_to(entry.resolve())


def replace(s, old, new):
    if s.count(old)!=1:
        raise ValueError(old)
    return s.replace(old,new)


def extract(cubin, output, names, header):
    data=cubin.read_bytes()
    off,=struct.unpack_from("<Q",data,40)
    stride,count,st=struct.unpack_from("<HHH",data,58)
    entries=[struct.unpack_from("<IIQQQQIIQQ",data,off+i*stride) for i in range(count)]
    strings=data[entries[st][4]:][:entries[st][5]]
    sections={strings[e[0]:].split(b"\0",1)[0].decode():e for e in entries}
    lines=[]
    for label,part in names.items():
        [name]=[k[6:] for k in sections if k.startswith(".text.") and part in k]
        key=".text."+name
        e=sections[key]
        code_limit = 131072 if label == "gu" else 49152
        if e[5]>code_limit or ".rel"+key in sections or ".rela"+key in sections:
            raise ValueError(f"unsupported code or relocation: {name}")
        (output/f"bp_{label}.sass").write_bytes(data[e[4]:e[4]+e[5]])
        sh=sections.get(".nv.shared."+name)
        lines+=[f"%define BP_{label.upper()}_REGS {e[7]>>24}",f"%define BP_{label.upper()}_SHARED {sh[5] if sh else 0}"]
        k=sections.get(".nv.constant2."+name)
        if k:
            if (label,k[5]) not in (("fx",8),("prep",8),("scan",16),("top",8),("jobs",8),("gu",48)):
                raise ValueError(f"unexpected constant bank: {name}")
            (output/f"bp_{label}_cb2.bin").write_bytes(data[k[4]:k[4]+k[5]])
    (output/header).write_text("\n".join(lines)+"\n")


def write_slot(out, data, capacity):
    if len(data) > capacity:
        raise ValueError("reference exceeds the window stride")
    out.write(data)
    out.write(bytes(capacity-len(data)))


through_layer = None
if sys.argv[-2:-1] == ["--through-layer"]:
    through_layer = int(sys.argv.pop())
    sys.argv.pop()
    if not 3 <= through_layer <= 47:
        raise SystemExit("the trunk contains layers 0 through 47")
sparse_attention = sys.argv[-1:] == ["--sparse-attention"]
if sparse_attention:
    sys.argv.pop()
sparse_prepare = sys.argv[-1:] == ["--sparse-prepare"]
if sparse_prepare:
    sys.argv.pop()
sparse_entry = None
if sys.argv[-2:-1] == ["--sparse-projections"]:
    sparse_entry = Path(sys.argv.pop()).resolve(strict=True)
    sys.argv.pop()
stream_layer = None
if sys.argv[-2:-1] == ["--stream-layer2"]:
    stream_layer = Path(sys.argv.pop()).resolve(strict=True)
    sys.argv.pop()
owner_experts = None
if sys.argv[-2:-1] == ["--layer1-experts"]:
    owner_experts = Path(sys.argv.pop()).resolve(strict=True)
    sys.argv.pop()
owner_mixer = None
if sys.argv[-2:-1] == ["--layer1-ffn"]:
    owner_mixer = Path(sys.argv.pop()).resolve(strict=True)
    sys.argv.pop()
next_deltanet = None
if sys.argv[-2:-1] == ["--layer1-deltanet"]:
    next_deltanet = Path(sys.argv.pop()).resolve(strict=True)
    sys.argv.pop()
ple_schedule = attention = None
if sys.argv[-3:-2] == ["--ple-gpu"]:
    ple_schedule,attention = (Path(p).resolve(strict=True) for p in sys.argv[-2:])
    del sys.argv[-3:]
ple_inputs = None
if sys.argv[-2:-1] == ["--ple-inputs"]:
    ple_inputs = Path(sys.argv.pop()).resolve(strict=True)
    sys.argv.pop()
continuation = None
full_prompts = sys.argv[-2:-1] == ["--full-prompts"]
if ple_inputs and not full_prompts:
    raise SystemExit("--ple-inputs DIRECTORY requires --full-prompts")
if ple_schedule and not ple_inputs:
    raise SystemExit("--ple-gpu SCHEDULE ATTENTION_DIRECTORY follows --ple-inputs DIRECTORY")
if next_deltanet and not ple_schedule:
    raise SystemExit("--layer1-deltanet CAPTURE follows --ple-gpu SCHEDULE ATTENTION_DIRECTORY")
if owner_mixer and not next_deltanet:
    raise SystemExit("--layer1-ffn OWNER_CAPTURE follows --layer1-deltanet CAPTURE")
if owner_experts and not owner_mixer:
    raise SystemExit("--layer1-experts QUALIFIED_REPLAY follows --layer1-ffn OWNER_CAPTURE")
if stream_layer and not owner_experts:
    raise SystemExit("--stream-layer2 CAPTURE follows --layer1-experts QUALIFIED_REPLAY")
if sparse_prepare and not sparse_entry:
    raise SystemExit("--sparse-prepare requires --sparse-projections CAPTURE")
if sparse_attention and not sparse_prepare:
    raise SystemExit("--sparse-attention follows --sparse-prepare")
if through_layer is not None and not sparse_attention:
    raise SystemExit("--through-layer requires --sparse-attention")
if sparse_entry and not stream_layer:
    raise SystemExit("--sparse-projections CAPTURE follows --stream-layer2 CAPTURE")
if full_prompts or sys.argv[-2:-1] == ["--two-chunks"]:
    continuation = Path(sys.argv.pop()).resolve(strict=True)
    sys.argv.pop()
experts = None
if sys.argv[-2:-1] == ["--experts"]:
    experts = json.loads(Path(sys.argv.pop()).read_text())
    sys.argv[-1] = "--router"
if continuation and experts is None:
    raise SystemExit("--two-chunks DIRECTORY follows --experts REPORT")
router = sys.argv[-1] == "--router"
ffn = router or sys.argv[-1] == "--ffn"
if ffn:
    sys.argv.pop()
if len(sys.argv) not in (5,7,8,10,11) or (ffn and len(sys.argv) != 11):
    raise SystemExit("stage_batch_mixer.py GREEDY_STAGE MIXER_CAPTURE PROMPTS FLASH_CUBIN [QUANT_REFERENCE GEMM_CUBIN [GDN_CAPTURE [CHUNK_CUBIN DECODE_VMDK [LAYER_EXIT_CAPTURE [--ffn|--router|--experts REPORT]]]]]")
parent, capture, prompts, cubin=(Path(x).resolve(strict=True) for x in sys.argv[1:5])
quant = len(sys.argv) >= 7
projection = len(sys.argv) >= 8
full = len(sys.argv) >= 10
residual = Path(sys.argv[10]).resolve(strict=True) if len(sys.argv) == 11 else None
here=Path(__file__).resolve().parent
root=Path("/home/jafa/llm/experiments/dhd-uefi-3090")
base=root/"two-card/00-engine/baremetal"
src,fw=parent/"firmware",here/"firmware"
driver=Path("drivers/nvidia_ga10x")
root_files = {"drivers","build"}
if ple_inputs:
    root_files.update(("state.inc","qfn_virtio_experts.inc"))
overlay(src,fw,root_files)
overlay(src/"drivers",fw/"drivers",{"nvidia_ga10x"})
changed = {"ga10x_pair.inc","ga10x_stream_trunk.inc"}
if experts is not None:
    changed.add("ga10x_m2.inc")
overlay(src/driver,fw/driver,changed)
if experts is not None:
    m2 = (src/driver/"ga10x_m2.inc").read_text()
    m2 = replace(m2, "add rax,640*1024*1024", "add rax,960*1024*1024")
    m2 = replace(m2, "mov edx,320                         ; rank scratch", "mov edx,480                         ; rank scratch")
    (fw/driver/"ga10x_m2.inc").write_text(m2)
overlay(src/"build",fw/"build",{"dc_constants.inc"} if full else set())
files=here/"fixture"
files.mkdir()
if through_layer == 47:
    archive = json.loads((prompts/"november-reference.json").read_text())
    first_tokens = []
    for case in ("rank-0", "rank-1"):
        path = prompts/(case+"-output.i32")
        if path.stat().st_size != 512*4 or digest(path) != archive["cases"][case]["output_sha256"]:
            raise ValueError(f"unexpected stock output token stream for {case}")
        first_tokens.append(struct.unpack_from("<i",path.read_bytes())[0])
    (files/"bp_first_tokens.inc").write_text("dd "+",".join(map(str,first_tokens))+"\n")
extract(cubin,files,{"down":"k_hcd_pf2","fx":"k_fx_to_f","mid":"k_hc_mid_pf","up":"k_hcu_pf2"},"bp_kernels.inc")
if quant:
    quant_path, gemm = (Path(x).resolve(strict=True) for x in sys.argv[5:7])
    quant_report = json.loads((quant_path/"quant.json").read_text())
    launch = quant_report["launch"]
    if digest(gemm) != quant_report["cubin"] or "x_to_i8_kernelILi64ELi2" not in launch["symbol"]:
        raise ValueError("wrong quantizer module or launch")
    extract(gemm,files,{"quant":launch["symbol"]},"bq_kernel.inc")
fields=("down.f32","squares.f32","hidden.f16","rinv.f32","inject.f32","x.bf16","xh.f16")
mixer_sources = {0:capture}
if continuation:
    mixer_sources[512] = continuation/"mixer-512"
if full_prompts:
    mixer_sources[1024] = continuation/"mixer-1024"
windows = [(case,off) for case in ("rank-0","rank-1") for off in mixer_sources]
later_gdn = {}
quant_sources = {0:quant_path} if quant else {}
if continuation:
    quant_sources[512] = continuation/"quant-512"
if full_prompts:
    quant_sources[1024] = continuation/"quant-tail"
with (files/"bp_refs.bin").open("xb") as refs, (files/"bp_ids.bin").open("xb") as ids:
    for case,off in windows:
        mixer_dir = mixer_sources[off]
        reports = json.loads((mixer_dir/"opening.json").read_text())
        if reports.get("position",0) != off:
            raise ValueError("opening mixer belongs to another position")
        rep=reports["cases"][case]
        rows = 70 if off == 1024 else 512
        if (rep["rows"],rep["fixed"],rep["up_y"],rep["output_tokens"])!=(rows,True,1,512):
            raise ValueError(f"unexpected capture: {case}")
        tokens=list(map(int,(prompts/(case+".ids")).read_text().split(",")))
        if len(tokens)!=1094 or not all(0<=t<248320 for t in tokens):
            raise ValueError(f"unexpected prompt: {case}")
        write_slot(ids,struct.pack(f"<{rows}i",*tokens[off:off+rows]),512*4)
        for field,row_bytes in zip(fields,(4*336*4,16,640,16,16,5120,5120)):
            path=mixer_dir/case/("r0-"+field)
            if path.stat().st_size != rows*row_bytes or digest(path)!=rep["fields"][field]:
                raise ValueError(path)
            write_slot(refs,path.read_bytes(),512*row_bytes)
        if quant:
            quant_dir = quant_sources[off]
            qreport = json.loads((quant_dir/"quant.json").read_text()) if off else quant_report
            if qreport["cubin"] != quant_report["cubin"] or qreport["launch"] != dict(launch,grid=[rows,1,1]):
                raise ValueError("later chunk uses another quantizer")
            case_ref = qreport["cases"][case]
            if case_ref["input"] != rep["fields"]["x.bf16"]:
                raise ValueError("quantizer input disagrees with mixer")
            for field, size, capacity in (("packed",rows*2560,512*2560),("records",((rows+15)//16)*16*640,512*640)):
                path = quant_dir/case/field
                if path.stat().st_size != size or digest(path) != case_ref["fields"][field]:
                    raise ValueError(path)
                write_slot(refs,path.read_bytes(),capacity)
if projection:
    gdn = Path(sys.argv[7]).resolve(strict=True)
    trace = json.loads((gdn/"deltanet.json").read_text())
    qlaunch, matrix, reduce = trace["launches"][:3]
    if (qlaunch != launch or matrix["grid"] != [82,1,1] or reduce["grid"] != [320,1,1]
            or matrix["dynamic_shared"] != 36048 or reduce["dynamic_shared"] != 0
            or any(op["block"] != [256,1,1] for op in (matrix,reduce))
            or "gemm_i8v_kernel" not in matrix["symbol"] or "sk_reduce_kernel" not in reduce["symbol"]):
        raise ValueError("unexpected projection geometry")
    extract(gemm,files,{"matrix":matrix["symbol"],"reduce":reduce["symbol"]},"bg_kernels.inc")
    if ple_inputs:
        ple = json.loads((ple_inputs/"ple.json").read_text())
        if ple["library_sha256"] != trace["library_sha256"]:
            raise ValueError("PLE and DeltaNet references use different stock libraries")
        with (files/"bp_ple_reference.bin").open("xb") as out:
            for case,off in windows:
                path = ple_inputs/case/f"{off}-ngram.bf16"
                if (path.stat().st_size != min(512,1094-off)*5120
                        or digest(path) != ple["cases"][case][str(off)]["ngram.bf16"]):
                    raise ValueError(path)
                out.write(path.read_bytes())
    with (files/"bg_refs.bin").open("xb") as out:
        for case,off in windows:
            dn_dir = continuation/f"chunk-{off}" if off else gdn
            report = json.loads((dn_dir/"deltanet.json").read_text()) if off else trace
            if off:
                if (report["library_sha256"] != trace["library_sha256"] or (off == 512 and report["launches"] != trace["launches"])
                        or report.get("position",512) != off
                        or report["mixer_sha256"] != digest(mixer_sources[off]/"opening.json")):
                    raise ValueError("incompatible continuation trace")
                later_gdn[off] = (dn_dir,report)
            ranks = report["cases"][case]
            qreport = json.loads((quant_sources[off]/"quant.json").read_text()) if off else quant_report
            rows = 70 if off == 1024 else 512
            if [r["rank"] for r in ranks] != list(range(4)):
                raise ValueError("unexpected projection rank order")
            for rank in ranks:
                path = dn_dir/case/f"r{rank['rank']}-projection.f32"
                fields = rank["fields"]
                if (fields["x.bf16"] != qreport["cases"][case]["input"]
                        or path.stat().st_size != rows*4096*4 or digest(path) != fields["projection.f32"]):
                    raise ValueError(path)
                write_slot(out,path.read_bytes(),512*4096*4)
if full:
    import batch_deltanet_media
    chunk, disk = (Path(x).resolve(strict=True) for x in sys.argv[8:10])
    ops = trace["launches"]
    if len(ops)!=14 or ops[12]!=ops[0]:
        raise ValueError("unexpected DeltaNet schedule")
    # Require the grid, block and dynamic shared-memory settings used below.
    schedule=((2,64,256,0),(48,1,256,0),(10,32,256,0),(10,1,256,0),(12,16,128,0),
              (512,5,128,0),(12,8,256,91136),(12,4,128,73728),(12,512,128,0),
              (512,1,256,0),(160,1,256,36048))
    for op,(gx,gy,threads,shared) in zip(ops[3:],schedule):
        if (op["grid"],op["block"],op["dynamic_shared"])!=([gx,gy,1],[threads,1,1],shared):
            raise ValueError(op)
    extract(cubin,files,{label:ops[i]["symbol"] for label,i in
        (("gate",3),("compact",4),("conv",5),("hist",6),("commit",7),("qk",8),("norm",11))},"bd_flash.inc")
    extract(chunk,files,{"prep":ops[9]["symbol"],"scan":ops[10]["symbol"]},"bd_chunk.inc")
    extract(gemm,files,{"outgemm":ops[13]["symbol"]},"bd_out.inc")
    if full_prompts:
        tail = later_gdn[1024][1]["launches"]
        grids = ((70,1),(48,1),(2,9),(7,1),(10,5),(10,1),(12,16),(70,5),(12,2),(12,4),(12,70),(70,1),(30,1))
        if len(tail)!=len(grids) or tail[1]["symbol"]!=tail[-1]["symbol"] or "gemm_i8v_kernel" not in tail[1]["symbol"]:
            raise ValueError("unexpected tail kernels")
        for i,(op,(gx,gy)) in enumerate(zip(tail,grids)):
            ref = ops[i if i<2 else i+1]
            matrix_op = i in (1,12)
            if (op["grid"] != [gx,gy,1] or op["block"] != ref["block"]
                    or op["dynamic_shared"] != (19152 if matrix_op else ref["dynamic_shared"])
                    or (not matrix_op and op["symbol"] != ref["symbol"])):
                raise ValueError(op)
        extract(gemm,files,{"tail_matrix":tail[1]["symbol"]},"bg_tail.inc")
    if router:
        extract(cubin,files,{"r8":"k_x_to_r8","router":"k_rows_qE","top":"k_topk_rows"},"bt_kernels.inc")
    if experts is not None:
        if (experts.get("row_offset",0) != 0 or experts["cubin_sha256"] != digest(cubin)
                or experts["capture_sha256"] != digest(residual/"layer-exit.json")):
            raise ValueError("expert replay and selected reference differ")
        with (disk.parent/"L00.bin").open("rb") as weights:
            if hashlib.file_digest(weights, "sha256").hexdigest() != experts["group_sha256"]:
                raise ValueError("expert replay used different layer-zero weights")
        counts = []
        for case,off in windows:
            report_name = "experts-tail.json" if off == 1024 else "experts-512.json"
            data = json.loads((continuation/report_name).read_text()) if off else experts
            if (data.get("row_offset",0) != off or any(data[key] != experts[key] for key in ("capture_sha256","group_sha256","cubin_sha256"))):
                raise ValueError("expert reference window mismatch")
            jobs = data["counts"][case]
            if len(jobs) != 4 or not all(0 < n <= 3072 for n in jobs):
                raise ValueError("unexpected replay job counts")
            counts.extend(jobs)
        (files/"bj_counts.bin").write_bytes(struct.pack(f"<{len(counts)}I", *counts))
        if owner_experts:
            extract(cubin,files,{"recast":"k_xh_to_xE"},"bl_recast.inc")
            owner_digest=digest(owner_mixer/"owners.json")
            with (disk.parent/"L01.bin").open("rb") as weights:
                group_digest=hashlib.file_digest(weights,"sha256").hexdigest()
            next_counts=[]
            for case,off in windows:
                replay=json.loads((owner_experts/f"counts-{off}.json").read_text())
                jobs=replay["counts"][case]
                if (replay["row_offset"]!=off or replay["capture_sha256"]!=owner_digest or
                        replay["group_sha256"]!=group_digest or replay["cubin_sha256"]!=experts["cubin_sha256"] or
                        len(jobs)!=4 or not all(0<n<=3072 for n in jobs)):
                    raise ValueError(f"incompatible layer-one expert schedule at {off}")
                next_counts.extend(jobs)
            (files/"lj_counts.bin").write_bytes(struct.pack(f"<{len(next_counts)}I",*next_counts))
        extract(cubin,files,{"jobs":"k_jobs_pfE","xq":"k_xh_to_qILi64E","gu":"k_moe_gu_qILi64ELi1E",
                             "edown":"k_moe_dn_pfILi2E"},"bj_kernels.inc")
    if ple_schedule:
        geometry=json.loads(ple_schedule.read_text())
        if geometry["library_sha256"] != trace["library_sha256"] or set(geometry["windows"])!={"0","512","1024"}:
            raise ValueError("unexpected layer-one reference")
        for pos,launches in geometry["windows"].items():
            short = pos=="1024"
            rows = 70 if short else 512
            key = dict(ops[13] if short else ops[1],grid=[160 if short else 82,1,1],
                       plan=dict(full=160 if short else 640,parts=1,group=8))
            value = dict(ops[13],grid=[40 if short else 160,1,1],plan=dict(full=40 if short else 160,parts=1,group=8))
            quant_op = dict(ops[0],grid=[rows,1,1])
            if (len(launches)!=6 or launches[:4]!=[quant_op,key,quant_op,value] or
                    any(op["grid"]!=grid or op["block"]!=[256,1,1] or op["dynamic_shared"]!=0
                        for op,grid in zip(launches[4:],([4,rows,1],[40,1,1])))):
                raise ValueError(f"unsupported layer-one launch schedule at {pos}")
        extract(cubin,files,{"pl_gate":launches[4]["symbol"],"pl_conv":launches[5]["symbol"]},"bl_kernels.inc")
        for name in ("gate","conv"):
            if digest(files/f"bp_pl_{name}.sass")!=digest(src/f"build/ple_{name}.sass"):
                raise ValueError(f"pinned layer-one {name} kernel differs")
    if sparse_entry:
        extract(cubin,files,{"sindex":"k_rows_gemmILb0ELi32E"},"bp_sparse_kernels.inc")
    if sparse_prepare:
        kernels = files/"sparse_heads.cubin"
        subprocess.run(["/usr/local/cuda/bin/nvcc","-arch=sm_86","-O3","-cubin",
                        str(here/"pack_sparse_heads.cu"),"-o",str(kernels)],check=True)
        extract(kernels,files,{"qpack":"pack_query_heads","qgather":"gather_query_heads"},"bp_qheads.inc")
    if sparse_attention:
        extract(cubin,files,{"qxlocal":"k_qxlocal16E",
                             "xsend":"k_xsend16E","comb":"k_qsa_comb16E"},"bp_sparse_attention.inc")
        extract(here/"staged.cubin",files,{"tc2":"bsa_staged_tc2"},"bp_staged_tc2.inc")
    replay_disk=batch_deltanet_media.build(disk,src/"build/dc_constants.inc",gdn,trace,here,files,fw/"build",residual,ffn,router,experts is not None,later_gdn,(ple_inputs,attention) if ple_schedule else None,next_deltanet,owner_mixer,owner_experts,stream_layer,sparse_entry,sparse_prepare,sparse_attention,through_layer)
for p in files.iterdir():
    (fw/"build"/p.name).symlink_to(p)
pair=(src/driver/"ga10x_pair.inc").read_text()
start=pair.index("    call ga10x_hc_input")
end=pair.index("%endif\n%endif\n%ifdef QFN_PLE",start)
pair=pair[:start]+"    call bp_probe\n    test eax,eax\n    jz .fail\n"+pair[end+len("%endif\n"):]
(fw/driver/"ga10x_pair.inc").write_text(pair)
trunk=(src/driver/"ga10x_stream_trunk.inc").read_text()
(fw/driver/"ga10x_stream_trunk.inc").write_text(trunk+'\n%include "drivers/nvidia_ga10x/ga10x_batch_mixer.inc"\n')
(fw/driver/"ga10x_batch_mixer.inc").symlink_to(here/"ga10x_batch_mixer.inc")
if ple_inputs:
    (fw/driver/"ga10x_batch_ple.inc").symlink_to(here/"ga10x_batch_ple.inc")
    if ple_schedule:
        (fw/driver/"ga10x_batch_ple_gpu.inc").symlink_to(here/"ga10x_batch_ple_gpu.inc")
        if sparse_entry:
            (fw/driver/"ga10x_batch_sparse.inc").symlink_to(here/"ga10x_batch_sparse.inc")
        if sparse_prepare:
            (fw/driver/"ga10x_batch_qheads.inc").symlink_to(here/"ga10x_batch_qheads.inc")
        if sparse_attention:
            (fw/driver/"ga10x_batch_sparse_attention.inc").symlink_to(here/"ga10x_batch_sparse_attention.inc")
    (fw/"state.inc").write_text((src/"state.inc").read_text()+
         "\nreserve_align 16\nbp_ple_rows: resb 2*1094*5120\n")
    vb = (src/"qfn_virtio_experts.inc").read_text()
    (fw/"qfn_virtio_experts.inc").write_text(replace(vb,"    say dc_disk_pass",
        "    say dc_disk_pass\n    call bp_gather_ple\n    test eax,eax\n    jz .fail"))
if full:
    (fw/driver/"ga10x_batch_deltanet.inc").symlink_to(here/"ga10x_batch_deltanet.inc")
if residual:
    (fw/driver/"ga10x_batch_residual.inc").symlink_to(here/"ga10x_batch_residual.inc")
if ffn:
    (fw/driver/"ga10x_batch_ffn.inc").symlink_to(here/"ga10x_batch_ffn.inc")
if router:
    (fw/driver/"ga10x_batch_router.inc").symlink_to(here/"ga10x_batch_router.inc")
if experts is not None:
    (fw/driver/"ga10x_batch_experts.inc").symlink_to(here/"ga10x_batch_experts.inc")
runner=(parent/"pair_3090.py").read_text()
if ple_inputs:
    anchor = '        raise RuntimeError("Dynamic decode disk validation failed")\n'
    runner = replace(runner,anchor,anchor+'''    if dn_conv and guest.expect_exact([b"QFN PLE INPUT PASS both 1094-token prompts, 35008 lookups and 5601280 BF16 words", b"QFN PLE INPUT FAILED", b"QFN EXPERT DISK FAILED", b"m0> "]) != 0:
        raise RuntimeError("Full-prompt PLE gather differs")
''')
start=runner.index("    if qfn and hardware:")
end=runner.index('    if guest.expect_exact([b"m0> ", b"PAIR FAILED"',start)
runner=runner[:start]+'''    if qfn and hardware:
        markers = [f"QFN BATCH prompt={p:016X} rank={r:016X} PASS first 512 live prompt rows and seven stock mixer outputs".encode()
                   for p in range(2) for r in range(4)]
        markers.append(b"QFN BATCH PASS both prompt openings on four ranks")
        for marker in markers:
            if guest.expect_exact([marker,b"QFN BATCH FAILED",*failures]) != 0:
                raise RuntimeError(f"Batched mixer failed before {marker!r}")
'''+runner[end:]
(here/"pair_3090.py").write_text(runner)
if quant:
    runner = replace(runner, "seven stock mixer outputs", "seven stock mixer outputs and checked INT8 input")
    if projection:
        runner = replace(runner, "checked INT8 input", "checked INT8 input and W4A8 projection")
    if full:
        runner = replace(runner, "checked INT8 input and W4A8 projection", "complete stock layer 0 DeltaNet")
    if residual:
        runner = replace(runner, '        markers.append(b"QFN BATCH PASS', '''        ordered = []
        for prompt in range(2):
            ordered.extend(markers[prompt*4:prompt*4+4])
            ordered.extend(f"QFN BATCH REDUCTION prompt={prompt:016X} rank={rank:016X} PASS 512 live four-rank residual rows".encode() for rank in range(4))
        markers = ordered
        markers.append(b"QFN BATCH PASS''')
    if ffn:
        runner = replace(runner,
            '            ordered.extend(f"QFN BATCH REDUCTION prompt={prompt:016X} rank={rank:016X} PASS 512 live four-rank residual rows".encode() for rank in range(4))',
            '''            for rank in range(4):
                ordered.append(f"QFN BATCH REDUCTION prompt={prompt:016X} rank={rank:016X} PASS 512 live four-rank residual rows".encode())
                ordered.append(f"QFN BATCH FFN prompt={prompt:016X} rank={rank:016X} PASS 512 live feed-forward mixer rows".encode())''')
    if router:
        marker = '                ordered.append(f"QFN BATCH FFN prompt={prompt:016X} rank={rank:016X} PASS 512 live feed-forward mixer rows".encode())'
        runner = replace(runner, marker, marker+'\n                ordered.append(f"QFN BATCH ROUTER prompt={prompt:016X} rank={rank:016X} PASS 512 live top-10 expert selections and gates".encode())')
    if experts is not None:
        start = runner.index('                ordered.append(f"QFN BATCH ROUTER')
        end = runner.index('\n',start)
        runner = runner[:end] + '''
                ordered.append(f"QFN BATCH EXPERT prompt={prompt:016X} rank={rank:016X} PASS 512 live routed expert partials".encode())
            ordered.extend(f"QFN BATCH EXIT prompt={prompt:016X} rank={rank:016X} PASS 512 live layer 0 output rows".encode() for rank in range(4))''' + runner[end:]
    if continuation:
        from check_batch_mixer import temporal_markers
        start=runner.index("        markers = [",runner.index("    if qfn and hardware:"))
        end=runner.index("        for marker in markers:",start)
        formatted="        markers = [\n" + "".join("            "+repr(m)+",\n" for m in temporal_markers(full_prompts,bool(ple_schedule),bool(next_deltanet),bool(owner_mixer),bool(owner_experts),bool(stream_layer),bool(sparse_entry),sparse_prepare,sparse_attention,through_layer)) + "        ]\n"
        runner=runner[:start]+formatted+runner[end:]
    (here/"pair_3090.py").write_text(runner)
window=replace((parent/"pair-window.sh").read_text(),"ga10x-greedy.iso","ga10x-batch.iso")
if full:
    window=replace(window,str(disk),str(replay_disk))
(here/"pair-window.sh").write_text(window)
(here/"pair-window.sh").chmod(0o755)
efi=fw/"build/BOOTX64_BATCH.EFI"
env=dict(os.environ,PATH=f"{root}/sysroot/usr/bin:"+os.environ["PATH"],LD_LIBRARY_PATH=str(root/"sysroot/usr/lib/x86_64-linux-gnu"))
defines=("GA10X_PAIR","GA10X_FOUR","GA10X_REDUCTION","GA10X_QFN_W4","QFN_DN_CONV","FAST_DEV")
if quant:
    defines += ("QFN_BATCH_QUANT",)
if projection:
    defines += ("QFN_BATCH_PROJECTION",)
if full:
    defines += ("QFN_BATCH_DELTANET",)
if residual:
    defines += ("QFN_BATCH_RESIDUAL",)
if ffn:
    defines += ("QFN_BATCH_FFN",)
if router:
    defines += ("QFN_BATCH_ROUTER",)
if experts is not None:
    defines += ("QFN_BATCH_EXPERTS",)
if continuation:
    defines += ("QFN_BATCH_TWO_CHUNKS",)
if full_prompts:
    defines += ("QFN_BATCH_FULL_PROMPTS",)
if ple_inputs:
    defines += ("QFN_BATCH_PLE_INPUTS",)
if ple_schedule:
    defines += ("QFN_BATCH_PLE_GPU",)
if next_deltanet:
    defines += ("QFN_BATCH_LAYER1_DN",)
if owner_mixer:
    defines += ("QFN_BATCH_LAYER1_FFN",)
if owner_experts:
    defines += ("QFN_BATCH_LAYER1_EXPERTS",)
if stream_layer:
    defines += ("QFN_BATCH_STREAM",)
if sparse_entry:
    defines += ("QFN_BATCH_SPARSE_ENTRY",)
if sparse_prepare:
    defines += ("QFN_BATCH_SPARSE_PREP",)
if sparse_attention:
    defines += ("QFN_BATCH_SPARSE_ATTN",)
if through_layer is not None:
    defines += ("QFN_BATCH_TRUNK",)
subprocess.run(["nasm","-Wall","-Werror",f"-I{base}/",*(f"-D{x}" for x in defines),"-f","bin","loader.asm","-o",efi],
               cwd=fw,env=env,check=True)
gsp=Path("/lib/firmware/nvidia/610.43.02/gsp_ga10x.bin")
mib=(gsp.stat().st_size+efi.stat().st_size+(1<<20)-1)//(1<<20)+12
script=replace((base/"tests/pair_media.sh").read_text(),"truncate -s 112M",f"truncate -s {mib}M")
subprocess.run(["bash","-s","--",gsp,efi,here/"ga10x-batch.iso"],input=script,text=True,cwd=fw,env=env,check=True)

"""Build the draft projection test on top of the verified, read-only draft reader guest."""
import argparse
import ctypes
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import re
import shutil
import subprocess

from build_projection_kernels import section_data
from cache_references import pack_cache, pack_chain_cache
from expert_references import pack_experts, pack_post_expert
from final_mixer_references import pack_final_mixer
from draft_head_references import pack_draft_head
from chain_references import pack_chain, pack_chain_attention
from feedback_cases import pack_cases
from router_references import pack_router
from score_references import pack_residual, pack_scores
from stage_draft_probe import DRIVER, HERE, assemble, once, overlay, write

OUTPUTS = (("embedding-norm.bf16", 5120), ("hidden-norm.bf16", 20480),
           ("embedding-projection.f32", 10240), ("hidden-projection.f32", 40960),
           ("draft-residual.f32", 40960))

# Argument offsets are relative to the SM86 kernel parameter area at CB0+0x160.
KERNELS = (
    ("gemv", "14gemv_w8_kernelE", 40, 4096, ((0,8),(8,8),(16,4),(24,8),(32,4),(40,8),(48,4),(52,4))),
    ("packed", "15gemv_w8p_kernelILi2EE", 52, 8192, ((0,8),(8,8),(16,4),(24,8),(32,8),(40,4),(44,4))),
    ("xpack", "12xpack_kernelE", 16, 0, ((0,8),(8,4),(12,4),(16,4),(20,4),(24,8),(32,1))),
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def kernels(runtime, native, build):
    lib = runtime / "build/libqflash.so"
    with lib.open("rb") as fp:
        if hashlib.file_digest(fp, "sha256").hexdigest() != "32f03d3f29b273acafa904a7473b4c90a0eab4a35d8ed21dc4444b8ddd5a54ae":
            raise ValueError("Unexpected Chevron binary")
    pick = ctypes.CDLL(str(lib))._Z10pick_warpsiib
    pick.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_bool]
    if pick(160, 20, True) != 5:
        raise ValueError("The draft W8 projections require the stock five-warp setting")
    tool = "/usr/local/cuda/bin/cuobjdump"
    subprocess.run([tool, "-xelf", "gemv.sm_86.cubin", lib], cwd=build, check=True, capture_output=True)
    cubin = build / "gemv.sm_86.cubin"
    info = subprocess.check_output([tool, "-elf", cubin], text=True)
    blocks = dict(re.findall(r"^\.nv\.info\.([^\n]+)\n(.*?)(?=^\.|\Z)", info, re.M | re.S))
    hashes = {}
    include = []
    def binary(label, code):
        name = "mp-" + label + ".bin"
        (build/name).write_bytes(code)
        hashes[label] = digest(code)
        include.extend((f'mp_{label}: incbin "build/{name}"', f"mp_{label}_end:"))
    for label, match, regs, shared, args in KERNELS:
        symbol, = [s for s in blocks if match in s]
        params = sorted(tuple(int(x,16) for x in entry) for entry in re.findall(
            r"Ordinal\s*:\s*0x(\w+)\s+Offset\s*:\s*0x(\w+)\s+Size\s*:\s*0x(\w+)",blocks[symbol]))
        usage = subprocess.check_output([tool, "-res-usage", "-fun", symbol, cubin], text=True)
        if params != [(i,*p) for i,p in enumerate(args)] or f"REG:{regs} STACK:0 SHARED:{shared} LOCAL:0 " not in usage:
            raise ValueError(f"Unexpected stock {label} launch ABI")
        binary(label, section_data(cubin, symbol))
    expected = json.loads((HERE / "projection-kernels.json").read_text())
    for label in ("prep","combine"):
        data = (native / (label+".bin")).read_bytes()
        if digest(data) != expected[label]["code_sha256"]:
            raise ValueError(f"Wrong {label} kernel")
        binary(label, data)
    (build/"mp_code.inc").write_text("\n".join(include)+"\n")
    return hashes


def references(source, build):
    refs = ["align 4,db 0", "mp_refs:"]
    bodies = []
    hashes = {}
    for m in range(1, 5):
        for k, (field, width) in enumerate(OUTPUTS):
            if source is None:
                refs.append("    dd 0")
                continue
            raw = (source/f"rows-{m}"/field).read_bytes()
            if len(raw) != m*width:
                raise ValueError(f"Invalid reference length for {field}, {m} rows")
            name = f"mp-ref-{m}-{k}.bin"
            symbol = f"mp_ref_{m}_{k}"
            (build/name).write_bytes(raw)
            hashes[f"rows-{m}/{field}"] = digest(raw)
            refs.append(f"    dd {symbol}-mp_refs")
            bodies.append(f'{symbol}: incbin "build/{name}"')
    (build/"mp_refs.inc").write_text("\n".join(refs + bodies) + "\n")
    return hashes


def attention_references(receipt, projection, build):
    """Store each tensor once and index its reference by rank, row count and field."""
    refs=["align 4,db 0", "ma_refs:"]
    bodies=[]
    hashes={}
    if receipt is not None:
        record=json.loads(receipt.read_bytes())
        if Path(record["stock_reference"]).resolve()!=projection.resolve() or record["logical_ranks"]!=4:
            raise ValueError("Draft attention and input projection must use the same stock capture")
        capture=Path(record["capture"])
    for rank in range(4):
        for m in range(1,5):
            fields=(("mixed","x.bf16",5120),("mixed","xh.f16",5120),("mixed","inject.f32",16),
                    ("attention",f"MTP-r{rank}-qkv.f32",16384),("attention",f"MTP-r{rank}-index.f32",2560))
            for group,name,width in fields:
                if receipt is None:
                    refs.append("    dd 0")
                    continue
                key=f"{group}/rows-{m}/{name}"
                symbol="ma_"+re.sub(r"[^a-zA-Z0-9]","_",key)
                refs.append(f"    dd {symbol}-mp_refs")
                if key in hashes:
                    continue
                raw=(capture/key).read_bytes()
                hashes[key]=digest(raw)
                if len(raw)!=m*width or hashes[key]!=record["output_sha256"][key]:
                    raise ValueError(f"Invalid stock draft reference {key}")
                (build/(symbol+".bin")).write_bytes(raw)
                bodies.append(f'{symbol}: incbin "build/{symbol}.bin"')
    (build/"ma_refs.inc").write_text("\n".join(refs+bodies)+"\n")
    return hashes


def install_runner(source, output, hardware, attention=False, cache=False, scores=False, residual=False, router=False, experts=False, post_expert=False, final_mixer=False, head=False, chain=False, chain_attention=False, chain_cache=False):
    runner = source.read_text()
    # Keep the established QEMU/VFIO arguments and restore checks in the calling service.
    runner = once(runner, "from hold_guest import", f"import sys\nsys.path.append({str(source.resolve().parent)!r})\nfrom hold_guest import")
    start = '                from verify_guest import verify\n                verify(guest,Path(tmp),args.log,Path(__file__).with_name("verification.json"))'
    extra = ", scores=True" if scores else ""
    if residual:
        extra += ", residual=True"
    if router:
        extra += ", router=True"
    if experts:
        extra += ", experts=True"
    if post_expert:
        extra += ", post_expert=True"
    if final_mixer:
        extra += ", final_mixer=True"
    if head:
        extra += ", head=True"
    if chain:
        extra += ", chain=True"
    if chain_attention:
        extra += ", chain_attention=True"
    if chain_cache:
        extra += ", chain_cache=True"
    runner = once(runner, start, f"                from projection_boot import verify_projection\n                verify_projection(guest, attention={attention}, cache={cache}{extra})")
    if not hardware:
        runner = once(runner, "    devices = []", '    if args.gpus:\n        parser.error("Build with stock projection references before a physical run")\n    devices = []')
    runner = once(runner, "    if ple or dn_conv:", """    if dn_conv and guest.expect_exact([b"QFN MTP EMBEDDINGS PASS 4 resident rows", b"QFN MTP EMBEDDINGS FAILED", *failures]) != 0:
        raise RuntimeError("Resident embedding verification failed")
    if ple or dn_conv:""")
    (output/"pair_3090.py").write_text(runner)
    shutil.copyfile(HERE/"projection_boot.py",output/"projection_boot.py")


def install_window(output, media, receipt):
    media = media.resolve(strict=True)
    verified = json.loads((HERE/"media-verification.json").read_text())
    if digest(media.read_bytes()) != verified["descriptor_sha256"]:
        raise ValueError("Unexpected draft disk descriptor")
    if (media.parent/"draft_media.inc").read_bytes() != (output/"firmware/build/draft_media.inc").read_bytes():
        raise ValueError("Draft media differs from the guest layout")
    (output/"draft.vmdk").symlink_to(media)
    (output/"draft-weights.bin").symlink_to(media.with_name("draft-weights.bin"))
    (output/"projection-build.json").write_text(json.dumps(receipt, indent=2) + "\n")
    paths = ("draft-projection.iso", "draft.vmdk", "pair_3090.py", "projection_boot.py", "projection-build.json")
    hashes = []
    for name in paths:
        with (output/name).open("rb") as src:
            hashes.append(f"{hashlib.file_digest(src, 'sha256').hexdigest()}  {name}")
    hashes.append(f"{verified['logical_suffix_sha256']}  draft-weights.bin")
    (output/"projection-files.sha256").write_text("\n".join(hashes) + "\n")
    shutil.copyfile(HERE/"projection-window.sh", output/"pair-window.sh")


def stage(parent, runtime, native, inputs, output, reference, runner, media=None, attention=False, attention_receipt=None, cache=False, cache_receipt=None, scores=False, output_receipt=None, residual=False, residual_receipt=None, router=False, router_receipt=None, experts=False, expert_receipt=None, post_expert=False, post_receipt=None, final_mixer=False, final_receipt=None, head=False, head_receipt=None, chain=False, chain_receipt=None, chain_attention=False, chain_attention_receipt=None, chain_cache=False, chain_cache_receipt=None):
    output.mkdir()
    fw = output / "firmware"
    overlay(parent/"firmware", fw, {"drivers","build"})
    overlay(parent/"firmware/drivers", fw/"drivers", {"nvidia_ga10x"})
    overlay(parent/"firmware"/DRIVER, fw/DRIVER)
    build = fw/"build"
    overlay(parent/"firmware/build", build, {"BOOTX64_BATCH.EFI"})
    hashes = kernels(runtime, native, build)
    expected = json.loads((HERE/"projection-inputs.json").read_text())["files"]
    for source, filename in (("target-residual.f32","mp-target.f32"),("embedding.bf16","mp-embedding.bf16"),("tokens.i32","mp-tokens.i32")):
        data = (inputs/source).read_bytes()
        if digest(data) != expected[source]["sha256"]:
            raise ValueError(f"Unexpected fixture {source}")
        (build/filename).write_bytes(data)
    reference_hashes = references(reference, build)
    for name in ("projection_guest.inc", "embedding_rows.inc", "projection_ops.inc"):
        shutil.copyfile(HERE/name,fw/name)
    pair = fw/DRIVER/"ga10x_pair.inc"
    src = once(pair.read_text(),"    call bp_probe\n", "    call mtp_projection_test\n")
    # vb_init runs before the GPU branch saves the original GS base on the stack.
    src = once(src, "    call vb_init\n    test eax,eax\n    jz .fail", """    call vb_init
    test eax,eax
    jnz .projection_disk_ready
    say pair_fail
    ret
.projection_disk_ready:
    call mp_check_embeddings
    test eax,eax
    jnz .projection_embeddings_ready
    say pair_fail
    ret
.projection_embeddings_ready:""")
    if attention:
        if (reference is None) != (attention_receipt is None):
            raise ValueError("Physical draft attention requires both stock reference captures")
        known = json.loads((HERE/"attention-guest-check.json").read_text())["verified_stock_kernel_sha256"]
        for filename, expected_hash in known.items():
            if digest((build/filename).read_bytes()) != expected_hash:
                raise ValueError(f"Draft attention kernel differs from pinned Chevron code: {filename}")
        attention_hashes = attention_references(attention_receipt, reference, build)
        shutil.copyfile(HERE/"attention_guest.inc",fw/"attention_guest.inc")
        src = "%define MP_ATTENTION 1\n"+src
    if cache:
        if not attention or (reference is None)!=(cache_receipt is None):
            raise ValueError("Cache mode requires the matching attention mode and stock cache receipt")
        cache_info=pack_cache(build,cache_receipt,attention_receipt)
        shutil.copyfile(HERE/"cache_guest.inc",fw/"cache_guest.inc")
        src="%define MP_CACHE 1\n"+src
    if scores:
        if not cache or (reference is None)!=(output_receipt is None):
            raise ValueError("Score mode requires cache mode and matching stock output references")
        score_info=pack_scores(build,output_receipt,cache_receipt,attention_receipt)
        shutil.copyfile(HERE/"score_guest.inc",fw/"score_guest.inc")
        src="%define MP_SCORES 1\n"+src
    if residual:
        if not scores or (reference is None)!=(residual_receipt is None):
            raise ValueError("Residual mode requires a matching draft score capture")
        residual_info=pack_residual(build,residual_receipt,output_receipt,attention_receipt)
        shutil.copyfile(HERE/"residual_guest.inc",fw/"residual_guest.inc")
        src="%define MP_RESIDUAL 1\n"+src
    if router:
        if not residual or (reference is None)!=(router_receipt is None):
            raise ValueError("Router mode requires matching stock residual and router captures")
        router_info = pack_router(build, router_receipt, residual_receipt)
        shutil.copyfile(HERE/"router_guest.inc",fw/"router_guest.inc")
        src="%define MP_ROUTER 1\n"+src
    if experts:
        if not router or (reference is None)!=(expert_receipt is None):
            raise ValueError("Expert mode requires matching stock routing and expert captures")
        expert_info=pack_experts(build,expert_receipt,router_receipt,residual_receipt)
        shutil.copyfile(HERE/"expert_guest.inc",fw/"expert_guest.inc")
        src="%define MP_EXPERTS 1\n"+src
    if post_expert:
        if not experts or (reference is None)!=(post_receipt is None):
            raise ValueError("Post-expert reduction requires matching expert and residual captures")
        post_info=pack_post_expert(build,post_receipt,expert_receipt,residual_receipt)
        with TemporaryDirectory(dir=output) as tmp:
            cubin=Path(tmp)/"flash.sm_86.cubin"
            subprocess.run(["/usr/local/cuda/bin/cuobjdump","-xelf",cubin.name,runtime/"build/libqflash.so"],
                           cwd=tmp,check=True,capture_output=True)
            code=section_data(cubin,"_ZN5flash10k_copy_rowEPfPKfPKii")
            if head:
                pinned=json.loads((HERE/"accept-check.json").read_bytes())["kernels"]
                feedback_kernels = [("accept","_ZN5flash8k_acceptEPKiS1_iPiS2_S2_S2_S2_"),
                           ("draft0","_ZN5flash8k_draft0EPKiS1_Pi")]
                if chain:
                    feedback_kernels.append(("setpos","_ZN5flash8k_setposEPiPKii"))
                for name,symbol in feedback_kernels:
                    kernel=section_data(cubin,symbol)
                    if digest(kernel)!=pinned[name]["sha256"]:
                        raise ValueError(f"Unexpected stock feedback kernel {name}")
                    hashes[name]=digest(kernel)
                    (build/f"mv-{name}.sass").write_bytes(kernel)
        hashes["carry"]=digest(code)
        if hashes["carry"]!="52773662f25d971c8afccd0451f1cec9d376861f8b0d3323a2f8c61853b333d3":
            raise ValueError("Unexpected stock draft carry kernel")
        (build/"mx_copy.sass").write_bytes(code)
        src="%define MP_POST_EXPERT 1\n"+src
    if final_mixer:
        if not post_expert or (reference is None)!=(final_receipt is None):
            raise ValueError("The final mixer requires the matching post-expert residual")
        final_info=pack_final_mixer(build,final_receipt,post_receipt)
        shutil.copyfile(HERE/"final_mixer_guest.inc",fw/"final_mixer_guest.inc")
        src="%define MP_FINAL_MIXER 1\n"+src
    if head:
        if not final_mixer or (reference is None)!=(head_receipt is None):
            raise ValueError("Draft head requires the matching stock final mixer capture")
        head_info=pack_draft_head(build,head_receipt,final_receipt)
        shutil.copyfile(HERE/"draft_head_guest.inc",fw/"draft_head_guest.inc")
        pack_cases(build)
        shutil.copyfile(HERE/"feedback_guest.inc",fw/"feedback_guest.inc")
        src="%define MP_FEEDBACK 1\n%define MP_DRAFT_HEAD 1\n"+src
    if chain:
        if not head or (reference is None)!=(chain_receipt is None):
            raise ValueError("Chained projection requires the corresponding stock draft head")
        chain_info=pack_chain(build,chain_receipt,post_receipt,final_receipt,head_receipt)
        shutil.copyfile(HERE/"chain_projection_guest.inc",fw/"chain_projection_guest.inc")
        src="%define MP_CHAIN 1\n"+src
    if chain_attention:
        if not chain or (reference is None)!=(chain_attention_receipt is None):
            raise ValueError("Chained attention requires the corresponding stock projection")
        chain_attention_info = pack_chain_attention(build,chain_attention_receipt,chain_receipt)
        shutil.copyfile(HERE/"chain_attention_guest.inc",fw/"chain_attention_guest.inc")
        src = "%define MP_CHAIN_ATTN 1\n"+src
    if chain_cache:
        if not chain_attention or (reference is None)!=(chain_cache_receipt is None):
            raise ValueError("Chained cache requires the matching selected-row attention receipt")
        chain_cache_info=pack_chain_cache(build,chain_cache_receipt,attention_receipt,chain_attention_receipt,chain_receipt,cache_receipt)
        shutil.copyfile(HERE/"chain_cache_guest.inc",fw/"chain_cache_guest.inc")
        src="%define MP_CHAIN_CACHE 1\n"+src
    if reference is not None:
        src = once(src, "    say mtp_probe_no_gpu", "    say mp_wrong_devices")
        src = once(src, "    cmp dword [ga102_count],0\n    je .no_gpu", """    cmp dword [ga102_count],GA10X_RANKS
    je .no_gpu
    cmp dword [ga102_count],0
    je .no_gpu""")
    write(pair,src+'\n%include "projection_guest.inc"\n')
    install_runner(runner, output, reference is not None, attention, cache, scores, residual, router, experts, post_expert, final_mixer, head, chain, chain_attention, chain_cache)
    assemble(fw,output/"draft-projection.iso")
    record = dict(kernels=hashes, hardware_compare=reference is not None)
    if attention:
        record["attention_reference_sha256"] = attention_hashes
    if cache:
        record["cache"]=cache_info
    if scores:
        record["scores"]=score_info
    if residual:
        record["residual"]=residual_info
    if router:
        record["router"]=router_info
    if experts:
        record["experts"]=expert_info
    if post_expert:
        record["post_expert"]=post_info
    if final_mixer:
        record["final_mixer"]=final_info
    if head:
        record["draft_head"]=head_info
    if chain:
        record["chained_projection"]=chain_info
    if chain_attention:
        record["chained_attention"]=chain_attention_info
    if chain_cache:
        record["chained_cache"]=chain_cache_info
    if media is not None:
        if not record["hardware_compare"]:
            raise ValueError("The physical window requires a stock GPU capture")
        record["reference_sha256"] = reference_hashes
        record["input_sha256"] = {k: v["sha256"] for k,v in expected.items()}
        install_window(output, media, record)
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reader_guest","runtime","kernels","inputs","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--runner", required=True, type=Path, help="Existing two-boot verifier runner with the selected PCI attachment order")
    parser.add_argument("--reference",type=Path,help="Stock GPU capture from mtp_projection_reference")
    parser.add_argument("--media",type=Path,help="Draft VMDK for a physical run under the DHD handoff service")
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--attention-control",action="store_true",help="Build the draft attention guest for a CPU-only control")
    mode.add_argument("--attention-receipt",type=Path,help="Stock mixer and QKV/index capture receipt for the physical comparison")
    mode.add_argument("--cache-control",action="store_true",help="Build the cache guest for a CPU-only boot")
    mode.add_argument("--score-control",action="store_true",help="Build opening draft score and output check for a CPU-only boot")
    mode.add_argument("--residual-control",action="store_true",help="CPU-only build including the four-rank residual and MLP mixer")
    mode.add_argument("--router-control",action="store_true",help="CPU-only build including the native four-rank expert router")
    mode.add_argument("--expert-control",action="store_true",help="CPU-only build with live draft expert dispatch")
    mode.add_argument("--post-expert-control",action="store_true",help="CPU-only build including the post-expert reduction")
    mode.add_argument("--final-mixer-control",action="store_true",help="CPU-only build including the decode and prefill final draft mixer")
    mode.add_argument("--draft-head-control",action="store_true",help="CPU-only build including the balanced four-rank head")
    mode.add_argument("--chain-control",action="store_true",help="CPU-only build including the selected one-row projection")
    mode.add_argument("--chain-attention-control",action="store_true",help="Build the guest with one-row chained attention checks")
    mode.add_argument("--chain-cache-control",action="store_true",help="Test the opening and selected one-row cache transitions")
    parser.add_argument("--chain-cache-receipt",type=Path,help="Stock chain-cache.json from the matching projection and opening cache")
    parser.add_argument("--chain-attention-receipt",type=Path,help="Stock chain-attention.json for the selected projection")
    parser.add_argument("--chain-receipt",type=Path,help="Stock chain-projection.json linked to the selected carry and head")
    parser.add_argument("--draft-head-receipt",type=Path,help="Stock draft-head.json for the verified final mixer")
    parser.add_argument("--final-mixer-receipt",type=Path,help="Stock final-mixer.json for the verified expert residual")
    parser.add_argument("--post-expert-receipt",type=Path,help="Post-expert residual receipt from the four stock partials")
    parser.add_argument("--expert-receipt",type=Path,help="Stock draft experts.json")
    parser.add_argument("--router-receipt",type=Path,help="Stock draft router.json")
    parser.add_argument("--residual-receipt",type=Path,help="Stock residual.json from the draft FFN mixer capture")
    parser.add_argument("--output-receipt",type=Path,help="Stock draft output.json with sibling scores and output directories")
    parser.add_argument("--cache-receipt",type=Path,help="Verified draft cache capture for the physical guest")
    a = parser.parse_args()
    if a.expert_control and (a.reference or a.expert_receipt):
        parser.error("--expert-control is a CPU-only build")
    if a.expert_receipt and not a.router_receipt:
        parser.error("--expert-receipt requires --router-receipt")
    if a.router_control and (a.reference or a.router_receipt):
        parser.error("--router-control is a CPU-only build")
    if a.router_receipt and not a.residual_receipt:
        parser.error("--router-receipt requires --residual-receipt")
    if a.residual_control and (a.reference or a.residual_receipt):
        parser.error("--residual-control is a CPU-only build")
    if a.residual_receipt and not a.output_receipt:
        parser.error("--residual-receipt requires --output-receipt")
    if a.score_control and (a.reference or a.output_receipt):
        parser.error("--score-control is a CPU-only build")
    if a.output_receipt and not a.cache_receipt:
        parser.error("--output-receipt requires --cache-receipt")
    if a.cache_receipt and not a.attention_receipt:
        parser.error("--cache-receipt requires --attention-receipt")
    if a.cache_control and a.reference:
        parser.error("--cache-control is a CPU-only build")
    if a.attention_receipt and not a.reference:
        parser.error("--attention-receipt requires --reference")
    if a.attention_control and a.reference:
        parser.error("--attention-control is a CPU-only build")
    if a.media and not a.reference:
        parser.error("--media requires --reference")
    chain_cache=a.chain_cache_control or bool(a.chain_cache_receipt)
    if (a.chain_cache_control and a.reference) or (a.chain_cache_receipt and not a.chain_attention_receipt):
        parser.error("Use chained cache control alone or supply the matching chained attention receipt")
    chain_attention=chain_cache or a.chain_attention_control or bool(a.chain_attention_receipt)
    if (a.chain_attention_control and a.reference) or (a.chain_attention_receipt and not a.chain_receipt):
        parser.error("Use chained attention control alone or supply the matching projection receipt")
    chain=chain_attention or a.chain_control or bool(a.chain_receipt)
    if (a.chain_control and a.reference) or (a.chain_receipt and not a.draft_head_receipt):
        parser.error("Use chain control alone or supply the matching draft head receipt")
    head=chain or a.draft_head_control or bool(a.draft_head_receipt)
    if (a.draft_head_control and a.reference) or (a.draft_head_receipt and not a.final_mixer_receipt):
        parser.error("Use draft head control alone or supply its final mixer receipt")
    final_mixer=head or a.final_mixer_control or bool(a.final_mixer_receipt)
    if (a.final_mixer_control and a.reference) or (a.final_mixer_receipt and not a.post_expert_receipt):
        parser.error("Use the final mixer control alone or supply its post-expert receipt")
    post_expert=final_mixer or a.post_expert_control or bool(a.post_expert_receipt)
    if (a.post_expert_control and a.reference) or (a.post_expert_receipt and not a.expert_receipt):
        parser.error("Use post-expert control alone or supply both stock expert receipts")
    experts=post_expert or a.expert_control or bool(a.expert_receipt)
    router=experts or a.router_control or bool(a.router_receipt)
    residual=router or a.residual_control or bool(a.residual_receipt)
    scores=residual or a.score_control or bool(a.output_receipt)
    cache=scores or a.cache_control or bool(a.cache_receipt)
    attention=cache or a.attention_control or bool(a.attention_receipt)
    stage(a.reader_guest.resolve(),a.runtime.resolve(),a.kernels.resolve(),a.inputs.resolve(),a.output.resolve(),
          a.reference,a.runner,a.media,attention,a.attention_receipt,cache,a.cache_receipt,
          scores,a.output_receipt,residual,a.residual_receipt,router,a.router_receipt,experts,a.expert_receipt,post_expert,a.post_expert_receipt,final_mixer,a.final_mixer_receipt,head,a.draft_head_receipt,chain,a.chain_receipt,chain_attention,a.chain_attention_receipt,chain_cache,a.chain_cache_receipt)

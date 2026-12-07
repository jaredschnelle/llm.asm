"""Extend a passing 48-layer image with a byte-for-byte prefill-to-decode state check."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory


NOVEMBER_LIBRARY = Path("/home/jafa/llm/experiments/rank-order-20261103/runtime/build/libqflash.so")


def stock_kernels(library, cubin, pins):
    if hashlib.sha256(library.read_bytes()).hexdigest() != "32f03d3f29b273acafa904a7473b4c90a0eab4a35d8ed21dc4444b8ddd5a54ae":
        raise ValueError("expected the archived Chevron library")
    with TemporaryDirectory() as tmp:
        subprocess.run(["/usr/local/cuda/bin/cuobjdump","-xelf",cubin,library.resolve()],
                       cwd=tmp,check=True,stdout=subprocess.DEVNULL)
        sections=[arg for i,symbol in enumerate(pins) for arg in ("--dump-section",f".text.{symbol}=kernel-{i}.sass")]
        subprocess.run(["objcopy","-I","elf64-little",*sections,cubin,"copy.elf"],
                       cwd=tmp,check=True,capture_output=True)
        result={}
        for i,(symbol,expected) in enumerate(pins.items()):
            code=(Path(tmp)/f"kernel-{i}.sass").read_bytes()
            if hashlib.sha256(code).hexdigest()!=expected:
                raise ValueError(f"Unexpected archived kernel {symbol}")
            result[symbol]=code
    return result


def stock_kernel(library,symbol,expected):
    return stock_kernels(library,"flash.sm_86.cubin",{symbol:expected})[symbol]


def install_decode_down_projection(ops, library, build):
    # November used both STARGATE_MOE_DN32=1 and FLASH_MOE_DN_1W=1.
    symbol = "_ZN5flash11k_moe_dn_32ILi1EEEvPKNS_6MoeJobEPKiPK6__halfPfi"
    code = stock_kernel(library,symbol,"38e581f54b72f10957ccf9585b90e9670fc8916e795f700a5bdc97c564b1fdc4")
    (build/"decode_dn32.sass").write_bytes(code)
    old = "    hc_launch xp_dn,xp_dn_end,48,5120,160,1,256,0x455802"
    ops = replace(ops, old, """    cmp dword [seq_position],1094
    jb .fixture_down
    hc_launch bp_dn32,bp_dn32_end,69,1024,160,1,32,0x455802
    jmp .down_args
.fixture_down:
"""+old)
    args = "    rec_ptr 0x168,RT_NJ\n    rec_ptr 0x170,XP_ACT\n    rec_ptr 0x178,XP_Y"
    start = "    rec_ptr 0x160,RT_JOBS\n"+args
    ops = replace(ops, start, ".down_args:\n"+start)
    return ops+'\nalign 128, db 0\nbp_dn32: incbin "build/decode_dn32.sass"\nbp_dn32_end:\n'


def overlay(source, destination, skip):
    destination.mkdir()
    for item in source.iterdir():
        if item.name not in skip:
            (destination/item.name).symlink_to(item.resolve(strict=True))


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"expected one instance of {old!r}")
    return text.replace(old, new)


def stage(parent, capture, output, decode_prefix=False, decode_row=False, output_tokens=2, archive=None, details=False,
          decode_library=NOVEMBER_LIBRARY):
    if details and not decode_row:
        raise ValueError("intermediate comparisons require --decode-row")
    streams = None
    if output_tokens != 2 or archive is not None:
        if not decode_row or archive is None:
            raise ValueError("extended generation needs --decode-row and --archive")
        from check_decode_stream import reference_streams
        streams = reference_streams(archive, parent/"firmware/build/bp_ids.bin",
                                    json.loads((capture/"manifest.json").read_text()), output_tokens)
    output.mkdir()
    fw = output/"firmware"
    driver = Path("drivers/nvidia_ga10x")
    root = Path("/home/jafa/llm/experiments/dhd-uefi-3090")
    base = root/"two-card/00-engine/baremetal"
    prior = parent/"firmware"
    overlay(prior, fw, {"drivers", "build"})
    overlay(prior/"drivers", fw/"drivers", {"nvidia_ga10x"})
    changed_drivers = {"ga10x_batch_sparse_attention.inc"}
    if decode_row or decode_prefix:
        changed_drivers.add("ga10x_continuation_ops.inc")
    overlay(prior/driver, fw/driver, changed_drivers)
    overlay(prior/"build", fw/"build", {"BOOTX64_BATCH.EFI","dc_constants.inc"})
    attn = (prior/driver/"ga10x_batch_sparse_attention.inc").read_text()
    hook = "    say bsa_first_pass\n"
    checks = ["bp_check_decode_state"]
    if decode_prefix or decode_row:
        checks.append("bp_decode_row" if decode_row else "bp_decode_prefix")
        name = "ga10x_full_decode_row.inc" if decode_row else "ga10x_full_decode_prefix.inc"
        (fw/driver/name).write_bytes(Path(__file__).with_name(name).read_bytes())
        attn += f'\n%include "drivers/nvidia_ga10x/{name}"\n'
        ops_name = "ga10x_continuation_ops.inc"
        ops = install_decode_down_projection((prior/driver/ops_name).read_text(), decode_library, fw/"build")
    if decode_row:
        hook_moe = "    mov r13d,[rbx]\n    mov rsi,OD_PART"
        ops = replace(ops, hook_moe, "    mov r13d,[rbx]\n    cmp byte [bp_row_checking],0\n    je .reduce\n    call bp_verify_decode_mixer\n    test eax,eax\n    jz .failed\n.reduce:\n    mov rsi,OD_PART")
        if details:
            for callee, probe in (("ct_ffn", "bp_check_moe_inputs"), ("ct_expert", "bp_check_moe_output")):
                anchor = f"    call {callee}\n    test eax,eax\n    jz .failed\n"
                ops = replace(ops, anchor, anchor+f"    call {probe}\n")
    if decode_row or decode_prefix:
        (fw/driver/ops_name).write_text(ops)
    attn = replace(attn, hook, hook+"".join(f"    call {fn}\n    test eax,eax\n    jz .failed\n" for fn in checks))
    (fw/driver/"ga10x_batch_sparse_attention.inc").write_text(attn+'\n%include "drivers/nvidia_ga10x/ga10x_full_prompt_state.inc"\n')
    (fw/driver/"ga10x_full_prompt_state.inc").write_bytes(Path(__file__).with_name("ga10x_full_prompt_state.inc").read_bytes())
    descriptor = (parent/"media/deltanet.vmdk").read_text()
    extents = re.findall(r'^RW (\d+) FLAT "([^"]+)" \d+$',descriptor,re.M)
    if len(extents) != sum(line.startswith("RW ") for line in descriptor.splitlines()):
        raise ValueError("unrecognized source disk layout")
    media = output/"media"
    media.mkdir()
    for name in {name for _,name in extents}:
        if Path(name).name != name:
            raise ValueError(f"unexpected extent filename {name}")
        (media/name).symlink_to((parent/"media"/name).resolve(strict=True))
    start = sum(int(n) for n,_ in extents)
    sector = start
    tables = []
    input_tables = []
    manifest = json.loads((capture/"manifest.json").read_text())
    if details:
        pack_intermediates(capture, manifest, fw/"build")
    if manifest["position"] != 1094 or len(set(manifest["ranks"])) != 4:
        raise ValueError("unexpected trace geometry")
    with (media/"decode-state.bin").open("xb") as disk:
        for case in ("rank-0","rank-1"):
            hashes = manifest["cases"][case]["sha256"]
            for rank in range(4):
                tensors = [(0,"embedding.f32",40960), (1,"ngram.bf16",5120), (1,"ple-history.f32",9*40960)]
                for li in range(48):
                    if li%4 != 3:
                        tensors.extend([(li,"history.f32",3*2560*4),(li,"state.f32",12*128*128*4)])
                state_count = len(tensors)
                if decode_prefix or decode_row:
                    tensors.extend((li, "input.bf16", 5120) for li in range(48 if decode_row else 4))
                sectors = []
                for li,field,size in tensors:
                    name = f"l{li}-r{rank}-{field}"
                    data = (capture/case/name).read_bytes()
                    if len(data)!=size or size%512 or hashlib.sha256(data).hexdigest()!=hashes[name]:
                        raise ValueError(f"{case}/{name}: invalid reference")
                    sectors.append(sector)
                    sector += size//512
                    disk.write(data)
                tables.append("dd "+",".join(map(str,sectors[:state_count])))
                if decode_prefix or decode_row:
                    input_tables.append("dd "+",".join(map(str,sectors[state_count:])))
    if decode_prefix or decode_row:
        (fw/"build/full_prefix_sectors.inc").write_text("\n".join(input_tables)+"\n")
    if decode_row:
        ids = [manifest["cases"][case]["next_token"] for case in ("rank-0", "rank-1")]
        (fw/"build/full_decode_ids.inc").write_text("dd "+",".join(map(str,ids))+"\n")
    (fw/"build/full_prompt_sectors.inc").write_text("\n".join(tables)+"\n")
    (media/"deltanet.vmdk").write_text(replace(descriptor,"ddb.adapterType",f'RW {sector-start} FLAT "decode-state.bin" 0\nddb.adapterType'))
    constants = (prior/"build/dc_constants.inc").read_text()
    (fw/"build/dc_constants.inc").write_text(replace(constants,f"%define DC_CAPACITY {start}\n",f"%define DC_CAPACITY {sector}\n"))
    opts = "GA10X_PAIR GA10X_FOUR GA10X_REDUCTION GA10X_QFN_W4 QFN_DN_CONV FAST_DEV".split()
    if streams:
        opts.append(f"QFN_STREAM_OUTPUTS={output_tokens}")
    if details:
        opts.append("QFN_ROW_DETAILS")
        name = "ga10x_decode_intermediates.inc"
        (fw/driver/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    opts += ["QFN_BATCH_"+s for s in "QUANT PROJECTION DELTANET RESIDUAL FFN ROUTER EXPERTS TWO_CHUNKS FULL_PROMPTS PLE_INPUTS PLE_GPU LAYER1_DN LAYER1_FFN LAYER1_EXPERTS STREAM SPARSE_ENTRY SPARSE_PREP SPARSE_ATTN TRUNK".split()]
    env = dict(os.environ,PATH=f"{root}/sysroot/usr/bin:"+os.environ["PATH"],LD_LIBRARY_PATH=str(root/"sysroot/usr/lib/x86_64-linux-gnu"))
    efi = fw/"build/BOOTX64_BATCH.EFI"
    subprocess.run(["nasm","-Wall","-Werror",f"-I{base}/",*("-D"+x for x in opts),"-f","bin","loader.asm","-o",efi],cwd=fw,env=env,check=True)
    gsp = Path("/lib/firmware/nvidia/610.43.02/gsp_ga10x.bin")
    mib = (gsp.stat().st_size+efi.stat().st_size+1048575)//1048576+12
    build = replace((base/"tests/pair_media.sh").read_text(),"truncate -s 112M",f"truncate -s {mib}M")
    iso = output/"ga10x-batch.iso"
    subprocess.run(["bash","-s","--",gsp,efi,iso],input=build,text=True,cwd=fw,env=env,check=True)
    reload_dir = output/"reload"
    reload_dir.mkdir()
    (reload_dir/iso.name).symlink_to(iso)
    runner = (parent/"reload/pair_3090.py").read_text()
    if streams:
        anchor = '                raise RuntimeError(f"Batched mixer failed before {marker!r}")'
        runner = replace(runner, anchor, anchor+"\n            expect_continuation(guest, marker, failures)")
        runner = replace(runner, "from hold_guest import await_image",
                         "from hold_guest import await_image\nfrom check_decode_stream import expect_continuation")
        (reload_dir/"stream-expected.json").write_text(json.dumps(streams)+"\n")
    (reload_dir/"pair_3090.py").write_text(runner)
    (reload_dir/"hold_guest.py").write_bytes((parent/"reload/hold_guest.py").read_bytes())
    window = replace((parent/"reload/pair-window.sh").read_text(),str(parent/"media/deltanet.vmdk"),str(media/"deltanet.vmdk"))
    if decode_prefix or decode_row:
        row_checker = "check_decode_row.py" if decode_row else "check_decode_prefix.py"
        checkers = ["check_batch_mixer.py", "check_full_prompt_state.py", row_checker]
        if streams:
            row_checker = "check_decode_stream.py"
            checkers.append(row_checker)
        for checker in checkers:
            (reload_dir/checker).write_bytes(Path(__file__).with_name(checker).read_bytes())
        result = '    printf \'%s\\n\' "$last" > "$session/attempt-$attempt.exit"'
        window = replace(window, result, f'    if [[ $last == 0 ]]; then python3 "$control/{row_checker}" "$log" || last=$?; fi\n'+result)
    (reload_dir/"pair-window.sh").write_text(window)
    (reload_dir/"pair-window.sh").chmod(0o755)


def pack_intermediates(capture, manifest, build):
    fields = (("att-residual.f32",40960), ("att-inject.f32",16), ("att-input.f16",5120),
              ("att-part.f32",10240), ("moe-residual.f32",40960), ("moe-inject.f32",16),
              ("moe-input.bf16",5120), ("moe-part.f32",10240))
    offsets = []
    stride = 0
    for _, size in fields:
        offsets.append(f"dd {stride}, {size}")
        stride += size
    (build/"row_probe_fields.inc").write_text("\n".join(offsets)+f"\nrow_probe_stride equ {stride}\n")
    with (build/"row-intermediates.bin").open("xb") as output:
        for case in ("rank-0","rank-1"):
            hashes = manifest["cases"][case]["sha256"]
            for layer in range(7):
                for rank in range(4):
                    for field, size in fields:
                        name = f"l{layer}-r{rank}-{field}"
                        data = (capture/case/name).read_bytes()
                        if len(data) != size or hashlib.sha256(data).hexdigest() != hashes[name]:
                            raise ValueError(f"{case}/{name}: invalid intermediate")
                        output.write(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--decode-prefix", action="store_true", help="execute the first self-fed row through the layer-three mixer")
    mode.add_argument("--decode-row", action="store_true", help="execute the first self-fed row through the distributed vocabulary head")
    parser.add_argument("--output-tokens", type=int, help="predictions per prompt, including the prefill prediction (smoke 1, full 2)")
    parser.add_argument("--resident-experts", action="store_true",
                        help="require preloaded rank-local VRAM for every target and draft expert dispatch")
    parser.add_argument("--resident-ple", action="store_true",
                        help="read dynamic PLE rows from a complete read-only host-RAM table")
    parser.add_argument("--smoke", action="store_true", help="run a 64-token prefix of each prompt through all 48 layers")
    parser.add_argument("--logits-reference", type=Path, help="capture_logits.py output directory, required for final-logit verification")
    parser.add_argument("--exhaustive", action="store_true", help="use the legacy intermediate-tensor verifier")
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--rtol", type=float, default=1e-5)
    parser.add_argument("--archive", type=Path, help="verified November fixtures for 3–512 outputs")
    parser.add_argument("--compare-intermediates", action="store_true", help="compare FP32 residuals, rank partials and mixer inputs in layers 0–6")
    parser.add_argument("--decode-library", type=Path, default=NOVEMBER_LIBRARY, help="archived Chevron library containing the SM86 one-warp expert down-projection")
    for field in ("parent","capture","output"):
        parser.add_argument(field,type=lambda value: Path(value).resolve())
    parser.add_argument("--mtp-prefill-inputs", nargs=2, type=Path, metavar=("NORM_WEIGHTS","PROJECTION_BUILD"))
    parser.add_argument("--mtp-prefill-fc", action="store_true", help="run the uniform W8A8 draft FC control on each prefill window")
    parser.add_argument("--mtp-projection-reference",type=Path,help="compare sparse FC rows against a validated stock capture (staging requires NumPy)")
    parser.add_argument("--mtp-prefill-expert-quant",action="store_true",help="verify the draft expert input before and after in-place INT8 quantization")
    parser.add_argument("--mtp-prefill-expert-jobs",action="store_true",help="verify the draft expert descriptors and token/weight lists after quantization")
    parser.add_argument("--mtp-prefill-expert-weights",action="store_true",help="load the draft expert groups and check both ends of each rank in VRAM")
    parser.add_argument("--mtp-prefill-expert-gate",action="store_true",help="execute the draft gate/up projection and check the last activation row and its guard")
    parser.add_argument("--mtp-prefill-chain-prepared",action="store_true",help="verify prepared chained query and KV heads and the persistent cache after one append")
    parser.add_argument("--mtp-prefill-chain-exchange",action="store_true",help="replicate the first chained FP32 query row across all four ranks and compare each receiver")
    parser.add_argument("--mtp-prefill-chain-score",type=Path,metavar="KERNEL_DIR",help="verify the first chained dense attention score on all ranks")
    parser.add_argument("--mtp-prefill-target-layer0", action="store_true", help="complete layer zero on the live four-row target window")
    parser.add_argument("--mtp-prefill-target-ple", action="store_true", help="apply layer-one n-gram injection to the four live target rows")
    parser.add_argument("--mtp-prefill-next-layer0", action="store_true",
                        help="Reduce and run the routed layer-zero experts on the second target opening")
    parser.add_argument("--mtp-prefill-repetitions", choices=(1,4), type=int, default=1,
                        help="For matched timing, repeat prefill four times per prompt and decode on the fourth pass")
    parser.add_argument("--mtp-prefill-reply-tokens", type=int, default=512, metavar="N",
                        help="Stop each matched speculative reply after 16–512 token IDs, including the prefill seed")
    parser.add_argument("--mtp-prefill-reply-timing", action=argparse.BooleanOptionalAction,
                        help="Time full archived replies using final logits and tokens (default). "
                             "Disable to check intermediate tensors at the first two openings.")
    parser.add_argument("--mtp-prefill-reply-archive", type=Path, metavar="DIR",
                        help="Check matched speculative replies against the full 512-token archives")
    parser.add_argument("--mtp-prefill-accepted-stream", action="store_true",
                        help="Publish the committed reply prefix from two live four-rank acceptances")
    parser.add_argument("--mtp-prefill-next-accept", action="store_true",
                        help="Apply the stock acceptance kernel to the second target opening")
    parser.add_argument("--mtp-prefill-next-trunk", action="store_true",
                        help="Finish the second four-row target opening and compare its logits and token IDs")
    parser.add_argument("--mtp-prefill-next-layer3", action="store_true",
                        help="Reduce the second opening's attention and run the routed layer-three experts")
    parser.add_argument("--mtp-prefill-next-output", action="store_true",
                        help="Combine second-opening scores and project the four attention rows on each rank")
    parser.add_argument("--mtp-prefill-next-score", action="store_true",
                        help="Gather second-opening query heads and compute causal scores at the accepted position")
    parser.add_argument("--mtp-prefill-next-sparse", action="store_true",
                        help="Project and prepare second-opening sparse heads in the retained layer-three cache")
    parser.add_argument("--mtp-prefill-next-prefix", action="store_true",
                        help="Advance DeltaNet and expert layers one and two on the second target window")
    parser.add_argument("--mtp-prefill-next-ple", action="store_true",
                        help="Commit the accepted PLE history and inject the second window's n-gram rows")
    parser.add_argument("--mtp-prefill-next-deltanet", action="store_true",
                        help="Advance layer-zero DeltaNet on the second live target window")
    parser.add_argument("--mtp-prefill-next-window", action="store_true",
                        help="Assemble the next target window and load its four live input rows")
    parser.add_argument("--mtp-prefill-last-proposal", action="store_true",
                        help="Compute the third draft proposal before the next target window")
    parser.add_argument("--mtp-prefill-followup-head", action="store_true",
                        help="Select the second proposal and retain both token IDs on every rank")
    parser.add_argument("--mtp-prefill-followup-final-mixer", action="store_true",
                   help="Copy the first following draft residual and mix its vocabulary-head input")
    parser.add_argument("--mtp-prefill-followup-expert-residual", action="store_true",
                   help="Reduce the first following draft token's four expert partials and update its residual")
    parser.add_argument("--mtp-prefill-followup-experts", action="store_true",
                   help="Run the selected W4 experts for the first following draft token")
    parser.add_argument("--mtp-prefill-followup-router", action="store_true",
                   help="Route the first following draft token and verify the expert jobs on each rank")
    parser.add_argument("--mtp-prefill-followup-ffn", action="store_true",
                   help="Reduce the following draft attention output and run its FFN input mixer")
    parser.add_argument("--mtp-prefill-followup-output", action="store_true",
                   help="Combine live score partials and project the next draft token on each rank")
    parser.add_argument("--mtp-prefill-followup-score", action="store_true",
                   help="Score the gathered live proposal against the causal draft cache")
    parser.add_argument("--mtp-prefill-followup-exchange", action="store_true",
                   help="Gather the first live post-acceptance query on every rank")
    parser.add_argument("--mtp-prefill-followup-prepared", action="store_true",
                   help="prepare the live one-row draft queries and verify the updated owner KV slot")
    parser.add_argument("--mtp-prefill-followup-projection", action="store_true",
                   help="project the selected token and carry through the next draft attention inputs")
    parser.add_argument("--mtp-prefill-accepted-head", action="store_true",
                   help="run the balanced four-row vocabulary head and select the next draft token")
    parser.add_argument("--mtp-prefill-accepted-final-mixer", action="store_true",
                        help="select the accepted draft carry and mix the four post-expert rows for the head")
    parser.add_argument("--mtp-prefill-accepted-expert-residual", action="store_true",
                        help="reduce the four DN32 partials and compare the complete post-expert residual")
    parser.add_argument("--mtp-prefill-accepted-experts", action="store_true",
                        help="verify four-row post-acceptance expert gate and down projections")
    parser.add_argument("--mtp-prefill-accepted-router", action="store_true",
                        help="Route the four post-acceptance FFN rows into rank-local expert jobs")
    parser.add_argument("--mtp-prefill-accepted-ffn", action="store_true",
                        help="Run the draft FFN mixer on all four post-acceptance rows")
    parser.add_argument("--mtp-prefill-accepted-residual", action="store_true",
                      help="Reduce the four-row draft projections and verify the residual entering the FFN")
    parser.add_argument("--mtp-prefill-accepted-output", action="store_true",
                      help="Combine the four draft score shards and project the four gated rows")
    parser.add_argument("--mtp-prefill-accepted-score", action="store_true",
                      help="Score the four post-acceptance query rows against the retained draft KV shards")
    parser.add_argument("--mtp-prefill-accepted-exchange", action="store_true",
                      help="Gather all four post-acceptance query rows on every draft rank")
    parser.add_argument("--mtp-prefill-accepted-prepared", action="store_true",
                      help="Prepare the four projected draft rows and update their rank-local KV cache")
    parser.add_argument("--mtp-prefill-accepted-attention", action="store_true",
                      help="Run the four-row draft attention mixer and QKV/index projections after acceptance")
    parser.add_argument("--mtp-prefill-accepted-projection", action="store_true",
                      help="Project the four live target rows into the next stock MTP draft block")
    parser.add_argument("--mtp-prefill-target-accept", action="store_true",
                   help="Run Chevron acceptance on four live target IDs and the three proposed tokens.")
    parser.add_argument("--mtp-prefill-target-trunk", action="store_true",
                        help="Run the first four-row target opening through layer 47 and the sharded vocabulary head")
    parser.add_argument("--mtp-prefill-target-trunk-history", action="store_true",
                        help="Retain each later sparse layer’s index ring and rank-owned pool in its prefill slot")
    parser.add_argument("--mtp-prefill-target-layer3", action="store_true",
                        help="finish layer three on the four live target rows")
    parser.add_argument("--mtp-prefill-target-attention-output", action="store_true",
                        help="combine the four target score partials and project the four live attention rows")
    parser.add_argument("--mtp-prefill-target-causal-score", action="store_true",
                        help="score the four gathered target rows against each rank's private KV cache")
    parser.add_argument("--mtp-prefill-target-sparse-exchange", action="store_true",
                        help="gather all 24 query heads for each live target row on every rank")
    parser.add_argument("--mtp-prefill-target-sparse-prepare", action="store_true",
                        help="prepare the four live target rows and update a private copy of the layer-three cache")
    parser.add_argument("--mtp-prefill-target-sparse-projection", action="store_true",
                        help="run the layer-three mixer, QKV and index projections on all four live target rows")
    parser.add_argument("--mtp-prefill-target-index-history",type=Path,metavar="FLASH_CUBIN",
                        help="retain the layer-three prefill ring and pooled keys for the target opening")
    parser.add_argument("--mtp-prefill-target-prefix", action="store_true", help="run target DeltaNet and experts through layer two on all four live rows")
    parser.add_argument("--mtp-prefill-target-deltanet", action="store_true", help="run the first four-row target DeltaNet from the live prefill state")
    parser.add_argument("--mtp-prefill-target-rows", type=Path, metavar="GATHER", help="assemble four live target embedding and n-gram rows and compare against the stock gather")
    parser.add_argument("--mtp-prefill-target-window", action="store_true", help="assemble the first four target tokens from the live prediction and three draft proposals")
    parser.add_argument("--mtp-prefill-second-chain-draft-head", action="store_true", help="run the third proposal head and verify all three resident proposal IDs")
    parser.add_argument("--mtp-prefill-second-chain-final-mixer", action="store_true", help="copy the second post-expert carry and execute the final mixer for the third proposal")
    parser.add_argument("--mtp-prefill-second-chain-experts", action="store_true", help="execute the second draft expert jobs, reduce their outputs and update the residual")
    parser.add_argument("--mtp-prefill-second-chain-router", action="store_true", help="route the second draft FFN activation and verify every rank's expert jobs")
    parser.add_argument("--mtp-prefill-second-chain-ffn", action="store_true", help="run the draft FFN mixer on the updated second-row residual")
    parser.add_argument("--mtp-prefill-second-chain-residual", action="store_true", help="reduce the four second-row attention projections and update the live draft residual")
    parser.add_argument("--mtp-prefill-second-chain-output", action="store_true", help="project the second draft row from each rank’s combined attention heads")
    parser.add_argument("--mtp-prefill-second-chain-combine", action="store_true", help="gather and combine the four score partials for the second draft row")
    parser.add_argument("--mtp-prefill-second-chain-score", action="store_true", help="score the second draft query against both appended cache rows")
    parser.add_argument("--mtp-prefill-second-chain-exchange", action="store_true", help="distribute the second draft query from its four producing ranks and verify every receiver")
    parser.add_argument("--mtp-prefill-second-chain-prepared", action="store_true", help="prepare the second chained row and verify its append against the committed cache")
    parser.add_argument("--mtp-prefill-second-chain-heads",action="store_true",help="continue the live draft ID and carry through the second row QKV and index projections")
    parser.add_argument("--mtp-prefill-chain-draft-head",action="store_true",help="compute and verify the balanced head for the first chained proposal")
    parser.add_argument("--mtp-prefill-chain-final-mixer",action="store_true",help="verify the first chained final mixer before the balanced draft head")
    parser.add_argument("--mtp-prefill-chain-carry",action="store_true",help="copy the post-expert residual into the next draft carry")
    parser.add_argument("--mtp-prefill-chain-expert-residual",action="store_true",help="reduce the four live DN32 partials and apply the chained FFN injection")
    parser.add_argument("--mtp-prefill-chain-experts",type=Path,metavar="MTP_EXPERT_EXTENT",help="verify the one-row W4 gate/up and DN32 rank partial after live routing")
    parser.add_argument("--mtp-prefill-chain-router",action="store_true",help="verify fused routing and rank-local expert jobs from the first chained BF16 row")
    parser.add_argument("--mtp-prefill-chain-ffn",action="store_true",help="verify the first chained BF16 and FP16 MoE activation row and FFN injection")
    parser.add_argument("--mtp-prefill-chain-residual",action="store_true",help="verify the first chained attention sum and consumed residual")
    parser.add_argument("--mtp-prefill-chain-output",action="store_true",help="verify the first chained W8 attention projection on every rank")
    parser.add_argument("--mtp-prefill-chain-combine",action="store_true",help="verify the first chained gated attention output across four ranks")
    parser.add_argument("--mtp-prefill-chain-heads",action="store_true",help="compare the first chained QKV and index projections with stock")
    parser.add_argument("--mtp-prefill-chain-mixer",action="store_true",help="verify the first chained attention mixer against the stock QSA inputs")
    parser.add_argument("--mtp-prefill-chain-projection",type=Path,metavar="MODEL",help="verify the first chained draft projection against stock")
    parser.add_argument("--mtp-prefill-draft-head",type=Path,metavar="GEMV_SASS",help="verify the four balanced draft shards and merged token")
    parser.add_argument("--mtp-prefill-final-mixer",type=Path,metavar="DRAFT_MEDIA",help="run the final single-row mixer and compare its live head input")
    parser.add_argument("--mtp-prefill-draft-carry",action="store_true",help="replicate the final expert row and preserve the draft chain input")
    parser.add_argument("--mtp-prefill-expert-residual",action="store_true",help="reduce the four expert partials and verify the updated residual rows")
    parser.add_argument("--mtp-prefill-expert-down",type=Path,metavar="FLASH_CUBIN",help="execute the observed down path and compare individual rank partials")
    parser.add_argument("--mtp-prefill-router",type=Path,metavar="WEIGHTS",help="verify draft router inputs, logits, expert choices and gates")
    parser.add_argument("--mtp-prefill-ffn-mixer",type=Path,metavar="WEIGHTS",help="verify the draft FFN mixer from the live post-attention residual")
    parser.add_argument("--mtp-verify-attention-residual",action="store_true",help="reduce the four draft projections and verify the updated owner residuals")
    parser.add_argument("--mtp-verify-attention-projection",action="store_true",help="verify rank-local attention output rows before reduction using the draft checkpoint shards")
    parser.add_argument("--mtp-verify-attention-combine",type=Path,metavar="KERNEL_DIR",help="exchange the four ranks’ score partials and verify the gated BF16 attention result")
    parser.add_argument("--mtp-verify-attention-partials",type=Path,nargs=2,metavar=("FP16_SASS","FP32_SASS"),help="score draft prefill chunks and verify rank-local TC2 endpoints")
    parser.add_argument("--mtp-verify-query-receive",type=Path,metavar="KERNEL_DIR",help="exchange the draft query rows and compare received endpoints")
    parser.add_argument("--mtp-verify-prefill-cache",action="store_true",help="compare the completed rank-local K/V and scale planes against the stock capture")
    parser.add_argument("--mtp-prefill-prepare",type=Path,nargs=2,metavar=("KERNEL_DIR","DRAFT_MEDIA"),help="prepare the six owned queries and four K/V heads and update the persistent draft cache")
    parser.add_argument("--mtp-prefill-index",action="store_true",help="add the replicated W16 index projection to --mtp-prefill-qkv and compare sampled outputs")
    parser.add_argument("--mtp-prefill-qkv",type=Path,metavar="WEIGHTS_DIR",help="run captured draft W8A8 QKV projections on gathered inputs and compare sampled outputs")
    parser.add_argument("--mtp-verify-qsa-inputs",action="store_true",help="compare post-gather attention input rows on every rank against the stock trace")
    parser.add_argument("--mtp-gather-xh",action="store_true",help="gather owned draft FP16 rows through guest RAM and recast them on each rank")
    parser.add_argument("--mtp-prefill-mixer",type=Path,metavar="ATTN_WEIGHTS",help="run the observed draft attention mixer after replaying the stock FC tiles")
    parser.add_argument("--mtp-replay-library",type=Path,help="replay the recorded per-rank FC kernels from the archived Chevron library")
    args = parser.parse_args()
    if args.mtp_prefill_reply_tokens != 512 and (
            not 16 <= args.mtp_prefill_reply_tokens <= 512 or not args.mtp_prefill_reply_archive):
        parser.error("A shortened reply requires 16–512 token IDs and --mtp-prefill-reply-archive")
    if args.mtp_prefill_repetitions == 4 and (not args.mtp_prefill_reply_archive or args.mtp_prefill_reply_timing is False):
        parser.error("--mtp-prefill-repetitions 4 requires timed archived replies")
    if args.mtp_prefill_accepted_stream and not args.mtp_prefill_next_accept:
        parser.error("--mtp-prefill-accepted-stream requires --mtp-prefill-next-accept")
    if args.mtp_prefill_next_accept and not args.mtp_prefill_next_trunk:
        parser.error("--mtp-prefill-next-accept requires --mtp-prefill-next-trunk")
    if args.mtp_prefill_next_trunk and not args.mtp_prefill_next_layer3:
        parser.error("--mtp-prefill-next-trunk requires --mtp-prefill-next-layer3")
    if args.mtp_prefill_next_layer3 and not args.mtp_prefill_next_output:
        parser.error("--mtp-prefill-next-layer3 requires --mtp-prefill-next-output")
    if args.mtp_prefill_next_output and not args.mtp_prefill_next_score:
        parser.error("--mtp-prefill-next-output requires --mtp-prefill-next-score")
    if args.mtp_prefill_next_score and not args.mtp_prefill_next_sparse:
        parser.error("--mtp-prefill-next-score requires --mtp-prefill-next-sparse")
    if args.mtp_prefill_next_sparse and not args.mtp_prefill_next_prefix:
        parser.error("--mtp-prefill-next-sparse requires --mtp-prefill-next-prefix")
    if args.mtp_prefill_next_prefix and not args.mtp_prefill_next_ple:
        parser.error("--mtp-prefill-next-prefix requires --mtp-prefill-next-ple")
    if args.mtp_prefill_next_ple and not args.mtp_prefill_next_layer0:
        parser.error("--mtp-prefill-next-ple requires --mtp-prefill-next-layer0")
    if args.mtp_prefill_next_layer0 and not args.mtp_prefill_next_deltanet:
        parser.error("--mtp-prefill-next-layer0 requires --mtp-prefill-next-deltanet")
    if args.mtp_prefill_next_deltanet and not args.mtp_prefill_next_window:
        parser.error("--mtp-prefill-next-deltanet requires --mtp-prefill-next-window")
    if args.mtp_prefill_next_window and not args.mtp_prefill_last_proposal:
        parser.error("--mtp-prefill-next-window requires --mtp-prefill-last-proposal")
    if args.mtp_prefill_last_proposal and not args.mtp_prefill_followup_head:
        parser.error("--mtp-prefill-last-proposal requires --mtp-prefill-followup-head")
    if args.mtp_prefill_followup_head and not args.mtp_prefill_followup_final_mixer:
        parser.error("--mtp-prefill-followup-head requires --mtp-prefill-followup-final-mixer")
    if args.mtp_prefill_followup_final_mixer and not args.mtp_prefill_followup_expert_residual:
        parser.error("--mtp-prefill-followup-final-mixer requires --mtp-prefill-followup-expert-residual")
    if args.mtp_prefill_followup_expert_residual and not args.mtp_prefill_followup_experts:
        parser.error("--mtp-prefill-followup-expert-residual requires --mtp-prefill-followup-experts")
    if args.mtp_prefill_followup_experts and not args.mtp_prefill_followup_router:
        parser.error("--mtp-prefill-followup-experts requires --mtp-prefill-followup-router")
    if args.mtp_prefill_followup_router and not args.mtp_prefill_followup_ffn:
        parser.error("--mtp-prefill-followup-router requires --mtp-prefill-followup-ffn")
    if args.mtp_prefill_followup_ffn and not args.mtp_prefill_followup_output:
        parser.error("--mtp-prefill-followup-ffn requires --mtp-prefill-followup-output")
    if args.mtp_prefill_followup_output and not args.mtp_prefill_followup_score:
        parser.error("--mtp-prefill-followup-output requires --mtp-prefill-followup-score")
    if args.mtp_prefill_followup_score and not args.mtp_prefill_followup_exchange:
        parser.error("--mtp-prefill-followup-score requires --mtp-prefill-followup-exchange")
    if args.mtp_prefill_followup_exchange and not args.mtp_prefill_followup_prepared:
        parser.error("--mtp-prefill-followup-exchange requires --mtp-prefill-followup-prepared")
    if args.mtp_prefill_followup_prepared and not args.mtp_prefill_followup_projection:
        parser.error("--mtp-prefill-followup-prepared requires --mtp-prefill-followup-projection")
    if args.mtp_prefill_followup_projection and not args.mtp_prefill_accepted_head:
        parser.error("--mtp-prefill-followup-projection requires --mtp-prefill-accepted-head")
    if args.mtp_prefill_accepted_head and not args.mtp_prefill_accepted_final_mixer:
        parser.error("--mtp-prefill-accepted-head requires --mtp-prefill-accepted-final-mixer")
    if args.mtp_prefill_accepted_final_mixer and not args.mtp_prefill_accepted_expert_residual:
        parser.error("--mtp-prefill-accepted-final-mixer requires --mtp-prefill-accepted-expert-residual")
    if args.mtp_prefill_accepted_expert_residual and not args.mtp_prefill_accepted_experts:
        parser.error("--mtp-prefill-accepted-expert-residual requires --mtp-prefill-accepted-experts")
    if args.mtp_prefill_accepted_experts and not args.mtp_prefill_accepted_router:
        parser.error("--mtp-prefill-accepted-experts requires --mtp-prefill-accepted-router")
    if args.mtp_prefill_accepted_router and not args.mtp_prefill_accepted_ffn:
        parser.error("--mtp-prefill-accepted-router requires --mtp-prefill-accepted-ffn")
    if args.mtp_prefill_accepted_ffn and not args.mtp_prefill_accepted_residual:
        parser.error("--mtp-prefill-accepted-ffn requires --mtp-prefill-accepted-residual")
    if args.mtp_prefill_accepted_residual and not args.mtp_prefill_accepted_output:
        parser.error("--mtp-prefill-accepted-residual requires --mtp-prefill-accepted-output")
    if args.mtp_prefill_accepted_output and not args.mtp_prefill_accepted_score:
        parser.error("--mtp-prefill-accepted-output requires --mtp-prefill-accepted-score")
    if args.mtp_prefill_accepted_score and not args.mtp_prefill_accepted_exchange:
        parser.error("--mtp-prefill-accepted-score requires --mtp-prefill-accepted-exchange")
    if args.mtp_prefill_accepted_exchange and not args.mtp_prefill_accepted_prepared:
        parser.error("--mtp-prefill-accepted-exchange requires --mtp-prefill-accepted-prepared")
    if args.mtp_prefill_accepted_prepared and not args.mtp_prefill_accepted_attention:
        parser.error("--mtp-prefill-accepted-prepared requires --mtp-prefill-accepted-attention")
    if args.mtp_prefill_accepted_attention and not args.mtp_prefill_accepted_projection:
        parser.error("--mtp-prefill-accepted-attention requires --mtp-prefill-accepted-projection")
    if args.mtp_prefill_accepted_projection and not args.mtp_prefill_target_accept:
        parser.error("--mtp-prefill-accepted-projection requires --mtp-prefill-target-accept")
    if args.mtp_prefill_target_accept and not args.mtp_prefill_target_trunk:
        parser.error("Opening acceptance requires the full target trunk")
    if args.mtp_prefill_target_trunk and not (args.mtp_prefill_target_trunk_history and args.mtp_prefill_target_layer3):
        parser.error("Full target trunk requires live layer three and all sparse index slots")
    if args.mtp_prefill_target_trunk_history and not args.mtp_prefill_target_index_history:
        parser.error("Trunk history requires the sparse prefill index kernels")
    if args.mtp_prefill_target_layer3 and not args.mtp_prefill_target_attention_output:
        parser.error("Layer three requires the live attention output")
    if args.mtp_prefill_target_attention_output and not args.mtp_prefill_target_causal_score:
        parser.error("Target attention output requires live causal scores")
    if args.mtp_prefill_target_causal_score and not args.mtp_prefill_target_sparse_exchange:
        parser.error("Causal target scores require the four gathered query rows")
    if args.mtp_prefill_target_sparse_exchange and not args.mtp_prefill_target_sparse_prepare:
        parser.error("Target query exchange requires prepared target heads")
    if args.mtp_prefill_target_sparse_prepare and not (args.mtp_prefill_target_sparse_projection and args.mtp_prefill_target_index_history):
        parser.error("Target sparse preparation requires projections and live index history")
    if args.mtp_prefill_target_sparse_projection and not args.mtp_prefill_target_prefix:
        parser.error("--mtp-prefill-target-sparse-projection requires the live layer-two output")
    if args.mtp_prefill_target_prefix and not args.mtp_prefill_target_ple:
        parser.error("--mtp-prefill-target-prefix requires layer-one PLE")
    if args.mtp_prefill_target_ple and not args.mtp_prefill_target_layer0:
        parser.error("--mtp-prefill-target-ple requires layer zero")
    if args.mtp_prefill_target_layer0 and not args.mtp_prefill_target_deltanet:
        parser.error("--mtp-prefill-target-layer0 requires the first target DeltaNet")
    if args.mtp_prefill_target_deltanet and not args.mtp_prefill_target_rows:
        parser.error("--mtp-prefill-target-deltanet requires live target rows")
    if args.mtp_prefill_target_rows and not (args.mtp_prefill_target_window and args.mtp_prefill_chain_projection):
        parser.error("--mtp-prefill-target-rows requires the target window and model checkpoint")
    if args.mtp_prefill_target_window and not args.mtp_prefill_second_chain_draft_head:
        parser.error("--mtp-prefill-target-window requires the three-proposal draft head")
    if args.mtp_prefill_second_chain_draft_head and not (args.mtp_prefill_second_chain_final_mixer and args.mtp_prefill_chain_draft_head):
        parser.error("--mtp-prefill-second-chain-draft-head requires the second final mixer and first chained draft head")
    if args.mtp_prefill_second_chain_final_mixer and not (args.mtp_prefill_second_chain_experts and args.mtp_prefill_chain_final_mixer):
        parser.error("--mtp-prefill-second-chain-final-mixer requires the second expert residual and first chained final mixer")
    if args.mtp_prefill_second_chain_experts and not (args.mtp_prefill_second_chain_router and args.mtp_prefill_chain_experts and args.mtp_prefill_chain_expert_residual):
        parser.error("--mtp-prefill-second-chain-experts requires the second router, expert weights and first expert residual")
    if args.mtp_prefill_second_chain_router and not (args.mtp_prefill_second_chain_ffn and args.mtp_prefill_chain_router):
        parser.error("--mtp-prefill-second-chain-router requires second-row FFN and the first fused router")
    if args.mtp_prefill_second_chain_ffn and not (args.mtp_prefill_second_chain_residual and args.mtp_prefill_chain_ffn):
        parser.error("--mtp-prefill-second-chain-ffn requires second-row residual and first-row FFN mixer")
    if args.mtp_prefill_second_chain_residual and not (args.mtp_prefill_second_chain_output and args.mtp_prefill_chain_residual):
        parser.error("--mtp-prefill-second-chain-residual requires second-row output and first-row residual")
    if args.mtp_prefill_second_chain_output and not (args.mtp_prefill_second_chain_combine and args.mtp_prefill_chain_output):
        parser.error("--mtp-prefill-second-chain-output requires second-row combine and first-row output projection")
    if args.mtp_prefill_second_chain_combine and not (args.mtp_prefill_second_chain_score and args.mtp_prefill_chain_combine):
        parser.error("--mtp-prefill-second-chain-combine requires second-row scoring and first-row combine")
    if args.mtp_prefill_second_chain_score and not args.mtp_prefill_second_chain_exchange:
        parser.error("--mtp-prefill-second-chain-score requires --mtp-prefill-second-chain-exchange")
    if args.mtp_prefill_second_chain_exchange and not args.mtp_prefill_second_chain_prepared:
        parser.error("--mtp-prefill-second-chain-exchange requires --mtp-prefill-second-chain-prepared")
    if args.mtp_prefill_second_chain_prepared and not args.mtp_prefill_second_chain_heads:
        parser.error("--mtp-prefill-second-chain-prepared requires --mtp-prefill-second-chain-heads")
    if args.mtp_prefill_second_chain_heads and not args.mtp_prefill_chain_draft_head:
        parser.error("--mtp-prefill-second-chain-heads requires --mtp-prefill-chain-draft-head")
    if args.mtp_prefill_chain_draft_head and not args.mtp_prefill_chain_final_mixer:
        parser.error("--mtp-prefill-chain-draft-head requires --mtp-prefill-chain-final-mixer")
    if args.mtp_prefill_chain_final_mixer and not args.mtp_prefill_chain_carry:
        parser.error("--mtp-prefill-chain-final-mixer requires --mtp-prefill-chain-carry")
    if args.mtp_prefill_chain_carry and not args.mtp_prefill_chain_expert_residual:
        parser.error("--mtp-prefill-chain-carry requires --mtp-prefill-chain-expert-residual")
    if args.mtp_prefill_chain_expert_residual and not args.mtp_prefill_chain_experts:
        parser.error("--mtp-prefill-chain-expert-residual requires --mtp-prefill-chain-experts")
    if args.mtp_prefill_chain_experts and not args.mtp_prefill_chain_router:
        parser.error("--mtp-prefill-chain-experts requires --mtp-prefill-chain-router")
    if args.mtp_prefill_chain_router and not args.mtp_prefill_chain_ffn:
        parser.error("--mtp-prefill-chain-router requires --mtp-prefill-chain-ffn")
    if args.mtp_prefill_chain_ffn and not args.mtp_prefill_chain_residual:
        parser.error("--mtp-prefill-chain-ffn requires --mtp-prefill-chain-residual")
    if args.mtp_prefill_chain_residual and not args.mtp_prefill_chain_output:
        parser.error("--mtp-prefill-chain-residual requires --mtp-prefill-chain-output")
    if args.mtp_prefill_chain_output and not args.mtp_prefill_chain_combine:
        parser.error("--mtp-prefill-chain-output requires --mtp-prefill-chain-combine")
    if args.mtp_prefill_chain_combine and not args.mtp_prefill_chain_score:
        parser.error("--mtp-prefill-chain-combine requires --mtp-prefill-chain-score")
    if args.mtp_prefill_chain_score and not args.mtp_prefill_chain_exchange:
        parser.error("--mtp-prefill-chain-score requires --mtp-prefill-chain-exchange")
    if args.mtp_prefill_chain_exchange and not args.mtp_prefill_chain_prepared:
        parser.error("--mtp-prefill-chain-exchange requires --mtp-prefill-chain-prepared")
    if args.mtp_prefill_chain_prepared and not (args.mtp_prefill_chain_heads and args.mtp_verify_prefill_cache):
        parser.error("--mtp-prefill-chain-prepared requires --mtp-prefill-chain-heads and --mtp-verify-prefill-cache")
    if args.mtp_prefill_chain_heads and not args.mtp_prefill_chain_mixer:
        parser.error("--mtp-prefill-chain-heads requires --mtp-prefill-chain-mixer")
    if args.mtp_prefill_chain_mixer and not args.mtp_prefill_chain_projection:
        parser.error("--mtp-prefill-chain-mixer requires --mtp-prefill-chain-projection")
    if args.mtp_prefill_chain_projection and not args.mtp_prefill_draft_head:
        parser.error("--mtp-prefill-chain-projection requires --mtp-prefill-draft-head")
    if args.mtp_prefill_draft_head and not args.mtp_prefill_final_mixer:
        parser.error("--mtp-prefill-draft-head requires --mtp-prefill-final-mixer")
    if args.mtp_prefill_final_mixer and not args.mtp_prefill_draft_carry:
        parser.error("--mtp-prefill-final-mixer requires --mtp-prefill-draft-carry")
    if args.mtp_prefill_draft_carry and not args.mtp_prefill_expert_residual:
        parser.error("--mtp-prefill-draft-carry requires --mtp-prefill-expert-residual")
    if args.mtp_prefill_expert_residual and not args.mtp_prefill_expert_down:
        parser.error("--mtp-prefill-expert-residual requires --mtp-prefill-expert-down")
    if args.mtp_prefill_expert_down and not args.mtp_prefill_expert_gate:
        parser.error("--mtp-prefill-expert-down requires --mtp-prefill-expert-gate")
    if args.mtp_prefill_expert_gate and not args.mtp_prefill_expert_weights:
        parser.error("--mtp-prefill-expert-gate requires --mtp-prefill-expert-weights")
    if args.mtp_prefill_expert_weights and not args.mtp_prefill_expert_jobs:
        parser.error("--mtp-prefill-expert-weights requires --mtp-prefill-expert-jobs")
    if args.mtp_prefill_expert_jobs and not args.mtp_prefill_expert_quant:
        parser.error("--mtp-prefill-expert-jobs requires --mtp-prefill-expert-quant")
    if args.mtp_prefill_expert_quant and not args.mtp_prefill_router:
        parser.error("--mtp-prefill-expert-quant requires --mtp-prefill-router")
    if args.mtp_prefill_router and not args.mtp_prefill_ffn_mixer:
        parser.error("--mtp-prefill-router requires --mtp-prefill-ffn-mixer")
    if args.mtp_prefill_ffn_mixer and not args.mtp_verify_attention_residual:
        parser.error("--mtp-prefill-ffn-mixer requires --mtp-verify-attention-residual")
    if args.mtp_verify_attention_residual and not args.mtp_verify_attention_projection:
        parser.error("--mtp-verify-attention-residual requires --mtp-verify-attention-projection")
    if args.mtp_verify_attention_projection and not args.mtp_verify_attention_combine:
        parser.error("--mtp-verify-attention-projection requires --mtp-verify-attention-combine")
    if args.mtp_verify_attention_combine and not args.mtp_verify_attention_partials:
        parser.error("--mtp-verify-attention-combine requires --mtp-verify-attention-partials")
    if args.mtp_verify_attention_partials and not args.mtp_verify_query_receive:
        parser.error("--mtp-verify-attention-partials requires --mtp-verify-query-receive")
    if args.mtp_verify_query_receive and not args.mtp_prefill_prepare:
        parser.error("--mtp-verify-query-receive requires --mtp-prefill-prepare")
    if args.mtp_verify_prefill_cache and not args.mtp_prefill_prepare:
        parser.error("--mtp-verify-prefill-cache requires --mtp-prefill-prepare")
    args.mtp_prefill_index |= bool(args.mtp_prefill_prepare)
    if args.mtp_prefill_index and not args.mtp_prefill_qkv:
        parser.error("--mtp-prefill-index requires --mtp-prefill-qkv WEIGHTS_DIR")
    if args.mtp_prefill_qkv:
        args.mtp_gather_xh=args.mtp_verify_qsa_inputs=True
    if args.mtp_verify_qsa_inputs and not args.mtp_gather_xh:
        parser.error("--mtp-verify-qsa-inputs requires --mtp-gather-xh")
    if args.mtp_gather_xh and not args.mtp_prefill_mixer:
        parser.error("--mtp-gather-xh requires --mtp-prefill-mixer")
    if args.mtp_prefill_mixer and not args.mtp_replay_library:
        parser.error("--mtp-prefill-mixer requires --mtp-replay-library")
    if args.mtp_replay_library and not args.mtp_projection_reference:
        parser.error("--mtp-replay-library requires --mtp-projection-reference")
    if args.mtp_projection_reference and not args.mtp_prefill_fc:
        parser.error("--mtp-projection-reference requires --mtp-prefill-fc")
    if args.mtp_prefill_fc and not args.mtp_prefill_inputs:
        parser.error("--mtp-prefill-fc requires --mtp-prefill-inputs")
    outputs=args.output_tokens if args.output_tokens is not None else (1 if args.smoke else 2)
    if args.resident_experts and not args.resident_ple:
        parser.error("--resident-experts requires --resident-ple")
    if args.smoke and (args.decode_prefix or args.compare_intermediates or args.exhaustive or outputs!=1):
        parser.error("--smoke requires final-logit mode and one prediction")
    if args.decode_prefix or args.exhaustive or args.compare_intermediates:
        if args.resident_ple:
            parser.error("--resident-ple uses the final-logit verifier")
        if args.mtp_prefill_inputs:
            parser.error("--mtp-prefill-inputs uses the final-logit verifier")
        if args.logits_reference:
            parser.error("--logits-reference applies to final-logit verification")
        stage(args.parent,args.capture,args.output,args.decode_prefix,args.decode_row,outputs,args.archive,args.compare_intermediates,args.decode_library)
    else:
        from stage_verification import build
        if not args.logits_reference or not 1<=outputs<=512:
            parser.error("provide --logits-reference and 1 to 512 predictions")
        parent=args.parent
        if not (parent/"firmware/drivers/nvidia_ga10x/ga10x_full_decode_row.inc").exists():
            # The downstream verifier shares the established four-rank runtime and media.
            parent=args.output.with_name(args.output.name+"-decode-runtime")
            stage(args.parent,args.capture,parent,decode_row=True,decode_library=args.decode_library)
        build(parent,args.output,args.logits_reference.resolve(),64 if args.smoke else 1094,outputs,args.atol,args.rtol,args.mtp_prefill_inputs,args.mtp_prefill_fc,args.mtp_projection_reference,args.mtp_replay_library,args.mtp_prefill_mixer,args.mtp_gather_xh,args.mtp_verify_qsa_inputs,args.mtp_prefill_qkv,args.mtp_prefill_index,args.mtp_prefill_prepare,args.mtp_verify_prefill_cache,args.mtp_verify_query_receive,args.mtp_verify_attention_partials,args.mtp_verify_attention_combine,args.mtp_verify_attention_projection,args.mtp_verify_attention_residual,args.mtp_prefill_ffn_mixer,args.mtp_prefill_router,args.mtp_prefill_expert_quant,args.mtp_prefill_expert_jobs,args.mtp_prefill_expert_weights,args.mtp_prefill_expert_gate,args.mtp_prefill_expert_down,args.mtp_prefill_expert_residual,args.mtp_prefill_draft_carry,args.mtp_prefill_final_mixer,args.mtp_prefill_draft_head,args.mtp_prefill_chain_projection,args.mtp_prefill_chain_mixer,args.mtp_prefill_chain_heads,args.mtp_prefill_chain_prepared,args.mtp_prefill_chain_exchange,args.mtp_prefill_chain_score,args.mtp_prefill_chain_combine,args.mtp_prefill_chain_output,args.mtp_prefill_chain_residual,args.mtp_prefill_chain_ffn,args.mtp_prefill_chain_router,args.mtp_prefill_chain_experts,args.mtp_prefill_chain_expert_residual,args.mtp_prefill_chain_carry,args.mtp_prefill_chain_final_mixer,args.mtp_prefill_chain_draft_head,args.mtp_prefill_second_chain_heads,args.mtp_prefill_second_chain_prepared,args.mtp_prefill_second_chain_exchange,args.mtp_prefill_second_chain_score,args.mtp_prefill_second_chain_combine,second_chain_output=args.mtp_prefill_second_chain_output,second_chain_residual=args.mtp_prefill_second_chain_residual,second_chain_ffn=args.mtp_prefill_second_chain_ffn,second_chain_router=args.mtp_prefill_second_chain_router,second_chain_experts=args.mtp_prefill_second_chain_experts,second_chain_final_mixer=args.mtp_prefill_second_chain_final_mixer,second_chain_draft_head=args.mtp_prefill_second_chain_draft_head,target_window=args.mtp_prefill_target_window,target_rows=args.mtp_prefill_target_rows,target_dn=args.mtp_prefill_target_deltanet,target_layer0=args.mtp_prefill_target_layer0,target_ple=args.mtp_prefill_target_ple,target_prefix=args.mtp_prefill_target_prefix,target_history=args.mtp_prefill_target_index_history,target_sparse_projection=args.mtp_prefill_target_sparse_projection,target_sparse_prepare=args.mtp_prefill_target_sparse_prepare,target_sparse_exchange=args.mtp_prefill_target_sparse_exchange,target_causal_score=args.mtp_prefill_target_causal_score,target_attention_output=args.mtp_prefill_target_attention_output,target_layer3=args.mtp_prefill_target_layer3,target_trunk_history=args.mtp_prefill_target_trunk_history,target_trunk=args.mtp_prefill_target_trunk,target_accept=args.mtp_prefill_target_accept,accepted_projection=args.mtp_prefill_accepted_projection,accepted_attention=args.mtp_prefill_accepted_attention,accepted_prepared=args.mtp_prefill_accepted_prepared,accepted_exchange=args.mtp_prefill_accepted_exchange,accepted_score=args.mtp_prefill_accepted_score,accepted_output=args.mtp_prefill_accepted_output,accepted_residual=args.mtp_prefill_accepted_residual,accepted_ffn=args.mtp_prefill_accepted_ffn,accepted_router=args.mtp_prefill_accepted_router,accepted_experts=args.mtp_prefill_accepted_experts,accepted_expert_residual=args.mtp_prefill_accepted_expert_residual,accepted_final_mixer=args.mtp_prefill_accepted_final_mixer,accepted_head=args.mtp_prefill_accepted_head,followup_projection=args.mtp_prefill_followup_projection,followup_prepared=args.mtp_prefill_followup_prepared,followup_exchange=args.mtp_prefill_followup_exchange,followup_score=args.mtp_prefill_followup_score,followup_output=args.mtp_prefill_followup_output,followup_ffn=args.mtp_prefill_followup_ffn,followup_router=args.mtp_prefill_followup_router,followup_experts=args.mtp_prefill_followup_experts,followup_expert_residual=args.mtp_prefill_followup_expert_residual,followup_final_mixer=args.mtp_prefill_followup_final_mixer,followup_head=args.mtp_prefill_followup_head,last_proposal=args.mtp_prefill_last_proposal,next_window=args.mtp_prefill_next_window,next_dn=args.mtp_prefill_next_deltanet,next_layer0=args.mtp_prefill_next_layer0,next_ple=args.mtp_prefill_next_ple,next_prefix=args.mtp_prefill_next_prefix,next_sparse=args.mtp_prefill_next_sparse,next_score=args.mtp_prefill_next_score,next_output=args.mtp_prefill_next_output,next_layer3=args.mtp_prefill_next_layer3,next_trunk=args.mtp_prefill_next_trunk,next_accept=args.mtp_prefill_next_accept,accepted_stream=args.mtp_prefill_accepted_stream,reply_archive=args.mtp_prefill_reply_archive, reply_timing=args.mtp_prefill_reply_timing, prefill_repetitions=args.mtp_prefill_repetitions, resident_ple=args.resident_ple, reply_tokens=args.mtp_prefill_reply_tokens, resident_experts=args.resident_experts)

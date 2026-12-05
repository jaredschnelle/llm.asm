"""Extend a passing 48-layer image with a byte-for-byte prefill-to-decode state check."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess


def overlay(source, destination, skip):
    destination.mkdir()
    for item in source.iterdir():
        if item.name not in skip:
            (destination/item.name).symlink_to(item.resolve(strict=True))


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"expected one instance of {old!r}")
    return text.replace(old, new)


def stage(parent, capture, output, decode_prefix=False, decode_row=False, output_tokens=2, archive=None, details=False):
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
    if decode_row:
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
    if decode_row:
        ops_name = "ga10x_continuation_ops.inc"
        ops = (prior/driver/ops_name).read_text()
        hook_moe = "    mov r13d,[rbx]\n    mov rsi,OD_PART"
        ops = replace(ops, hook_moe, "    mov r13d,[rbx]\n    cmp byte [bp_row_checking],0\n    je .reduce\n    call bp_verify_decode_mixer\n    test eax,eax\n    jz .failed\n.reduce:\n    mov rsi,OD_PART")
        if details:
            for callee, probe in (("ct_ffn", "bp_check_moe_inputs"), ("ct_expert", "bp_check_moe_output")):
                anchor = f"    call {callee}\n    test eax,eax\n    jz .failed\n"
                ops = replace(ops, anchor, anchor+f"    call {probe}\n")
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
    parser.add_argument("--output-tokens", type=int, default=2, help="total greedy output IDs per prompt, including the prefill prediction")
    parser.add_argument("--archive", type=Path, help="verified November fixtures for 3–512 outputs")
    parser.add_argument("--compare-intermediates", action="store_true", help="compare FP32 residuals, rank partials and mixer inputs in layers 0–6")
    for field in ("parent","capture","output"):
        parser.add_argument(field,type=lambda value: Path(value).resolve())
    args = parser.parse_args()
    stage(args.parent,args.capture,args.output,args.decode_prefix,args.decode_row,args.output_tokens,args.archive,args.compare_intermediates)

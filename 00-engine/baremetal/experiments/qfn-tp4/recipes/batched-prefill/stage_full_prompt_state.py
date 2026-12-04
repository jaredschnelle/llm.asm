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


def stage(parent, capture, output):
    output.mkdir()
    fw = output/"firmware"
    driver = Path("drivers/nvidia_ga10x")
    root = Path("/home/jafa/llm/experiments/dhd-uefi-3090")
    base = root/"two-card/00-engine/baremetal"
    prior = parent/"firmware"
    overlay(prior, fw, {"drivers", "build"})
    overlay(prior/"drivers", fw/"drivers", {"nvidia_ga10x"})
    overlay(prior/driver, fw/driver, {"ga10x_batch_sparse_attention.inc"})
    overlay(prior/"build", fw/"build", {"BOOTX64_BATCH.EFI","dc_constants.inc"})
    attn = (prior/driver/"ga10x_batch_sparse_attention.inc").read_text()
    hook = "    say bsa_first_pass\n"
    attn = replace(attn, hook, hook+"    call bp_check_decode_state\n    test eax,eax\n    jz .failed\n")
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
    manifest = json.loads((capture/"manifest.json").read_text())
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
                sectors = []
                for li,field,size in tensors:
                    name = f"l{li}-r{rank}-{field}"
                    data = (capture/case/name).read_bytes()
                    if len(data)!=size or size%512 or hashlib.sha256(data).hexdigest()!=hashes[name]:
                        raise ValueError(f"{case}/{name}: invalid reference")
                    sectors.append(sector)
                    sector += size//512
                    disk.write(data)
                tables.append("dd "+",".join(map(str,sectors)))
    (fw/"build/full_prompt_sectors.inc").write_text("\n".join(tables)+"\n")
    (media/"deltanet.vmdk").write_text(replace(descriptor,"ddb.adapterType",f'RW {sector-start} FLAT "decode-state.bin" 0\nddb.adapterType'))
    constants = (prior/"build/dc_constants.inc").read_text()
    (fw/"build/dc_constants.inc").write_text(replace(constants,f"%define DC_CAPACITY {start}\n",f"%define DC_CAPACITY {sector}\n"))
    opts = "GA10X_PAIR GA10X_FOUR GA10X_REDUCTION GA10X_QFN_W4 QFN_DN_CONV FAST_DEV".split()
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
    (reload_dir/"pair_3090.py").write_bytes((parent/"reload/pair_3090.py").read_bytes())
    (reload_dir/"hold_guest.py").write_bytes((parent/"reload/hold_guest.py").read_bytes())
    window = replace((parent/"reload/pair-window.sh").read_text(),str(parent/"media/deltanet.vmdk"),str(media/"deltanet.vmdk"))
    (reload_dir/"pair-window.sh").write_text(window)
    (reload_dir/"pair-window.sh").chmod(0o755)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("parent","capture","output"):
        parser.add_argument(field,type=lambda value: Path(value).resolve())
    args = parser.parse_args()
    stage(args.parent,args.capture,args.output)

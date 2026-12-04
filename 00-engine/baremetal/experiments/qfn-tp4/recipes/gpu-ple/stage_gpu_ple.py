"""Stage the opening-token layer 1 PLE check from the tested layer 0 guest."""
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from checkpoint_ple import install

parent, golden = (Path(arg).resolve() for arg in sys.argv[1:3])
here = Path(__file__).resolve().parent
root = Path("/home/jafa/llm/experiments/dhd-uefi-3090")
base = root/"two-card/00-engine/baremetal"
driver = Path("drivers/nvidia_ga10x")
src, fw = parent/"firmware", here/"firmware"


def overlay(old, new, exclude):
    new.mkdir()
    for path in old.iterdir():
        if path.name not in exclude:
            (new/path.name).symlink_to(path)


def edit(text, old, new):
    if text.count(old) != 1:
        raise ValueError(old)
    return text.replace(old, new)


def kernel(cubin, match):
    elf = cubin.read_bytes()
    off, = struct.unpack_from("<Q", elf, 40)
    stride, count, index = struct.unpack_from("<HHH", elf, 58)
    headers = [struct.unpack_from("<IIQQQQIIQQ",elf,off+i*stride) for i in range(count)]
    names = headers[index][4]
    found = []
    for h in headers:
        name = elf[names+h[0]:elf.index(0,names+h[0])]
        if name.startswith(b".text.") and match in name:
            found.append(elf[h[4]:h[4]+h[5]])
    if len(found) != 1 or len(found[0]) > 48*1024:
        raise ValueError(match)
    return found[0]


overlay(src,fw,{"drivers","build","loader.asm","state.inc","qfn_opening_ple.inc"})
install(src, fw, edit)
overlay(src/"drivers",fw/"drivers",{"nvidia_ga10x"})
overlay(src/driver,fw/driver,{"ga10x_pair.inc"})
overlay(src/"build",fw/"build",set())
build = fw/"build"
flash = root/"runs/qfn-dn-conv-SeqrcZ/flash.sm_86.cubin"
gemv = root/"runs/qfn-pack-F3nKRn/gemv.sm_86.cubin"
for name, cubin, match in (("pack",gemv,b"14xh_pack_kernelEPK"),("gate",flash,b"10k_ple_gateEP"),
                           ("conv",flash,b"10k_ple_convEP")):
    (build/f"ple_{name}.sass").write_bytes(kernel(cubin,match))
with (build/"ple_weights.bin").open("xb") as output:
    for name in ("key.q","key.s","val.q","val.s"):
        output.write((golden/name).read_bytes())
    layer = Path("/mnt/llm-experiments/models/Qwen3.8-Flash-Next-QEngine/layer-01.safetensors")
    with layer.open("rb") as inp:
        length, = struct.unpack("<Q",inp.read(8))
        catalogue = json.loads(inp.read(length))
        for tag, shape in (("norm_key",[10240]),("norm_query",[10240]),("norm_conv",[10240]),
                           ("conv1d",[10240,1,4])):
            item = catalogue["model.language_model.layers.1.ple."+tag+".weight"]
            if item["dtype"] != "BF16" or item["shape"] != shape:
                raise ValueError(tag)
            start, end = item["data_offsets"]
            inp.seek(8+length+start)
            output.write(inp.read(end-start))
for fixture, name in (("x.f16","xh.bin"),("key.f32","key.f32"),("val.f32","val.f32"),
                      ("gate.f32","gate.f32"),("pending.f32","pending.f32"),("residual.f32","res.f32")):
    (build/("ple_"+name)).symlink_to(golden/fixture)
guard = "\n    test eax,eax\n    jz .fail\n"
pair = edit((src/driver/"ga10x_pair.inc").read_text(),"    call ga10x_layer_exit"+guard,
            "    call ga10x_layer_exit"+guard+"    call ga10x_live_ple"+guard)
(fw/driver/"ga10x_pair.inc").write_text(pair+'\n%include "drivers/nvidia_ga10x/ga10x_live_ple.inc"\n')
(fw/driver/"ga10x_live_ple.inc").symlink_to(here/"ga10x_live_ple.inc")
runner = (parent/"pair_3090.py").read_text()
runner = edit(runner, "    if ple:\n", "    if ple or dn_conv:\n")
marker = '    if guest.expect_exact([b"m0> ", b"PAIR FAILED", b"REDUCE FAILED"])'
runner = edit(runner,marker,'''        for rank in range(4):
            mark = f"QFN L1 PLE rank={rank:016X} PASS live projections, gate, residual, pending and committed history".encode()
            if guest.expect_exact([mark,b"QFN L1 PLE FAILED",*failures]) != 0:
                raise RuntimeError(f"PLE integration failed on rank {rank}")
'''+marker)
(here/"pair_3090.py").write_text(runner)
iso = here/"ga10x-gpu-ple.iso"
window = edit((parent/"pair-window.sh").read_text(),"ga10x-opening-ple.iso",iso.name)
(here/"pair-window.sh").write_text(edit(window,'--dn-conv --ple-table "$control/table"','--dn-conv'))
efi = build/"BOOTX64_GPU_PLE.EFI"
env = dict(os.environ, PATH=f"{root}/sysroot/usr/bin:"+os.environ["PATH"],
           LD_LIBRARY_PATH=str(root/"sysroot/usr/lib/x86_64-linux-gnu"))
defines = ("GA10X_PAIR","GA10X_FOUR","GA10X_REDUCTION","GA10X_QFN_W4","QFN_DN_CONV","FAST_DEV")
subprocess.run(["nasm","-Wall","-Werror",f"-I{base}/",*(f"-D{d}" for d in defines),"-f","bin",
                "loader.asm","-o",efi],cwd=fw,env=env,check=True)
gsp = Path("/lib/firmware/nvidia/610.43.02/gsp_ga10x.bin")
mib = (gsp.stat().st_size+efi.stat().st_size+(1<<20)-1)//(1<<20)+12
script = edit((base/"tests/pair_media.sh").read_text(),"truncate -s 112M",f"truncate -s {mib}M")
subprocess.run(["bash","-s","--",gsp,efi,iso],input=script,text=True,cwd=fw,env=env,check=True)

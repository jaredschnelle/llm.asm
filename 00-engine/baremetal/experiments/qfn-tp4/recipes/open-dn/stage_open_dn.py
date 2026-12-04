"""Build the four-token layer 1 DeltaNet image from the validated PLE guest."""
from pathlib import Path
import hashlib
import os
import subprocess
import sys

parent, trace, packed = [Path(x).resolve(strict=True) for x in sys.argv[1:4]]
here = Path(__file__).resolve().parent
root = Path("/home/jafa/llm/experiments/dhd-uefi-3090")
base = root/"two-card/00-engine/baremetal"
driver = Path("drivers/nvidia_ga10x")
src, fw = parent/"firmware", here/"firmware"


def overlay(source, dest, exceptions):
    dest.mkdir()
    for path in source.iterdir():
        if path.name not in exceptions:
            (dest/path.name).symlink_to(path)


def edit(text, old, new):
    if text.count(old) != 1:
        raise ValueError(old)
    return text.replace(old, new)


def checked_bytes(file, size):
    raw = file.read_bytes()
    if len(raw) != size:
        raise ValueError(f"{file} has {len(raw)} bytes, expected {size}")
    return raw


overlay(src, fw, {"drivers","build","loader.asm"})
overlay(src/"drivers",fw/"drivers",{"nvidia_ga10x"})
overlay(src/driver,fw/driver,{"ga10x_pair.inc"})
overlay(src/"build",fw/"build",set())
build = fw/"build"
loader = edit((src/"loader.asm").read_text(),"    call ple_prepare_rows",
              "    call ple_prepare_rows\n    lea rdi,[od_desc]\n    mov esi,4\n    call od_load_matrices")
(fw/"loader.asm").write_text(loader)
guard = "\n    test eax,eax\n    jz .fail\n"
pair = edit((src/driver/"ga10x_pair.inc").read_text(), "    call ga10x_live_ple"+guard,
            "    call ga10x_live_ple"+guard+"    call od_layer1"+guard)
(fw/driver/"ga10x_pair.inc").write_text(pair+'\n%include "drivers/nvidia_ga10x/ga10x_open_dn.inc"\n')
(fw/driver/"ga10x_open_dn.inc").symlink_to(here/"ga10x_open_dn.inc")
checked_bytes(packed,6894080)
(build/"od_mixer.bin").symlink_to(packed)
desc = ["align 8, db 0","od_desc:"]
weights = (("weight-ab",163840),("weight-conv",20480),("weight-A",48),("weight-dt",48),("weight-norm",256))
oracles = (("attn-x",20480),("attn-xh",20480),("attn-inj",64),("dn-proj",65536),("dn-ab",384),
           ("dn-conv",40960),("dn-recurrent",24576),("dn-normalized",12288),("dn-part",40960))
with (build/"od_oracles.bin").open("xb") as refs, (build/"od_weights.bin").open("xb") as params:
    for rank in range(4):
        first = f"L01-r{rank}-"
        desc.append(f"    dq od_mix-od_desc, od_weights-od_desc+{params.tell()}, od_oracles-od_desc+{refs.tell()}, OD_STATE")
        for name, size in weights:
            params.write(checked_bytes(trace/(first+name+".bin"),size))
        # The stock trunk increments its sequence step once before the layer loop.
        for name, value in (("step",1),("accepted",0)):
            scalar = value.to_bytes(4,"little")
            if checked_bytes(trace/(first+name+".bin"),4) != scalar:
                raise ValueError(f"unexpected initial {name} on rank {rank}")
            params.write(scalar)
        for name,size in oracles:
            refs.write(checked_bytes(trace/(first+name+".bin"),size))
        for matrix,n,k in (("dn_in",4096,2560),("dn_out",2560,1536)):
            for kind,size in (("q",n*k//2),("s",n*k//64)):
                name = f"tp4/{first}{matrix}.bin/{kind}"
                key = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8],"little")
                desc.append(f"    dq 0x{key:016x}, {size}, 0")
desc.append("times -(($-od_desc)!=4*OD_DESC_BYTES) db 0")
(build/"od_desc.inc").write_text("\n".join(desc)+"\n")
runner=(parent/"pair_3090.py").read_text()
anchor='    if guest.expect_exact([b"m0> ", b"PAIR FAILED", b"REDUCE FAILED"])'
runner=edit(runner,anchor,'''        for rank in range(4):
            marker = f"QFN L1 DN rank={rank:016X} PASS mixer, QKVZ, gates, convolution, recurrence, norm and output projection".encode()
            if guest.expect_exact([marker,b"QFN L1 DN FAILED",*failures]) != 0:
                raise RuntimeError(f"Opening DeltaNet failed on rank {rank}")
'''+anchor)
(here/"pair_3090.py").write_text(runner)
iso=here/"ga10x-open-dn.iso"
(here/"pair-window.sh").write_text(edit((parent/"pair-window.sh").read_text(),"ga10x-gpu-ple.iso",iso.name))
efi=build/"BOOTX64_OPEN_DN.EFI"
env=dict(os.environ,PATH=f"{root}/sysroot/usr/bin:"+os.environ["PATH"],
         LD_LIBRARY_PATH=str(root/"sysroot/usr/lib/x86_64-linux-gnu"))
defines=("GA10X_PAIR","GA10X_FOUR","GA10X_REDUCTION","GA10X_QFN_W4","QFN_DN_CONV","FAST_DEV")
subprocess.run(["nasm","-Wall","-Werror",f"-I{base}/",*(f"-D{d}" for d in defines),"-f","bin",
                "loader.asm","-o",efi],cwd=fw,env=env,check=True)
gsp=Path("/lib/firmware/nvidia/610.43.02/gsp_ga10x.bin")
mib=(gsp.stat().st_size+efi.stat().st_size+(1<<20)-1)//(1<<20)+12
script=edit((base/"tests/pair_media.sh").read_text(),"truncate -s 112M",f"truncate -s {mib}M")
subprocess.run(["bash","-s","--",gsp,efi,iso],input=script,text=True,cwd=fw,env=env,check=True)

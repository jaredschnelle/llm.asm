"""Build the opening-token image plus the real two-position layer 3 check."""
from pathlib import Path
import os
import subprocess
import sys


parent,kernels,fixture=(Path(x).resolve(strict=True) for x in sys.argv[1:])
here=Path(__file__).resolve().parent
root=Path("/home/jafa/llm/experiments/dhd-uefi-3090")
base=root/"two-card/00-engine/baremetal"
fw=here/"firmware"
src=parent/"firmware"
drivers=Path("drivers/nvidia_ga10x")


def overlay(old,new,excluded):
    new.mkdir()
    for p in old.iterdir():
        if p.name not in excluded:
            (new/p.name).symlink_to(p)


def replace(text,old,new):
    if text.count(old)!=1:
        raise ValueError(old)
    return text.replace(old,new)


overlay(src,fw,{"build","drivers"})
overlay(src/"drivers",fw/"drivers",{"nvidia_ga10x"})
overlay(src/drivers,fw/drivers,{"ga10x_stream_trunk.inc"})
overlay(src/"build",fw/"build",set())
for file in [*kernels.glob("bs_*.sass"),kernels/"bs_launch.inc",*fixture.glob("bs_*")]:
    (fw/"build"/file.name).symlink_to(file)
if list(kernels.glob("*_cb2.bin")):
    raise ValueError("boundary kernels need an additional constant bank")
tr=(src/drivers/"ga10x_stream_trunk.inc").read_text()
tr=replace(tr,"    call hd_head\n    jmp .done", "    call hd_head\n    test eax,eax\n    jz .done\n    call bs_boundary\n    jmp .done")
(fw/drivers/"ga10x_stream_trunk.inc").write_text(tr+'\n%include "drivers/nvidia_ga10x/ga10x_sparse_boundary.inc"\n')
(fw/drivers/"ga10x_sparse_boundary.inc").symlink_to(here/"ga10x_sparse_boundary.inc")
runner=(parent/"pair_3090.py").read_text()
anchor='            raise RuntimeError("Missing output token")\n'
runner=replace(runner,anchor,anchor+'''        for visible in (2051,2052):
            for rank in range(4):
                marker=f"QFN BOUNDARY rank={rank:016X} visible={visible:016X} PASS live projections, KV, selected blocks and attention output".encode()
                if guest.expect_exact([marker,b"QFN BOUNDARY FAILED",*failures]) != 0:
                    raise RuntimeError(f"Sparse history boundary failed before {marker!r}")
        if guest.expect_exact([b"QFN BOUNDARY PASS dense 2051 and sparse 2052 with seeded history",*failures]) != 0:
            raise RuntimeError("Missing sparse boundary result")
''')
(here/"pair_3090.py").write_text(runner)
(here/"pair-window.sh").write_text(replace((parent/"pair-window.sh").read_text(),"ga10x-head.iso","ga10x-boundary.iso"))
(here/"pair-window.sh").chmod(0o755)
efi=fw/"build/BOOTX64_BOUNDARY.EFI"
env=dict(os.environ,PATH=f"{root}/sysroot/usr/bin:"+os.environ["PATH"],
         LD_LIBRARY_PATH=str(root/"sysroot/usr/lib/x86_64-linux-gnu"))
defines=("GA10X_PAIR","GA10X_FOUR","GA10X_REDUCTION","GA10X_QFN_W4","QFN_DN_CONV","FAST_DEV")
subprocess.run(["nasm","-Wall","-Werror",f"-I{base}/",*(f"-D{d}" for d in defines),
                "-f","bin","loader.asm","-o",efi],cwd=fw,env=env,check=True)
gsp=Path("/lib/firmware/nvidia/610.43.02/gsp_ga10x.bin")
mib=(gsp.stat().st_size+efi.stat().st_size+(1<<20)-1)//(1<<20)+12
script=replace((base/"tests/pair_media.sh").read_text(),"truncate -s 112M",f"truncate -s {mib}M")
subprocess.run(["bash","-s","--",gsp,efi,here/"ga10x-boundary.iso"],input=script,text=True,cwd=fw,env=env,check=True)

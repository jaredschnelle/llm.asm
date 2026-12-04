"""Extend the live feedback image through the second greedy output token."""
from pathlib import Path
import os
import subprocess
import sys

from continuation_ops import change, head, moe, ple, sparse
from continuation_refs import pack


def overlay(src, target, exclude):
    target.mkdir()
    for p in src.iterdir():
        if p.name not in exclude:
            (target / p.name).symlink_to(p)


parent, trace = (Path(arg).resolve(strict=True) for arg in sys.argv[1:])
here = Path(__file__).resolve().parent
root = Path("/home/jafa/llm/experiments/dhd-uefi-3090")
base = root / "two-card/00-engine/baremetal"
src, fw = parent/"firmware", here/"firmware"
driver = Path("drivers/nvidia_ga10x")
d = src/driver
overlay(src,fw,{"drivers","build"})
overlay(src/"drivers",fw/"drivers",{"nvidia_ga10x"})
overlay(d,fw/driver,{"ga10x_feedback.inc","ga10x_feedback_dn.inc","ga10x_stream_trunk.inc"})
overlay(src/"build",fw/"build",set())
fixtures = here/"fixture"
pack(trace,fixtures)
for path in fixtures.iterdir():
    (fw/"build"/path.name).symlink_to(path)
feedback = (d/"ga10x_feedback.inc").read_text()
feedback = change(feedback,"    say dc_pass\n    mov eax,1","    say dc_pass\n    call ct_finish")
(fw/driver/"ga10x_feedback.inc").write_text(feedback)
dn = (d/"ga10x_feedback_dn.inc").read_text()
dn = change(dn,"    imul ebp,r13d,dc_dn_stride\n    lea rax,[dc_dn_ref]\n    add rbp,rax","    ct_ref rbp,r13d")
dn = change(dn,"    show32 dc_rank_label,r13d\n    say dc_partial_pass",
            "    cmp dword [fm_desc],0\n    jne .verified\n    show32 dc_rank_label,r13d\n    say dc_partial_pass\n.verified:")
(fw/driver/"ga10x_feedback_dn.inc").write_text(dn)
(fw/driver/"ga10x_continuation.inc").symlink_to(here/"ga10x_continuation.inc")
(fw/driver/"ga10x_continuation_ops.inc").write_text("\n".join((moe(d),ple(d),sparse(d),head(d))))
tr = (d/"ga10x_stream_trunk.inc").read_text()
anchor = '%include "drivers/nvidia_ga10x/ga10x_feedback_dn.inc"'
tr = change(tr,anchor,'%include "drivers/nvidia_ga10x/ga10x_continuation.inc"\n'+anchor+
            '\n%include "drivers/nvidia_ga10x/ga10x_continuation_ops.inc"')
(fw/driver/"ga10x_stream_trunk.inc").write_text(tr)
runner = (parent/"pair_3090.py").read_text()
anchor = '                raise RuntimeError(f"Self-fed decode failed before {marker!r}")\n'
runner = change(runner,anchor,anchor+'''        markers=[f"QFN CONTINUATION layer={layer:016X} PASS single native row and four-rank residual".encode() for layer in range(48)]
        markers += [f"QFN CONTINUATION rank={rank:016X} next token=00000000000000C6".encode() for rank in range(4)]
        markers.append(b"QFN CONTINUATION PASS second greedy token from retained state")
        for marker in markers:
            if guest.expect_exact([marker,b"QFN CONTINUATION FAILED",*failures]) != 0:
                raise RuntimeError(f"Stock continuation failed before {marker!r}")
''')
(here/"pair_3090.py").write_text(runner)
window = change((parent/"pair-window.sh").read_text(),"ga10x-feedback.iso","ga10x-continuation.iso")
(here/"pair-window.sh").write_text(window)
(here/"pair-window.sh").chmod(0o755)
efi = fw/"build/BOOTX64_CONTINUATION.EFI"
env = dict(os.environ,PATH=f"{root}/sysroot/usr/bin:"+os.environ["PATH"],
           LD_LIBRARY_PATH=str(root/"sysroot/usr/lib/x86_64-linux-gnu"))
defines = ("GA10X_PAIR","GA10X_FOUR","GA10X_REDUCTION","GA10X_QFN_W4","QFN_DN_CONV","FAST_DEV")
subprocess.run(["nasm","-Wall","-Werror",f"-I{base}/",*(f"-D{d}" for d in defines),
                "-f","bin","loader.asm","-o",efi],cwd=fw,env=env,check=True)
gsp = Path("/lib/firmware/nvidia/610.43.02/gsp_ga10x.bin")
mib = (gsp.stat().st_size+efi.stat().st_size+(1<<20)-1)//(1<<20)+12
script = change((base/"tests/pair_media.sh").read_text(),"truncate -s 112M",f"truncate -s {mib}M")
subprocess.run(["bash","-s","--",gsp,efi,here/"ga10x-continuation.iso"],input=script,text=True,cwd=fw,env=env,check=True)

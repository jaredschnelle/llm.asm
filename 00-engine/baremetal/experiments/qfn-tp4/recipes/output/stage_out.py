"""Extend the known-good four-card recurrence image with gated normalization and local W4 outputs."""
import os
import hashlib
from pathlib import Path
import shutil
import subprocess

here=Path(__file__).resolve().parent
root=here.parent.parent
parent=root/"runs/qfn-dn-rec-Pg3GVy"
prior=parent/"firmware"
base=root/"two-card/00-engine/baremetal"
work=here/"firmware"
driver=Path("drivers/nvidia_ga10x")

def replace(text, old, new):
    if text.count(old)!=1: raise ValueError(f"Unexpected source at {old!r}")
    return text.replace(old,new)

def overlay(src, dst, except_for):
    dst.mkdir(exist_ok=True)
    for entry in src.iterdir():
        link=dst/entry.name
        if entry.name not in except_for and not link.is_symlink(): link.symlink_to(entry)

overlay(prior,work,{"drivers","build"})
overlay(prior/"drivers",work/"drivers",{"nvidia_ga10x"})
overlay(prior/driver,work/driver,{"ga10x_dn_conv.inc","ga10x_pair.inc","ga10x_dn_out.inc"})
overlay(prior/"build",work/"build",{"BOOTX64_DNREC.EFI"})
build=work/"build"
for name,digest in (("norm.sass","0a1a5b2341413f0f4a45d56b0d1d28e7a1eb6255955dd111d0183d594fc74fec"),
                    ("w4h.sass","ce14cbc1c6e27626c49be5597e1098eec1f4fcf56a9fa10f49a8400a6e2f58b6")):
    if hashlib.sha256((here/name).read_bytes()).hexdigest()!=digest: raise ValueError(name)
    shutil.copyfile(here/name,build/name)
with (build/"out_fixture.bin").open("wb") as f:
    for rank in range(4):
        data=(here/"golden"/f"L00-r{rank}-out.bin").read_bytes()
        if len(data)!=2120960: raise ValueError("Incomplete projection fixture")
        f.write(data)
pair=(prior/driver/"ga10x_pair.inc").read_text()
(work/driver/"ga10x_pair.inc").write_text(replace(pair,"QFN DNREC requires exactly four","QFN DNOUT requires exactly four"))
conv=(prior/driver/"ga10x_dn_conv.inc").read_text()
for action in ("init","window"):
    old=f"    call rec_{action}\n    test eax,eax\n    jz .rec_failed\n"
    conv=replace(conv,old,old+f"    call out_{action}\n    test eax,eax\n    jz .out_failed\n")
conv=replace(conv,"    say rec_pass\n","    say rec_pass\n    show32 out_rank,r12d\n    say out_pass\n")
conv=replace(conv,".rec_failed:\n",".out_failed:\n    show32 out_failed,r12d\n    show32 dn_window,r13d\n    call nl\n    jmp .fail\n.rec_failed:\n")
(work/driver/"ga10x_dn_conv.inc").write_text(conv+'\n%include "drivers/nvidia_ga10x/ga10x_dn_out.inc"\n')
shutil.copyfile(here/"ga10x_dn_out.inc",work/driver/"ga10x_dn_out.inc")
efi=build/"BOOTX64_DNOUT.EFI"
env={**os.environ,"PATH":f"{root}/sysroot/usr/bin:"+os.environ["PATH"],
     "LD_LIBRARY_PATH":f"{root}/sysroot/usr/lib/x86_64-linux-gnu"}
subprocess.run(["nasm","-Wall","-Werror",f"-I{base}/","-DGA10X_PAIR","-DGA10X_FOUR","-DGA10X_REDUCTION",
                "-DGA10X_QFN_W4","-DQFN_DN_CONV","-DFAST_DEV","-f","bin","loader.asm","-o",str(efi)],cwd=work,env=env,check=True)
fw=Path("/lib/firmware/nvidia/610.43.02/gsp_ga10x.bin")
esp=(efi.stat().st_size+fw.stat().st_size+(1<<20)-1)//(1<<20)+12
media=replace((base/"tests/pair_media.sh").read_text(),"truncate -s 112M",f"truncate -s {esp}M")
iso=here/"ga10x-dn-out.iso"
subprocess.run(["bash","-s","--",str(fw),str(efi),str(iso)],input=media,text=True,cwd=work,env=env,check=True)
runner=(parent/"pair_3090.py").read_text()
runner=replace(runner,"QFN DNREC requires exactly four","QFN DNOUT requires exactly four")
runner=replace(runner,"    if ple and hardware:",'''            output = f"QFN DNOUT rank={rank:016X} PASS 10752/10752 packed FP16 values, 17920/17920 FP32 rank-local output words".encode()
            if guest.expect_exact([output,b"QFN DNOUT FAILED",*failures]) != 0:
                raise RuntimeError(f"Gated norm or local output failed on rank {rank}")
    if ple and hardware:''')
runner=replace(runner,"PASS layer 0 gates and recurrence;","PASS gated norm and local output; layer 0 gates and recurrence;")
(here/"pair_3090.py").write_text(runner)
for name in ("test-pair.sh","pair-window.sh"):
    (here/name).write_text(replace((parent/name).read_text(),"ga10x-dn-rec.iso","ga10x-dn-out.iso"))
    subprocess.run(["bash","-n",here/name],check=True)
with iso.open("rb") as f: digest=hashlib.file_digest(f,"sha256").hexdigest()
print("EFI bytes",efi.stat().st_size,"ISO SHA-256",digest)

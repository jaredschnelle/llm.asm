"""Build a separate layer 0 recurrence diagnostic from the validated convolution checkout."""
import hashlib
from pathlib import Path
import shutil
import subprocess
import os

here = Path(__file__).resolve().parent
root = here.parent.parent
base = root / "two-card/00-engine/baremetal"
control = root / "runs/reset-order-1KoJZP"
work = here / "firmware"
driver = Path("drivers/nvidia_ga10x")

def replace(s, old, new):
    if s.count(old) != 1:
        raise ValueError(f"Unexpected source at {old!r}")
    return s.replace(old,new)

def link_dir(src, dst, omit):
    dst.mkdir(exist_ok=True)
    for item in src.iterdir():
        link = dst / item.name
        if item.name not in omit and not link.is_symlink():
            link.symlink_to(item)

link_dir(base, work, {"build","drivers"})
link_dir(base/"drivers", work/"drivers", {"nvidia_ga10x"})
link_dir(base/driver, work/driver, {"ga10x_pair.inc","ga10x_dn_conv.inc","ga10x_dn_rec.inc"})
build = work/"build"
build.mkdir(exist_ok=True)
for name in ("manifest.inc","ga102_blobs.inc","four_reduce.sass","four_vectors.bin","qfn_w4.sass",
             "qfn_w4_fixture.bin","dn_conv.sass","dn_conv_fixture.bin","pair_reduce.sass","pair_vectors.bin"):
    if not (build/name).exists(): (build/name).symlink_to(base/"build"/name)
for name,digest in (("gate.sass","480a64351c2d018bb5c0c8a5d7d6d9120bbeeb83cdefa147934428fd4c2dcc12"),
                    ("rec.sass","f226c7db0dce537186e0c5ece11eb219ad25c386daab99e9a14422fa4102fbff")):
    if hashlib.sha256((here/name).read_bytes()).hexdigest()!=digest: raise ValueError(name)
    shutil.copyfile(here/name,build/name)
with (build/"rec_fixture.bin").open("wb") as f:
    for rank in range(4):
        data=(here/"golden"/f"L00-r{rank}-rec.bin").read_bytes()
        if len(data)!=3830304: raise ValueError("Incomplete recurrence fixture")
        f.write(data)
pair=(base/driver/"ga10x_pair.inc").read_text()
pair=replace(pair,"QFN DNCONV requires exactly four","QFN DNREC requires exactly four")
(work/driver/"ga10x_pair.inc").write_text(pair)
conv=(base/driver/"ga10x_dn_conv.inc").read_text()
conv=replace(conv,"    call red_select\n","    call red_select\n    call rec_init\n    test eax,eax\n    jz .rec_failed\n")
conv=replace(conv,"    inc r13d\n","    call rec_window\n    test eax,eax\n    jz .rec_failed\n    inc r13d\n")
conv=replace(conv,"    say dn_pass\n","    say dn_pass\n    show32 rec_rank,r12d\n    say rec_pass\n")
conv=replace(conv,".fail:\n",".rec_failed:\n    show32 rec_fail,r12d\n    show32 dn_window,r13d\n    call nl\n.fail:\n")
(work/driver/"ga10x_dn_conv.inc").write_text(conv+'\n%include "drivers/nvidia_ga10x/ga10x_dn_rec.inc"\n')
shutil.copyfile(here/"ga10x_dn_rec.inc",work/driver/"ga10x_dn_rec.inc")
env={**os.environ, "PATH":f"{root}/sysroot/usr/bin:"+os.environ["PATH"],
     "LD_LIBRARY_PATH":f"{root}/sysroot/usr/lib/x86_64-linux-gnu"}
efi=build/"BOOTX64_DNREC.EFI"
subprocess.run(["nasm","-Wall","-Werror",f"-I{base}/","-DGA10X_PAIR","-DGA10X_FOUR","-DGA10X_REDUCTION",
                "-DGA10X_QFN_W4","-DQFN_DN_CONV","-DFAST_DEV","-f","bin","loader.asm","-o",str(efi)],cwd=work,env=env,check=True)
fw=Path("/lib/firmware/nvidia/610.43.02/gsp_ga10x.bin")
# Leave enough space for both files, FAT metadata, and cluster rounding.
esp_mib=(efi.stat().st_size+fw.stat().st_size+(1<<20)-1)//(1<<20)+12
media=replace((base/"tests/pair_media.sh").read_text(),"truncate -s 112M",f"truncate -s {esp_mib}M")
iso=here/"ga10x-dn-rec.iso"
subprocess.run(["bash","-s","--",str(fw),str(efi),str(iso)],input=media,text=True,cwd=work,env=env,check=True)
runner=(control/"pair_3090.py").read_text()
runner=replace(runner,'count_marker = b"QFN DNCONV requires exactly four"','count_marker = b"QFN DNREC requires exactly four"')
runner=replace(runner,'    if ple and hardware:', '''            recurrent = f"QFN DNREC rank={rank:016X} PASS 224 gate words, 916368/916368 recurrent output and state words".encode()
            if guest.expect_exact([recurrent,b"QFN DNREC FAILED",*failures]) != 0:
                raise RuntimeError(f"Recurrent matrix or gate comparison failed on rank {rank}")
    if ple and hardware:''')
runner=replace(runner,'print("PASS layer 0 convolution:','print("PASS layer 0 gates and recurrence; verified convolution:')
(here/"pair_3090.py").write_text(runner)
window=replace((control/"pair-window.sh").read_text(),"iso=$bm/build/ga10x-dn-conv.iso","iso=$control/ga10x-dn-rec.iso")
(here/"pair-window.sh").write_text(window)
wrapper=replace((control/"test-pair.sh").read_text(),'/bin/bash "$root/test-pair.sh" --service',
                '/bin/bash "$control/test-pair.sh" --service')
wrapper=replace(wrapper,"-r $bm/build/ga10x-dn-conv.iso","-r $control/ga10x-dn-rec.iso")
(here/"test-pair.sh").write_text(wrapper)
for f in ("test-pair.sh","pair-window.sh"):
    subprocess.run(["bash","-n",here/f],check=True)
print("EFI bytes",efi.stat().st_size,"ISO SHA-256",hashlib.file_digest(iso.open("rb"),"sha256").hexdigest())

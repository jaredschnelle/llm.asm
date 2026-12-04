from pathlib import Path
import hashlib
import os
import shutil
import subprocess
import sys

here=Path(__file__).resolve().parent
root=Path("/home/jafa/llm/experiments/dhd-uefi-3090")
base=root/"two-card/00-engine/baremetal"
firm=here/"firmware"
build=firm/"build"
resident="--resident" in sys.argv[1:]

def overlay(src,dst,skip):
    dst.mkdir(exist_ok=True)
    for f in src.iterdir():
        target=dst/f.name
        if f.name not in skip and not target.is_symlink():
            target.symlink_to(f)

def insert(s,before,additional):
    if s.count(before)!=1: raise ValueError(before)
    return s.replace(before,additional+before)

overlay(base,firm,{"build","loader.asm","state.inc","qfn_disk.inc","qfn_disk_check.inc","qfn_embedding.inc"})
overlay(base/"build",build,{"BOOTX64_CK.EFI","ck_constants.inc","ck_probes.bin","ck_ids.i32","ck_gold.bf16"})
for name in ("qfn_disk.inc","qfn_disk_check.inc"):
    shutil.copyfile(here/name,firm/name)
for source,target in (("constants.inc","ck_constants.inc"),("probes.bin","ck_probes.bin"),
                      ("prompt-ids.i32","ck_ids.i32"),("embeddings.bf16","ck_gold.bf16")):
    p=build/target
    if not p.is_symlink(): p.symlink_to(here/"refs"/source)
loader=(base/"loader.asm").read_text()
loader=insert(loader,"    lea rdi,[gop_guid]","    call ck_load_inputs\n")
loader=insert(loader,"    call report_acpi","    call ck_compare_inputs\n")
loader=insert(loader,'%include "discovery.inc"','%include "qfn_disk.inc"\n%include "qfn_disk_check.inc"\n')
extra=""
if resident:
    shutil.copyfile(here/"qfn_embedding.inc",firm/"qfn_embedding.inc")
    for name,local in (("ck_decode_ids.i32","decode-ids.i32"),("ck_residual_gold.f32","residual-one-stream.f32")):
        if not (build/name).is_symlink(): (build/name).symlink_to(here/local)
    loader=insert(loader,"    lea rdi,[gop_guid]","    call qfn_load_embeddings\n")
    loader=insert(loader,"    call report_acpi","    call ck_compare_residuals\n")
    loader=insert(loader,'%include "discovery.inc"','%include "qfn_embedding.inc"\n')
    extra="\nreserve_align 16\nck_emb_chunks: resq CK_EMB_CHUNKS\nck_residual_scratch: resd 4*CK_EMB_WIDTH\n"
(firm/"loader.asm").write_text(loader)
(firm/"state.inc").write_text((base/"state.inc").read_text()+"""
reserve_align 16
ck_handles: resq 1
ck_handle_count: resq 1
ck_disk_io: resq 1
ck_block_io: resq 1
ck_disk_bytes: resq 1
ck_data_start: resq 1
ck_catalog: resq 1
ck_embedding_rows: resq 1
ck_count: resd 1
ck_media_id: resd 1
reserve_align 4096
ck_scratch: resb 4096
"""+extra)
env={**os.environ,"PATH":f"{root}/sysroot/usr/bin:"+os.environ["PATH"],"LD_LIBRARY_PATH":f"{root}/sysroot/usr/lib/x86_64-linux-gnu"}
efi=build/"BOOTX64_CK.EFI"
subprocess.run(["nasm","-Wall","-Werror",f"-I{base}/","-DGA10X_PAIR","-DGA10X_FOUR","-DGA10X_REDUCTION","-DFAST_DEV",
                "-f","bin","loader.asm","-o",efi],cwd=firm,env=env,check=True)
gsp=Path("/lib/firmware/nvidia/610.43.02/gsp_ga10x.bin")
mib=(efi.stat().st_size+gsp.stat().st_size+(1<<20)-1)//(1<<20)+12
media=(base/"tests/pair_media.sh").read_text().replace("truncate -s 112M",f"truncate -s {mib}M")
iso=here/"checkpoint-reader.iso"
subprocess.run(["bash","-s","--",gsp,efi,iso],input=media,text=True,cwd=firm,env=env,check=True)
with iso.open("rb") as f: print("ISO SHA256",hashlib.file_digest(f,"sha256").hexdigest())

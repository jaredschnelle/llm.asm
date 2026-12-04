"""Build the layer 0 collective on top of the verified rank-local output diagnostic."""
from pathlib import Path
import hashlib
import os
import shutil
import subprocess

here=Path(__file__).resolve().parent
root=here.parent.parent
parent=root/"runs/qfn-dn-out-1jlCpi"
base=root/"two-card/00-engine/baremetal"
prior=parent/"firmware"
work=here/"firmware"
driver=Path("drivers/nvidia_ga10x")

def overlay(src,dst,omit):
    dst.mkdir(exist_ok=True)
    for f in src.iterdir():
        link=dst/f.name
        if f.name not in omit and not link.is_symlink(): link.symlink_to(f)

def edit(text,old,new):
    if text.count(old)!=1: raise ValueError(old)
    return text.replace(old,new)

overlay(prior,work,{"drivers","build"})
overlay(prior/"drivers",work/"drivers",{"nvidia_ga10x"})
changed={"ga10x_dn_out.inc","ga10x_pair.inc","ga10x_pair_reduce.inc","ga10x_dn_collective.inc"}
overlay(prior/driver,work/driver,changed)
overlay(prior/"build",work/"build",{"BOOTX64_DNOUT.EFI"})
dst=work/driver
src=prior/driver
if (here/"reduced.f32").stat().st_size!=7*2560*4: raise ValueError("Incomplete collective reference")
shutil.copyfile(here/"reduced.f32",work/"build/reduced.f32")
shutil.copyfile(here/"ga10x_dn_collective.inc",dst/"ga10x_dn_collective.inc")
out=(src/"ga10x_dn_out.inc").read_text()
out=edit(out,"    xor r13d,r13d\n.tile:","    mov r12d,r13d                    ; verifier window in the live archive\n    xor r13d,r13d\n.tile:")
out=edit(out,"    inc ebx\n    cmp ebx,[rbp+4]","    call sum_archive_tile\n    test eax,eax\n    jz .done\n    inc ebx\n    cmp ebx,[rbp+4]")
(dst/"ga10x_dn_out.inc").write_text(out+'\n%include "drivers/nvidia_ga10x/ga10x_dn_collective.inc"\n')
pair=edit((src/"ga10x_pair.inc").read_text(),"QFN DNOUT requires exactly four","QFN DNSUM requires exactly four")
old="    call ga10x_dn_conv\n    test eax,eax\n    jz .fail\n"
(dst/"ga10x_pair.inc").write_text(edit(pair,old,old+"    call ga10x_dn_collective\n    test eax,eax\n    jz .fail\n"))
red=(src/"ga10x_pair_reduce.inc").read_text()
red=edit(red,"red_dispatch:\n    push rbx\n    push r12","""red_dispatch:
    mov rsi,RED_RANK0
    mov edx,RED_STRIDE
    mov rcx,RED_RES
; edi = token rows, rsi = rank 0 VA, edx = rank stride, rcx = additive output VA.
red_dispatch_at:
    push rbx
    push r13
    push r14
    push r15
    push r12
    mov r13,rsi
    mov r14d,edx
    mov r15,rcx""")
red=edit(red,"%assign rank 0\n%rep GA10X_RANKS\n    mov rax,RED_RANK0 + rank * RED_STRIDE",
         "    mov rax,r13\n%assign rank 0\n%rep GA10X_RANKS")
red=edit(red,"    mov [rbx+0x260 + rank * 8],rax\n","    mov [rbx+0x260 + rank * 8],rax\n    add rax,r14\n")
red=edit(red,"    mov rax,RED_RES\n    mov [rbx+0x260 + GA10X_RANKS * 8],rax","    mov [rbx+0x260 + GA10X_RANKS * 8],r15")
red=edit(red,"    call red_submit_prepared\n    pop r12\n    pop rbx","    call red_submit_prepared\n    pop r12\n    pop r15\n    pop r14\n    pop r13\n    pop rbx")
(dst/"ga10x_pair_reduce.inc").write_text(red)
env={**os.environ,"PATH":f"{root}/sysroot/usr/bin:"+os.environ["PATH"],"LD_LIBRARY_PATH":f"{root}/sysroot/usr/lib/x86_64-linux-gnu"}
efi=work/"build/BOOTX64_DNSUM.EFI"
subprocess.run(["nasm","-Wall","-Werror",f"-I{base}/","-DGA10X_PAIR","-DGA10X_FOUR","-DGA10X_REDUCTION","-DGA10X_QFN_W4",
                "-DQFN_DN_CONV","-DFAST_DEV","-f","bin","loader.asm","-o",str(efi)],cwd=work,env=env,check=True)
fw=Path("/lib/firmware/nvidia/610.43.02/gsp_ga10x.bin")
esp=(efi.stat().st_size+fw.stat().st_size+(1<<20)-1)//(1<<20)+12
media=edit((base/"tests/pair_media.sh").read_text(),"truncate -s 112M",f"truncate -s {esp}M")
iso=here/"ga10x-dn-collective.iso"
subprocess.run(["bash","-s","--",str(fw),str(efi),str(iso)],input=media,text=True,cwd=work,env=env,check=True)
runner=edit((parent/"pair_3090.py").read_text(),"QFN DNOUT requires exactly four","QFN DNSUM requires exactly four")
runner=edit(runner,"    if ple and hardware:",'''        for window in range(3):
            for rank in range(4):
                marker = f"QFN DNSUM window={window:016X} rank={rank:016X} PASS reduced FP32 rows".encode()
                if guest.expect_exact([marker,b"QFN DNSUM FAILED",*failures]) != 0:
                    raise RuntimeError(f"Collective output differs on window {window}, rank {rank}")
    if ple and hardware:''')
runner=edit(runner,"PASS gated norm and local output;","PASS complete four-rank collective; gated norm and local output;")
(here/"pair_3090.py").write_text(runner)
for name in ("test-pair.sh","pair-window.sh"):
    (here/name).write_text(edit((parent/name).read_text(),"ga10x-dn-out.iso","ga10x-dn-collective.iso"))
    subprocess.run(["bash","-n",here/name],check=True)
with iso.open("rb") as f: print("ISO SHA-256",hashlib.file_digest(f,"sha256").hexdigest())

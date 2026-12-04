"""Build the complete layer-zero expert arithmetic check with all groups on the checkpoint disk."""
import hashlib
import os
import struct
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
parent, golden = (Path(p).resolve() for p in sys.argv[1:3])
root=Path("/home/jafa/llm/experiments/dhd-uefi-3090")
base=root/"two-card/00-engine/baremetal"
src,fw=parent/"firmware",here/"firmware"
driver=Path("drivers/nvidia_ga10x")


def overlay(source,destination,excluded):
    destination.mkdir()
    for item in source.iterdir():
        if item.name not in excluded:
            (destination/item.name).symlink_to(item)


def edit(text,old,new):
    if text.count(old)!=1:
        raise ValueError(old)
    return text.replace(old,new)


overlay(src,fw,{"loader.asm","state.inc","drivers","build"})
overlay(src/"drivers",fw/"drivers",{"nvidia_ga10x"})
overlay(src/driver,fw/driver,{"ga10x_pair.inc","ga10x_m2.inc"})
overlay(src/"build",fw/"build",set())
loader=edit((src/"loader.asm").read_text(),"    call qfn_load_embeddings","    call qfn_load_embeddings\n    call qfn_load_expert_groups")
loader=edit(loader,'%include "qfn_embedding.inc"','%include "qfn_embedding.inc"\n%include "qfn_expert_disk.inc"')
key=hashlib.sha256(b"tp4/L00-expert-groups").digest()[:8]
(fw/"qfn_expert_disk.inc").write_text(f"%define XP_TENSOR_ID 0x{int.from_bytes(key,'little'):016x}\n"+(here/"qfn_expert_disk.inc").read_text())
(fw/"loader.asm").write_text(loader)
(fw/"state.inc").write_text((src/"state.inc").read_text()+"\nreserve_align 16\nxp_chunks: resq (2565+15)/16\n")
pair=(src/driver/"ga10x_pair.inc").read_text()
check="    call ga10x_expert_router\n    test eax,eax\n    jz .fail\n"
pair=edit(pair,check,check+check.replace("ga10x_expert_router","ga10x_expert_compute"))
pair=edit(pair,"QFN ROUTE requires exactly four","QFN EXPERT requires exactly four")
(fw/driver/"ga10x_pair.inc").write_text(pair+'\n%include "drivers/nvidia_ga10x/ga10x_expert_compute.inc"\n')
(fw/driver/"ga10x_expert_compute.inc").symlink_to(here/"ga10x_expert_compute.inc")
m2=(src/driver/"ga10x_m2.inc").read_text()
m2=edit(m2,"add rax,384*1024*1024","add rax,512*1024*1024")
m2=edit(m2,"mov edx,192                         ; rank scratch and resident expert groups",
        "mov edx,256                         ; rank scratch, resident expert groups and thread-local memory")
m2=edit(m2,"    mov rax,M2_VA_LMEM\n    shr rax,32","    mov rax,M2_VA_SMOKE_VRAM+0x18000000\n    shr rax,32")
m2=edit(m2,"(M2_VA_LMEM & 0xffffffff)","((M2_VA_SMOKE_VRAM+0x18000000) & 0xffffffff)")
m2=edit(m2,"mov dword [r8+rcx*4],0x40000","mov dword [r8+rcx*4],0x80000")
(fw/driver/"ga10x_m2.inc").write_text(m2)
build=fw/"build"
cubin=(root/"runs/qfn-dn-conv-SeqrcZ/flash.sm_86.cubin").read_bytes()
shoff=struct.unpack_from("<Q",cubin,40)[0]
stride,n,strings=struct.unpack_from("<HHH",cubin,58)
def section(i):
    return struct.unpack_from("<IIQQQQIIQQ",cubin,shoff+i*stride)
names=section(strings)[4]
for tag,length in (("gu",15360),("dn",6144)):
    matches=[]
    for i in range(n):
        ix,_,_,_,offset,size,*_=section(i)
        name=cubin[names+ix:cubin.index(0,names+ix)]
        if name.startswith((".text._ZN5flash8k_moe_"+tag+"ILi1E").encode()):
            matches.append(cubin[offset:offset+size])
    if len(matches)!=1 or len(matches[0])!=length:
        raise ValueError(tag)
    (build/("experts_"+tag+".sass")).write_bytes(matches[0])
with (build/"experts_offsets.bin").open("xb") as offsets,(build/"experts_reverse.bin").open("xb") as reverse,(build/"experts_partial.f32").open("xb") as partial:
    jobs=[]
    for rank in range(4):
        lookup=(golden/f"placement-{rank}.bin").read_bytes()[2565*4:]
        ndev=len(lookup)//4
        offsets.write(struct.pack("<I",reverse.tell()))
        reverse.write(struct.pack("<I",ndev)+lookup)
        jobs.append((golden/f"jobs-{rank}.bin").stat().st_size//4)
        partial.write((golden/f"rank-{rank}.bin").read_bytes()[-4*2560*4:])
runner=(parent/"pair_3090.py").read_text().replace("QFN ROUTE requires exactly four","QFN EXPERT requires exactly four")
runner=edit(runner,"/mnt/llm-experiments/staging/qfn-media-tMWnpZ/checkpoint/checkpoint.vmdk",str(here/"media/checkpoint.vmdk"))
runner=edit(runner,"    if ple and hardware:",f'''        for rank, jobs in enumerate({jobs!r}):
            mark=f"QFN EXPERT rank={{rank:016X}} jobs={{jobs:016X}} PASS live routed/shared expert partial".encode()
            if guest.expect_exact([mark,b"QFN EXPERT FAILED",*failures]) != 0:
                raise RuntimeError(f"Expert arithmetic failed on rank {{rank}}")
    if ple and hardware:''')
(here/"pair_3090.py").write_text(runner)
env=dict(os.environ,PATH=f"{root}/sysroot/usr/bin:"+os.environ["PATH"],
         LD_LIBRARY_PATH=str(root/"sysroot/usr/lib/x86_64-linux-gnu"))
efi=build/"BOOTX64_EXPERT.EFI"
subprocess.run(["nasm","-Wall","-Werror",f"-I{base}/","-DGA10X_PAIR","-DGA10X_FOUR","-DGA10X_REDUCTION",
                "-DGA10X_QFN_W4","-DQFN_DN_CONV","-DFAST_DEV","-f","bin","loader.asm","-o",efi],cwd=fw,env=env,check=True)
gsp=Path("/lib/firmware/nvidia/610.43.02/gsp_ga10x.bin")
mib=(gsp.stat().st_size+efi.stat().st_size+(1<<20)-1)//(1<<20)+12
media=edit((base/"tests/pair_media.sh").read_text(),"truncate -s 112M",f"truncate -s {mib}M")
iso=here/"ga10x-expert.iso"
subprocess.run(["bash","-s","--",gsp,efi,iso],input=media,text=True,cwd=fw,env=env,check=True)
(here/"pair-window.sh").write_text(edit((parent/"pair-window.sh").read_text(),"ga10x-router.iso",iso.name))
with iso.open("rb") as inp:
    print("Expert image SHA-256",hashlib.file_digest(inp,"sha256").hexdigest())

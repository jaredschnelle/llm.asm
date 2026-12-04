"""Build a private QEMU image connecting checkpoint token IDs to the four DeltaNet input projections."""
from pathlib import Path
import hashlib
import os
import shutil
import struct
import subprocess

here = Path(__file__).resolve().parent
root = Path("/home/jafa/llm/experiments/dhd-uefi-3090")
staging = Path("/mnt/llm-experiments/staging")
qsa = staging/"qfn-qsa3-dNhCIX"
resident = staging/"qfn-resident-buhkMN"
reference = staging/"qfn-hyper-nLJVAA"
base = root/"two-card/00-engine/baremetal"
source, fw = qsa/"firmware", here/"firmware"
drivers = Path("drivers/nvidia_ga10x")
build = fw/"build"
env = dict(os.environ, PATH=f"{root}/sysroot/usr/bin:"+os.environ["PATH"],
           LD_LIBRARY_PATH=str(root/"sysroot/usr/lib/x86_64-linux-gnu"))

def overlay(old,new,excluded):
    new.mkdir()
    for item in old.iterdir():
        if item.name not in excluded: (new/item.name).symlink_to(item)

def edit(text,old,new):
    if text.count(old)!=1: raise ValueError(old)
    return text.replace(old,new)

def checked_bytes(path,size):
    contents = path.read_bytes()
    if len(contents)!=size: raise ValueError(path)
    return contents

overlay(source,fw,{"drivers","build","loader.asm","state.inc"})
overlay(source/"drivers",fw/"drivers",{"nvidia_ga10x"})
overlay(source/drivers,fw/drivers,{"ga10x_m2.inc","ga10x_pair.inc"})
overlay(source/"build",build,set())
names={"down":"7k_hcd_sILi1E","mid":"12k_hc_mid_decE","up":"5k_hcuILi1E"}
cubin=(root/"runs/qfn-dn-conv-SeqrcZ/flash.sm_86.cubin").read_bytes()
off=struct.unpack_from("<Q",cubin,40)[0]
stride,n,string_idx=struct.unpack_from("<HHH",cubin,58)
def section(i): return struct.unpack_from("<IIQQQQIIQQ",cubin,off+i*stride)
strings=section(string_idx)[4]
for name,symbol in names.items():
    matches=[]
    for i in range(n):
        ix,_,_,_,start,size,*_=section(i)
        key=cubin[strings+ix:cubin.index(0,strings+ix)].decode()
        if key.startswith(".text._ZN5flash"+symbol): matches.append(cubin[start:start+size])
    if len(matches)!=1 or len(matches[0])!={"down":0x2980,"mid":0x3300,"up":0x4600}[name]:
        raise ValueError(symbol)
    (build/f"hc_{name}.sass").write_bytes(matches[0])

(build/"ck_constants.inc").symlink_to(resident/"refs/constants.inc")
(fw/"qfn_disk.inc").symlink_to(resident/"qfn_disk.inc")
emb=(resident/"qfn_embedding.inc").read_text().split("ck_compare_residuals:",1)[0]
(fw/"qfn_embedding.inc").write_text(emb)
loader=(source/"loader.asm").read_text()
loader=edit(loader,"    lea rdi,[gop_guid]","    call ck_open\n    call qfn_load_embeddings\n    say hc_loaded\n    lea rdi,[gop_guid]")
loader=edit(loader,'%include "discovery.inc"','%include "qfn_disk.inc"\n%include "qfn_embedding.inc"\nhc_loaded: db "QFN HC resident vocabulary ready",13,10,0\n%include "discovery.inc"')
(fw/"loader.asm").write_text(loader)
state=(resident/"firmware/state.inc").read_text()
extra=state[state.rindex("ck_handles:"):]
extra=extra.split("ck_residual_scratch:",1)[0]
(fw/"state.inc").write_text((source/"state.inc").read_text()+"\nreserve_align 16\n"+extra+"\nreserve_align 16\nhc_host_residual: resd 4*4*CK_EMB_WIDTH\n")

m2=(source/drivers/"ga10x_m2.inc").read_text()
m2=edit(m2,"    add qword [GPU_FIELD(m2_vram_cur)],0x200000\n    mov edx,1                           ; 1 x 2 MiB huge page",
        """    mov rax,rsi
    add rax,16*1024*1024
    jc .err10
    cmp rax,[GPU_FIELD(m2_vram_limit)]
    ja .err10
    mov [GPU_FIELD(m2_vram_cur)],rax
    mov edx,8                           ; 8 x 2 MiB pages""")
(fw/drivers/"ga10x_m2.inc").write_text(m2)
pair=(source/drivers/"ga10x_pair.inc").read_text()
call="    call ga10x_qsa_projection\n    test eax,eax\n    jz .fail\n"
pair=edit(pair,call,call+call.replace("ga10x_qsa_projection","ga10x_hc_input"))
pair=edit(pair,"QFN QSA3 requires exactly four","QFN HC requires exactly four")
(fw/drivers/"ga10x_pair.inc").write_text(pair+'\n%include "drivers/nvidia_ga10x/ga10x_hc_input.inc"\n')
if (reference/"projections.log").read_text().count("5 warps, two 4x4096 outputs")!=4:
    raise ValueError("Stock W4h scheduling changed")
(fw/drivers/"ga10x_hc_input.inc").write_text("%define HC_W4_THREADS 160\n"+(here/"ga10x_hc_input.inc").read_text())

weights=reference/"packed/L00-attn.bin"
if hashlib.sha256(weights.read_bytes()).hexdigest()!="9f4eb37294d58b3511127c29cb05ab0a75cc1396a189d3b695ae03160bc3b60e":
    raise ValueError("Layer 0 mixer weights changed")
(build/"hc_weights.bin").symlink_to(weights)
ids=struct.unpack("<3212i",checked_bytes(resident/"decode-ids.i32",3212*4))
tokens=ids[16:20]+ids[1622:1626]
if tokens[0]==tokens[4]: raise ValueError("Expected distinct first tokens")
(build/"hc_test_ids.bin").write_bytes(struct.pack("<8i",*tokens))
with (build/"hc_mix_gold.bin").open("xb") as mix,(build/"hc_proj_gold.bin").open("xb") as proj:
    for p in range(2):
        pre=reference/"golden-distinct"/f"prompt-{p}-pos-16"
        for suffix,length in [("x.bf16",20480),("xh.f16",20480),("inject.f32",64)]:
            mix.write(checked_bytes(Path(str(pre)+"-"+suffix),length))
        for r in range(4):
            proj.write(checked_bytes(reference/"mixed-projections"/f"prompt-{p}-r{r}.f32",65536))
efi=build/"BOOTX64_HC.EFI"
subprocess.run(["nasm","-Wall","-Werror",f"-I{base}/","-DGA10X_PAIR","-DGA10X_FOUR","-DGA10X_REDUCTION",
                "-DGA10X_QFN_W4","-DQFN_DN_CONV","-DFAST_DEV","-f","bin","loader.asm","-o",efi],cwd=fw,env=env,check=True)
gsp=Path("/lib/firmware/nvidia/610.43.02/gsp_ga10x.bin")
mib=(efi.stat().st_size+gsp.stat().st_size+(1<<20)-1)//(1<<20)+12
media=edit((base/"tests/pair_media.sh").read_text(),"truncate -s 112M",f"truncate -s {mib}M")
iso=here/"ga10x-hc-input.iso"
subprocess.run(["bash","-s","--",gsp,efi,iso],input=media,text=True,cwd=fw,env=env,check=True)
runner=edit((qsa/"pair_3090.py").read_text(),"QFN QSA3 requires exactly four","QFN HC requires exactly four")
line='    guest.expect_exact(b"ExitBootServices OK")'
runner=edit(runner,line,'    guest.expect_exact(b"QFN HC resident vocabulary ready")\n'+line)
runner=edit(runner,'    if ple and hardware:', '''        for rank in range(4):
            for prompt in range(2):
                marker = f"QFN HC rank={rank:016X} prompt={prompt:016X} PASS resident embedding, live mixer, DeltaNet W4h input projection".encode()
                outcome=guest.expect_exact([marker,b"QFN HC FAILED",*failures])
                if outcome==1:
                    guest.expect_exact(b"PAIR FAILED")
                if outcome!=0:
                    raise RuntimeError(f"Mixer or DeltaNet input projection differs on rank {rank}, prompt {prompt}")
    if ple and hardware:''')
disk=staging/"qfn-media-tMWnpZ/checkpoint/checkpoint.vmdk"
runner=edit(runner,'"-cdrom", str(args.iso), *devices]',f'''"-cdrom", str(args.iso), "-drive",
               "if=none,id=model,format=vmdk,readonly=on,file={disk}",
               "-device","virtio-blk-pci,drive=model,bus=pcie.0,addr=13", *devices]''')
(here/"pair_3090.py").write_text(runner)
(here/"pair-window.sh").write_text(edit((qsa/"pair-window.sh").read_text(),"ga10x-qsa-projection.iso",iso.name))
with iso.open("rb") as f: print("ISO",hashlib.file_digest(f,"sha256").hexdigest())

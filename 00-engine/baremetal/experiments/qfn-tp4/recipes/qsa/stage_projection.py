"""Stage the layer 3 QSA projections after the full layer 0 collective in a private checkout."""
from pathlib import Path
import ctypes
import hashlib
import os
import re
import shutil
import struct
import subprocess

here=Path(__file__).resolve().parent
root=Path("/home/jafa/llm/experiments/dhd-uefi-3090")
previous=root/"runs/qfn-dn-reduce-ySeGX1"
data=Path("/mnt/llm-experiments/staging/qfn-qsa-pack-BQV20Q")
base=root/"two-card/00-engine/baremetal"
src=previous/"firmware"
fw=here/"firmware"
drv=Path("drivers/nvidia_ga10x")
build=fw/"build"
env={**os.environ,"PATH":f"{root}/sysroot/usr/bin:"+os.environ["PATH"],"LD_LIBRARY_PATH":f"{root}/sysroot/usr/lib/x86_64-linux-gnu"}

def overlay(a,b,skip):
    b.mkdir()
    for f in a.iterdir():
        if f.name not in skip: (b/f.name).symlink_to(f)

def replace(s,a,b):
    if s.count(a)!=1: raise ValueError(a)
    return s.replace(a,b)

def digest(path):
    with path.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()

cubin=root/"runs/qfn-pack-F3nKRn/gemv.sm_86.cubin"
def section(data,symbol):
    off=struct.unpack_from("<Q",data,40)[0]
    size,n,names=struct.unpack_from("<HHH",data,58)
    def info(i): return struct.unpack_from("<IIQQQQIIQQ",data,off+i*size)
    name_offset=info(names)[4]
    matches=[]
    for i in range(n):
        name,_,_,_,start,length,*_=info(i)
        decoded=data[name_offset+name:data.index(0,name_offset+name)].decode()
        if decoded.startswith(".text.") and symbol in decoded: matches.append(data[start:start+length])
    if len(matches)!=1: raise ValueError(symbol)
    return matches[0]

def verify_abi(asm):
    kernels={"gemv_w8_kernelE":asm.split("rec_launch_shape QSA_TILE/16,1,160",1)[1].split(".index:",1)[0],
             "gemv_w16_kernelILi1EE":asm.split("rec_launch_shape QSA_TILE/16,1,256",1)[1].split(".submit:",1)[0]}
    actual={k:set() for k in kernels}
    proc=subprocess.Popen(["/usr/local/cuda/bin/cuobjdump","--dump-elf",cubin],stdout=subprocess.PIPE,text=True)
    current=None
    for line in proc.stdout:
        if line.startswith("."):
            current=next((k for k in kernels if line.startswith(".nv.info.") and k in line),None)
        if current and (m:=re.search(r"Ordinal\s*:\s*0x\w+\s+Offset\s*:\s*(0x\w+)\s+Size\s*:\s*(0x\w+)",line)):
            actual[current].add((0x160+int(m[1],16),int(m[2],16)))
    if proc.wait(): raise RuntimeError("cuobjdump failed")
    for k,source in kernels.items():
        native={(int(v,16),8) for v in re.findall(r"rec_ptr (0x[0-9a-f]+)",source)}
        for size,addr in re.findall(r"mov (dword |qword )?\[rdi\+(0x[0-9a-f]+)\]",source):
            native.add((int(addr,16),4 if size=="dword " else 8))
        if len(native)!=8 or native!=actual[k]: raise ValueError((k,native,actual[k]))
        print(k,"all eight parameter offsets and widths match")

assembly=(here/"ga10x_qsa_projection.inc").read_text()
verify_abi(assembly)
pick=ctypes.CDLL("/home/jafa/llm/chevron/bin/libqflash.so")._Z10pick_warpsiib
if (pick(256,20,1),pick(40,160,0))!=(5,8): raise ValueError("Stock warp counts changed")
overlay(src,fw,{"drivers","build"})
overlay(src/"drivers",fw/"drivers",{"nvidia_ga10x"})
overlay(src/drv,fw/drv,{"ga10x_pair.inc","ga10x_qsa_projection.inc"})
overlay(src/"build",build,{"BOOTX64_DNSUM.EFI"})
text=(src/drv/"ga10x_pair.inc").read_text()
old="    call ga10x_dn_collective\n    test eax,eax\n    jz .fail\n"
text=replace(text,old,old+"    call ga10x_qsa_projection\n    test eax,eax\n    jz .fail\n")
text=replace(text,"QFN DNSUM requires exactly four","QFN QSA3 requires exactly four")
(fw/drv/"ga10x_pair.inc").write_text(text+'\n%include "drivers/nvidia_ga10x/ga10x_qsa_projection.inc"\n')
(fw/drv/"ga10x_qsa_projection.inc").write_text(assembly)
binary=section(cubin.read_bytes(),"gemv_w8_kernelE")
if len(binary)!=8960: raise ValueError("Wrong kernel image size")
(build/"qsa_w8.sass").write_bytes(binary)
packed=data/"packed-sm86"; golden=data/"golden-sm86"
with (build/"qsa_input_ranks.bin").open("xb") as out:
    for rank in range(4):
        prefix=f"L03-r{rank}"
        for path in (packed/(prefix+"-qkv.bin"),golden/(prefix+"-qkv.f32")):
            with path.open("rb") as f: shutil.copyfileobj(f,out)
if len({digest(golden/f"L03-r{r}-index.f32") for r in range(4)})!=1: raise ValueError("Replicated indexer output differs")
(build/"qsa_index.bin").write_bytes((packed/"L03-index.bin").read_bytes()+(golden/"L03-r0-index.f32").read_bytes())
efi=build/"BOOTX64_QSA3.EFI"
subprocess.run(["nasm","-Wall","-Werror",f"-I{base}/","-DGA10X_PAIR","-DGA10X_FOUR","-DGA10X_REDUCTION","-DGA10X_QFN_W4",
                "-DQFN_DN_CONV","-DFAST_DEV","-f","bin","loader.asm","-o",efi],cwd=fw,env=env,check=True)
gsp=Path("/lib/firmware/nvidia/610.43.02/gsp_ga10x.bin")
mib=(efi.stat().st_size+gsp.stat().st_size+(1<<20)-1)//(1<<20)+12
media=replace((base/"tests/pair_media.sh").read_text(),"truncate -s 112M",f"truncate -s {mib}M")
iso=here/"ga10x-qsa-projection.iso"
subprocess.run(["bash","-s","--",gsp,efi,iso],input=media,text=True,cwd=fw,env=env,check=True)
runner=replace((previous/"pair_3090.py").read_text(),"QFN DNSUM requires exactly four","QFN QSA3 requires exactly four")
runner=replace(runner,"    if ple and hardware:",'''        for rank in range(4):
            marker = f"QFN QSA3 rank={rank:016X} PASS 16384 QKV/gate and 2560 indexer FP32 words".encode()
            if guest.expect_exact([marker,b"QFN QSA3 FAILED",*failures]) != 0:
                raise RuntimeError(f"Layer 3 QSA projection differs on rank {rank}")
    if ple and hardware:''')
(here/"pair_3090.py").write_text(runner)
(here/"pair-window.sh").write_text(replace((previous/"pair-window.sh").read_text(),"ga10x-dn-collective.iso",iso.name))
subprocess.run(["bash","-n",here/"pair-window.sh"],check=True)
print(f"ISO {digest(iso)} {iso}")

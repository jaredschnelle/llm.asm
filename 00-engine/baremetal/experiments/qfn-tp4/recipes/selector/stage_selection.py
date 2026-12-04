from pathlib import Path
import hashlib
import os
import struct
import subprocess

here=Path(__file__).resolve().parent
root=Path("/home/jafa/llm/experiments/dhd-uefi-3090")
base=root/"two-card/00-engine/baremetal"
old=Path("/mnt/llm-experiments/staging/qfn-hc-stock-Km0fWA")
src,fw=old/"firmware",here/"firmware"
driver=Path("drivers/nvidia_ga10x")
def overlay(a,b,skip):
    b.mkdir()
    for item in a.iterdir():
        if item.name not in skip: (b/item.name).symlink_to(item)
def edit(txt,a,b):
    if txt.count(a)!=1: raise ValueError(a)
    return txt.replace(a,b)
overlay(src,fw,{"drivers","build"})
overlay(src/"drivers",fw/"drivers",{"nvidia_ga10x"})
overlay(src/driver,fw/driver,{"ga10x_pair.inc"})
overlay(src/"build",fw/"build",set())
pair=(src/driver/"ga10x_pair.inc").read_text()
hook="    call ga10x_hc_input\n    test eax,eax\n    jz .fail\n"
pair=edit(pair,hook,hook+hook.replace("ga10x_hc_input","ga10x_idx_select"))
pair=edit(pair,"QFN HC requires exactly four","QFN IDX requires exactly four")
(fw/driver/"ga10x_pair.inc").write_text(pair+'\n%include "drivers/nvidia_ga10x/ga10x_idx_select.inc"\n')
(fw/driver/"ga10x_idx_select.inc").symlink_to(here/"ga10x_idx_select.inc")
(fw/"build/selection.bin").symlink_to(here/"selection.bin")
binary=(here/"selector.cubin").read_bytes()
start=struct.unpack_from("<Q",binary,40)[0]
stride,n,strings=struct.unpack_from("<HHH",binary,58)
def sec(i): return struct.unpack_from("<IIQQQQIIQQ",binary,start+i*stride)
names=sec(strings)[4]
for symbol,target in (("local_keys","idx_local"),("select_staged","idx_global")):
    match=[]
    for i in range(n):
        name,_,_,_,off,length,*_=sec(i)
        if binary[names+name:binary.index(0,names+name)]==(".text."+symbol).encode(): match.append(binary[off:off+length])
    if len(match)!=1: raise ValueError(symbol)
    (fw/"build"/(target+".sass")).write_bytes(match[0])
env={**os.environ,"PATH":f"{root}/sysroot/usr/bin:"+os.environ["PATH"],"LD_LIBRARY_PATH":str(root/"sysroot/usr/lib/x86_64-linux-gnu")}
efi=fw/"build/BOOTX64_IDX.EFI"
subprocess.run(["nasm","-Wall","-Werror",f"-I{base}/","-DGA10X_PAIR","-DGA10X_FOUR","-DGA10X_REDUCTION",
                "-DGA10X_QFN_W4","-DQFN_DN_CONV","-DFAST_DEV","-f","bin","loader.asm","-o",efi],cwd=fw,env=env,check=True)
gsp=Path("/lib/firmware/nvidia/610.43.02/gsp_ga10x.bin")
mib=(efi.stat().st_size+gsp.stat().st_size+(1<<20)-1)//(1<<20)+12
media=edit((base/"tests/pair_media.sh").read_text(),"truncate -s 112M",f"truncate -s {mib}M")
iso=here/"ga10x-index.iso"
subprocess.run(["bash","-s","--",gsp,efi,iso],input=media,text=True,cwd=fw,env=env,check=True)
runner=edit((old/"pair_3090.py").read_text(),"QFN HC requires exactly four","QFN IDX requires exactly four")
runner=edit(runner,"    if ple and hardware:",'''        for rank in range(4):
            marker=f"QFN IDX rank={rank:016X} PASS eight rows, ordered block IDs, counts and unused slots".encode()
            outcome=guest.expect_exact([marker,b"QFN IDX FAILED",*failures])
            if outcome==1: guest.expect_exact(b"PAIR FAILED")
            if outcome!=0: raise RuntimeError(f"Block selector failed on rank {rank}")
    if ple and hardware:''')
(here/"pair_3090.py").write_text(runner)
(here/"pair-window.sh").write_text(edit((old/"pair-window.sh").read_text(),"ga10x-hc-input.iso",iso.name))
with iso.open("rb") as f: print("ISO",hashlib.file_digest(f,"sha256").hexdigest())

"""Stage an opening MoE layer with device-selected expert reads after ExitBootServices."""
from pathlib import Path
import os
import struct
import subprocess
import sys

parent, run, packed, media = (Path(arg).resolve(strict=True) for arg in sys.argv[1:5])
here = Path(__file__).resolve().parent
root = Path("/home/jafa/llm/experiments/dhd-uefi-3090")
base = root/"two-card/00-engine/baremetal"
driver = Path("drivers/nvidia_ga10x")
src, fw = parent/"firmware", here/"firmware"
trace = run/"trace"


def overlay(old, new, exclude):
    new.mkdir()
    for p in old.iterdir():
        if p.name not in exclude:
            (new/p.name).symlink_to(p)


def edit(text,old,new):
    if text.count(old) != 1:
        raise ValueError(old)
    return text.replace(old,new)


def read(path,n):
    data = path.read_bytes()
    if len(data) != n:
        raise ValueError(path)
    return data


overlay(src,fw,{"state.inc","discovery.inc","runtime.inc","drivers","build"})
overlay(src/"drivers",fw/"drivers",{"nvidia_ga10x"})
overlay(src/driver,fw/driver,{"ga10x_pair.inc"})
overlay(src/"build",fw/"build",set())
build = fw/"build"
(fw/"state.inc").write_text((src/"state.inc").read_text()+"""
reserve_align 8
vb_record: resq 1
vb_ecam: resq 1
vb_common: resq 1
vb_notify_addr: resq 1
vb_device: resq 1
vb_multiplier: resd 1
vb_notify_len: resd 1
reserve_align 4096
vb_qdesc: resb 8*16
vb_avail: resb 4+8*2+2
reserve_align 4
vb_used: resb 4+8*8+2
reserve_align 16
vb_request: resb 16
vb_status: resb 1
reserve_align 4096
vb_buffer: resb 506880
""")
pciscan = (src/"discovery.inc").read_text()
pciscan = edit(pciscan,"    mov [rdi+4],eax\n    call gpu_match_pci_id","""    mov [rdi+4],eax
    cmp eax,0x10421af4               ; modern virtio block device
    jne .ordinary_device
    cmp bl,0xa0                      ; experiment's second disk, 00:14.0
    jne .ordinary_device
    test r14d,r14d
    jnz .ordinary_device
    cmp word [r13+8],0               ; PCI segment zero
    jne .ordinary_device
    mov [vb_ecam],rsi
    mov [vb_record],rdi
.ordinary_device:
    call gpu_match_pci_id""")
(fw/"discovery.inc").write_text(pciscan)
runtime=edit((src/"runtime.inc").read_text(),"    mov rdi,[r12+56]\n    test rdi,rdi",
             """    mov rdi,[r12+56]              ; GA102's assigned ECAM page
    cmp r12,[vb_record]
    jne .device_ecam
    mov rdi,[vb_ecam]               ; block-device ECAM has its own record
.device_ecam:
    test rdi,rdi""")
(fw/"runtime.inc").write_text(runtime)
guard = "\n    test eax,eax\n    jz .fail\n"
pair=edit((src/driver/"ga10x_pair.inc").read_text(),"ga10x_pair_test:\n","ga10x_pair_test:\n    call vb_init"+guard)
pair=edit(pair,"    call od_layer1"+guard,"    call od_layer1"+guard+"    call fm_layer1"+guard)
(fw/driver/"ga10x_pair.inc").write_text(pair+'\n%include "qfn_virtio_experts.inc"\n%include "drivers/nvidia_ga10x/ga10x_open_moe.inc"\n')
(fw/"qfn_virtio_experts.inc").symlink_to(here/"qfn_virtio_experts.inc")
(fw/driver/"ga10x_open_moe.inc").symlink_to(here/"ga10x_open_moe.inc")
(build/"expert_checks.inc").symlink_to(media/"expert_checks.inc")
(build/"fm_mixer.bin").symlink_to(packed/"L01-mlp.bin")
(build/"fm_router.bin").write_bytes(read(trace/"L01-r0-router-q.bin",528*2560)+read(trace/"L01-r0-router-s.bin",528*2560//64))
fields=(("attn-sum",40960),("mlp-r",163840),("mlp-inj",64),("mlp-x",20480),("mlp-xh",20480),
        ("expert-ids",160),("expert-weights",160),("expert-shared",16),("job-count",4),
        ("expert-part",40960),("expert-sum",40960))
exit_res=read(run/"opening.f32",48*163840)[163840:2*163840]
assignment=[0]*2565
with (build/"fm_maps.bin").open("xb") as maps, (build/"fm_ref.bin").open("xb") as refs:
    for rank in range(4):
        prefix=f"L01-r{rank}-"
        raw=read(trace/(prefix+"group-map.bin"),2565*4)
        groupmap=struct.unpack("<2565i",raw)
        reverse=sorted((slot,g) for g,slot in enumerate(groupmap) if slot>=0)
        if not 0<len(reverse)<=642 or any(s!=i for i,(s,g) in enumerate(reverse)):
            raise ValueError(f"invalid local placement on rank {rank}")
        for _,g in reverse: assignment[g]+=1
        keys=[g for _,g in reverse]+[-1]*(642-len(reverse))
        maps.write(struct.pack("<I",len(reverse))+raw+struct.pack("<642i",*keys))
        for label,n in fields:
            refs.write(read(trace/(prefix+label+".bin"),n))
        refs.write(exit_res)
if any(n!=1 for n in assignment):
    raise ValueError("Each expert group must belong to one rank")
runner=(parent/"pair_3090.py").read_text()
runner=edit(runner,'    guest.expect_exact(b"ExitBootServices OK")','''    guest.expect_exact(b"ExitBootServices OK")
    if dn_conv and guest.expect_exact([b"QFN EXPERT DISK PASS after ExitBootServices: 49 layers, 4 group CRCs",b"QFN EXPERT DISK FAILED",b"m0> "]) != 0:
        raise RuntimeError("Native expert disk validation failed")''')
anchor='    if guest.expect_exact([b"m0> ", b"PAIR FAILED", b"REDUCE FAILED"])'
runner=edit(runner,anchor,'''        for rank in range(4):
            marker = f"QFN LAYER 1 rank={rank:016X} PASS attention reduction, MLP mixer, disk experts and final residual".encode()
            if guest.expect_exact([marker,b"QFN LAYER 1 FAILED",*failures]) != 0:
                raise RuntimeError(f"Opening MoE failed on rank {rank}")
'''+anchor)
runner=edit(runner,'    parser.add_argument("--ovmf",','    parser.add_argument("--expert-disk", type=Path, required=True)\n    parser.add_argument("--ovmf",')
runner=edit(runner,'"virtio-blk-pci,drive=model,bus=pcie.0,addr=13", *devices]', '''"virtio-blk-pci,drive=model,bus=pcie.0,addr=13",
               "-drive", f"if=none,id=experts,format=vmdk,readonly=on,file={args.expert_disk.resolve()}",
               "-device", "virtio-blk-pci,drive=experts,disable-legacy=on,bus=pcie.0,addr=14", *devices]''')
(here/"pair_3090.py").write_text(runner)
iso=here/"ga10x-open-moe.iso"
window=edit((parent/"pair-window.sh").read_text(),"ga10x-open-dn.iso",iso.name)
(here/"pair-window.sh").write_text(edit(window,'checks=(--four --qfn --dn-conv)',f'checks=(--four --qfn --dn-conv --expert-disk "{media}/experts.vmdk")'))
efi=build/"BOOTX64_OPEN_MOE.EFI"
env=dict(os.environ,PATH=f"{root}/sysroot/usr/bin:"+os.environ["PATH"],LD_LIBRARY_PATH=str(root/"sysroot/usr/lib/x86_64-linux-gnu"))
defines=("GA10X_PAIR","GA10X_FOUR","GA10X_REDUCTION","GA10X_QFN_W4","QFN_DN_CONV","FAST_DEV")
subprocess.run(["nasm","-Wall","-Werror",f"-I{base}/",*(f"-D{d}" for d in defines),"-f","bin","loader.asm","-o",efi],cwd=fw,env=env,check=True)
gsp=Path("/lib/firmware/nvidia/610.43.02/gsp_ga10x.bin")
mib=(gsp.stat().st_size+efi.stat().st_size+(1<<20)-1)//(1<<20)+12
script=edit((base/"tests/pair_media.sh").read_text(),"truncate -s 112M",f"truncate -s {mib}M")
subprocess.run(["bash","-s","--",gsp,efi,iso],input=script,text=True,cwd=fw,env=env,check=True)

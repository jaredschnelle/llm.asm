"""Stage the full opening with one reusable layer packet in guest RAM."""
from pathlib import Path
import os
import subprocess
import sys


parent,media=(Path(x).resolve(strict=True) for x in sys.argv[1:])
here=Path(__file__).resolve().parent
root=Path("/home/jafa/llm/experiments/dhd-uefi-3090")
base=root/"two-card/00-engine/baremetal"
drv=Path("drivers/nvidia_ga10x")
src,fw=parent/"firmware",here/"firmware"


def change(text,old,new):
    if text.count(old)!=1:
        raise ValueError(old)
    return text.replace(old,new)


def overlay(old,new,omit):
    new.mkdir()
    for p in old.iterdir():
        if p.name not in omit:
            (new/p.name).symlink_to(p)


overlay(src,fw,{"state.inc","loader.asm","drivers","build","qfn_virtio_experts.inc"})
overlay(src/"drivers",fw/"drivers",{"nvidia_ga10x"})
overlay(src/drv,fw/drv,{"ga10x_pair.inc","ga10x_open_dn.inc","ga10x_open_moe.inc","ga10x_open_sparse.inc","ga10x_m2.inc"})
build=fw/"build"
unused={"fm_mixer.bin","fm_router.bin","fm_ref.bin","fm_maps.bin","fm_desc.inc","od_desc.inc",
        "od_weights.bin","od_oracles.bin","od_mixer.bin","L03-norms.bin","qs_mixer.bin","qs_out_weights.bin",
        "qs_refs.bin","qs_cache_ref.bin"}
overlay(src/"build",build,unused)
for name in ("tr_constants.inc","tr_records.inc"):
    (build/name).symlink_to(media/name)
table=[]
for v in range(256):
    crc=v
    for _ in range(8):
        crc=(crc>>1)^(0xedb88320 if crc&1 else 0)
    table.append(f"0x{crc:08x}")
(build/"tr_crc.inc").write_text("".join("    dd "+",".join(table[i:i+8])+"\n" for i in range(0,256,8)))
(fw/"state.inc").write_text((src/"state.inc").read_text()+"\nreserve_align 4096\ntr_slab: resb TR_BUFFER_SIZE\n")
loader=(src/"loader.asm").read_text()
loader=change(loader,"    lea rdi,[od_desc]\n    mov esi,open_rank_count\n    call od_load_matrices\n","")
(fw/"loader.asm").write_text('%include "build/tr_constants.inc"\n'+loader)
vb=(src/"qfn_virtio_experts.inc").read_text()
vb=change(vb,"mov ecx,VB_CAPACITY","mov ecx,TR_CAPACITY")
vb=change(vb,"cmp dword [rdx],VB_CAPACITY","cmp dword [rdx],TR_CAPACITY")
vb=change(vb,"    say vb_pass\n","""    say vb_pass
    mov r15d,6
    mov edi,1
    call tr_load
    test eax,eax
    jz .fail
    mov edi,47
    call tr_load
    test eax,eax
    jz .fail
    say tr_disk_pass
""")
(fw/"qfn_virtio_experts.inc").write_text(vb)
pair=(src/drv/"ga10x_pair.inc").read_text()
(fw/drv/"ga10x_pair.inc").write_text(pair+'\n%include "drivers/nvidia_ga10x/ga10x_stream_trunk.inc"\n')
(fw/drv/"ga10x_stream_trunk.inc").symlink_to(here/"ga10x_stream_trunk.inc")
m2=(src/drv/"ga10x_m2.inc").read_text()
m2=change(m2,"add rax,512*1024*1024","add rax,640*1024*1024")
m2=change(m2,"mov edx,256                         ; rank scratch, resident expert groups and thread-local memory",
          "mov edx,320                         ; rank scratch, experts, TLS and independent layer histories")
(fw/drv/"ga10x_m2.inc").write_text(m2)
dn=(src/drv/"ga10x_open_dn.inc").read_text()
dn=dn[:dn.index('align 16, db 0\nod_mix:')]
dn=dn[:dn.index('; rdi = table of descriptors')]+dn[dn.index('%macro od_matrix'): ]
(fw/drv/"ga10x_open_dn.inc").write_text(dn)
fm=(src/drv/"ga10x_open_moe.inc").read_text()
fm=fm[:fm.index("opening_dn_layers:")]+fm[fm.index("; rdi points to the current layer descriptor."):]
fm=fm[:fm.index("align 16, db 0\nfm_mixer:")]
(fw/drv/"ga10x_open_moe.inc").write_text(fm)
qs=(src/drv/"ga10x_open_sparse.inc").read_text()
qs=change(qs,"imul eax,r13d,QSA_RANK_BYTES","imul eax,r13d,QSA_QBYTES+QSA_SBYTES")
qs=change(qs,"lea r14,[qsa_qkv]","lea r14,[tr_slab+TR_QS_QKV]")
qs=change(qs,"qs_upload HC_W,[qsa_index]","qs_upload HC_W,[tr_slab+TR_QS_INDEX]")
qs=qs[:qs.index("qs_norms: incbin")]+"""
qs_norms equ tr_slab+TR_QS_NORM
qs_mixer equ tr_slab+TR_ATTN_MIX
qs_refs equ tr_slab+TR_QS_REFS
qs_cache equ tr_slab+TR_QS_CACHE
qs_out equ tr_slab+TR_QS_OUT
"""
state="""; Flat four-row KV, a 32-row pending index ring and the pooled block key
; live in this sparse layer's own 64 KiB history, including across MoE.
%macro tr_sp_address 1
    mov eax,[fm_desc]
    shr eax,2
    shl eax,16
    mov rcx,M2_VA_SMOKE_VRAM+0x24800000+%1
    add rax,rcx
%endmacro
"""
qs=state+qs
for old,off in (("0x178,QS_KV",0),("0x168,QS_KV",0),("0x178,QS_TAIL",8192),("0x180,QS_POOL",32768)):
    dest=old.split(",")[0]
    qs=change(qs,"    rec_ptr "+old,f"    tr_sp_address {off}\n    mov [rdi+{dest}],rax")
qs=change(qs,"    qs_check QS_TAIL,","    tr_sp_address 8192\n    qs_check rax,")
qs=change(qs,"    hc_check QS_KV,","    tr_sp_address 0\n    hc_check rax,")
qs=change(qs,"    hc_check QS_POOL,","    tr_sp_address 32768\n    hc_check rax,")
(fw/drv/"ga10x_open_sparse.inc").write_text(qs)
runner=(parent/"pair_3090.py").read_text()
runner=change(runner,"for layer in (1, 2, 3):","for layer in range(1,48):")
runner=change(runner,"if layer == 3:","if layer%4 == 3:")
anchor='        raise RuntimeError("Native expert disk validation failed")\n'
runner=change(runner,anchor,anchor+'''    if dn_conv and guest.expect_exact([b"QFN TRUNK DISK PASS first and last packets after ExitBootServices",b"QFN EXPERT DISK FAILED",b"m0> "]) != 0:
        raise RuntimeError("Layer packet checksum failed")
''')
anchor='    if guest.expect_exact([b"m0> ", b"PAIR FAILED", b"REDUCE FAILED"])'
runner=change(runner,anchor,'''        if guest.expect_exact([b"QFN TRUNK PASS 48 layers, four live opening rows, four ranks",b"QFN TRUNK FAILED",*failures]) != 0:
            raise RuntimeError("Opening trunk failed")
'''+anchor)
(here/"pair_3090.py").write_text(runner)
window=(parent/"pair-window.sh").read_text()
window=change(window,"ga10x-opening-layers.iso","ga10x-trunk.iso")
old_disk=window.split('--expert-disk "',1)[1].split('"',1)[0]
(here/"pair-window.sh").write_text(change(window,old_disk,str(media/"trunk.vmdk")))
efi=build/"BOOTX64_TRUNK.EFI"
iso=here/"ga10x-trunk.iso"
env=dict(os.environ,PATH=f"{root}/sysroot/usr/bin:"+os.environ["PATH"],
         LD_LIBRARY_PATH=str(root/"sysroot/usr/lib/x86_64-linux-gnu"))
defines=("GA10X_PAIR","GA10X_FOUR","GA10X_REDUCTION","GA10X_QFN_W4","QFN_DN_CONV","FAST_DEV")
subprocess.run(["nasm","-Wall","-Werror",f"-I{base}/",*(f"-D{d}" for d in defines),
                "-f","bin","loader.asm","-o",efi],cwd=fw,env=env,check=True)
gsp=Path("/lib/firmware/nvidia/610.43.02/gsp_ga10x.bin")
mib=(gsp.stat().st_size+efi.stat().st_size+(1<<20)-1)//(1<<20)+12
script=change((base/"tests/pair_media.sh").read_text(),"truncate -s 112M",f"truncate -s {mib}M")
subprocess.run(["bash","-s","--",gsp,efi,iso],input=script,text=True,cwd=fw,env=env,check=True)

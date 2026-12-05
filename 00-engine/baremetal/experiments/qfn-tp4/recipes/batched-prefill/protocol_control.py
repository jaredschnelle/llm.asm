"""Exercise guest serial, shared RAM, TSC and failure bisection under TCG with a CPU producer."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import zlib
from stage_verification import BASE, ROOT, DRIVER, overlay, once, write
from verify_guest import SHARD

def control(parent,out):
    out.mkdir()
    fw=out/"firmware"
    overlay(parent/"firmware",fw,{"drivers","build"})
    overlay(parent/"firmware/drivers",fw/"drivers",{"nvidia_ga10x"})
    drv=fw/DRIVER
    overlay(parent/"firmware"/DRIVER,drv)
    overlay(parent/"firmware/build",fw/"build",{"BOOTX64_BATCH.EFI"})
    p=drv/"ga10x_pair.inc"
    s=p.read_text()
    write(p,once(s,".wrong_count:\n    field pair_count,[ga102_count]",""".wrong_count:
    call vf_protocol_control
    ret
    field pair_count,[ga102_count]"""))
    p=drv/"verify_dma.inc"
    s=once(p.read_text(),"    call m2_dma_copy","""    lea rdi,[vf_buffer]
    mov dword [rdi],0
    mov dword [rdi+rbx-4],0
    mov eax,1 ; only the no-GPU control uses this CPU producer""")
    write(p,s+"""
vf_protocol_control:
    call vf_begin
    test eax,eax
    jz .bad
    mov eax,[vf_case]
    mov [bp_prompt_no],eax
.prompt:
    call vf_start
    xor ebp,ebp
.rank:
    lea rdi,[vf_buffer]
    mov ecx,64*5120/4
    xor eax,eax
    rep stosd
    mov r8d,[vf_depth]
    mov r9d,0
    mov r10d,64
    mov edx,64*5120
    cmp r8d,48
    jb .publish
    mov r9d,63
    mov r10d,1
    mov edx,5120
    cmp r8d,49
    jne .publish
    mov edx,62080*4
.publish:
    mov ecx,ebp
    xor esi,esi
    call vf_emit
    test eax,eax
    jz .exit
    inc ebp
    cmp ebp,4
    jb .rank
    call vf_finish
    inc dword [bp_prompt_no]
    cmp dword [bp_prompt_no],2
    jb .prompt
    say vf_complete_label
.exit:
    ret
.bad:
    say pair_fail
    ret
""")
    env=dict(os.environ,PATH=f"{ROOT}/sysroot/usr/bin:"+os.environ["PATH"],LD_LIBRARY_PATH=str(ROOT/"sysroot/usr/lib/x86_64-linux-gnu"))
    opts="GA10X_PAIR GA10X_FOUR GA10X_REDUCTION GA10X_QFN_W4 QFN_DN_CONV FAST_DEV VF_TAIL=64".split()
    opts+=["QFN_BATCH_"+x for x in "QUANT PROJECTION DELTANET RESIDUAL FFN ROUTER EXPERTS TWO_CHUNKS FULL_PROMPTS PLE_INPUTS PLE_GPU LAYER1_DN LAYER1_FFN LAYER1_EXPERTS STREAM SPARSE_ENTRY SPARSE_PREP SPARSE_ATTN TRUNK".split()]
    efi=fw/"build/BOOTX64_BATCH.EFI"
    subprocess.run(["nasm","-Wall","-Werror",f"-I{BASE}/",*("-D"+x for x in opts),"-f","bin","loader.asm","-o",efi],env=env,cwd=fw,check=True)
    gsp=Path("/lib/firmware/nvidia/610.43.02/gsp_ga10x.bin")
    iso=out/"control.iso"
    mib=(efi.stat().st_size+gsp.stat().st_size+1048575)//1048576+12
    media=once((BASE/"tests/pair_media.sh").read_text(),"truncate -s 112M",f"truncate -s {mib}M")
    subprocess.run(["bash","-s","--",gsp,efi,iso],input=media,text=True,cwd=fw,env=env,check=True)
    runner=out/"pair_3090.py"
    overlay(parent/"reload",out/"modules")
    s=(parent/"reload/pair_3090.py").read_text()
    runner.write_text(once(s,"            if args.gpus:\n                from verify_guest import verify","            if args.tcg and not args.gpus:\n                from verify_guest import verify"))
    cfg=json.loads((parent/"reload/verification.json").read_text())
    env=dict(os.environ,PATH=f"{ROOT}/bin:"+os.environ["PATH"],PYTHONPATH=str(out/"modules"))
    cmd=["python3",runner,"--four","--qfn","--dn-conv","--tcg","--iso",iso,"--expert-disk",parent/"media/deltanet.vmdk","--ovmf",ROOT/"sysroot/usr/share/OVMF"]
    for bad in (False,True):
        folder=out/("bad" if bad else "ok")
        folder.mkdir()
        cfg["reference"]=str(folder)
        (out/"verification.json").write_text(json.dumps(cfg))
        manifest=dict(version=1,length=64,outputs=1,shard=SHARD,library_sha256=cfg["library_sha256"],
                      prompts=[dict(ids_sha256=h) for h in cfg["prompt_sha256"]],rank_order=["8bb7","8c4c","c77d","d09c"],files={})
        crc=struct.pack("<I",zlib.crc32(bytes(5120)))
        for c in range(2):
            sub=folder/f"rank-{c}"
            sub.mkdir()
            for r in range(4):
                for d in range(50):
                    # Deliberately change only a non-winning logit and fingerprint
                    # from depth 37 on one rank of the second prompt.
                    change=bad and c==1 and r==2 and d>=37
                    if d==49:
                        data=(struct.pack("<f",-1 if change else 0)+bytes(SHARD*4-4))
                        key=f"p63-r{r}.f32"
                    else:
                        n,p=(1,63) if d==48 else (64,0)
                        data=(bytes(4) if change else crc)+crc*(n-1)
                        key=f"p{p}-n{n}-l{d}-r{r}.crc"
                    (sub/key).write_bytes(data)
                    manifest["files"][f"rank-{c}/{key}"]=hashlib.sha256(data).hexdigest()
        (folder/"manifest.json").write_text(json.dumps(manifest))
        ret=subprocess.run([*cmd,"--log",folder/"boot.serial"],env=env)
        res=json.loads((folder/"boot.verification.json").read_text())
        if bad:
            assert ret.returncode and res.get("divergence_interval")==dict(first_bad_boundary=37,last_matching_boundary=36),res
            if cfg.get("stop_on_logit_mismatch"):
                boot,=res["boots"]
                assert boot["shards"]==7 and len(boot["prompts"])==1,res
                assert boot["partial_prompt"]["dma_submissions"]==3,res
        else: assert not ret.returncode and res["status"]=="pass" and len(res["boots"])==2,res
        print("PASS TCG protocol",folder.name,flush=True)

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",type=lambda s:Path(s).resolve(),help="64-token final-logit stage")
    p.add_argument("output",type=lambda s:Path(s).resolve(),help="new control staging directory")
    a=p.parse_args()
    control(a.stage,a.output)

"""Run the native draft cache test on the CPU with simulated VRAM and recorded GPU submissions."""
import argparse
import json
from pathlib import Path
import shutil
import struct
import subprocess
from tempfile import TemporaryDirectory

from cache_references import CASES, FIELDS, GUARD, PAGE, PAGES, pack_cache, sha
from check_projection_launches import BASE, CBUF, CODE, launch_definitions, verify_descriptors

HERE=Path(__file__).resolve().parent


def reference(root, build):
    source=root/"fixture"
    source.mkdir()
    attention=root/"attention.json"
    attention.write_text("{}")
    pinned=json.loads((HERE/"cache-prep-check.json").read_bytes())
    hashes={}
    ring=struct.pack("<4096f",*((i%113-56)/64 for i in range(4096)))
    for pos,m in CASES:
        for rank in range(4):
            d=source/f"pos-{pos}-rows-{m}"/f"rank-{rank}"; d.mkdir(parents=True)
            for name,n,row_field in FIELDS:
                raw=bytearray(b"\xff"*n*(m if row_field else 1))
                if name=="tail":
                    raw[:]=ring if pos else bytes(n)
                if row_field:
                    for t in range(m):
                        struct.pack_into("<I",raw,t*n,4096*rank+pos+t)
                f=d/(name+".bin")
                f.write_bytes(raw)
                hashes[str(f.relative_to(source))]=sha(raw)
    receipt=source/"cache.json"
    receipt.write_text(json.dumps(dict(cases=CASES,kernels=pinned["kernels"],norm_sha256=pinned["norm_sha256"],
                                       input_receipt_sha256=sha(attention.read_bytes()),output_sha256=hashes)))
    return pack_cache(build,receipt,attention)


def schedules():
    # Derive the live producer outputs from the compact projection and mixer layouts.
    mix=BASE+512*10240*4
    qweight=mix+6894080
    iweight=qweight+4096*2560*(64+1)//64
    part=iweight+640*2560*2
    inj=part+4*4*10*336*4+4*320*2+4*4*4
    qy=inj+4*4*4+2*4*2560*2
    iy=qy+4*4096*4
    norm=(iy+4*640*4+255)&~255
    kv=(norm+1536+255)&~255
    tail=kv+516*1040+16
    pool=tail+16384+16
    qb=pool+129*256+16
    iq=qb+4*28*256*4+16
    expected=[]
    for rank in range(4):
        for pos,m in CASES:
            for t in range(m):
                expected.append((m,0x4d4301,"bs_prep.sass",26,1152,(10,1,256),"4Q2I",
                                 (qy+t*4096*4,norm,qb+t*28*256*4,kv,rank,pos+t)))
                expected.append((m,0x4d4302,"bs_index.sass",26,640,(1,1,128),"5Q2I",
                                 (iy+t*640*4,norm+1024,iq+t*512*4,tail,pool,rank,pos+t)))
    return expected


def run(guest, nasm):
    fw=guest/"firmware"
    with TemporaryDirectory() as tmp:
        wd=Path(tmp); build=wd/"build"; build.mkdir()
        for name in ("draft_media.inc","bs_prep.sass","bs_index.sass","bs_launch.inc"):
            (build/name).symlink_to((fw/"build"/name).resolve(strict=True))
        record=reference(wd,build)
        src=(fw/"attention_guest.inc").read_text()
        layout=src[src.index("%define MA_MIX"):src.index("ma_load_weights:")]
        (wd/"cache_guest.inc").symlink_to((fw/"cache_guest.inc").resolve(strict=True))
        text=["bits 64\ndefault rel\nsection .text\nglobal _start",
              f"%define BP_FX {BASE+512*40960}\n%define M2_VA_SMOKE_VRAM {BASE-0x4000000}\n%define VB_GROUP_BYTES 506880",
              f"%define QFN_CODE {CODE}\n%define RED_CBUF {CBUF}",
              '%include "build/draft_media.inc"\n%include "build/bs_launch.inc"',layout,
              "%macro gpu_addr 2\n lea %1,[rel %2]\n%endmacro",*launch_definitions(fw/"drivers/nvidia_ga10x"),
              (HERE/"cache_simulation.inc").read_text()]
        (wd/"check.asm").write_text("\n".join(text))
        subprocess.run([nasm,"-Wall","-Werror","-felf64","check.asm","-o","check.o"],cwd=wd,check=True)
        subprocess.run(["ld","-o","check","check.o"],cwd=wd,check=True)
        def execute(offset):
            return subprocess.run([wd/"check"],input=struct.pack("<i",offset),capture_output=True)
        ok=execute(-1)
        if ok.returncode!=0:
            raise ValueError(f"Native cache fixture failed: {ok.stderr.hex()}")
        count=verify_descriptors(ok.stdout,build,schedules())
        starts=[]
        offset=0
        for _,size,per_row in FIELDS:
            starts.extend((offset,offset+size*(4 if per_row else 1)))
            offset=starts[-1]+len(GUARD)
        flips=[*starts,PAGES*PAGE-1]
        for offset in flips:
            failed=execute(offset)
            if failed.returncode!=1 or failed.stderr!=struct.pack("<I",offset):
                raise ValueError(f"Cache comparator missed corruption at {offset}")
        return dict(cpu_descriptors=count,rank_cases=4*len(CASES),fault_offsets=flips,synthetic_reference=record)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("guest",type=Path)
    p.add_argument("--nasm",default=shutil.which("nasm") or "/home/jafa/llm/experiments/dhd-uefi-3090/sysroot/usr/bin/nasm")
    a=p.parse_args()
    print(json.dumps(run(a.guest.resolve(),a.nasm),indent=2))

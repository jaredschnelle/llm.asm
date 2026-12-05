"""Execute the guest's x86 launch builder on the CPU and check its emitted SM86 descriptors."""
import argparse
from pathlib import Path
import re
import shutil
import struct
import subprocess
from tempfile import TemporaryDirectory

BASE = 0x2004000000
CODE = 0x100004000
CBUF = 0x100000900
PACKET = 8 + 1024 + 0x3000


def capture(guest, source, nasm):
    fw = guest/"firmware"
    drv = fw/"drivers/nvidia_ga10x"
    def macro(filename, name):
        contents = (drv/filename).read_text()
        return re.search(r"^%macro "+name+r" \d+\n.*?^%endmacro", contents, re.M | re.S)[0]
    m2 = (drv/"ga10x_m2.inc").read_text()
    definitions = re.findall(r"^%define (?:M2_GPU_(?:LOCAL|SHARED)_MEM_WINDOW|M2_QMD_(?:DW4_FLAGS|DW5_INVALIDATE|DW11_FLAGS|SASS_SM86))\s+[^\n]+",m2,re.M)
    if len(definitions) != 6:
        raise ValueError("Unexpected QMD definitions")
    parts = [
        "bits 64\ndefault rel\nsection .text\nglobal _start",
        f"%define BP_R {BASE}\n%define BP_FX (BP_R+512*40960)\n%define QFN_CODE {CODE}\n%define RED_CBUF {CBUF}",
        '%include "build/draft_media.inc"',
        source[source.index("%define MP_EW"):source.index("; rdi = allocated local GPU VA")],
        "%macro gpu_addr 2\n lea %1,[rel %2]\n%endmacro",
        *definitions, macro("ga10x_dn_rec.inc","rec_ptr"), macro("ga10x_dn_rec.inc","rec_launch_shape"),
        macro("ga10x_hc_input.inc","hc_launch"),
        "%macro qs_submit 0\n call record\n%endmacro",
        re.search(r"^m2_zero:.*?^    ret\s*$",m2,re.M|re.S)[0],
        re.search(r"^m2_fill_qmd_base:.*?^    ret\s*$",m2,re.M|re.S)[0],
        source[source.index("%macro mp_dense"):source.index("mp_check_rows:")],
        """
_start:
    mov dword [mp_rows],1
.next:
    call mp_run_rows
    test eax,eax
    jz .bad
    inc dword [mp_rows]
    cmp dword [mp_rows],4
    jbe .next
    xor edi,edi
    jmp .exit
.bad:
    mov edi,1
.exit:
    mov eax,60
    syscall
; Verify the poison transfer arguments and its source bytes inside this process.
m2_dma_copy:
    mov rax,MP_EN
    cmp rdi,rax
    jne .bad
    mov rax,0x1100000000
    cmp rsi,rax
    jne .bad
    cmp edx,MP_PACK-MP_EN
    jne .bad
    lea rdi,[vf_buffer]
    mov ecx,(MP_PACK-MP_EN)/4
    mov eax,0x7fc0dead
    repe scasd
    jne .bad
    mov eax,1
    ret
.bad:
    xor eax,eax
    ret
record:
    lea rsi,[mp_rows]
    mov edx,8
    call emit
    lea rsi,[m2_qmd_buf+0x800]
    mov edx,1024
    call emit
    lea rsi,[m2_code_buf+0x4000]
    mov edx,0x3000
emit:
    mov edi,1
.again:
    mov eax,1
    syscall
    test eax,eax
    jle _start.bad
    add rsi,rax
    sub edx,eax
    jnz .again
    ret
section .rodata
%include "build/mp_code.inc"
section .bss
mp_rows: resd 1
hc_step_no: resd 1
m2_qmd_buf: resb 65536
m2_code_buf: resb 65536
vf_buffer: resb 512*5120
"""]
    with TemporaryDirectory() as tmp:
        wd = Path(tmp)
        (wd/"build").symlink_to((fw/"build").resolve())
        (wd/"check.asm").write_text("\n".join(parts))
        subprocess.run([nasm,"-Wall","-Werror","-felf64","check.asm","-o","check.o"],cwd=wd,check=True)
        subprocess.run(["ld","-o","check","check.o"],cwd=wd,check=True)
        return subprocess.check_output([wd/"check"])


def verify(raw, build):
    # Derive buffer layout from tensor dimensions, keeping sizes in bytes.
    h = 2560
    rw = 4*h
    w8 = h*h + h*h//64
    address = {}
    cursor = BASE
    for label, size in (("ew",w8),("hw",w8),("we",h*2),("wh",rw*2),("embedding",4*h*2),
                        ("target",4*rw*4),("en",4*h*2),("hn",4*rw*2),("fe",4*h*4),
                        ("fh",4*rw*4),("sum",4*rw*4),("xp",2*(h//32)*32*16),("ids",16)):
        address[label] = cursor
        cursor += size
    def args(*items):
        return tuple((address[item] if isinstance(item,str) else item) for item in items)
    def dense(weight, x, y, m):
        return args(weight,address[weight]+h*h,h,x,h,y,h,m)
    schedules=[]
    for m in range(1,5):
        schedules.extend([(m,1,"prep",32,128,(m,5,256),"7Q",args("embedding","ids","target","we","wh","en","hn")),
                          (m,2,"gemv",40,4096,(160,1,160),"2QI4xQI4xQ2I",dense("ew","en","fe",m))])
        if 4*m <= 8:
            schedules.append((m,3,"gemv",40,4096,(160,1,160),"2QI4xQI4xQ2I",dense("hw","hn","fh",4*m)))
        else:
            schedules.extend([(m,4,"xpack",16,0,(20,1,256),"Q4IQB",args("hn",h,h,4*m,2,"xp",1)),
                              (m,5,"packed",52,8192,(160,1,160),"2QI4x2Q2I",args("hw",address["hw"]+h*h,h,"xp","fh",h,4*m))])
        schedules.append((m,6,"combine",22,0,(m,1,512),"3Q",args("fe","fh","sum")))
    if len(raw)!=len(schedules)*PACKET:
        raise ValueError("Unexpected submission count")
    for i,(m,step,label,regs,shared,(gx,gy,threads),fmt,params) in enumerate(schedules):
        block=raw[i*PACKET:(i+1)*PACKET]
        rows, tag = struct.unpack_from("<II",block)
        words = struct.unpack_from("<64I",block,8)
        cb = block[264:1032]
        kernel=(build/f"mp-{label}.bin").read_bytes()
        if (rows!=m or tag!=0x4d5000+step or words[12:15]!=(gx,gy,1) or words[18]>>16!=threads
                or words[20]>>8 & 511 != regs or words[17]&0x3ffff != max(1024,shared)
                or words[48] + ((words[49]&0x1ffff)<<32) != CODE
                or words[32] + ((words[33]&0x1ffff)<<32) != CBUF
                or struct.unpack_from("<6I",cb)!=(threads,1,1,gx,gy,1)
                or struct.unpack_from("<"+fmt,cb,0x160)!=params
                or block[1032:1032+len(kernel)]!=kernel):
            raise ValueError(f"Incorrect descriptor or code for {label} at {m} rows")
    return len(schedules)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("guest",type=Path)
    parser.add_argument("--nasm",default=shutil.which("nasm") or "/home/jafa/llm/experiments/dhd-uefi-3090/sysroot/usr/bin/nasm")
    a=parser.parse_args()
    raw=capture(a.guest.resolve(), (a.guest/"firmware/projection_guest.inc").read_text(), a.nasm)
    count=verify(raw,a.guest/"firmware/build")
    print(f"PASS {count} native launch descriptors for 1–4 rows, kernel bytes and all arguments")

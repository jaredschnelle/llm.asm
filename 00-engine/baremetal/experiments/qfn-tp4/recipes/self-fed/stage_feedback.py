"""Build a four-rank physical guest test of the first ordinary decode row."""
from pathlib import Path
import os
import struct
import subprocess
import sys


def change(source, old, new):
    if source.count(old) != 1:
        raise ValueError(old)
    return source.replace(old, new)


def overlay(src, dest, exclude):
    dest.mkdir()
    for p in src.iterdir():
        if p.name not in exclude:
            (dest / p.name).symlink_to(p)


def refs(trace, build):
    def read(rank, layer, name, size):
        f = trace / f"L{layer:02d}-r{rank}-{name}.bin"
        raw = f.read_bytes()
        if len(raw) != size:
            raise ValueError(f)
        return raw
    for name, layer, field, size in (("embedding", 0, "embedding", 40960), ("ple", 1, "ple-input", 5120)):
        copies = {read(r, layer, field, size) for r in range(4)}
        if len(copies) != 1:
            raise ValueError(f"rank disagreement for {name}")
        (build / f"dc_{name}.bin").write_bytes(copies.pop())
    fields = (("attn-x",5120),("attn-xh",5120),("attn-inj",16),("dn-proj",16384),
              ("dn-ab",96),("dn-conv",10240),("dn-recurrent",6144),("dn-normalized",3072),("dn-part",10240))
    data = bytearray()
    for rank in range(4):
        for label, expected in (("token",248046),("step",2),("accepted",4)):
            if read(rank,0,label,4) != struct.pack("<i",expected):
                raise ValueError(f"unexpected continuation {label} on rank {rank}")
        if read(rank,48,"head-ids",4) != struct.pack("<i",198):
            raise ValueError("unexpected next stock ID")
        for label, length in fields:
            data.extend(read(rank,0,label,length))
    (build / "dc_dn.bin").write_bytes(data)


def decode_dn(d):
    # The opening and one-row path share the same stock <1> specialization
    # for widths 1..8. The logical row arguments and grid dimensions change.
    hc = (d / "ga10x_hc_input.inc").read_text()
    hc = hc[hc.index("hc_decode_mixer:"):hc.index("%macro hc_check")]
    hc = hc.replace("hc_decode_", "dc_hc_")
    for arg in ("0x180","0x1a8","0x194"):
        hc = change(hc, f"mov dword [rdi+{arg}],4", f"mov dword [rdi+{arg}],1")
    hc = change(hc, "hc_mid_end,40,1024,4,1", "hc_mid_end,40,1024,1,1")
    dn = (d / "ga10x_open_dn.inc").read_text()
    dn = dn[dn.index("od_rank:"):dn.index("; rsi = first rank descriptor")]
    dn = change(dn, "od_rank:", "dc_dn_rank:")
    dn = change(dn, "lea rbp,[od_desc]\n    add rbp,[r14+16]",
                "imul ebp,r13d,dc_dn_stride\n    lea rax,[dc_dn_ref]\n    add rbp,rax")
    dn = change(dn, "call hc_decode_window", "call dc_hc_window")
    start = dn.index("    ; A new sequence starts")
    end = dn.index("    hc_launch gate_sass", start)
    dn = dn[:start] + """    mov rdi,OD_STEP
    lea rsi,[dc_step]
    mov edx,8
    call red_upload
    test eax,eax
    jz .failed
""" + dn[end:]
    for arg in ("0x18c","0x198","0x1c0","0x194"):
        dn = change(dn, f"mov dword [rdi+{arg}],4", f"mov dword [rdi+{arg}],1")
    dn = change(dn, "cmp ebx,4", "cmp ebx,1")
    dn = change(dn, "out_norm_end,21,1024,12,4", "out_norm_end,21,1024,12,1")
    for raw in ("HC_X,QFN_X_BYTES","HC_XH,QFN_X_BYTES","HC_INJ,64","HC_Y,4*QFN_N*4","OD_GATE,REC_LOG",
                "OD_CONV,4*DN_ROW","OD_REC,4*REC_ROW","OD_HALF,4*OUT_K*2","OD_PART,4*OUT_N*4"):
        dn = change(dn, "od_compare " + raw, "od_compare " + raw + "/4")
    dn = change(dn, "show32 od_prefix,r13d\n    say od_pass",
                "show32 dc_rank_label,r13d\n    say dc_partial_pass")
    return hc + "\n" + dn


parent, media, trace = (Path(s).resolve(strict=True) for s in sys.argv[1:])
here = Path(__file__).resolve().parent
root = Path("/home/jafa/llm/experiments/dhd-uefi-3090")
base = root / "two-card/00-engine/baremetal"
src, fw = parent / "firmware", here / "firmware"
drivers = Path("drivers/nvidia_ga10x")
d = src / drivers
overlay(src,fw,{"build","drivers","loader.asm","state.inc","qfn_opening_ple.inc","qfn_virtio_experts.inc"})
overlay(src / "drivers",fw / "drivers",{"nvidia_ga10x"})
overlay(d,fw / drivers,{"ga10x_dn_conv.inc","ga10x_stream_trunk.inc"})
overlay(src / "build",fw / "build",set())
refs(trace,fw / "build")
for name in ("dc_constants.inc","dc_shards.inc"):
    (fw / "build" / name).symlink_to(media / name)
(fw / "loader.asm").write_text('%include "build/dc_constants.inc"\n' + (src / "loader.asm").read_text())
(fw / "state.inc").write_text((src / "state.inc").read_text()+"""
reserve_align 16
dc_residual: resb 40960
dc_ple: resb 5120
dc_history: resd 3
dc_token: resd 1
dc_step: resd 1
dc_accept: resd 1
""")
ple = (src / "qfn_opening_ple.inc").read_text()
anchor = "    ; Keep rows in private guest memory across ExitBootServices."
ple = change(ple, anchor, """    cmp r15d,2
    jne .opening_table
    push rdi
    call dc_row
    pop rdi
    test rax,rax
    jz .bad
    mov rsi,rax
    jmp .unpack
.opening_table:
""" + anchor)
ple = change(ple, "    movzx eax,word [rsi+160]", ".unpack:\n    movzx eax,word [rsi+160]")
(fw / "qfn_opening_ple.inc").write_text(ple)
vb = (src / "qfn_virtio_experts.inc").read_text().replace("HD_CAPACITY","DC_CAPACITY")
vb = change(vb, "    say hd_disk_pass", """    say hd_disk_pass
    xor edi,edi
    call tr_load
    test eax,eax
    jz .fail
    mov edi,248046                   ; fixed CPU-only storage control
    lea rsi,[hc_test_ids+8]
    call dc_inputs
    test eax,eax
    jz .fail
    call dc_input_check
    test eax,eax
    jz .fail
    say dc_disk_pass""")
(fw / "qfn_virtio_experts.inc").write_text(vb)
conv = (d / "ga10x_dn_conv.inc").read_text()
conv = change(conv, "    call out_window", """    test r13d,r13d
    jnz .saved_opening
    call dc_save_opening_state
    test eax,eax
    jz .fail
.saved_opening:
    call out_window""")
(fw / drivers / "ga10x_dn_conv.inc").write_text(conv)
tr = (d / "ga10x_stream_trunk.inc").read_text()
tr = change(tr, "    mov eax,edi\n    dec eax", """    lea rbx,[dc_layer0_record]
    test edi,edi
    jz .entry
    mov eax,edi
    dec eax""")
tr = change(tr,"    cmp edi,[rbx+12]",".entry:\n    cmp edi,[rbx+12]")
tr = change(tr,"    call bs_boundary\n    jmp .done","    call bs_boundary\n    test eax,eax\n    jz .done\n    call dc_feedback\n    jmp .done")
(fw / drivers / "ga10x_stream_trunk.inc").write_text(tr + '\n%include "drivers/nvidia_ga10x/ga10x_feedback.inc"\n%include "drivers/nvidia_ga10x/ga10x_feedback_dn.inc"\n')
(fw / drivers / "ga10x_feedback.inc").symlink_to(here / "ga10x_feedback.inc")
(fw / drivers / "ga10x_feedback_dn.inc").write_text(decode_dn(d))
runner = (parent / "pair_3090.py").read_text()
anchor = '        raise RuntimeError("Vocabulary disk validation failed")\n'
runner = change(runner,anchor,anchor+'''    if dn_conv and guest.expect_exact([b"QFN DECODE DISK PASS layer zero and post-boot n-gram gather",b"QFN EXPERT DISK FAILED",b"m0> "]) != 0:
        raise RuntimeError("Dynamic decode disk validation failed")
''')
anchor = '            raise RuntimeError("Missing sparse boundary result")\n'
runner = change(runner,anchor,anchor+'''        markers=[b"QFN DECODE input token=000000000003C8EE PASS live embedding and disk n-gram rows"]
        markers += [f"QFN DECODE layer 0 rank={r:016X} PASS single-row mixer, committed DeltaNet and output projection".encode() for r in range(4)]
        markers.append(b"QFN DECODE PASS self-fed input and layer 0 DeltaNet on four ranks")
        for marker in markers:
            if guest.expect_exact([marker,b"QFN DECODE FAILED",*failures]) != 0:
                raise RuntimeError(f"Self-fed decode failed before {marker!r}")
''')
(here / "pair_3090.py").write_text(runner)
window = change((parent / "pair-window.sh").read_text(),"ga10x-boundary.iso","ga10x-feedback.iso")
previous = window.split('--expert-disk "',1)[1].split('"',1)[0]
(here / "pair-window.sh").write_text(window.replace(previous,str(media/"decode.vmdk")))
(here / "pair-window.sh").chmod(0o755)
efi = fw / "build/BOOTX64_FEEDBACK.EFI"
env = dict(os.environ, PATH=f"{root}/sysroot/usr/bin:"+os.environ["PATH"],
           LD_LIBRARY_PATH=str(root/"sysroot/usr/lib/x86_64-linux-gnu"))
defines = ("GA10X_PAIR","GA10X_FOUR","GA10X_REDUCTION","GA10X_QFN_W4","QFN_DN_CONV","FAST_DEV")
subprocess.run(["nasm","-Wall","-Werror",f"-I{base}/",*(f"-D{d}" for d in defines),
                "-f","bin","loader.asm","-o",efi],cwd=fw,env=env,check=True)
gsp = Path("/lib/firmware/nvidia/610.43.02/gsp_ga10x.bin")
mib = (gsp.stat().st_size+efi.stat().st_size+(1<<20)-1)//(1<<20)+12
script = change((base/"tests/pair_media.sh").read_text(),"truncate -s 112M",f"truncate -s {mib}M")
subprocess.run(["bash","-s","--",gsp,efi,here/"ga10x-feedback.iso"],input=script,text=True,cwd=fw,env=env,check=True)

"""Add the stock four-row output head to the verified 48-layer guest."""
from pathlib import Path
import os
import subprocess
import sys


parent, media = (Path(arg).resolve(strict=True) for arg in sys.argv[1:])
here = Path(__file__).resolve().parent
root = Path("/home/jafa/llm/experiments/dhd-uefi-3090")
base = root / "two-card/00-engine/baremetal"
driver = Path("drivers/nvidia_ga10x")
source = parent / "firmware"
fw = here / "firmware"


def change(text, old, new):
    if text.count(old) != 1:
        raise ValueError(old)
    return text.replace(old, new)


def overlay(src, dest, excluded):
    dest.mkdir()
    for path in src.iterdir():
        if path.name not in excluded:
            (dest / path.name).symlink_to(path)


overlay(source, fw, {"build", "drivers", "qfn_virtio_experts.inc", "loader.asm"})
overlay(source / "drivers", fw / "drivers", {"nvidia_ga10x"})
overlay(source / driver, fw / driver, {"ga10x_stream_trunk.inc", "ga10x_hc_input.inc"})
overlay(source / "build", fw / "build", set())
for name in ("head_records.inc", "head_capacity.inc", "head_local.sass", "head_final.sass",
             "head_final.bin", "head_refs.bin", "head_maps.bin"):
    (fw / "build" / name).symlink_to(media / name)
(fw / "loader.asm").write_text('%include "build/head_capacity.inc"\n' + (source / "loader.asm").read_text())
(fw / driver / "ga10x_output_head.inc").symlink_to(here / "ga10x_output_head.inc")
trunk = (source / driver / "ga10x_stream_trunk.inc").read_text()
trunk = change(trunk, "    say tr_pass\n    mov eax,1", "    say tr_pass\n    call hd_head")
(fw / driver / "ga10x_stream_trunk.inc").write_text(trunk + '\n%include "drivers/nvidia_ga10x/ga10x_output_head.inc"\n')
hc = (source / driver / "ga10x_hc_input.inc").read_text()
start = hc.index("hc_decode_mixer:")
end = hc.index("hc_decode_window:", start)
body = change(hc[start:end], "hc_decode_mixer:", """hc_decode_mixer:
    push r13
    mov r13,HC_INJ
    jmp hc_decode_body
hc_decode_final:
    push r13
    xor r13d,r13d                    ; no injection output from final mixer
hc_decode_body:""")
body = change(body, "    rec_ptr 0x180,HC_INJ", "    mov [rdi+0x180],r13")
body = change(body, "    pop rbx\n    ret", "    pop rbx\n    pop r13\n    ret")
(fw / driver / "ga10x_hc_input.inc").write_text(hc[:start] + body + hc[end:])
vb = (source / "qfn_virtio_experts.inc").read_text()
vb = change(vb, "mov ecx,TR_CAPACITY", "mov ecx,HD_CAPACITY")
vb = change(vb, "cmp dword [rdx],TR_CAPACITY", "cmp dword [rdx],HD_CAPACITY")
vb = change(vb, "    say tr_disk_pass\n", """    say tr_disk_pass
    xor edi,edi
    call hd_load
    test eax,eax
    jz .fail
    mov edi,159
    call hd_load
    test eax,eax
    jz .fail
    say hd_disk_pass
""")
(fw / "qfn_virtio_experts.inc").write_text(vb)
runner = (parent / "pair_3090.py").read_text()
runner = change(runner, '        raise RuntimeError("Layer packet checksum failed")\n',
                '        raise RuntimeError("Layer packet checksum failed")\n'
                '    if dn_conv and guest.expect_exact([b"QFN HEAD DISK PASS first and last weight tiles", b"QFN EXPERT DISK FAILED", b"m0> "]) != 0:\n'
                '        raise RuntimeError("Vocabulary disk validation failed")\n')
runner = change(runner, '            raise RuntimeError("Opening trunk failed")\n', '''            raise RuntimeError("Opening trunk failed")
        for suffix in (" PASS final mixer, 248320 logits and local winners", " next token=000000000003C8EE"):
            for rank in range(4):
                marker = f"QFN HEAD rank={rank:016X}{suffix}".encode()
                if guest.expect_exact([marker, b"QFN HEAD FAILED", *failures]) != 0:
                    raise RuntimeError(f"Vocabulary head failed before {marker!r}")
        if guest.expect_exact([b"QFN HEAD PASS first output from four live input tokens", b"QFN HEAD FAILED", *failures]) != 0:
            raise RuntimeError("Missing output token")
''')
(here / "pair_3090.py").write_text(runner)
window = change((parent / "pair-window.sh").read_text(), "ga10x-trunk.iso", "ga10x-head.iso")
old = window.split('--expert-disk "', 1)[1].split('"', 1)[0]
(here / "pair-window.sh").write_text(change(window, old, str(media / "head.vmdk")))
(here / "pair-window.sh").chmod(0o755)
efi = fw / "build/BOOTX64_HEAD.EFI"
env = dict(os.environ, PATH=f"{root}/sysroot/usr/bin:" + os.environ["PATH"],
           LD_LIBRARY_PATH=str(root / "sysroot/usr/lib/x86_64-linux-gnu"))
defines = ("GA10X_PAIR", "GA10X_FOUR", "GA10X_REDUCTION", "GA10X_QFN_W4", "QFN_DN_CONV", "FAST_DEV")
subprocess.run(["nasm", "-Wall", "-Werror", f"-I{base}/", *(f"-D{d}" for d in defines),
                "-f", "bin", "loader.asm", "-o", efi], cwd=fw, env=env, check=True)
gsp = Path("/lib/firmware/nvidia/610.43.02/gsp_ga10x.bin")
mib = (gsp.stat().st_size + efi.stat().st_size + (1<<20)-1) // (1<<20) + 12
script = change((base / "tests/pair_media.sh").read_text(), "truncate -s 112M", f"truncate -s {mib}M")
subprocess.run(["bash", "-s", "--", gsp, efi, here / "ga10x-head.iso"], input=script, text=True,
               cwd=fw, env=env, check=True)

"""Build a no-GPU control for the native guest reader using the staged 512-output firmware."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import zlib

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "batched-prefill"))
from stage_verification import BASE, ROOT, DRIVER, once, overlay, patch, write

WINDOW = 506880


def probe_table(media, layout):
    rows = []
    with (media / "draft-weights.bin").open("rb") as raw:
        for name, field in layout["fields"].items():
            symbol = "DRAFT_" + re.sub("[^A-Z0-9]", "_", name.upper())
            raw.seek(512 * (field["sector"] - layout["base_sectors"]))
            digest = hashlib.sha256()
            for start in range(0, field["bytes"], WINDOW):
                size = min(WINDOW, field["bytes"] - start)
                data = raw.read(size)
                if len(data) != size:
                    raise ValueError(f"Truncated field {name}")
                digest.update(data)
                rows.append(f"    dd {symbol}_LBA,{symbol}_BYTES,{start},{size},0x{zlib.crc32(data):08x}")
            if digest.hexdigest() != field["sha256"]:
                raise ValueError(f"Changed field {name}")
    return rows


def assemble(fw, iso):
    builddir = fw / "build"
    env = dict(os.environ, PATH=f"{ROOT}/sysroot/usr/bin:" + os.environ["PATH"],
               LD_LIBRARY_PATH=str(ROOT / "sysroot/usr/lib/x86_64-linux-gnu"))
    features = "QUANT PROJECTION DELTANET RESIDUAL FFN ROUTER EXPERTS TWO_CHUNKS FULL_PROMPTS PLE_INPUTS PLE_GPU LAYER1_DN LAYER1_FFN LAYER1_EXPERTS STREAM SPARSE_ENTRY SPARSE_PREP SPARSE_ATTN TRUNK"
    flags = "GA10X_PAIR GA10X_FOUR GA10X_REDUCTION GA10X_QFN_W4 QFN_DN_CONV FAST_DEV VF_TAIL=70 QFN_STREAM_OUTPUTS=512".split()
    flags += ["QFN_BATCH_" + feature for feature in features.split()]
    efi = builddir / "BOOTX64_BATCH.EFI"
    subprocess.run(["nasm", "-Wall", "-Werror", f"-I{BASE}/", *("-D" + f for f in flags),
                    "-f", "bin", "loader.asm", "-o", efi], cwd=fw, env=env, check=True)
    gsp = Path("/lib/firmware/nvidia/610.43.02/gsp_ga10x.bin")
    mib = (efi.stat().st_size + gsp.stat().st_size + 1048575) // 1048576 + 12
    script = once((BASE / "tests/pair_media.sh").read_text(), "truncate -s 112M", f"truncate -s {mib}M")
    subprocess.run(["bash", "-s", "--", gsp, efi, iso],
                   cwd=fw, env=env, input=script, text=True, check=True)


def build(parent, media, out):
    layout = json.loads((media / "draft-layout.json").read_text())
    out.mkdir()
    fw = out / "firmware"
    overlay(parent / "firmware", fw, {"drivers", "build"})
    overlay(parent / "firmware/drivers", fw / "drivers", {"nvidia_ga10x"})
    overlay(parent / "firmware" / DRIVER, fw / DRIVER)
    overlay(parent / "firmware/build", fw / "build", {"BOOTX64_BATCH.EFI"})
    builddir = fw / "build"
    include = builddir / "dc_constants.inc"
    original = f"%define DC_CAPACITY {layout['base_sectors']}\n"
    patch(include, original, '%include "build/draft_media.inc"\n%define DC_CAPACITY MTP_DISK_SECTORS\n')
    shutil.copyfile(media / "draft_media.inc", builddir / "draft_media.inc")
    rows = probe_table(media, layout)
    (builddir / "mtp_probe_rows.inc").write_text("\n".join(rows) + "\n")
    for inc in ("draft_read.inc", "probe_draft.inc"):
        shutil.copyfile(HERE / inc, fw / inc)
    pair = fw / DRIVER / "ga10x_pair.inc"
    src = once(pair.read_text(), "ga10x_pair_test:\n", """ga10x_pair_test:
    cmp dword [ga102_count],0
    je .no_gpu
    say mtp_probe_no_gpu
    ret
.no_gpu:
""")
    src = once(src, ".wrong_count:\n", """.wrong_count:
    call mtp_media_probe
    test eax,eax
    jnz .read_ok
    ret
.read_ok:
""")
    write(pair, src + '\n%include "draft_read.inc"\n%include "probe_draft.inc"\n')
    assemble(fw, out / "draft-probe.iso")
    print(f"Built a native probe for {len(layout['fields'])} draft fields in {len(rows)} reads")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "media", "output"):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    build(a.parent.resolve(), a.media.resolve(), a.output.resolve())

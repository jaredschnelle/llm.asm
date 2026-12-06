"""Retain the layer-three sparse index from the stock prefill projections."""
import hashlib
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

ROWS = "_ZN5flash15k_idx_prep_rowsEPKfiPK13__nv_bfloat16S4_PKiPfS1_PS2_NS_4PlanES6_"
TAIL = "_ZN5flash10k_idx_tailEPKfiPKiPfi"
RING_BYTES = 32 * 128 * 4
POOL_BYTES = 129 * 128 * 2


def install_kernels(cubin, build):
    if hashlib.sha256(cubin.read_bytes()).hexdigest() != "221759a4708a8acf34cba3fdcd93ac0b6ea440d93cabab6abbfdb397d69ce603":
        raise ValueError("Unexpected Chevron SM86 cubin for sparse prefill history")
    sections = [
        (".text." + ROWS, "target_index_rows.sass", "8f86c4a291780f844bc9e87f72527bc9a09055e250c4ec3009510395eb3ac29b"),
        (".nv.constant2." + ROWS, "target_index_rows.cb2", "2543b2e4d76a897dcd6c49c85efcecac9c1e7912013b0c7c91722516b5dc7ded"),
        (".text." + TAIL, "target_index_tail.sass", "a425be21402190e4fdd73e7bb23f4b91e278e48902b7dc316c814a63ec872caf"),
        (".nv.global.init", "target_index_globals.bin", "a9612a32b8c6b921406dd177b9743d6ba0ed900ba7b77ef9a5664ebfb6d75ec5"),
    ]
    with TemporaryDirectory() as tmp:
        args = [arg for section, name, _ in sections for arg in ("--dump-section", section + "=" + name)]
        subprocess.run(["objcopy", "-I", "elf64-little", *args, cubin.resolve(), "copy.elf"],
                       check=True, cwd=tmp, capture_output=True)
        for _, name, expected in sections:
            raw = (Path(tmp) / name).read_bytes()
            if hashlib.sha256(raw).hexdigest() != expected:
                raise ValueError("Unexpected sparse kernel section " + name)
            if name == "target_index_globals.bin":
                # The linked cubin places the 144-byte reduction table first and
                # the 136-byte default YaRN state second. MmPos is zero-initialized.
                raw = raw[:280] + bytes(24)
            (build / name).write_bytes(raw)


def install_reference(build, capture, stock, length):
    from verify_mtp_full_scores import source
    import struct

    packed = bytearray()
    for case in ("rank-0", "rank-1"):
        folder = capture / case
        hashes = stock["cases"][case]["file_sha256"]
        shared_ring = None
        for rank in range(4):
            prefix = f"s0-r{rank}-qsa3-"
            layout = struct.unpack("<4i", source(folder, hashes, prefix + "layout", 16))
            if layout[:3] != (2048, rank * 512, 512):
                raise ValueError("Unexpected layer-three prefill ownership")
            rows = length // 2048 * 512 + min(512, max(0, length % 2048 - rank * 512))
            pool_bytes = (rows // 4) * 256
            if pool_bytes > POOL_BYTES:
                raise ValueError("Sparse prefill history exceeds the GPU allocation")
            ring = source(folder, hashes, prefix + "p0-tail-in", RING_BYTES)
            if shared_ring is not None and ring != shared_ring:
                raise ValueError("Layer-three prefill index rings differ between ranks")
            shared_ring = ring
            pool = source(folder, hashes, prefix + "prefix-pool", pool_bytes)
            if pool != source(folder, hashes, prefix + "pool-in", pool_bytes):
                raise ValueError("Sparse prefill pool differs from the target opening")
            packed.extend(ring)
            packed.extend(pool.ljust(POOL_BYTES, bytes(1)))
    path = build / "s2_target_history.ref"
    path.write_bytes(packed)
    return str(path.resolve()), hashlib.sha256(packed).hexdigest()

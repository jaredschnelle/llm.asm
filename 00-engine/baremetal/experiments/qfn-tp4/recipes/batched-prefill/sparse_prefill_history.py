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


def install_reference(build, capture, stock, length, *, trunk=False):
    from verify_mtp_full_scores import source
    import struct

    packed = bytearray()
    for case in ("rank-0", "rank-1"):
        folder = capture / case
        hashes = stock["cases"][case]["file_sha256"]
        rings = {}
        for rank in range(4):
            for layer in (range(7,48,4) if trunk else (3,)):
                prefix = f"s0-r{rank}-qsa{layer}-"
                layout = struct.unpack("<4i", source(folder, hashes, prefix + "layout", 16))
                if layout[:3] != (2048, rank * 512, 512) or (trunk and layout[3] not in (0,1)):
                    raise ValueError(f"Unexpected sparse prefill ownership for layer {layer}")
                rows = length // 2048 * 512 + min(512, max(0, length % 2048 - rank * 512))
                pool_bytes = (rows // 4) * 256
                if pool_bytes > POOL_BYTES:
                    raise ValueError("Sparse prefill history exceeds the GPU allocation")
                ring = source(folder, hashes, prefix + "p0-tail-in", RING_BYTES)
                if rings.setdefault(layer,ring) != ring:
                    raise ValueError(f"Sparse prefill index rings differ between ranks for layer {layer}")
                pool = source(folder, hashes, prefix + "prefix-pool", pool_bytes)
                if layer == 3 and pool != source(folder, hashes, prefix + "pool-in", pool_bytes):
                    raise ValueError("Sparse prefill pool differs from the target opening")
                packed.extend(ring)
                packed.extend(pool.ljust(POOL_BYTES, bytes(1)))
    path = build / ("s2_trunk_history.ref" if trunk else "s2_target_history.ref")
    path.write_bytes(packed)
    return str(path.resolve()), hashlib.sha256(packed).hexdigest()

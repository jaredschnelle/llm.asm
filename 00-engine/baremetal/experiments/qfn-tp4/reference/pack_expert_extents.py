"""Write a flat, group-indexed expert extent for each decoder layer and stock MTP."""
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from pack_expert_groups import GROUP, H, NGROUP, ROUTED, Tensors, checkpoint_arrays, group_bytes

GROUP_BYTES = 3 * GROUP * H // 2 + 3 * GROUP * H // 64
COUNT = (ROUTED + 1) * NGROUP


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def pack_layer(model, dest, layer):
    key = "mtp" if layer == "mtp" else f"L{int(layer):02}"
    filename = "mtp-int4.safetensors" if layer == "mtp" else f"layer-{int(layer):02}.safetensors"
    prefix = "mtp.layers.0.mlp." if layer == "mtp" else f"model.language_model.layers.{int(layer)}.mlp."
    path = model / filename
    output = dest / key
    source_hash = digest(path)
    if output.exists():
        manifest = json.loads((output / "manifest.json").read_text())
        if (source_hash != manifest["source_sha256"] or manifest["group_count"] != COUNT
                or manifest["group_bytes"] != GROUP_BYTES or
                (output / "groups.bin").stat().st_size != GROUP_BYTES * COUNT
                or digest(output / "groups.bin") != manifest["sha256"]):
            raise ValueError(f"Existing extent differs for {key}")
        return key, manifest["sha256"]
    tensors = Tensors(path)
    routed = checkpoint_arrays(tensors, prefix, False)
    shared = checkpoint_arrays(tensors, prefix, True)
    try:
        with TemporaryDirectory(dir=dest, prefix=key + "-") as tmp:
            stage = Path(tmp) / key
            stage.mkdir()
            rolling = hashlib.sha256()
            with (stage / "groups.bin").open("xb") as out:
                for expert in range(ROUTED + 1):
                    for group in range(NGROUP):
                        chunk = group_bytes(shared if expert == ROUTED else routed,
                                            0 if expert == ROUTED else expert, group)
                        if len(chunk) != GROUP_BYTES:
                            raise ValueError((key, expert, group, len(chunk)))
                        out.write(chunk)
                        rolling.update(chunk)
            manifest = dict(source=filename, source_sha256=source_hash, group_count=COUNT,
                            group_bytes=GROUP_BYTES, sha256=rolling.hexdigest())
            if digest(stage / "groups.bin") != manifest["sha256"]:
                raise ValueError(f"Extent readback failed for {key}")
            (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            os.rename(stage, output)
            return key, manifest["sha256"]
    finally:
        del shared, routed
        tensors.data.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("verified_layer0", type=Path, help="Flat extent from the checked UEFI layer 0 disk")
    parser.add_argument("--jobs", type=int, default=4, choices=range(1, 17))
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True)
    with (args.output / "pack.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        zero, actual = pack_layer(args.model, args.output, "0")
        if actual != digest(args.verified_layer0):
            raise ValueError("Layer 0 differs from the physical guest's extent")
        print(zero, actual, "matches tested disk", flush=True)
        with concurrent.futures.ProcessPoolExecutor(args.jobs) as pool:
            jobs = [pool.submit(pack_layer, args.model, args.output, layer)
                    for layer in [*map(str, range(1, 48)), "mtp"]]
            for job in concurrent.futures.as_completed(jobs):
                print(*job.result(), flush=True)

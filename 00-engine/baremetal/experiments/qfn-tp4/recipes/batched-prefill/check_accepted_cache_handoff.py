"""Check the draft KV handoff from the two single-row appends to the four-row opening."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

from prefill_cache_reference import PLANES
from prefill_chain_prepared import references
from trace_mtp_steps import FIRST, PROMPT
from verify_mtp_cache import encode_fp8, equal
from verify_mtp_full_scores import local_cache, source


def replay(layout, before, tokens, read):
    """Update the owner slots and compare every plane, including unused rows."""
    if layout.length != PROMPT + 2 or tuple(tokens) != tuple(range(PROMPT, PROMPT + 4)):
        raise ValueError("Expected the first four-row opening after two draft appends")
    if struct.unpack("<i", read("p0-pos", 4)) != (PROMPT,):
        raise ValueError("Trace and staged opening positions differ")
    if struct.unpack("<4i", read("layout", 16))[:3] != layout[:3]:
        raise ValueError("Trace and staged cache stripes differ")

    history = layout.count(PROMPT)
    prefix = {field: read("prefix-" + field, history * width) for field, width in PLANES}
    input_rows = layout.count(PROMPT) - layout.count(FIRST)
    local_cache(prefix, read("p0-kv-in", input_rows * 1040), layout[:4], PROMPT)
    after = bytearray(before)
    writes = []
    for row, token in enumerate(tokens):
        slot = layout.slot(token)
        if slot is None:
            continue
        if slot >= layout.capacity:
            raise ValueError("Draft cache write exceeds staged capacity")
        raw = read(f"p0-prepared-kv-{row}", 4096)
        codes, scales = encode_fp8(np.frombuffer(raw, "<f4").reshape(1, 4, 256))
        record = codes.tobytes() + scales.tobytes()
        base = offset = 0
        for _, width in PLANES:
            dst = base + slot * width
            after[dst:dst+width] = record[offset:offset+width]
            base += layout.capacity * width
            offset += width
        writes.append(token)

    high = PROMPT + 4
    boundary_rows = layout.count(high) - layout.count(FIRST)
    packed, positions = local_cache(prefix, read("p0-kv-out", boundary_rows * 1040), layout[:4], high)
    # The independent trace reconstruction packs planes tightly. The guest keeps
    # full-capacity planes, including reserved rows beyond the active history.
    used = len(positions)
    base = offset = 0
    for field, width in PLANES:
        end = base + layout.capacity * width
        equal(after[base:base+used*width], packed[offset:offset+used*width], f"opening {field}")
        equal(before[base:base+history*width], prefix[field], f"incoming {field} prefix")
        equal(after[base+used*width:end], before[base+used*width:end], f"unused {field} slots")
        base = end
        offset += max(1, used) * width
    return after, writes


def gpu_control(image, cubin):
    """Run the same kernel binary under Linux on the four assigned headless GPUs."""
    from build_projection_kernels import section_data
    from prompt_schedule_reference import idle
    from verify_boundary import Device, call

    recipe = Path(__file__).resolve().parent.parent / "mtp"
    pin = json.loads((recipe / "prefill-prepare-kernel.json").read_bytes())
    build = image / "firmware/build"
    kernel = section_data(cubin, "mtp_prefill_prepare")
    if (hashlib.sha256(cubin.read_bytes()).hexdigest() != pin["cubin_sha256"] or
            kernel != (build / "pp_prepare.sass").read_bytes() or
            hashlib.sha256(kernel).hexdigest() != pin["kernels"]["mtp_prefill_prepare"]["sha256"]):
        raise ValueError("Linux control and guest differ in their preparation kernel")
    norm = (build / "pp_norm.bin").read_bytes()
    if hashlib.sha256(norm).hexdigest() != json.loads((recipe / "cache-prep-check.json").read_bytes())["norm_sha256"]:
        raise ValueError("Unexpected draft normalization inputs")

    idle()
    call("cuInit", 0)
    guard = bytes.fromhex("217bd246") * 4
    devices = []
    for bdf in ("0000:c2:00.0", "0000:81:00.0", "0000:83:00.0", "0000:82:00.0"):
        sysdev = Path("/sys/bus/pci/devices") / bdf
        if (sysdev / "boot_vga").read_text().strip() != "0":
            raise ValueError(f"Expected headless GPU at {bdf}")
        device = Device(bdf)
        device.load(cubin, {"prepare": "mtp_prefill_prepare"})
        device.put("norm", norm)
        device.alloc("kv", 1106 * 1040 + len(guard))
        devices.append((device, bdf))

    def run(rank, layout, before, after, read):
        device, bdf = devices[rank]
        device.select()
        row_bytes = 28 * 1024
        heads = bytearray([0xa5]) * (4 * row_bytes)
        projection = read("p0-qkv-projection", 4 * 16384)
        device.put("projection", projection)
        device.put("heads", bytes(heads) + guard)
        device.put("kv", bytes(before) + guard)
        device.kernel("prepare", (10,4), 256, "projection", "norm", "heads", "kv",
                      rank, PROMPT, *layout[:4])
        for row in range(4):
            query = row * row_bytes + rank * 6144
            keys = row * row_bytes + 24 * 1024
            heads[query:query+6144] = read(f"p0-prepared-q-{row}", 6144)
            heads[keys:keys+4096] = read(f"p0-prepared-kv-{row}", 4096)
        equal(device.get("heads", len(heads)+len(guard)), bytes(heads)+guard, "prepared heads and unused lanes")
        equal(device.get("kv", len(after)+len(guard)), bytes(after)+guard, "full draft cache and guard")
        equal(device.get("projection", len(projection)), projection, "input projection after preparation")
        equal(device.get("norm", len(norm)), norm, "normalization weights after preparation")
        return bdf

    return run


def check(image, capture, cubin=None):
    manifest = (capture / "manifest.json").read_bytes()
    cfg = json.loads((image / "reload/verification.json").read_bytes())["projection_samples"]
    if cfg["stock_manifest_sha256"] != hashlib.sha256(manifest).hexdigest():
        raise ValueError("Staged references and Chevron capture use different manifests")
    cases = json.loads(manifest)["cases"]
    run = gpu_control(image, cubin) if cubin is not None else None
    records = []
    schedule = [[], []]
    tokens = range(PROMPT, PROMPT+4)
    for header, _, layout, before in references(cfg, second=True):
        case, _, depth, rank, _, _ = header
        if depth != 112:
            continue
        name = f"rank-{case}"
        def read(field, size):
            return source(capture / name, cases[name]["file_sha256"], f"s0-r{rank}-{field}", size)
        after, writes = replay(layout, before, tokens, read)
        schedule[case].extend(writes)
        records.append(dict(case=case, rank=rank, owned_writes=writes, capacity=layout.capacity,
                            checked_bytes=len(after), incoming_sha256=hashlib.sha256(before).hexdigest(),
                            outgoing_sha256=hashlib.sha256(after).hexdigest()))
        if run is not None:
            records[-1]["linux_gpu_bdf"] = run(rank, layout, before, after, read)
    if [(r["case"], r["rank"]) for r in records] != [(c, r) for c in range(2) for r in range(4)]:
        raise ValueError("Incomplete cache handoff")
    if any(sorted(rows) != list(tokens) for rows in schedule):
        raise ValueError("Missing or overlapping writes across the four ranks")
    scope = ("CPU replay of the captured four-row draft KV update after the two prior appends" if run is None else
             "Linux control using the guest SM86 preparation kernel on four headless GPUs and captured Chevron projection inputs")
    return dict(scope=scope, physical_execution=run is not None, prompt_tokens=PROMPT, stock_manifest_sha256=cfg["stock_manifest_sha256"],
                replaced_positions_per_prompt=list(tokens)[:2], appended_positions_per_prompt=list(tokens)[2:],
                verified_bytes=sum(r["checked_bytes"] for r in records), ranks=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--cubin", type=Path, help="Also execute the matching SM86 kernel on DHD's four headless Linux GPUs")
    args = parser.parse_args()
    print(json.dumps(check(args.image, args.capture, args.cubin), indent=2))

"""Replay the stock batched Qwen layer-zero router using the guest checkpoint packet."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct

from prompt_schedule_reference import idle, sha
from verify_boundary import Device, U, call


ROWS, H, N = 512, 2560, 528
SHARED = 3*(128*128 + 128*128 + 128*8)
GUARD = bytes([0xA5])*16
FIELDS = {"logits": ("router-logits.f32", N*4), "ids": ("expert-ids.i32", 40),
          "weights": ("expert-weights.f32", 40), "shared": ("shared-weight.f32", 4)}


def prefix(case, records, field, stride, row_offset=0):
    segments = records[0]["segments"]["moe"]
    if row_offset < 0:
        raise ValueError("negative router window offset")
    digest = hashlib.sha256()
    selected = bytearray()
    consumed = 0
    for offset, _, n in segments:
        data = (case/f"r0-{offset}-{field}").read_bytes()
        if offset != consumed or len(data) != n*stride:
            raise ValueError(field)
        consumed += n
        digest.update(data)
        start, end = max(offset,row_offset), min(offset+n,row_offset+ROWS)
        if start < end:
            selected.extend(data[(start-offset)*stride:(end-offset)*stride])
    if len(selected) != ROWS*stride or {r["fields"][field] for r in records} != {digest.hexdigest()}:
        raise ValueError(f"incorrect captured tensor {field}")
    return bytes(selected)


def run(a):
    trace = json.loads((a.capture/"layer-exit.json").read_text())
    source = a.packet.read_bytes()
    if struct.unpack_from("<8sIIII", source) != (b"QFNTRNK1", 1, 0, 0, len(source)):
        raise ValueError("invalid layer-zero checkpoint packet")
    offsets = dict(re.findall(r"^%define (TR_FM_\w+) (\d+)$", a.constants.read_text(), re.M))
    start = int(offsets["TR_FM_ROUTER"])
    qbytes, sbytes = H*N, H*N//64
    if start + qbytes + sbytes > int(offsets["TR_FM_MAPS"]):
        raise ValueError("router exceeds its checkpoint region")
    idle()
    call("cuInit", 0)
    device = Device("0000:81:00.0")
    device.load(a.cubin, {"quant": "k_x_to_r8", "matrix": "k_rows_qE", "top": "k_topk_rows"})
    call("cuFuncSetAttribute", device.ops["matrix"], 8, SHARED)
    device.put("q", source[start:start+qbytes])
    device.put("scales", source[start+qbytes:start+qbytes+sbytes])
    for case in ("rank-0", "rank-1"):
        records = trace["cases"][case]
        device.put("x", prefix(a.capture/case, records, "ff-input.bf16", H*2, a.row_offset))
        sizes = {"packed": ROWS*H, "qs": ROWS*(H//128)*8}
        sizes.update({key: ROWS*stride for key, (_, stride) in FIELDS.items()})
        for key, size in sizes.items():
            device.put(key, bytes([0xCD])*size + GUARD)
        device.kernel("quant", (ROWS, 1), H//16, "x", H, H, "packed", "qs")
        device.kernel("matrix", (ROWS//128, (N+127)//128), 256, "q", "scales", H, N,
                      "packed", "qs", "logits", N, ROWS, shared=SHARED)
        device.kernel("top", (ROWS, 1), 512, "logits", 1, "ids", "weights", "shared", U(0), ROWS)
        for key, (field, stride) in FIELDS.items():
            got = device.get(key, ROWS*stride)
            expected = prefix(a.capture/case, records, field, stride, a.row_offset)
            if got != expected:
                byte = next(i for i, (x,y) in enumerate(zip(got, expected)) if x != y)
                raise ValueError(f"{case} {field} row {byte//stride}, byte {byte%stride} differs")
        for key, size in sizes.items():
            if device.get(key, len(GUARD), offset=size) != GUARD:
                raise ValueError(f"{case} {key} trailing guard changed")
        print(f"{case}: all {ROWS*N} logits, {ROWS*10} expert IDs and weights and {ROWS} shared gates matched", flush=True)
    print("stock SM86 cubin", sha(a.cubin), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--row-offset", type=int, choices=(0,512), default=0)
    for name in ("capture", "packet", "constants", "cubin"):
        parser.add_argument(name, type=Path)
    run(parser.parse_args())

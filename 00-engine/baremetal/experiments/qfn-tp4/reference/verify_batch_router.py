"""Replay the stock batched Qwen router using a guest checkpoint packet."""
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


def chunk_rows(offset):
    if offset not in (0,512,1024):
        raise ValueError("unexpected prompt window")
    return min(ROWS,1094-offset)


OWNER_FIELDS = {
    "ff-input.bf16":("router","x.bf16"), "ff-input.f16":("ffn","xh.f16"),
    "router-logits.f32":("router","logits.f32"), "expert-ids.i32":("moe","ids.i32"),
    "expert-weights.f32":("moe","weights.f32"), "shared-weight.f32":("moe","shared.f32"),
    "expert-partial.f32":("moe","partial.f32"),
}


def owner_prefix(case, records, field, stride, offset, rank):
    stage, tensor = OWNER_FIELDS[field]
    count = chunk_rows(offset)
    selected = bytearray()
    for unit,(first,rows) in enumerate(records["geometry"][stage]):
        ranks = records["units"][stage][str(unit)]
        participants = [0 if rank is None else rank] if stage == "moe" else range(4)
        for index in participants:
            begin = first if stage == "moe" else first+rows*index//4
            end = first+rows if stage == "moe" else first+rows*(index+1)//4
            left,right = max(begin,offset),min(end,offset+count)
            if left >= right:
                continue
            record = ranks[str(index)]
            path = case/f"{stage}-r{index}-u{unit}-{tensor}"
            data = path.read_bytes()
            if (record["rows"]!=end-begin or len(data)!=(end-begin)*stride or
                    hashlib.sha256(data).hexdigest()!=record[tensor]):
                raise ValueError(path)
            if stage == "moe" and rank is None and any(r[tensor]!=record[tensor] for r in ranks.values()):
                raise ValueError(f"rank disagreement in {tensor}")
            selected.extend(data[(left-begin)*stride:(right-begin)*stride])
    if len(selected)!=count*stride:
        raise ValueError(f"incomplete owner window for {field}")
    return bytes(selected)


def prefix(case, records, field, stride, row_offset=0, rank=None):
    if "units" in records:
        return owner_prefix(case,records,field,stride,row_offset,rank)
    count = chunk_rows(row_offset)
    index = 0 if rank is None else rank
    segments = records[index]["segments"]["moe"]
    digest = hashlib.sha256()
    selected = bytearray()
    consumed = 0
    for offset, _, n in segments:
        data = (case/f"r{index}-{offset}-{field}").read_bytes()
        if offset != consumed or len(data) != n*stride:
            raise ValueError(field)
        consumed += n
        digest.update(data)
        start, end = max(offset,row_offset), min(offset+n,row_offset+count)
        if start < end:
            selected.extend(data[(start-offset)*stride:(end-offset)*stride])
    expected = {r["fields"][field] for r in records} if rank is None else {records[rank]["fields"][field]}
    if len(selected) != count*stride or expected != {digest.hexdigest()}:
        raise ValueError(f"incorrect captured tensor {field}")
    return bytes(selected)


def run(a):
    trace = json.loads((a.capture/("owners.json" if a.owners else "layer-exit.json")).read_text())
    layer = trace["layer"] if a.owners else 0
    source = a.packet.read_bytes()
    if struct.unpack_from("<8sIIII", source) != (b"QFNTRNK1", 1, layer, int(layer%4==3), len(source)):
        raise ValueError(f"invalid layer {layer} checkpoint packet")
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
    count = chunk_rows(a.row_offset)
    for case in ("rank-0", "rank-1"):
        records = trace["cases"][case]
        device.put("x", prefix(a.capture/case, records, "ff-input.bf16", H*2, a.row_offset))
        sizes = {"packed": count*H, "qs": count*(H//128)*8}
        sizes.update({key: count*stride for key, (_, stride) in FIELDS.items()})
        for key, size in sizes.items():
            device.put(key, bytes([0xCD])*size + GUARD)
        device.kernel("quant", (count, 1), H//16, "x", H, H, "packed", "qs")
        device.kernel("matrix", ((count+127)//128, (N+127)//128), 256, "q", "scales", H, N,
                      "packed", "qs", "logits", N, count, shared=SHARED)
        device.kernel("top", (count, 1), 512, "logits", 1, "ids", "weights", "shared", U(0), count)
        for key, (field, stride) in FIELDS.items():
            got = device.get(key, count*stride)
            expected = prefix(a.capture/case, records, field, stride, a.row_offset)
            if got != expected:
                byte = next(i for i, (x,y) in enumerate(zip(got, expected)) if x != y)
                raise ValueError(f"{case} {field} row {byte//stride}, byte {byte%stride} differs")
        for key, size in sizes.items():
            if device.get(key, len(GUARD), offset=size) != GUARD:
                raise ValueError(f"{case} {key} trailing guard changed")
        print(f"{case}: all {count*N} logits, {count*10} expert IDs and weights and {count} shared gates matched", flush=True)
    print("stock SM86 cubin", sha(a.cubin), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owners",action="store_true",help="use checked sequence-parallel owner routing data")
    parser.add_argument("--row-offset", type=int, choices=(0,512,1024), default=0)
    for name in ("capture", "packet", "constants", "cubin"):
        parser.add_argument(name, type=Path)
    run(parser.parse_args())

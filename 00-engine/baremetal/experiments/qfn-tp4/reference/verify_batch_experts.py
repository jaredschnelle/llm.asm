"""Validate stock batched expert jobs and replay them from the guest's checkpoint."""
import argparse
from collections import Counter
import ctypes as C
import json
from pathlib import Path
import re
import struct

from prompt_schedule_reference import idle, sha
from verify_batch_router import GUARD, H, chunk_rows, prefix
from verify_boundary import Device, U, call

GROUPS = 513*5
GU_Q, GU_S, DN_Q, DN_S = 327680, 10240, 163840, 5120
GROUP_BYTES = GU_Q+GU_S+DN_Q+DN_S
MAX_JOBS = 3072


class ColdTab(C.Structure):
    _fields_ = [("ptr", U), ("touch", U)]


def expected_jobs(selected, weights, shared, placement):
    rows = [[] for _ in range(513)]
    for i, (expert, weight) in enumerate(zip(selected, weights, strict=True)):
        rows[expert].append((i//10, weight))
    rows[-1] = list(enumerate(shared))
    descriptors = []
    token_offset, activation = 0, 0
    for expert, entries in enumerate(rows):
        groups = [g for g in placement[expert*5:expert*5+5] if g >= 0]
        for offset in range(0, len(entries), 64):
            length = min(64, len(entries)-offset)
            for i, group in enumerate(groups):
                descriptors.append((group, token_offset+offset, length,
                                    activation + i*len(entries) + offset, len(groups) if i == 0 else 0))
        token_offset += len(entries)
        activation += len(groups)*len(entries)
    return rows, descriptors, activation


def check_jobs(d, rows, descriptors, base):
    nj, = struct.unpack("<i", d.get("count", 4))
    if not 0 < nj <= MAX_JOBS or nj != len(descriptors):
        raise ValueError(f"computed {nj} jobs, expected {len(descriptors)}")
    list_rows = sum(map(len,rows))
    all_tokens = struct.unpack(f"<{list_rows}i", d.get("tl", list_rows*4))
    all_weights = struct.unpack(f"<{list_rows}I", d.get("wl", list_rows*4))
    start = 0
    for expert, entries in enumerate(rows):
        end = start + len(entries)
        if Counter(zip(all_tokens[start:end], all_weights[start:end])) != Counter(entries):
            raise ValueError(f"expert {expert} row or weight list differs")
        start = end
    for j, (ptrs, expected) in enumerate(zip(struct.iter_unpack("<4Q4i", d.get("jobs", nj*48)),
                                             descriptors, strict=True)):
        group, *geometry = expected
        address = base + group*GROUP_BYTES
        if ptrs != (address, address+GU_Q, address+GU_Q+GU_S, address+GU_Q+GU_S+DN_Q, *geometry):
            raise ValueError(f"job {j} differs for local group {group}")
    return nj


def run(a):
    idle()
    packet = a.packet.read_bytes()
    capture_report = a.capture/("owners.json" if a.owners else "layer-exit.json")
    trace = json.loads(capture_report.read_text())
    layer = trace["layer"] if a.owners else 0
    if struct.unpack_from("<8sIIII", packet) != (b"QFNTRNK1", 1, layer, int(layer%4==3), len(packet)):
        raise ValueError("wrong layer packet")
    [offset] = [int(x) for x in re.findall(r"^%define TR_FM_MAPS (\d+)$", a.constants.read_text(), re.M)]
    manifest = json.loads((a.groups.parent / "manifest.json").read_text())
    if ((manifest["group_count"],manifest["group_bytes"]) != (GROUPS,GROUP_BYTES)
            or (a.owners and manifest.get("source")!=f"layer-{layer:02d}.safetensors")
            or sha(a.groups) != manifest["sha256"]):
        raise ValueError(f"incorrect packed layer {layer} expert weights")
    call("cuInit", 0)
    d = Device("0000:81:00.0")
    d.load(a.cubin, {"jobs":"k_jobs_pfE", "quant":"k_xh_to_qILi64E", "gu":"k_moe_gu_qILi64ELi1E",
                     "down":"k_moe_dn_pfILi2E", "convert":"k_fx_to_fE"})
    max_group = 642
    d.alloc("groups", max_group*GROUP_BYTES)
    count = chunk_rows(a.row_offset)
    list_rows = count*11
    sizes = {"count":4, "jobs":MAX_JOBS*48, "tl":list_rows*4, "wl":list_rows*4,
             "act":list_rows*5*128*2, "acc":count*H*8, "part":count*H*4}
    counts = {}
    with a.groups.open("rb") as weights_file:
        for rank in range(4):
            placement = struct.unpack_from("<3208i", packet, offset+rank*3208*4)
            ndev, loc, reverse = placement[0], placement[1:2566], placement[2566:]
            if not 0 < ndev <= max_group or sorted(x for x in loc if x>=0) != list(range(ndev)):
                raise ValueError("invalid resident group placement")
            for idx, global_group in enumerate(reverse[:ndev]):
                if not 0 <= global_group < GROUPS or loc[global_group] != idx:
                    raise ValueError("invalid inverse group placement")
                weights_file.seek(global_group*GROUP_BYTES)
                data = weights_file.read(GROUP_BYTES)
                if len(data) != GROUP_BYTES:
                    raise ValueError("short group read")
                d.put("groups", data, idx*GROUP_BYTES)
            d.put("map", struct.pack("<2565i", *loc))
            for name in ("rank-0", "rank-1"):
                case, records = a.capture/name, trace["cases"][name]
                ids = prefix(case, records, "expert-ids.i32", 40, a.row_offset)
                gates = prefix(case, records, "expert-weights.f32", 40, a.row_offset)
                shared = prefix(case, records, "shared-weight.f32", 4, a.row_offset)
                rows, desc, used = expected_jobs(struct.unpack(f"<{count*10}i",ids), struct.unpack(f"<{count*10}I",gates),
                                                 struct.unpack(f"<{count}I",shared),loc)
                if used > sizes["act"]//256 or len(desc)>MAX_JOBS:
                    raise ValueError("job geometry exceeds allocation")
                d.put("ids",ids); d.put("gates",gates); d.put("shared",shared)
                d.put("xh",prefix(case, records, "ff-input.f16", H*2, a.row_offset)+GUARD)
                for key, n in sizes.items():
                    d.put(key, (bytes(n) if key=="acc" else b"\xcd"*n)+GUARD)
                d.kernel("jobs",(1,1),512,count,"map","groups",ColdTab(),ndev,"ids","gates","shared",
                         "jobs","tl","wl","count",U(0))
                nj = check_jobs(d, rows, desc, d.mem["groups"])
                d.kernel("quant",(count,1),160,"xh","xh",U(d.mem["xh"]+H))
                d.kernel("gu",(nj*2,1),256,"jobs","count","tl","wl","xh",U(d.mem["xh"]+H),"act")
                d.kernel("down",(20,nj),128,"jobs","count","tl","act","part","acc")
                d.kernel("convert",(256,1),256,"acc","part",U(count*H))
                expected = prefix(case,records,"expert-partial.f32",H*4,a.row_offset,rank=rank)
                got = d.get("part", count*H*4)
                if got != expected:
                    i=next(i for i,(x,y) in enumerate(zip(got,expected)) if x!=y)//4
                    raise ValueError(f"{name} rank {rank} partial word {i}: got {got[4*i:4*i+4].hex()}, expected {expected[4*i:4*i+4].hex()}")
                for key,n in {**sizes,"xh":count*H*2}.items():
                    if d.get(key,len(GUARD),n)!=GUARD: raise ValueError(f"{key} guard changed")
                counts.setdefault(name, []).append(nj)
                print(f"{name} rank {rank}: {nj} job descriptors, {list_rows:,} weighted row entries and {count*H:,} local expert output words matched", flush=True)
    if a.report:
        with a.report.open("x") as out:
            json.dump(dict(capture_sha256=sha(capture_report), cubin_sha256=sha(a.cubin),
                           group_sha256=manifest["sha256"], row_offset=a.row_offset, counts=counts), out, indent=2)
            out.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--owners",action="store_true",help="use checked sequence-parallel expert data")
    p.add_argument("--row-offset", type=int, choices=(0,512,1024), default=0)
    for name in ("capture","packet","constants","cubin","groups"):
        p.add_argument(name,type=Path)
    p.add_argument("--report",type=Path)
    run(p.parse_args())

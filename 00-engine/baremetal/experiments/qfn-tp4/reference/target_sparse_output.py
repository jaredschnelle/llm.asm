"""Verify the four-row layer-three gated attention output from the target model packet."""
import hashlib
import json
from pathlib import Path
import re
import struct

from verify_mtp_full_scores import source
from verify_mtp_scores import COMBINED, PART, check_output_projection
from verify_mtp_cache import GUARD, equal

PACKET_OFFSET = 63058432
WEIGHT_BYTES = 2560 * 1536 * 65 // 64
RESULT_BYTES = 4 * 2560 * 4
PIN = Path(__file__).resolve().parents[1]/"recipes/mtp/target-output-weights.json"


def packet_span(descriptor, offset, size):
    matches = re.findall(r'^RW (\d+) FLAT "opening-L03.bin" (\d+)$', descriptor.read_text(), re.M)
    if len(matches) != 1:
        raise ValueError("Missing unique layer-three opening packet")
    sectors, first = map(int, matches[0])
    with descriptor.with_name("opening-L03.bin").open("rb") as f:
        f.seek(512*first)
        header = f.read(24)
        if len(header)!=24 or struct.unpack("<8sIIII", header)!=(b"QFNTRNK1",1,3,1,sectors*512):
            raise ValueError("Unexpected layer-three packet header")
        if offset < 24 or size < 0 or offset+size > sectors*512:
            raise ValueError("Invalid layer-three packet span")
        f.seek(512*first+offset)
        data = f.read(size)
        if len(data) != size:
            raise ValueError("Short layer-three packet")
        return data


def weights(descriptor):
    data = packet_span(descriptor, PACKET_OFFSET, 4*WEIGHT_BYTES)
    result = [data[i:i+WEIGHT_BYTES] for i in range(0,len(data),WEIGHT_BYTES)]
    hashes = [hashlib.sha256(v).hexdigest() for v in result]
    if hashes != json.loads(PIN.read_bytes())["rank_sha256"]:
        raise ValueError("Layer-three projection differs from the matched SM86 packet")
    return result


def openings(trace, cases):
    batches = []
    for case in ("rank-0","rank-1"):
        for step in range(2):
            ranks = []
            for rank in range(4):
                prefix = f"s{step}-r{rank}-qsa3-p0-"
                def read(field, n):
                    return source(trace/case, cases[case]["file_sha256"], prefix+field, n)
                ranks.append((read("qkv-projection",4*16384), read("attention-output",4*COMBINED),
                              read("output-partial",RESULT_BYTES)))
            batches.append(ranks)
    return batches


def check_projection_rows(shards, batches):
    """Replay four gated BF16 rows against each rank's W8 output matrix on the CPU."""
    import numpy as np
    from verify_mtp_router import bf16, unpack_w8_tiles

    width, outputs = 1536, 2560
    coefficients = width * outputs
    if len(shards) != 4 or len(batches) != 4 or any(len(ranks) != 4 for ranks in batches):
        raise ValueError("Expected four target openings and four projection shards")
    max_error = 0.0
    for rank, shard in enumerate(shards):
        quant, scales = unpack_w8_tiles(shard[:coefficients], shard[coefficients:], width)
        matrix = (quant.astype(np.float64) * scales[:, :, None]).reshape(outputs, width)
        for opening, ranks in enumerate(batches):
            _, combined, partial = ranks[rank]
            x = bf16(combined).reshape(4, width)
            expected = np.frombuffer(partial, "<f4").reshape(4, outputs)
            actual = x.astype(np.float64) @ matrix.T
            close = np.isfinite(expected) & np.isfinite(actual) & np.isclose(actual, expected, atol=1e-5, rtol=1e-5)
            if not close.all():
                row, lane = np.argwhere(~close)[0]
                raise ValueError(f"Target output projection differs at opening {opening}, rank {rank}, row {row}, lane {lane}")
            max_error = max(max_error, float(np.max(np.abs(actual - expected))))
    return dict(openings=len(batches), rank_rows=len(batches)*len(shards)*4,
                fp32_values=len(batches)*len(shards)*4*outputs, max_absolute_error=max_error,
                atol=1e-5, rtol=1e-5)


def check_output_kernels(build):
    binaries = {"qs_combine.sass":"db4d9e19c687e341009356498d57b4aff7924873504b6d40e317c2614ff0688d",
                "qsa_w8.sass":"f3e01c3f6bdb2a66873f6c6c3cd8596c305026eb16ce5ef10bb30c79bd252e67"}
    if any(hashlib.sha256((build/k).read_bytes()).hexdigest()!=v for k,v in binaries.items()):
        raise ValueError("Unexpected target combine or projection kernel")


def install(fw, descriptor, trace, cases):
    constants = (fw/"build/tr_constants.inc").read_text()
    for name,expected in (("TR_QS_OUT",PACKET_OFFSET),("TR_QS_REFS",PACKET_OFFSET+4*WEIGHT_BYTES)):
        match = re.search(r"^%define "+name+r" (\d+)$",constants,re.M)
        if not match or int(match[1])!=expected:
            raise ValueError("Unexpected projection offset in guest firmware")
    shards = weights(descriptor)
    check_output_kernels(fw/"build")
    # OD_PART feeds the following layer's collective. Its check covers exactly
    # four output rows. MS_AB has a separately allocated trailing guard.
    report = {}
    if trace is None:
        refs = bytes(16*(4*COMBINED+16+RESULT_BYTES))
    else:
        batches = openings(trace, cases)
        report["cpu_projection_replay"] = check_projection_rows(shards, batches)
        refs = b"".join(combined+b"\xa5"*16+output for ranks in batches for _,combined,output in ranks)
    (fw/"build/to_refs.bin").write_bytes(refs)
    return dict(bytes=len(refs), reference="matched stock MTP3" if trace else "absent-device control", **report)


def replay_output(device, partials, ranks):
    if len(partials)!=4 or len(ranks)!=4 or any(len(p)!=4*PART for p in partials):
        raise ValueError("Missing target producer partial")
    device.put("partials",b"".join(partials))
    for rank,(projection,combined,output) in enumerate(ranks):
        device.put("proj",projection)
        device.put("out",b"\xa5"*(4*COMBINED)+GUARD)
        device.kernel("guest-combine",(6,4),256,"partials","proj","out",rank)
        equal(device.get("out",4*COMBINED+len(GUARD)),combined+GUARD,f"target rank {rank} gated heads")
        check_output_projection(device,rank,4,output,f"target layer 3 W8 rank {rank}")

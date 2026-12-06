"""Bind all four preparation rows and the resulting rank-local draft KV cache."""
import hashlib
from pathlib import Path

from prefill_cache_reference import PLANES, cache_references


def install(build, capture, stock, config):
    import numpy as np
    from prefill_chain_prepared import references as chained
    from verify_mtp_cache import encode_fp8
    from verify_mtp_full_scores import source

    out = bytearray()
    for header, _, layout, before in chained(config, second=True):
        case, _, depth, rank, _, _ = header
        if depth != 112:
            continue
        length = config["ffn_length"]
        if layout.length != length + 2:
            raise ValueError("Missing the two preceding speculative draft rows")
        case_name = f"rank-{case}"
        hashes = stock["cases"][case_name]["file_sha256"]
        cache = bytearray(before)
        for row in range(4):
            prefix = f"s0-r{rank}-p0-prepared-"
            query = source(capture/case_name, hashes, f"{prefix}q-{row}", 6144)
            kv = source(capture/case_name, hashes, f"{prefix}kv-{row}", 4096)
            out.extend(query)
            out.extend(kv)
            slot = layout.slot(length + row)
            if slot is None:
                continue
            if slot >= layout.capacity:
                raise ValueError("Four-row draft write exceeds cache capacity")
            codes, scales = encode_fp8(np.frombuffer(kv, "<f4").reshape(1,4,256))
            record = codes.tobytes() + scales.tobytes()
            offset = base = 0
            for _, width in PLANES:
                start = base + slot * width
                cache[start:start+width] = record[offset:offset+width]
                offset += width
                base += layout.capacity * width
        out.extend(cache)
    path = build / "ad_prepared.ref"
    path.write_bytes(out)
    return str(path.resolve()), hashlib.sha256(out).hexdigest()


def references(config):
    raw = Path(config["accepted_prepared_file"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != config["accepted_prepared_sha256"]:
        raise ValueError("Changed four-row draft preparation reference")
    offset = 0
    for header, _, layout, _ in cache_references(config):
        case, _, _, rank, _, _ = header
        fields = [(184+2*i+t, label, size, 4) for i in range(4)
                  for t, label, size in ((0,"query",6144),(1,"KV",4096))]
        fields.append((192, "cache", layout.capacity * 1040, 1))
        for depth, label, size, unit in fields:
            end = offset + size
            if end > len(raw):
                raise ValueError("Truncated four-row draft preparation reference")
            yield (case,config["ffn_length"],depth,rank,1,size), "four-row prepared "+label, unit, memoryview(raw)[offset:end]
            offset = end
    if offset != len(raw):
        raise ValueError("Trailing four-row draft preparation data")

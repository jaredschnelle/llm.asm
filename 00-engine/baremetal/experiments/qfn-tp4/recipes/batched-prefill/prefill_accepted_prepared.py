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


def gathered_references(config):
    """Join the six owner queries in rank order and retain each receiver's KV."""
    prepared = iter(references(config))
    for case in range(2):
        queries = [bytearray() for _ in range(4)]
        private_kv = []
        for rank in range(4):
            tails = []
            for row in range(4):
                _, _, _, q = next(prepared)
                _, _, _, kv = next(prepared)
                queries[row].extend(q)
                tails.append(kv)
            next(prepared)  # Complete owner cache, already checked during preparation.
            private_kv.append(tails)
        for rank, tails in enumerate(private_kv):
            data = b"".join(q + kv for q, kv in zip(queries, tails))
            yield (case,config["ffn_length"],193,rank,1,len(data)), "four-row gathered draft heads", 4, data


FOLLOWUP_PREPARED_FIELDS = ((222, "query", 6144, 4), (223, "KV", 4096, 4)) + tuple(
    (224+i, field, width, 1) for i, (field, width) in enumerate(PLANES))


def followup_capture(capture, stock, length):
    """Read owner-row bytes from Chevron's interleaved post-call boundary."""
    import struct
    from prefill_cache_reference import CacheLayout
    from verify_mtp_full_scores import source

    for case in range(2):
        folder = capture / f"rank-{case}"
        state = stock["cases"][folder.name]
        owners = []
        positions = set()
        for rank, stripe in enumerate(state["layouts"]):
            layout = CacheLayout(*stripe, length)
            def read(field, size):
                return source(folder, state["file_sha256"], f"s0-r{rank}-{field}", size)
            pos, = struct.unpack("<i", read("p1-pos", 4))
            accepted, = struct.unpack("<i", read("accepted", 4))
            if not 0 <= accepted < 4 or pos != length + accepted + 1:
                raise ValueError("Unexpected live draft preparation position")
            positions.add(pos)
            yield (case,length,222,rank), read("p1-prepared-q-0", 6144)
            yield (case,length,223,rank), read("p1-prepared-kv-0", 4096)
            slot = layout.slot(pos)
            if slot is None:
                continue
            owners.append(rank)
            first = layout.count(length-4)
            high = layout.count(max(length+4, pos+1))
            raw = read("p1-kv-out", (high-first)*1040)
            offset = (slot-first)*1040
            for i, (_, width) in enumerate(PLANES):
                yield (case,length,224+i,rank), raw[offset:offset+width]
                offset += width
        if len(owners) != 1 or len(positions) != 1:
            raise ValueError("Expected a common position and a single cache owner")


def install_followup_prepared(build, capture, stock, length):
    import numpy as np
    from prefill_attention_combine import HEADER
    from verify_mtp_cache import encode_fp8

    data = bytearray()
    for (case, pos, tag, rank), raw in followup_capture(capture, stock, length):
        if tag == 223:
            codes, scales = encode_fp8(np.frombuffer(raw, "<f4").reshape(1,4,256))
            row = codes.tobytes() + scales.tobytes()
            offset = 0
        elif tag >= 224:
            if raw != row[offset:offset+len(raw)]:
                raise ValueError("Captured owner cache differs from FP8-encoded prepared KV")
            offset += len(raw)
        data.extend(HEADER.pack(case, pos, tag, rank, 1, len(raw)))
        data.extend(raw)
    path = build / "nx_prepared.ref"
    path.write_bytes(data)
    return str(path.resolve()), hashlib.sha256(data).hexdigest()


def followup_prepared_references(config):
    import struct
    from prefill_chain_projection import followup_references
    from prefill_ffn_replay import final_references

    positions = {(h[0],h[3]): struct.unpack("<i", raw)[0]
                 for h, _, _, raw in followup_references(config) if h[2] == 215}
    length = config["ffn_length"]
    records = final_references(config, "followup_prepared", FOLLOWUP_PREPARED_FIELDS,
                               "single-row draft preparation", positions=(length,))
    for h, _, layout, _ in cache_references(config):
        case, _, _, rank, _, _ = h
        slot = layout.slot(positions[case,rank])
        if slot is not None and slot >= layout.capacity:
            raise ValueError("Followup cache slot exceeds the staged GPU allocation")
        fields = FOLLOWUP_PREPARED_FIELDS if slot is not None else FOLLOWUP_PREPARED_FIELDS[:2]
        for tag, _, size, _ in fields:
            item = next(records, None)
            if item is None or item[0] != (case,length,tag,rank,1,size):
                raise ValueError("Missing or misordered followup preparation endpoint")
            yield item
    if next(records, None) is not None:
        raise ValueError("Trailing followup preparation data")


def followup_exchange_references(config):
    """Join six query heads from each producer and retain the local KV tail."""
    queries = []
    tails = []
    length = config["ffn_length"]
    for header, _, _, data in followup_prepared_references(config):
        case, _, tag, rank, _, _ = header
        if tag == 222:
            queries.append(bytes(data))
        elif tag == 223:
            tails.append(bytes(data))
            if rank == 3:
                joined = b"".join(queries)
                for receiver, tail in enumerate(tails):
                    result = joined + tail
                    yield (case,length,228,receiver,1,len(result)), "next draft gathered query and KV", 4, result
                queries.clear()
                tails.clear()

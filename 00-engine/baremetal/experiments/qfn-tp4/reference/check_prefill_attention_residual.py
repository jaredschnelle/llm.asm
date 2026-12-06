"""Replay sampled attention collectives using the CPU reducer and the observed projection endpoints.

Pass one prompt's collective folder, projection folder and a JSON receipt from
check_prefill_attention_output.validate_output. File prefixes are r{rank}-p{position}-.
Each collective layout contains seven little-endian i32s: version, rank, absolute
position, row count, own_rows, accepted, blocks. 'partials' stores one FP32 hidden
row for each unique endpoint across all owners, sorted by absolute position.
'before', 'inject' and 'after' store just this rank's unique endpoints in order.
Replicated collectives sample the unit's two outer endpoints on each rank.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from verify_mtp_full_residual import compile_reducer

HIDDEN = 2560
RANKS = range(4)


def endpoints(pos, rows, rank, owned):
    first = pos + (rows * rank // 4 if owned else 0)
    stop = pos + (rows * (rank + 1) // 4 if owned else rows)
    if first >= stop:
        return ()
    return tuple(sorted({first, stop - 1}))


def projection_schedule(folder, receipt, length):
    tiles = [[] for _ in RANKS]
    for tile in receipt["tiles"]:
        pos, rows, rank = (tile[key] for key in ("position", "rows", "rank"))
        if rank not in RANKS or rows <= 0 or pos < 0 or pos + rows > length:
            raise ValueError("Invalid stock projection tile")
        name = f"r{rank}-p{pos}-projected"
        raw = (folder/name).read_bytes()
        if (len(raw) != 2 * HIDDEN * 4 or
                hashlib.sha256(raw).hexdigest() != receipt["file_sha256"][name]):
            raise ValueError(f"Projection snapshot changed: {name}")
        if rows == 1 and raw[:HIDDEN*4] != raw[HIDDEN*4:]:
            raise ValueError(f"Conflicting projection endpoints: {name}")
        tiles[rank].append((pos, pos + rows, raw))
    for rank_tiles in tiles:
        rank_tiles.sort(key=lambda tile: tile[0])
        cursor = 0
        for pos, end, _ in rank_tiles:
            if pos != cursor:
                raise ValueError("Gap or overlap in projected prompt")
            cursor = end
        if cursor != length:
            raise ValueError("Incomplete projected prompt")
    return tiles


def validate(folder, projections, receipt, length, reducer, scratch):
    tiles = projection_schedule(projections, receipt, length)

    def check_partials(rank,pos,rows,partials,sample_index):
        prefix = f"r{rank}-p{pos}-"
        projection_matches = 0
        covered = [tile for tile in tiles[rank] if pos <= tile[0] < pos+rows]
        if not covered or covered[0][0] != pos or covered[-1][1] != pos+rows:
            raise ValueError(f"Collective boundary splits a projection tile: {prefix}")
        for start, stop, raw in covered:
            for token, endpoint in ((start, raw[:HIDDEN*4]), (stop-1, raw[HIDDEN*4:])):
                if token in sample_index:
                    if partials[sample_index[token]] != endpoint:
                        raise ValueError(f"Projection mismatch at rank {rank}, token {token}")
                    projection_matches += 1
        return projection_matches

    return validate_collectives(folder,length,reducer,scratch,check_partials)


def validate_collectives(folder,length,reducer,scratch,check_partials,check_input=None):
    if length <= 0:
        raise ValueError("Empty prompt")
    errors = sorted(folder.glob("r*-p*-error"))
    if errors:
        raise ValueError("; ".join(f"{p.name}: {p.read_text()}" for p in errors))
    seen, units = {}, []

    def read(name):
        raw = (folder/name).read_bytes()
        seen[name] = hashlib.sha256(raw).hexdigest()
        return raw

    def tensor(prefix, field, count, words):
        raw = read(prefix + field)
        if len(raw) != count*words*4 or not np.isfinite(np.frombuffer(raw, "<f4")).all():
            raise ValueError(f"Invalid FP32 tensor: {prefix}{field}")
        return [raw[i:i+words*4] for i in range(0, len(raw), words*4)]

    pos = 0
    while pos < length:
        layouts = []
        for rank in RANKS:
            raw = read(f"r{rank}-p{pos}-layout")
            if len(raw) != 28:
                raise ValueError(f"Incomplete collective layout at rank {rank}, position {pos}")
            version, r, start, rows, owned, accepted, blocks = struct.unpack("<7i", raw)
            if ((version,r,start,accepted) != (1,rank,pos,1) or owned not in (0,1)
                    or rows <= 0 or pos+rows > length or blocks <= 0):
                raise ValueError(f"Invalid collective at rank {rank}, position {pos}")
            layouts.append((rows,owned,blocks))
        if len(set(layouts)) != 1:
            raise ValueError(f"Collective geometry differs across ranks at position {pos}")
        rows, owned, blocks = layouts[0]
        by_rank = [endpoints(pos, rows, r, owned) for r in RANKS]
        samples = sorted(set().union(*by_rank))
        sample_index = {token:i for i, token in enumerate(samples)}
        records, partial_paths = {}, []
        projection_matches = 0
        for rank in RANKS:
            prefix = f"r{rank}-p{pos}-"
            partials = tensor(prefix, "partials", len(samples), HIDDEN)
            projection_matches += check_partials(rank,pos,rows,partials,sample_index)
            path = scratch/f"partial-{rank}"
            path.write_bytes(b"".join(partials))
            partial_paths.append(path)
            fields = [tensor(prefix, key, len(by_rank[rank]), width) for key,width in
                      (("before",4*HIDDEN), ("inject",4), ("after",4*HIDDEN))]
            for token, data in zip(by_rank[rank], zip(*fields), strict=True):
                if check_input is not None:
                    check_input(rank,token,data[0],data[1])
                if token in records and records[token] != data:
                    raise ValueError(f"Replicated residual or injection differs at token {token}")
                records[token] = data
        inputs = []
        for field, name in enumerate(("before","inject","after")):
            path = scratch/name
            path.write_bytes(b"".join(records[t][field] for t in samples))
            inputs.append(path)
        run = subprocess.run([reducer,str(len(samples)),*inputs,*partial_paths],
                             capture_output=True, text=True)
        if run.returncode:
            raise ValueError(f"Residual mismatch for sampled tokens {samples}: {run.stderr.strip()}")
        units.append(dict(position=pos, rows=rows, own_rows=bool(owned), blocks=blocks,
                          sampled_tokens=samples, projection_endpoint_checks=projection_matches,
                          residual_words=len(samples)*4*HIDDEN))
        pos += rows
    if set(seen) != {p.name for p in folder.iterdir()}:
        raise ValueError("Unexpected collective capture files")
    return dict(prompt_length=length, units=units, file_sha256=seen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("projections", type=Path)
    parser.add_argument("projection_receipt", type=Path)
    parser.add_argument("prompt_length", type=int)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        report = validate(args.capture, args.projections,
                          json.loads(args.projection_receipt.read_bytes()), args.prompt_length,
                          compile_reducer(scratch), scratch)
    print(json.dumps(report, indent=2))

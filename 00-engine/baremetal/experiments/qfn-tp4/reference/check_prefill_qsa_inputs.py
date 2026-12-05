"""Check the activation rows read by Chevron's draft attention on every rank."""
import hashlib
import struct

import numpy as np

WIDTH = 2560
ROW_BYTES = WIDTH*2


def recast_xh(raw):
    """Stock k_xh_to_x unswizzles, scales by 16, and rounds to nearest-even BF16."""
    col = np.arange(WIDTH)
    physical = (col & ~63) | (col & 1) | ((col >> 2) & 14) | ((col & 6) << 3)
    values = np.frombuffer(raw, "<f2")[physical].astype("<f4") * 16
    bits = values.view("<u4")
    return ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype("<u2").tobytes()


def producer_rows(folder, mixer, length):
    scopes = [None]*length
    samples = {}
    for tile in mixer["tiles"]:
        rank, pos, n, scope = (tile[k] for k in ("rank","position","rows","scope"))
        points = [pos] if n == 1 else [pos,pos+n-1]
        scopes[pos:pos+n] = [scope]*n
        for field in ("x","xh"):
            if field not in tile["fields"]:
                if scope == "owned":
                    raise ValueError(f"Owned mixer tile lacks {field} at token {pos}")
                continue
            filename = f"r{rank}-p{pos}-{field}"
            raw = (folder/filename).read_bytes()
            if (len(raw) != len(points)*ROW_BYTES or
                    hashlib.sha256(raw).hexdigest() != mixer["file_sha256"][filename]):
                raise ValueError(f"Mixer sample changed at {filename}")
            for i,token in enumerate(points):
                row = raw[i*ROW_BYTES:(i+1)*ROW_BYTES]
                if samples.setdefault((token,field),row) != row:
                    raise ValueError(f"Producer disagreement at token {token} for {field}")
    if len(scopes)!=length or any(scope not in ("owned","replicated") for scope in scopes):
        raise ValueError("Incomplete verified mixer coverage")
    return scopes,samples


def validate_qsa_inputs(folder, mixer_folder, mixer, length):
    scopes,producer = producer_rows(mixer_folder,mixer,length)
    hashes = {}
    def read(name):
        raw = (folder/name).read_bytes()
        hashes[name] = hashlib.sha256(raw).hexdigest()
        return raw

    chunks = []
    consensus = {}
    matched = {"owned":0,"replicated":0}
    layout = None
    for rank in range(4):
        log = read(f"r{rank}-chunks")
        if not log or len(log)%12:
            raise ValueError(f"Invalid draft attention chunk log on rank {rank}")
        entries = list(struct.iter_unpack("<3i",log))
        if layout is None:
            layout = entries
        elif entries != layout:
            raise ValueError(f"Draft attention chunk layout differs on rank {rank}")
        cursor = 0
        for pos,n,packed in entries:
            if pos != cursor or n<1 or n>min(512,length-pos) or packed not in (0,1):
                raise ValueError(f"Invalid draft attention chunk at rank {rank}, position {pos}")
            cursor += n
            points = [pos] if n==1 else [pos,pos+n-1]
            fields = ["x","xh"] if packed else ["x"]
            rows = {}
            for field in fields:
                raw = read(f"r{rank}-p{pos}-{field}")
                if len(raw)!=len(points)*ROW_BYTES:
                    raise ValueError(f"Short attention {field} at rank {rank}, position {pos}")
                bits = np.frombuffer(raw,"<u2")
                exponent = 0x7f80 if field=="x" else 0x7c00
                if np.any((bits & exponent)==exponent):
                    raise ValueError(f"Nonfinite attention {field} at rank {rank}, position {pos}")
                if consensus.setdefault((pos,field),raw)!=raw:
                    raise ValueError(f"Attention {field} differs on rank {rank}, position {pos}")
                rows[field] = raw
            for i,token in enumerate(points):
                row = slice(i*ROW_BYTES,(i+1)*ROW_BYTES)
                x = rows["x"][row]
                xh = rows["xh"][row] if packed else None
                scope = scopes[token]
                if scope=="owned" and (xh is None or x!=recast_xh(xh)):
                    raise ValueError(f"Gathered BF16 conversion differs at rank {rank}, token {token}")
                source = producer.get((token,"xh" if scope=="owned" else "x"))
                if source is not None:
                    if source != (xh if scope=="owned" else x):
                        raise ValueError(f"Attention input differs from {scope} mixer at rank {rank}, token {token}")
                    matched[scope] += 1
                source_xh = producer.get((token,"xh"))
                if scope=="replicated" and source_xh is not None and source_xh!=xh:
                    raise ValueError(f"Replicated packed input differs at rank {rank}, token {token}")
            chunks.append(dict(rank=rank,position=pos,rows=n,fields=fields))
        if cursor!=length:
            raise ValueError(f"Missing attention inputs after token {cursor} on rank {rank}")
    if set(hashes)!={p.name for p in folder.iterdir()}:
        raise ValueError("Unexpected draft attention input files")
    return dict(tiles=chunks,file_sha256=hashes,producer_matched_rank_rows=matched,
                sampled_rank_rows=sum(min(2,t["rows"]) for t in chunks))

"""Check stock outputs, logical KV continuity and sparse block IDs at 2,052."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct


def verify(run):
    trace = run / "trace"
    gen = []
    for filename in ("boundary.log", "stock.log"):
        matches = re.findall(r"^generated: ([0-9 ]+)$", (run / filename).read_text(), re.M)
        if len(matches) != 1:
            raise ValueError(f"expected one completed generation in {filename}")
        gen.append([int(word) for word in matches[0].split()])
    if gen[0] != gen[1] or len(gen[0]) != 3:
        raise ValueError("instrumented and control continuations differ")
    log = (run / "boundary.log").read_text()
    records, missing = [], []
    for rank in range(4):
        prev = None
        for visible in (2051, 2052):
            rows = 512 + (visible - 2048 if rank == 0 else 0)
            use_selector = visible == 2052
            prefix = f"v{visible}-r{rank}-"
            def field(name, size):
                path = trace / (prefix + name + ".bin")
                raw = path.read_bytes()
                if len(raw) != size:
                    raise ValueError(f"incorrect size {path}")
                return raw
            marker = f"boundary visible={visible} rank={rank} owned={rows} selection={int(use_selector)}"
            if log.splitlines().count(marker) != 1:
                raise ValueError(marker)
            x = field("x", 5120)
            if x != (trace / f"v{visible}-r0-x.bin").read_bytes():
                raise ValueError("rank-local inputs differ")
            for name, size in (("proj",16384),("index",2560),("q",6144),("index-query",2048),
                               ("tail",32*128*4),("partial",24*258*4),("combined",3072),("output",10240)):
                field(name,size)
            pooled = field("pooled", (rows//4)*128*2)
            kv = field("kv", rows*(2*512+2*8))
            a, s = rows*512, rows*8
            current = (kv[:a], kv[a:2*a], kv[2*a:2*a+s], kv[2*a+s:], pooled)
            if prev and not all(new.startswith(old) for old,new in zip(prev,current)):
                raise ValueError(f"previous KV rows or pooled keys changed on rank {rank}")
            prev = current
            path = trace / (prefix + "selected.bin")
            if use_selector:
                raw = path.read_bytes()
                ids = [word[0] for word in struct.iter_unpack("<i",raw)]
                if ids != sorted(set(ids)) or any(i < 0 or i >= rows//4 for i in ids):
                    raise ValueError("invalid local sparse block selection")
                missing.extend((rank,i) for i in sorted(set(range(rows//4))-set(ids)))
            elif path.exists():
                raise ValueError("unexpected block selection before the boundary")
            records.append(dict(visible=visible,rank=rank,rows=rows,selected=len(ids) if use_selector else None,
                                logical_kv_sha256=hashlib.sha256(kv).hexdigest()))
    if len(missing) != 1:
        raise ValueError("expected this stock fixture to exclude exactly one of 513 blocks")
    return dict(generated=gen[0], excluded_rank_and_local_block=missing[0], snapshots=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    print(json.dumps(verify(parser.parse_args().run), indent=2))

"""Pack the stock reference fields into the byte layout read back by the draft cache test."""
import hashlib
import json
from pathlib import Path
import struct

PAGE = 4096
CASES = [(0,1),(0,2),(0,3),(0,4),(510,4),(1094,4),(2046,4)]
# Last two fields have one logical tensor row per input row. Each allocation holds four.
FIELDS = (("kv",516*1040,False),("tail",32*128*4,False),("pool",129*256,False),
          ("qb",28*256*4,True),("iq",512*4,True))
GUARD = bytes.fromhex("5ea7c1d0")*4
ARENA_BYTES = sum(n*(4 if per_row else 1)+len(GUARD) for _,n,per_row in FIELDS)
PAGES = (ARENA_BYTES+PAGE-1)//PAGE


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pack_cache(build, receipt, attention_receipt):
    pinned=json.loads(Path(__file__).with_name("cache-prep-check.json").read_bytes())
    known=pinned["kernels"]
    for kernel in ("bs_prep","bs_index"):
        if sha((build/(kernel+".sass")).read_bytes()) != known[kernel]:
            raise ValueError(f"Unexpected cache kernel {kernel}")
    table=bytearray()
    pages={}
    if receipt is None:
        table.extend(b"\xff"*(len(CASES)*4*PAGES*4))
    else:
        record=json.loads(receipt.read_bytes())
        if (record["input_receipt_sha256"] != sha(attention_receipt.read_bytes())
                or record["norm_sha256"] != pinned["norm_sha256"] or record["kernels"]!=known
                or [tuple(c) for c in record["cases"]]!=CASES):
            raise ValueError("Cache capture does not match the stock attention inputs, kernels, norms or cases")
        used=set()
        for rank in range(4):
            for pos,m in CASES:
                arena=bytearray()
                for name,width,per_row in FIELDS:
                    key=f"pos-{pos}-rows-{m}/rank-{rank}/{name}.bin"
                    used.add(key)
                    raw=(receipt.parent/key).read_bytes()
                    if len(raw)!=width*(m if per_row else 1) or sha(raw)!=record["output_sha256"][key]:
                        raise ValueError(f"Invalid stock cache reference {key}")
                    arena.extend(raw)
                    if per_row:
                        arena.extend(b"\xff"*(width*(4-m)))
                    arena.extend(GUARD)
                arena.extend(b"\xff"*(PAGES*PAGE-len(arena)))
                for start in range(0,len(arena),PAGE):
                    page=bytes(arena[start:start+PAGE])
                    offset=pages.setdefault(page,PAGE*len(pages))
                    table.extend(struct.pack("<I",offset))
        if used!=set(record["output_sha256"]):
            raise ValueError("Unexpected cache reference field set")
    (build/"mc-pages.bin").write_bytes(table)
    (build/"mc-literals.bin").write_bytes(b"".join(pages))
    (build/"mc-history.bin").write_bytes(struct.pack("<4096f",*((i%113-56)/64 for i in range(4096))))
    return {"reference_sha256":sha(receipt.read_bytes()) if receipt else None,
            "case_bytes":PAGE*PAGES,"unique_pages":len(pages),"page_table_sha256":sha(table)}

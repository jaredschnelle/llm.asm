"""Independently check the four-rank vocabulary map, logits and greedy IDs."""
import argparse
from array import array
import json
import math
from pathlib import Path
import re
import struct
import sys


def check(run):
    if sys.byteorder!="little":
        raise ValueError("this stock trace uses little-endian words")
    vocab=248320
    seen=bytearray(vocab)
    candidates=[[] for _ in range(4)]
    stock_ids=[]
    first_input=None
    for rank in range(4):
        prefix=run/"trace"/f"L48-r{rank}-"
        def path(field):
            return prefix.with_name(prefix.name+field+".bin")
        ids=array("i",path("head-map").read_bytes())
        n=len(ids)
        if n!=vocab//4 or n%16 or ids.itemsize!=4:
            raise ValueError(f"unexpected vocabulary size for rank {rank}")
        if path("head-q").stat().st_size!=n*2560 or path("head-s").stat().st_size!=n*2560//64:
            raise ValueError("incorrect weight shapes")
        for token in ids:
            if not 0<=token<vocab or seen[token]:
                raise ValueError("rank maps must be disjoint")
            seen[token]=1
        head_input=path("head-x").read_bytes()
        if len(head_input)!=4*2560*2 or (first_input is not None and first_input!=head_input):
            raise ValueError("rank output-head inputs differ")
        first_input=head_input
        raw=path("head-logits").read_bytes()
        logits=array("f",raw)
        if len(logits)!=4*n or not all(map(math.isfinite,logits)):
            raise ValueError("incorrect or non-finite logit rows")
        expected_pairs=bytearray()
        for lane in range(4):
            row=logits[lane*n:(lane+1)*n]
            index=max(range(n),key=row.__getitem__)
            token=ids[index]
            expected_pairs.extend(raw[4*(lane*n+index):4*(lane*n+index+1)])
            expected_pairs.extend(struct.pack("<i",token))
            candidates[lane].append((row[index],token))
        if expected_pairs!=path("head-pairs").read_bytes():
            raise ValueError(f"local argmax mismatch on rank {rank}")
        stock_ids.append(struct.unpack("<4i",path("head-ids").read_bytes()))
    if not all(seen):
        raise ValueError("missing vocabulary ID")
    selected=tuple(max(choices,key=lambda pair:(pair[0],-pair[1]))[1] for choices in candidates)
    if any(ids!=selected for ids in stock_ids):
        raise ValueError("distributed argmax mismatch")
    cli=re.findall(r"^generated: (\d+)\s*$",(run/"run.log").read_text(),re.M)
    if cli!=[str(selected[-1])]:
        raise ValueError("fourth row differs from the unmodified CLI token")
    return dict(rows=4,vocabulary=vocab,logits_checked=4*vocab,greedy_ids=selected,next_token=selected[-1])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    print(json.dumps(check(parser.parse_args().run),indent=2))

"""Validate decode input and state markers in the two-boot full-prompt transcript."""
import argparse
from pathlib import Path
import re

from check_batch_mixer import BOOT, verify


def check(data):
    boots = data.split(BOOT)[1:]
    if len(boots) != 2:
        raise ValueError("expected exactly two guest boots")
    checked = verify(data, through_layer=47)
    for boot in boots:
        lines = boot.splitlines()
        events = [line for line in lines if line.startswith((b"QFN HANDOFF", b"QFN BATCH FIRST"))]
        expected = []
        for prompt in range(2):
            expected.append(f"QFN BATCH FIRST prompt={prompt:016X} PASS distributed greedy token".encode())
            for rank in range(4):
                expected.append(f"QFN HANDOFF prompt={prompt:016X} rank={rank:016X} PASS embedding, n-gram, PLE history and 36 DeltaNet states".encode())
        if events != expected:
            raise ValueError("missing, repeated or out-of-order prefill-to-decode state check")
        ids = re.findall(rb"^QFN GREEDY position=0000000000000445 rank=(\w+) next token=(\w+)",boot,re.M)
        if [(int(r,16),int(t,16)) for r,t in ids] != [(r,t) for t in (71093,2) for r in range(4)]:
            raise ValueError("unexpected first generated token")
    return checked


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("serial",type=Path)
    parser.add_argument("destination",type=Path)
    args = parser.parse_args()
    checked = check(args.serial.read_bytes())
    with args.destination.open("xb") as out:
        out.write(checked)

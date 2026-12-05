"""Require both independent prompt transitions on both physical firmware boots."""
import argparse
from pathlib import Path
import re

from check_batch_mixer import BOOT
from check_full_prompt_state import check


def verify_intermediates(data):
    pattern = re.compile(rb"QFN ROW DETAIL prompt=([0-9A-F]{16}) layer=([0-9A-F]{16}) rank=([0-9A-F]{16}) field=([0-9A-F]{16}) match=([0-9A-F]{16})")
    expected = {(p, l, r, f) for p in range(2) for l in range(7) for r in range(4) for f in range(8)}
    boots = data.split(BOOT)[1:]
    if len(boots) != 2:
        raise ValueError(f"expected two firmware boots, saw {len(boots)}")
    for boot_id, boot in enumerate(boots, 1):
        seen = set()
        for line in boot.splitlines():
            if not line.startswith(b"QFN ROW DETAIL"):
                continue
            match = pattern.fullmatch(line)
            if not match:
                raise ValueError(f"boot {boot_id}: malformed intermediate marker {line!r}")
            *indices, equal = (int(value, 16) for value in match.groups())
            key = tuple(indices)
            if key not in expected or key in seen or equal != 1:
                raise ValueError(f"boot {boot_id}: unexpected, repeated or mismatched intermediate {line!r}")
            seen.add(key)
        if seen != expected:
            raise ValueError(f"boot {boot_id}: missing {len(expected - seen)} intermediate comparisons")


def verify_row(data):
    check(data)
    expected = []
    for prompt, token in enumerate((12305, 417)):
        for layer in range(48):
            for rank in range(4):
                expected.append(
                    f"QFN DECODE ROW prompt={prompt:016X} layer={layer:016X} rank={rank:016X} PASS 2560 live BF16 attention inputs"
                )
        for rank in range(4):
            expected.append(f"QFN GREEDY position=0000000000000446 rank={rank:016X} next token={token:016X}")
        expected.append(f"QFN SECOND prompt={prompt:016X} next token={token:016X} PASS distributed greedy token")
    for index, boot in enumerate(data.split(BOOT)[1:], start=1):
        rows = [line.decode("ascii") for line in boot.splitlines() if line.startswith(
            (b"QFN DECODE ROW", b"QFN GREEDY position=0000000000000446", b"QFN SECOND")
        )]
        if rows != expected:
            raise ValueError(f"boot {index}: incomplete or incorrect decode row or distributed token")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("serial", type=Path)
    parser.add_argument("--details", action="store_true", help="also require every instrumented buffer in layers 0 through 6 to match")
    args = parser.parse_args()
    data = args.serial.read_bytes()
    verify_row(data)
    if args.details:
        verify_intermediates(data)
        print("PASS all 448 intermediate buffers on each boot")
    print("PASS both second tokens on four GPUs and both boots")

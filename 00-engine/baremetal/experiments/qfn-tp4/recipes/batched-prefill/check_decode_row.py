"""Require both independent prompt transitions on both physical firmware boots."""
import argparse
from pathlib import Path

from check_batch_mixer import BOOT
from check_full_prompt_state import check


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
    args = parser.parse_args()
    verify_row(args.serial.read_bytes())
    print("PASS both second tokens on four GPUs and both boots")

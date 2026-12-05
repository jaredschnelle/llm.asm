"""Check the complete two-boot prefill and its first four decode mixers."""
import argparse
from pathlib import Path

from check_batch_mixer import BOOT
from check_full_prompt_state import check


def check_prefix(data):
    check(data)
    expected = [
        f"QFN DECODE PREFIX prompt={prompt:016X} layer={layer:016X} rank={rank:016X} PASS 2560 live BF16 attention inputs".encode()
        for prompt in range(2)
        for layer in range(4)
        for rank in range(4)
    ]
    for index, boot in enumerate(data.split(BOOT)[1:], start=1):
        observed = [line for line in boot.splitlines() if line.startswith(b"QFN DECODE PREFIX")]
        if observed != expected:
            raise ValueError(f"boot {index}: missing, unexpected or out-of-order decode mixer comparison")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("serial", type=Path)
    args = parser.parse_args()
    check_prefix(args.serial.read_bytes())
    print("PASS both prompts, four ranks and layers 0–3 on both physical boots")

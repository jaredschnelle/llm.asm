"""Check the complete trunk and stock next token on two physical UEFI boots."""
import argparse
import importlib.util
from pathlib import Path


def verify_head(serial, trunk_checker, token):
    spec = importlib.util.spec_from_file_location("trunk_serial", trunk_checker)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load trunk checker {trunk_checker}")
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    result = checker.verify(serial, layers=range(1, 48))
    for boot in result.split(b"M0 EFI x64 / boot-device filesystem")[1:]:
        markers = [b"QFN TRUNK PASS 48 layers, four live opening rows, four ranks"]
        markers += [f"QFN HEAD rank={rank:016X} PASS final mixer, 248320 logits and local winners".encode()
                    for rank in range(4)]
        markers += [f"QFN HEAD rank={rank:016X} next token={token:016X}".encode() for rank in range(4)]
        markers += [b"QFN HEAD PASS first output from four live input tokens"]
        offset = 0
        for marker in markers:
            found = boot.find(marker, offset)
            if found < 0 or boot.count(marker) != 1:
                raise ValueError(f"missing, duplicate or out-of-order marker: {marker!r}")
            offset = found + len(marker)
        if b"QFN HEAD FAILED" in boot or boot.count(b"QFN HEAD DISK PASS first and last weight tiles") != 1:
            raise ValueError("failed head or unverified weight disk")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("serial", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("trunk_checker", type=Path)
    parser.add_argument("--token", required=True, type=int)
    args = parser.parse_args()
    checked = verify_head(args.serial.read_bytes(), args.trunk_checker, args.token)
    with args.destination.open("xb") as stream:
        stream.write(checked)

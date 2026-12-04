"""Verify the physical opening and the retained-state decode on the final two guest boots."""
import argparse
import importlib.util
from pathlib import Path


def verify(a):
    spec = importlib.util.spec_from_file_location("boundary_checker", a.boundary_checker)
    if spec is None or spec.loader is None:
        raise ValueError("missing boundary checker")
    check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check)
    data = check.verify(a.serial.read_bytes(), a.head_checker, a.trunk_checker, 248046)
    boots = data.split(b"M0 EFI x64 / boot-device filesystem")[1:]
    if len(boots) != 2:
        raise ValueError("expected two complete boots")
    for boot in boots:
        order = [b"QFN DECODE DISK PASS layer zero and post-boot n-gram gather",
                 b"QFN BOUNDARY PASS dense 2051 and sparse 2052 with seeded history",
                 b"QFN DECODE input token=000000000003C8EE PASS live embedding and disk n-gram rows"]
        order += [f"QFN DECODE layer 0 rank={r:016X} PASS single-row mixer, committed DeltaNet and output projection".encode() for r in range(4)]
        order += [b"QFN DECODE PASS self-fed input and layer 0 DeltaNet on four ranks"]
        if a.second_token is not None:
            order += [f"QFN CONTINUATION layer={li:016X} PASS single native row and four-rank residual".encode() for li in range(48)]
            order += [f"QFN CONTINUATION rank={r:016X} next token={a.second_token:016X}".encode() for r in range(4)]
            order += [b"QFN CONTINUATION PASS second greedy token from retained state"]
        offset = 0
        for marker in order:
            index = boot.find(marker, offset)
            if index < 0 or boot.count(marker) != 1:
                raise ValueError(f"missing, duplicate or out-of-order marker {marker!r}")
            offset = index + len(marker)
        if b"QFN DECODE FAILED" in boot or b"QFN CONTINUATION FAILED" in boot:
            raise ValueError("physical continuation check failed")
    with a.destination.open("xb") as file:
        file.write(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("serial","destination","boundary_checker","head_checker","trunk_checker"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--second-token", type=int)
    verify(parser.parse_args())

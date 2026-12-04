"""Verify the opening token and both physical sparse-boundary boots."""
import argparse
import importlib.util
from pathlib import Path


def verify(serial, head_checker, trunk_checker, token):
    spec=importlib.util.spec_from_file_location("head_serial",head_checker)
    if spec is None or spec.loader is None:
        raise ValueError(head_checker)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result=module.verify_head(serial,trunk_checker,token)
    for boot in result.split(b"M0 EFI x64 / boot-device filesystem")[1:]:
        start=boot.index(b"QFN HEAD PASS first output from four live input tokens")
        markers=[f"QFN BOUNDARY rank={r:016X} visible={v:016X} PASS live projections, KV, selected blocks and attention output".encode()
                 for v in (2051,2052) for r in range(4)]
        markers.append(b"QFN BOUNDARY PASS dense 2051 and sparse 2052 with seeded history")
        for marker in markers:
            index=boot.find(marker,start)
            if index<0 or boot.count(marker)!=1:
                raise ValueError(f"missing or reordered {marker!r}")
            start=index+len(marker)
        if b"QFN BOUNDARY FAILED" in boot:
            raise ValueError("guest boundary failure")
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("serial","destination","head_checker","trunk_checker"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--token",type=int,required=True)
    args=parser.parse_args()
    data=verify(args.serial.read_bytes(),args.head_checker,args.trunk_checker,args.token)
    with args.destination.open("xb") as output:
        output.write(data)

"""Build the stock-ABI CPU fixture and check sparse draft collective readbacks."""
import argparse
import hashlib
from pathlib import Path
import json
import struct
import subprocess
from tempfile import TemporaryDirectory

from check_prefill_attention_residual import compile_reducer, validate


def projection_receipt(folder, length):
    tiles, hashes = [], {}
    for rank in range(4):
        for pos in range(0, length, 512):
            rows = min(512, length-pos)
            prefix = f"r{rank}-p{pos}-"
            layout = struct.unpack("<6i", (folder/(prefix+"layout")).read_bytes())
            if layout[:3] != (1, rank, rows):
                raise ValueError(f"Missing projected tile at {prefix}")
            key = prefix+"projected"
            hashes[key] = hashlib.sha256((folder/key).read_bytes()).hexdigest()
            tiles.append(dict(rank=rank, position=pos, rows=rows))
    return dict(tiles=tiles, file_sha256=hashes)


def check(runtime, root):
    src = Path(__file__).with_suffix(".cpp")
    stub, driver = root/"control-stock.so", root/"control"
    flags = ["c++", "-O2", "-std=gnu++20", "-I"+str(runtime/"src/flash"),
             "-I"+str(runtime/"src"), "-isystem", "/usr/local/cuda/include"]
    subprocess.run([*flags, "-shared", "-fPIC", "-DQFN_STOCK_COLLECTIVE_STUB", src, "-o", stub], check=True)
    subprocess.run([*flags, "-DQFN_PREFILL_QKV", "-DQFN_CAPTURE_ATTENTION_OUTPUT", "-DQFN_CAPTURE_ATTENTION_RESIDUAL",
                    src, "-rdynamic", "-Wl,--no-as-needed", stub, "-L/usr/local/cuda/lib64", "-lcupti", "-lcudart", "-ldl",
                    "-L"+str(runtime/"build"), "-Wl,-rpath,"+str(runtime/"build"), "-lqflash", "-o", driver], check=True)
    reducer = compile_reducer(root)
    cases = {}
    for length in (64, 1094):
        for owned in (0, 1):
            folder = root/f"case-{length}-{owned}"
            subprocess.run([driver, folder, str(length), str(owned), "ok"], check=True)
            projection = folder/"projection"
            report = validate(folder/"collective", projection, projection_receipt(projection, length),
                              length, reducer, root)
            cases[folder.name] = report["units"]
    faults = {"wrong-mixer":"do not match the draft mixer", "wrong-partial":"does not consume complete",
              "invalid-projection":"experts reached before attention capture", "declined":"stock declined",
              "late-expert":"experts reached before attention capture", "copy-error":"could not queue",
              "unavailable-storage":"could not allocate"}
    for fault, message in faults.items():
        folder = root/fault
        subprocess.run([driver, folder, "64", "1", fault], check=True)
        capture = folder/"collective"
        errors = [p.read_text() for p in sorted(capture.glob("*-error"))]
        if len(errors)!=4 or any(message not in error for error in errors):
            raise ValueError(f"Unexpected diagnostic for {fault}: {errors}")
        if fault=="declined" and (len(list(capture.glob("*-layout")))!=4 or list(capture.glob("*-after"))):
            raise ValueError("Declined collective produced a post-update receipt")
    disabled = root/"disabled"
    subprocess.run([driver, disabled, "64", "1", "disabled"], check=True)
    if any((disabled/"collective").iterdir()):
        raise ValueError("Disabled collector produced output")
    return dict(execution="CPU stock-ABI fixture", cases=cases, rejected=list(faults), disabled=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as temp:
        print(json.dumps(check(args.runtime.resolve(), Path(temp)), indent=2))

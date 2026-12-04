"""Compare each published flat expert extent to CUDA's stock repacker."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import time


def check_lane(device, layers, args):
    for layer in layers:
        key = "mtp" if layer == "mtp" else f"L{int(layer):02}"
        name = "mtp-int4.safetensors" if layer == "mtp" else f"layer-{int(layer):02}.safetensors"
        extent = args.packed / key / "groups.bin"
        deadline = time.monotonic() + args.wait
        while not extent.exists() and time.monotonic() < deadline:
            time.sleep(2)
        subprocess.run([args.verifier, args.model / name, layer, extent, device, "--all"], check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("verifier", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("packed", type=Path)
    p.add_argument("devices", nargs="+", help="CUDA device PCI IDs")
    p.add_argument("--wait", type=int, default=0, help="Seconds to wait for each atomically published layer")
    args = p.parse_args()
    args.verifier = args.verifier.resolve(strict=True)
    if len(set(args.devices)) != len(args.devices):
        p.error("Supply each GPU only once")
    layers = [*map(str, range(48)), "mtp"]
    with ThreadPoolExecutor(len(args.devices)) as pool:
        jobs = [pool.submit(check_lane, dev, layers[i::len(args.devices)], args)
                for i, dev in enumerate(args.devices)]
        for job in jobs:
            job.result()
    print("PASS all 48 trunk layers and the stock MTP head", flush=True)

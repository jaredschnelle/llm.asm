"""Run a paired stock and instrumented sparse-boundary fixture on DHD."""
import argparse
import hashlib
import os
from pathlib import Path
import struct
import subprocess


UUIDS = ("55521bd6-e1d2-5c8e-d0d6-d47a8d708bb7", "b658ef60-e095-82d4-624d-215071cd8c4c",
         "74ebdbba-df5b-7fd8-5d5c-82c1847dc77d", "05487b3a-94ae-a8e6-d1dd-a585eb5ad09c")


def available():
    for flags, unit in (([], "dhd-uefi-pair.service"), (["--user"], "alexy-paired-campaign.service"),
                        (["--user"], "alexy-paired-t2.service")):
        state = subprocess.check_output(["systemctl", *flags, "show", unit, "-p", "ActiveState", "--value"], text=True)
        if state.strip() != "inactive":
            raise RuntimeError(f"{unit} is {state.strip()}")
    if subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip():
        raise RuntimeError("another job owns the GPUs")


def run(a):
    out = a.destination.resolve()
    out.mkdir()
    (out / "trace").mkdir()
    raw = a.ids.read_bytes()
    ids = struct.unpack("<2188i", raw)[:2050]
    if ids[:4] != (248045,846,198,74194) or not all(0 <= x < 248320 for x in ids):
        raise ValueError("unexpected archived inputs")
    (out / "input.ids").write_text(",".join(map(str,ids)))
    (out / "input.sha256").write_text(hashlib.sha256(raw[:len(ids)*4]).hexdigest()+"\n")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join("GPU-"+u for u in UUIDS),
               FLASH_EXPERIMENTAL_4GPU="1", FLASH_MAX_SEQS="1", FLASH_PREFIX_GB="0",
               FLASH_KV="ram", FLASH_GRAPH="0", FLASH_NGRAM="int8", FLASH_COMM="ce", FLASH_PF="0")
    args = ["--model",str(a.model.resolve()),"--dev","0,1,2,3","--ctx","4096",
            "--ids","@"+str(out/"input.ids"),"--k","0","--gen","3"]
    for name, executable in (("stock",a.stock),("boundary",a.instrumented)):
        available()
        settings = env.copy()
        settings.pop("QFN_BOUNDARY_TRACE",None)
        if name == "boundary":
            settings["QFN_BOUNDARY_TRACE"] = str(out / "trace")
        with (out / (name+".log")).open("x") as stream:
            subprocess.run([executable.resolve(),*args],cwd=out,env=settings,stdout=stream,
                           stderr=subprocess.STDOUT,check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("stock","instrumented","model","ids","destination"):
        parser.add_argument(name,type=Path)
    run(parser.parse_args())

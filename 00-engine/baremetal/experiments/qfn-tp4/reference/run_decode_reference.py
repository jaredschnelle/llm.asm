"""Capture the first self-fed stock decode and the two drafting-off prompt replays."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess


def check_idle():
    units = (("system", "dhd-uefi-pair.service"), ("user", "alexy-paired-campaign.service"),
             ("user", "alexy-paired-t2.service"))
    for scope, unit in units:
        command = ["systemctl", "--" + scope, "show", unit, "-p", "ActiveState", "--value"]
        if subprocess.check_output(command, text=True).strip() != "inactive":
            raise RuntimeError(f"{unit} is using the machine")
    if subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid",
                                "--format=csv,noheader"], text=True).strip():
        raise RuntimeError("a compute process is active")


def digest(path):
    with path.open("rb") as data:
        return hashlib.file_digest(data, "sha256").hexdigest()


def run(a):
    check_idle()
    out = a.destination.resolve()
    out.mkdir()
    inputs = struct.unpack("<2188i", a.prompt_ids.read_bytes())
    opening = inputs[:4]
    if opening != (248045, 846, 198, 74194) or any(i < 0 or i >= 248320 for i in inputs):
        raise ValueError("unexpected archived prompts")
    reports = {}
    settings = dict(os.environ, CUDA_VISIBLE_DEVICES=a.devices, FLASH_EXPERIMENTAL_4GPU="1",
                    FLASH_MAX_SEQS="1", FLASH_PREFIX_GB="0", FLASH_KV="ram", FLASH_GRAPH="0",
                    FLASH_NGRAM="int8", FLASH_COMM="ce", FLASH_PF="0")
    cases = (("opening", opening, 2), ("rank-0", inputs[:1094], 512), ("rank-1", inputs[1094:], 512))
    for case, prompt, length in cases:
        ids = out / (case + ".ids")
        ids.write_text(",".join(map(str, prompt)))
        outputs = {}
        for name, executable in (("stock", a.stock), ("control", a.control)):
            check_idle()
            logfile = out / f"{case}-{name}.log"
            with logfile.open("x") as log:
                subprocess.run([executable.resolve(), "--model", a.model.resolve(), "--dev", "0,1,2,3",
                                "--ctx", "4096", "--ids", "@" + str(ids), "--k", "0", "--gen", str(length)],
                               cwd=out, env=settings, stdout=log, stderr=subprocess.STDOUT, check=True)
            lines = re.findall(r"^generated:[ \t]*([0-9 \t]+)$", logfile.read_text(), re.MULTILINE)
            if len(lines) != 1:
                raise ValueError(f"missing complete greedy output: {logfile}")
            outputs[name] = tuple(int(i) for i in lines[0].split())
        if outputs["stock"] != outputs["control"] or len(outputs["stock"]) != length:
            raise ValueError(f"stock replay disagrees or stopped early: {case}")
        tokens = outputs["stock"]
        if case == "opening" and tokens[0] != 248046:
            raise ValueError("stock opening differs from validated guest")
        target = out / (case + "-output.i32")
        target.write_bytes(struct.pack(f"<{len(tokens)}i", *tokens))
        reports[case] = dict(input_tokens=len(prompt), output_tokens=length,
                             prompt_sha256=hashlib.sha256(struct.pack(f"<{len(prompt)}i", *prompt)).hexdigest(),
                             output_sha256=digest(target), first_two=list(tokens[:2]))
        print(case, reports[case], flush=True)
    (out / "reference.json").write_text(json.dumps(dict(devices=a.devices, stock_sha256=digest(a.stock),
        control_sha256=digest(a.control), cases=reports), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("stock", "control", "model", "prompt_ids", "destination"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--devices", required=True, help="Ordered CUDA GPU UUIDs for the four guest ranks")
    run(parser.parse_args())

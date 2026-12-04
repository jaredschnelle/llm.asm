"""Replay the November stock CE configuration and compare the archived response text and IDs."""
import argparse
import json
import os
from pathlib import Path
import re
import struct
import subprocess

from tokenizers import Tokenizer
from run_decode_reference import check_idle, digest


def replay(a):
    library = a.library.resolve()
    if digest(library) != "32f03d3f29b273acafa904a7473b4c90a0eab4a35d8ed21dc4444b8ddd5a54ae":
        raise ValueError("unexpected November library")
    exe = a.cli.resolve()
    launch = json.loads(a.launch.read_text())
    prefixes = ("STARGATE_", "CUDA_", "FLASH_")
    env = {k: v for k, v in os.environ.items() if not k.startswith((*prefixes, "QE_"))}
    env.update({k: v for k, v in launch["env"].items() if k.startswith(prefixes)})
    env.update(LD_LIBRARY_PATH=str(library.parent), FLASH_COMM="ce", FLASH_MTP_K="0")
    if f"libqflash.so => {library} " not in subprocess.check_output(["ldd", exe], env=env, text=True):
        raise ValueError("CLI did not resolve the pinned November library")
    raw = a.prompt_ids.read_bytes()
    ids = struct.unpack("<2188i", raw)
    tok = Tokenizer.from_file(str(a.model / "tokenizer.json"))
    rows = [json.loads(line) for line in a.responses.read_text().splitlines()]
    out = a.destination.resolve()
    out.mkdir()
    results = {}
    for i, name in enumerate(("rank-0", "rank-1")):
        historical = {row["result"]["text"] for row in rows if row["fixture"] == name
                      and row["rep"] >= 0 and row["same_historical_response"]}
        if len(historical) != 1:
            raise ValueError(f"missing consistent historical response for {name}")
        expected, = historical
        inputs = out / (name + ".ids")
        inputs.write_text(",".join(map(str, ids[i*1094:(i+1)*1094])))
        log = out / (name + ".log")
        check_idle()
        with log.open("x") as stream:
            subprocess.run([exe, "--model", a.model.resolve(), "--dev", "0,1,2,3", "--ctx", "262144",
                            "--ids", "@" + str(inputs), "--k", "0", "--gen", "512"],
                           cwd=out, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
        hits = re.findall(r"^generated: ([0-9 ]+)$", log.read_text(), re.MULTILINE)
        if len(hits) != 1:
            raise ValueError(f"missing output line for {name}")
        current = list(map(int, hits[0].split()))
        if len(current) != 512 or tok.decode(current) != expected or tok.encode(expected, add_special_tokens=False).ids != current:
            raise ValueError(f"November response or retokenized IDs differ for {name}")
        target = out / (name + "-output.i32")
        target.write_bytes(struct.pack("<512i", *current))
        results[name] = dict(tokens=len(current), response_characters=len(expected), output_sha256=digest(target))
        print(name, results[name], flush=True)
    manifest = dict(library_sha256=digest(library), cli_sha256=digest(exe), launch_sha256=digest(a.launch),
                    prompt_ids_sha256=digest(a.prompt_ids), replay_sha256=digest(a.responses), cases=results)
    (out / "november-reference.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cli", "library", "launch", "model", "prompt_ids", "responses", "destination"):
        parser.add_argument(name, type=Path)
    replay(parser.parse_args())

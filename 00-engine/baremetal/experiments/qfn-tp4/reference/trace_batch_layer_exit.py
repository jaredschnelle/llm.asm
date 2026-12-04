"""Capture layer-zero batch boundaries from the pinned four-rank Chevron run."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess

from prompt_schedule_reference import idle, sha


ROWS = 1094
FIELDS = {
    "moe": {"attention-residual.f32": 40960, "ff-inject.f32": 16,
            "ff-input.bf16": 5120, "ff-input.f16": 5120, "expert-partial.f32": 10240},
    "ple": {"layer-exit.f32": 40960},
}


ROUTER = {"router-logits.f32": 528*4, "expert-ids.i32": 10*4,
          "expert-weights.f32": 10*4, "shared-weight.f32": 4}


def check_routing(case, segments):
    for offset, _, count in segments:
        def rows(field, fmt):
            return struct.iter_unpack(fmt, (case / f"r0-{offset}-{field}").read_bytes())
        for i, (logits, chosen, weights, shared) in enumerate(zip(rows("router-logits.f32", "<528f"),
                rows("expert-ids.i32", "<10i"), rows("expert-weights.f32", "<10f"),
                rows("shared-weight.f32", "<f"), strict=True)):
            if not all(math.isfinite(x) for x in logits[:513]):
                raise ValueError(f"nonfinite router logits at row {offset+i}")
            experts = sorted(range(512), key=lambda e: (-logits[e], e))[:10]
            if list(chosen) != experts:
                raise ValueError(f"expert selection mismatch at row {offset+i}")
            scores = [math.exp(logits[e] - logits[experts[0]]) for e in experts]
            total = sum(scores)
            sigmoid = 1/(1+math.exp(-logits[512]))
            if (not all(abs(weight-score/total) < 1e-6 for weight, score in zip(weights, scores))
                    or not abs(shared[0]-sigmoid) < 1e-6):
                raise ValueError(f"routing gate mismatch at row {offset+i}")


def qualify(case, reference, name, router=False):
    log = (case / "run.log").read_text()
    [result] = re.findall(r"^generated: ([0-9 ]+)$", log, re.M)
    if struct.pack("<512i", *map(int, result.split())) != (reference / (name + "-output.i32")).read_bytes():
        raise ValueError(f"{name}: token capture changed the November continuation")
    cases = []
    field_sets = {"moe": FIELDS["moe"] | (ROUTER if router else {}), "ple": FIELDS["ple"]}
    for rank in range(4):
        buffers, geometry = {}, {}
        for stage, fields in field_sets.items():
            segments = [tuple(map(int, row)) for row in re.findall(
                rf"^EXIT TRACE {stage} rank={rank} offset=(\d+) native=(\d+) saved=(\d+)$", log, re.M)]
            consumed = 0
            for offset, native, saved in segments:
                if offset != consumed or not 0 < saved <= native or saved != min(native, ROWS - consumed):
                    raise ValueError(f"unexpected {stage} capture geometry {segments}")
                consumed += saved
            if consumed != ROWS:
                raise ValueError(f"rank {rank} has {consumed} of {ROWS} {stage} rows")
            geometry[stage] = segments
            for field, stride in fields.items():
                digest = hashlib.sha256()
                for offset, _, saved in segments:
                    path = case / f"r{rank}-{offset}-{field}"
                    if path.stat().st_size != saved * stride:
                        raise ValueError(f"incorrect tensor size: {path}")
                    with path.open("rb") as stream:
                        while chunk := stream.read(1 << 20):
                            digest.update(chunk)
                buffers[field] = digest.hexdigest()
        cases.append(dict(rank=rank, fields=buffers, segments=geometry))
    for field in set(field_sets["moe"]) | set(field_sets["ple"]):
        distinct = len({rank["fields"][field] for rank in cases})
        if (field == "expert-partial.f32" and distinct < 2) or (field != "expert-partial.f32" and distinct != 1):
            raise ValueError(f"{name}: unexpected number of distinct {field} buffers: {distinct}")
    if router:
        check_routing(case, cases[0]["segments"]["moe"])
    return cases


def run(args):
    runtime, reference, launch, cli, model, opening, out = (
        getattr(args, name).resolve() for name in ("runtime", "reference", "launch", "cli", "model", "opening", "out"))
    archive = json.loads((reference / "november-reference.json").read_text())
    library = runtime / "build/libqflash.so"
    mixer = json.loads(opening.read_text())
    if (sha(library) != archive["library_sha256"] or sha(launch) != archive["launch_sha256"]
            or sha(cli) != mixer["cli_sha256"] or sha(library) != mixer["library_sha256"]):
        raise ValueError("incorrect stock runtime, CLI or launch settings")
    out.mkdir()
    profiler = out / "capture.so"
    source = runtime / "src/flash"
    subprocess.run(["c++", "-shared", "-fPIC", "-O2", "-std=gnu++20", "-I"+str(source), "-I"+str(source.parent),
                    "-isystem", "/usr/local/cuda/include", Path(__file__).with_suffix(".cpp"),
                    "-L/usr/local/cuda/lib64", "-lcudart", "-ldl", "-o", profiler], check=True)
    prefixes = ("FLASH_", "CUDA_", "STARGATE_")
    env = {k: v for k, v in os.environ.items() if not k.startswith((*prefixes, "QE_"))}
    env.update({k: v for k, v in json.loads(launch.read_text())["env"].items() if k.startswith(prefixes)})
    env.update(FLASH_GRAPH="0", FLASH_COMM="ce", FLASH_MTP_K="0", LD_LIBRARY_PATH=str(library.parent))
    env.pop("QFN_CAPTURE_ROUTER", None)
    if args.router:
        env["QFN_CAPTURE_ROUTER"] = "1"
    if f"libqflash.so => {library} " not in subprocess.check_output(["ldd", cli], env=env, text=True):
        raise ValueError("CLI mapped a different runtime")
    results = {}
    for name in ("rank-0", "rank-1"):
        idle()
        case = out / name
        case.mkdir()
        with (case / "run.log").open("x") as log:
            subprocess.run([cli, "--model", model, "--dev", "0,1,2,3", "--ctx", "262144",
                            "--ids", "@"+str(reference / (name+".ids")), "--k", "0", "--gen", "512"],
                           env=dict(env, LD_PRELOAD=str(profiler), QFN_CAPTURE_LAYER_EXIT=str(case)),
                           stdout=log, stderr=subprocess.STDOUT, cwd=case, check=True)
        results[name] = qualify(case, reference, name, args.router)
        suffix = ", top-10 routing and gates checked" if args.router else ""
        print(f"{name}: {ROWS} input rows, four ranks, six layer boundaries, 512 matching tokens{suffix}", flush=True)
    (out / "layer-exit.json").write_text(json.dumps(dict(library_sha256=sha(library), cli_sha256=sha(cli),
        launch_sha256=sha(launch), profiler_sha256=sha(profiler), cases=results), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--router", action="store_true", help="also capture and independently check layer-zero expert routing")
    for name in ("runtime", "reference", "launch", "cli", "model", "opening", "out"):
        parser.add_argument(name, type=Path)
    run(parser.parse_args())

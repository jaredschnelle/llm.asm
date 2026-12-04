"""Replay the layer-zero residual updates using qualified Chevron batch captures."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from prompt_schedule_reference import sha


def tensor(case, report, rank, stage, field, directory):
    segments = report[rank]["segments"][stage]
    parts = [case / f"r{rank}-{offset}-{field}" for offset, _, _ in segments]
    if len(parts) == 1:
        path = parts[0]
    else:
        path = directory / f"r{rank}-{field}"
        with path.open("xb") as dest:
            for part in parts:
                with part.open("rb") as source:
                    shutil.copyfileobj(source, dest)
    if sha(path) != report[rank]["fields"][field]:
        raise ValueError(path)
    return path


def main(args):
    capture, opening, dn = [p.resolve() for p in (args.capture, args.opening, args.deltanet)]
    report = json.loads((capture / "layer-exit.json").read_text())
    mixer = json.loads((opening / "opening.json").read_text())
    local = json.loads((dn / "deltanet.json").read_text())
    if (len({r["library_sha256"] for r in (report, mixer, local)}) != 1
            or report["cli_sha256"] != mixer["cli_sha256"] or local["mixer_sha256"] != sha(opening / "opening.json")):
        raise ValueError("captures come from different runs or binaries")
    with tempfile.TemporaryDirectory(dir=args.scratch) as tmp:
        base = Path(tmp)
        verifier = base / "verify-residual"
        subprocess.run(["c++", "-O2", "-std=c++20", "-Wall", "-Wextra",
                        Path(__file__).with_name("verify_batch_residual.cpp"), "-o", verifier], check=True)
        for name in ("rank-0", "rank-1"):
            case = capture / name
            records = report["cases"][name]
            dest = base / name
            dest.mkdir()
            attention = tensor(case, records, 0, "moe", "attention-residual.f32", dest)
            input_residual = opening / name / "r0-residual.f32"
            injection = opening / name / "r0-inject.f32"
            partials = [dn / name / f"r{rank}-partial.f32" for rank in range(4)]
            if (sha(input_residual) != mixer["cases"][name]["fields"]["residual.f32"]
                    or sha(injection) != mixer["cases"][name]["fields"]["inject.f32"]
                    or any(sha(p) != local["cases"][name][rank]["fields"]["partial.f32"] for rank, p in enumerate(partials))):
                raise ValueError(f"{name}: mismatched attention inputs")
            print(name, "first attention chunk", flush=True)
            subprocess.run([verifier, "512", input_residual, injection, attention, *partials], check=True)
            injection = tensor(case, records, 0, "moe", "ff-inject.f32", dest)
            partials = [tensor(case, records, rank, "moe", "expert-partial.f32", dest) for rank in range(4)]
            expected = tensor(case, records, 0, "ple", "layer-exit.f32", dest)
            print(name, "full prompt feed-forward residual", flush=True)
            subprocess.run([verifier, "1094", attention, injection, expected, *partials], check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "opening", "deltanet", "scratch"):
        p.add_argument(name, type=Path)
    main(p.parse_args())

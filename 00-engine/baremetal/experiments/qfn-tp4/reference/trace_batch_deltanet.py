"""Record stock prefill DeltaNet intermediates for both November prompts."""
import argparse
import json
import os
from pathlib import Path
import re
import struct
import subprocess

from prompt_schedule_reference import idle, sha


def qualify(case, reference, name, mixer, all_chunks=False, layer=None):
    log = (case / "run.log").read_text()
    [result] = re.findall(r"^generated: ([0-9 ]+)$", log, re.M)
    ids = list(map(int, result.split()))
    if struct.pack("<512i", *ids) != (reference / (name + "-output.i32")).read_bytes():
        raise ValueError(f"{name}: stock token output changed during capture")
    shapes = sorted(tuple(map(int, row)) for row in re.findall(
        r"GDN CAPTURE rank=(\d+) rows=(\d+) pos=(\d+) k=(\d+)\.\.(\d+) v=(\d+)\.\.(\d+)", log))
    positions = {0:512,512:512,1024:70} if all_chunks else {0:512}
    expected = [(rank,rows,pos) for rank in range(4) for pos,rows in positions.items()]
    if sorted(row[:3] for row in shapes) != sorted(expected):
        raise ValueError(f"missing or unexpected rank/chunk: {shapes}")
    chunks = {}
    for pos,rows in positions.items():
        directory = case if pos == 0 else case/str(pos)
        chunks[pos] = qualify_chunk(directory, [s for s in shapes if s[2] == pos], all_chunks)
        ranks = chunks[pos]
        if len({r["fields"]["x.bf16"] for r in ranks}) != 1:
            raise ValueError(f"ranks disagree on input at {pos}")
        if layer is not None and ranks[0]["fields"]["x.bf16"] != mixer["cases"][name][layer][str(pos)]["input_bf16"]:
            raise ValueError(f"wrong input to layer {layer} at {pos}")
        if layer is None and pos == 0 and ranks[0]["fields"]["x.bf16"] != mixer["cases"][name]["fields"]["x.bf16"]:
            raise ValueError("DeltaNet input differs from the verified UEFI mixer")
        if pos:
            for previous,current in zip(chunks[pos-512],ranks,strict=True):
                for field in ("history.f32","state.f32"):
                    if previous["fields"][field] != current["fields"]["entry-"+field]:
                        raise ValueError(f"{name} rank {current['rank']} {field} changed between chunks at {pos}")
    return chunks if all_chunks else chunks[0]


def qualify_chunk(case, shapes, all_chunks):
    ranks = []
    key_heads, value_heads = [], []
    for rank, rows, position, k0, k1, v0, v1 in shapes:
        if not (0 <= k0 < k1 <= 16 and 0 <= v0 < v1 <= 48):
            raise ValueError(f"unexpected rank dimensions: {shapes}")
        key_heads.extend(range(k0, k1))
        value_heads.extend(range(v0, v1))
        keys, values = k1 - k0, v1 - v0
        channels = 128 * (2 * keys + values)
        sizes = {"x.bf16": rows * 2560 * 2, "projection.f32": rows * (channels + values * 128) * 4,
                 "ab-gates.f32": rows * 2 * values * 4, "convolution.f32": rows * channels * 4,
                 "history.f32": 3 * channels * 4, "qk.f32": rows * 2 * keys * 128 * 4,
                 "decay-beta.f32": rows * 2 * values * 4, "state.f32": values * 128 * 128 * 4,
                 "recurrent.f32": rows * values * 128 * 4, "normalized.bf16": rows * values * 128 * 2,
                 "partial.f32": rows * 2560 * 4}
        if all_chunks:
            sizes.update({"entry-"+k:sizes[k] for k in ("history.f32","state.f32")})
        fields = {}
        for field, size in sizes.items():
            path = case / f"r{rank}-{field}"
            if path.stat().st_size != size:
                raise ValueError(f"unexpected size of {path}")
            fields[field] = sha(path)
        ranks.append(dict(rank=rank, rows=rows, key_heads=[k0, k1], value_heads=[v0, v1], fields=fields))
    # Key heads can be replicated at a value-head partition boundary.
    if set(key_heads) != set(range(16)) or sorted(value_heads) != list(range(48)):
        raise ValueError("rank plan does not cover the layer")
    return ranks


def run(args):
    runtime, reference, launch, cli, model, opening, out = (
        getattr(args, name).resolve() for name in ("runtime", "reference", "launch", "cli", "model", "opening", "out"))
    archive = json.loads((reference / "november-reference.json").read_text())
    mixer = json.loads(opening.read_text())
    pinned = runtime / "build/libqflash.so"
    if sha(pinned) != archive["library_sha256"] or sha(launch) != archive["launch_sha256"]:
        raise ValueError("incorrect library or launch settings")
    if sha(cli) != mixer["cli_sha256"] or sha(pinned) != mixer["library_sha256"]:
        raise ValueError("incorrect mixer reference or test CLI")
    out.mkdir()
    profiler = out / "profile.so"
    src = runtime / "src/flash"
    subprocess.run(["c++", "-std=gnu++20", "-O2", "-shared", "-fPIC", "-I"+str(src), "-I"+str(src.parent),
                    "-isystem", "/usr/local/cuda/include", Path(__file__).with_suffix(".cpp"),
                    "-L/usr/local/cuda/lib64", "-Wl,-rpath,/usr/local/cuda/lib64", "-lcupti", "-lcudart",
                    "-ldl", "-o", profiler], check=True)
    prefixes = ("FLASH_", "STARGATE_", "CUDA_")
    env = {k: v for k, v in os.environ.items() if not k.startswith((*prefixes, "QE_"))}
    env.update({k: v for k, v in json.loads(launch.read_text())["env"].items() if k.startswith(prefixes)})
    env.update(FLASH_GRAPH="0", FLASH_COMM="ce", FLASH_MTP_K="0", LD_LIBRARY_PATH=str(pinned.parent))
    if f"libqflash.so => {pinned} " not in subprocess.check_output(["ldd", cli], env=env, text=True):
        raise ValueError("CLI mapped the wrong runtime")
    results = {}
    launches = []
    chunk_launches = {}
    for name in ("rank-0", "rank-1"):
        idle()
        case = out / name
        case.mkdir()
        command = [cli, "--model", model, "--dev", "0,1,2,3", "--ctx", "262144", "--ids",
                   "@" + str(reference / (name + ".ids")), "--k", "0", "--gen", "512"]
        capture_env = dict(env, LD_PRELOAD=str(profiler), QFN_CAPTURE_GDN=str(case),
                           QFN_GDN_LAYER=str(args.layer or 0))
        capture_env.pop("QFN_GDN_ALL_CHUNKS", None)
        capture_env.pop("QFN_PROFILE_GDN", None)
        if args.all_chunks:
            capture_env["QFN_GDN_ALL_CHUNKS"] = "1"
        if args.launches and name == "rank-0":
            capture_env["QFN_PROFILE_GDN"] = "1"
        with (case / "run.log").open("x") as log:
            subprocess.run(command, cwd=case, stdout=log, stderr=subprocess.STDOUT, check=True, env=capture_env)
        results[name] = qualify(case, reference, name, mixer, args.all_chunks, args.layer)
        if args.launches and name == "rank-0":
            for line in (case / "run.log").read_text().splitlines():
                if line.startswith(("GDN LAUNCH ", "GDN CHUNK ")):
                    fields = line.split()
                    position = int(fields[2]) if fields[1] == "CHUNK" else 0
                    symbol, *dimensions = fields[3 if position else 2:]
                    if len(dimensions) != 7 or symbol == "(unknown)":
                        raise ValueError(f"malformed launch record: {line}")
                    grid_x, grid_y, grid_z, block_x, block_y, block_z, shared = map(int, dimensions)
                    records = chunk_launches.setdefault(position,[]) if position else launches
                    records.append(dict(symbol=symbol, grid=[grid_x, grid_y, grid_z],
                                         block=[block_x, block_y, block_z], dynamic_shared=shared))
            if not all(any(kernel in launch["symbol"] for launch in launches)
                       for kernel in ("k_dn_conv_par", "k_dn_qk", "k_dn_out")):
                raise ValueError("missing expected DeltaNet launches")
            if args.all_chunks and set(chunk_launches) != {512,1024}:
                raise ValueError("missing launch dimensions for the later chunks")
        print(f"{name}: four ranks, {1094 if args.all_chunks else 512} prompt rows and 512 matching output IDs", flush=True)
    (out / "deltanet.json").write_text(json.dumps(dict(library_sha256=sha(pinned), mixer_sha256=sha(opening),
                                               profiler_sha256=sha(profiler), cases=results, launches=launches,
                                               **({"layer":args.layer} if args.layer is not None else {}),
                                               **({"later_launches":chunk_launches} if args.all_chunks else {})), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runtime", "reference", "launch", "cli", "model", "opening", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--launches", action="store_true", help="capture rank zero's first batch launch dimensions with CUPTI")
    parser.add_argument("--all-chunks", action="store_true", help="capture every prompt chunk and verify the carried convolution and recurrent state")
    parser.add_argument("--layer",type=int,choices=[i for i in range(48) if i%4!=3],
                        help="check this DeltaNet layer using the all-layer attention report as OPENING")
    run(parser.parse_args())

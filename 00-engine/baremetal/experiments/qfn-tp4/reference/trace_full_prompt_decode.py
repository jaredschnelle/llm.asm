"""Capture the first ordinary decode row from the pinned Chevron library."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess

from prompt_schedule_reference import idle, sha


def validate(case, folder, log, reference, details=False):
    expected = struct.unpack_from("<2i", (reference / f"{case}-output.i32").read_bytes())
    returns = re.findall(r"^SELF-FED rank=(\d+) position=1094 input=(\d+) output=(\d+)$", log, re.M)
    if sorted(tuple(map(int, row)) for row in returns) != [(i, *expected) for i in range(4)]:
        raise ValueError(f"{case}: unexpected rank, input or output token")
    if re.findall(r"^generated: ([0-9 ]+)$", log, re.M) != [" ".join(map(str, expected))]:
        raise ValueError(f"{case}: stock output differs from the archive")
    files = {}
    for li in range(48):
        fields = {"input.bf16": 5120}
        if details and li <= 6:
            fields.update({"att-residual.f32":40960, "att-inject.f32":16, "att-input.f16":5120,
                           "att-part.f32":10240, "moe-residual.f32":40960, "moe-inject.f32":16,
                           "moe-input.bf16":5120, "moe-part.f32":10240})
        if li % 4 != 3:
            fields.update({"history.f32": 3*2560*4, "state.f32": 12*128*128*4})
        if li == 0:
            fields.update({"position-commit.i32": 8, "embedding.f32": 40960})
        if li == 1:
            fields.update({"ngram.bf16": 5120, "ple-history.f32": 9*40960})
        for field, size in fields.items():
            hashes = []
            for rank in range(4):
                path = folder / f"l{li}-r{rank}-{field}"
                data = path.read_bytes()
                if len(data) != size:
                    raise ValueError(f"{path}: expected {size} bytes, got {len(data)}")
                if field == "position-commit.i32" and struct.unpack("<2i", data) != (1094, 0):
                    raise ValueError(f"{path}: unexpected position or commit count")
                files[path.name] = hashlib.sha256(data).hexdigest()
                hashes.append(files[path.name])
            if field in {"embedding.f32","ngram.bf16","input.bf16","ple-history.f32"} and len(set(hashes)) != 1:
                raise ValueError(f"{case}: ranks disagree on layer {li} {field}")
    if {p.name for p in folder.iterdir()} != set(files):
        raise ValueError(f"{case}: unexpected capture files")
    return {"input_token": expected[0], "next_token": expected[1], "sha256": files}


def stock_environment(root, ref, launch_path, baseline_path, k):
    baseline = json.loads(baseline_path.read_text())
    launch = json.loads(launch_path.read_text())
    archive = json.loads((ref / "november-reference.json").read_text())
    library = root / "build/libqflash.so"
    cli = baseline_path.parent / "timed_flash"
    if sha(cli) != baseline["timed_cli_sha256"] or sha(root/"src/flash/flash_main.cpp") != baseline["stock_main_sha256"]:
        raise ValueError("CLI or stock source differs from the matched Linux baseline")
    for path, key in ((library, "library_sha256"), (launch_path, "launch_sha256")):
        if sha(path) != archive[key]:
            raise ValueError(f"{path}: hash differs from the archived runtime")
    uuids = {row.split(",")[0][-7:].lower(): row.split(",")[1].strip() for row in baseline["inventory"]}
    cards = [uuids[bus] for bus in baseline["logical_pci_order"]]
    if len(set(cards)) != 4:
        raise ValueError("expected four benchmark ranks")
    env = {k:v for k,v in os.environ.items() if not k.startswith(("FLASH_","QE_","QFN_","CUDA_","STARGATE_")) and k != "LD_PRELOAD"}
    env.update({k:v for k,v in launch["env"].items() if k.startswith(("FLASH_","CUDA_","STARGATE_"))})
    env.update(CUDA_VISIBLE_DEVICES=",".join(cards), LD_LIBRARY_PATH=str(library.parent),
               FLASH_GRAPH="0", FLASH_COMM="auto", FLASH_PREFIX_GB="0", FLASH_MTP_K=str(k), FLASH_PFREP="1")
    if f"libqflash.so => {library} " not in subprocess.check_output(["ldd",cli],env=env,text=True):
        raise ValueError("capture CLI resolved a different library")
    return baseline, archive, library, cli, cards, env


def checked_prompt(case, ref, baseline, archive):
    prompt = ref / (case+".ids")
    prompt_ids = [int(x) for x in prompt.read_text().strip().split(",")]
    prompt_hashes = {t["prompt_sha256"] for t in baseline["trials"] if t["prompt"] == case}
    if sha(ref/(case+"-output.i32")) != archive["cases"][case]["output_sha256"] or prompt_hashes != {hashlib.sha256(struct.pack("<1094i",*prompt_ids)).hexdigest()}:
        raise ValueError(f"{case}: archived tokens changed")
    return prompt


def run(args):
    idle()
    root, ref, output = args.runtime, args.reference, args.output
    output.mkdir()
    baseline,archive,library,cli,cards,env=stock_environment(root,ref,args.launch,args.baseline,0)
    if args.details:
        env["QFN_DECODE_DETAIL"] = "1"
    src = root / "src/flash"
    trace = output / "capture.so"
    subprocess.run(["c++","-O2","-shared","-fPIC","-std=gnu++20","-I"+str(src),"-I"+str(src.parent),
                    "-isystem","/usr/local/cuda/include",Path(__file__).with_suffix(".cpp"),
                    "-L/usr/local/cuda/lib64","-lcudart","-ldl","-o",trace],check=True)
    cases = {}
    for case in ("rank-0","rank-1"):
        idle()
        folder = output / case
        folder.mkdir()
        logfile = output / (case+".log")
        prompt = checked_prompt(case,ref,baseline,archive)
        with logfile.open("x") as log:
            subprocess.run([cli,"--model",args.model,"--dev","0,1,2,3","--ctx","262144","--ids","@"+str(prompt),
                            "--k","0","--gen","2"],env=dict(env,LD_PRELOAD=str(trace),QFN_DECODE_CAPTURE=str(folder)),
                           cwd=output,stdout=log,stderr=subprocess.STDOUT,check=True)
        cases[case] = validate(case, folder, logfile.read_text(), ref, args.details)
        print(case, "verified", len(cases[case]["sha256"]), "tensors", flush=True)
    (output/"manifest.json").write_text(json.dumps(dict(library_sha256=sha(library),ranks=cards,position=1094,cases=cases),indent=2)+"\n")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--details", action="store_true", help="also capture attention and expert intermediates in layers 0–6")
    for field in ("runtime","launch","reference","baseline","model","output"):
        parser.add_argument(field,type=lambda value: Path(value).resolve())
    run(parser.parse_args())

"""Reconstruct both layer-one residuals from Chevron's owner rows and rank partials."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess

from prompt_schedule_reference import sha


def assemble(path, pieces):
    with path.open("xb") as output:
        for source, expected in pieces:
            if sha(source) != expected:
                raise ValueError(f"capture changed: {source}")
            with source.open("rb") as stream:
                shutil.copyfileobj(stream,output)
    return path


def verify(owner, ple, dn, out):
    report = json.loads((owner/"owners.json").read_text())
    ngram = json.loads((ple/"ple.json").read_text())
    delta = json.loads((dn/"deltanet.json").read_text())
    if (report["layer"] != 1 or delta["layer"] != 1 or
            len({data["library_sha256"] for data in (report,ngram,delta)}) != 1):
        raise ValueError("inputs must come from the same layer-one stock runtime")
    out.mkdir()
    program = out/"verify-residual"
    subprocess.run(["c++","-std=c++20","-O2",Path(__file__).with_name("verify_batch_residual.cpp"),
                    "-o",program],check=True)
    for name in ("rank-0","rank-1"):
        dest = out/name
        dest.mkdir()
        units = report["cases"][name]["units"]
        def rows(stage, field, ranks):
            return [(owner/name/f"{stage}-r{rank}-u{unit}-{field}",units[stage][unit][str(rank)][field])
                    for unit in sorted(units[stage],key=int) for rank in ranks]
        offsets = (0,512,1024)
        before = assemble(dest/"entry.f32",[(ple/name/f"{pos}-exit.f32",ngram["cases"][name][str(pos)]["exit.f32"])
                                            for pos in offsets])
        injection = assemble(dest/"attention-inject.f32",rows("entry","inject.f32",[0]))
        attention = assemble(dest/"attention-residual.f32",rows("ffn","residual.f32",range(4)))
        partials = []
        for rank in range(4):
            sources = []
            for pos in offsets:
                folder = dn/name/str(pos) if pos else dn/name
                record = delta["cases"][name][str(pos)][rank]
                sources.append((folder/f"r{rank}-partial.f32",record["fields"]["partial.f32"]))
            partials.append(assemble(dest/f"r{rank}-attention-partial.f32",sources))
        print(name,"layer-one attention residual",flush=True)
        subprocess.run([program,"1094",before,injection,attention,*partials],check=True)
        inject = assemble(dest/"ff-inject.f32",rows("ffn","inject.f32",range(4)))
        exit_rows = assemble(dest/"layer-exit.f32",rows("next","residual.f32",range(4)))
        partials = [assemble(dest/f"r{r}-expert-partial.f32",rows("moe","partial.f32",[r])) for r in range(4)]
        print(name,"layer-one expert residual",flush=True)
        subprocess.run([program,"1094",attention,inject,exit_rows,*partials],check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("owner","ple","deltanet","out"):
        parser.add_argument(name,type=lambda value:Path(value).resolve())
    args = parser.parse_args()
    verify(args.owner,args.ple,args.deltanet,args.out)

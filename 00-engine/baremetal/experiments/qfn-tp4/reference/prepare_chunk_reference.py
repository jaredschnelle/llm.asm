"""Select a verified prompt position for the standalone quantizer and DeltaNet replays."""
import argparse
import json
from pathlib import Path
import re

from prompt_schedule_reference import sha


def run(args):
    source = json.loads((args.capture/"deltanet.json").read_text())
    layer = source.get("layer")
    mixer_file = args.mixer/"opening.json" if layer is None else args.mixer
    mixer = json.loads(mixer_file.read_text())
    off = args.offset
    if (layer is None and mixer.get("position",0) != off) or source["library_sha256"] != mixer["library_sha256"]:
        raise ValueError("the opening mixer does not match the selected window")
    cases = {}
    for case in ("rank-0","rank-1"):
        window = source["cases"][case][str(off)]
        folder = args.capture/case/(str(off) if off else "")
        if [r["rank"] for r in window] != list(range(4)):
            raise ValueError("incomplete four-rank capture")
        expected = mixer["cases"][case]["fields"]["x.bf16"] if layer is None else mixer["cases"][case][layer][str(off)]["input_bf16"]
        for r in window:
            if r["rows"] != min(512,1094-off) or r["fields"]["x.bf16"] != expected:
                raise ValueError(f"{case}: wrong input or row count")
            for name,digest in r["fields"].items():
                if not re.fullmatch(r"[a-z0-9.-]+",name) or sha(folder/f"r{r['rank']}-{name}") != digest:
                    raise ValueError(f"{case}: changed capture {name}")
            if off:
                previous = source["cases"][case][str(off-512)][r["rank"]]
                for field in ("history.f32", "state.f32"):
                    if r["fields"]["entry-"+field] != previous["fields"][field]:
                        raise ValueError(f"{case}: lost {field} at rank {r['rank']}")
        cases[case] = window
    args.out.mkdir()
    for case in cases:
        (args.out/case).symlink_to((args.capture/case/(str(off) if off else "")).resolve(strict=True))
    report = {key:source[key] for key in ("library_sha256","profiler_sha256")}
    report.update(cases=cases,launches=source["later_launches"][str(off)] if off else source["launches"],mixer_sha256=sha(mixer_file),position=off)
    if layer is not None:
        report["layer"] = layer
    (args.out/"deltanet.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("offset",type=int,choices=(0,512,1024))
    for key in ("capture","mixer","out"):
        parser.add_argument(key,type=Path)
    run(parser.parse_args())

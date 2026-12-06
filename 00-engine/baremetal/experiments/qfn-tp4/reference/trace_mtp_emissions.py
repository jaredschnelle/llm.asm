"""Record true MTP3 opening boundaries from the matched stock Linux CLI."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess

from paired_linux_baseline import benchmark_ranks
from trace_full_prompt_decode import checked_prompt, idle, sha, stock_environment


def opening_schedule(log, reference, first_widths):
    if "XRANK MISMATCH" in log:
        raise ValueError("Chevron ranks disagreed on an emission")
    # In earlier captures a whole stderr cache report could land between two
    # buffered stdout writes to the same file, even in the middle of one word.
    cache_report = (r"\[kvstream\] rank [0-3]: block cache \d+ x \d+ rows per layer "
                    r"\(usable \d+\), hits \d+, misses \d+ \([\d.]+ MB from host\), "
                    r"host fallbacks \d+; host rows [\d.]+ GB\r?\n")
    log = re.sub(cache_report, "", log)
    generated = re.findall(r"^generated: ([0-9 ]+)$", log, re.M)
    summary = re.findall(r"^MTP k=3 \(device loop\): (\d+) steps,", log, re.M)
    seeds = re.findall(r"^prompt 1094 tokens in [0-9.]+ s; next (\d+)$", log, re.M)
    if len(generated) != 1 or len(summary) != 1 or len(seeds) != 1:
        raise ValueError("Missing or duplicated prompt, output stream or step count")
    ids = list(map(int, generated[0].split()))
    if not 512 <= len(ids) <= 515 or ids[0] != int(seeds[0]) or ids[:512] != reference:
        raise ValueError("Chevron output differs from the archived 512-token reply")
    widths = []
    for line in log.splitlines():
        if not line.startswith("lkstep "):
            continue
        row = re.fullmatch(r"lkstep 0 3 ([1-4]) [0-9]+\.[0-9]+ -?\d+ -?\d+", line)
        if not row:
            raise ValueError(f"Unexpected stock MTP3 step record: {line}")
        widths.append(int(row[1]))
    if len(widths) != int(summary[0]) or widths[:2] != first_widths:
        raise ValueError("Opening count or initial two widths disagree with the stock capture")
    if sum(widths) != len(ids)-1 or 1+sum(widths[:-1]) >= 512:
        raise ValueError("Opening widths do not partition the generated reply at the limit")
    return dict(seed=ids[0], widths=widths, output_ids=ids, committed=512,
                executed_excess=len(ids)-512, final_target_position=1094+sum(widths))


def inputs(args):
    baseline, archive, lib, cli, cards, env = stock_environment(
        args.runtime, args.reference, args.launch, args.baseline, 3)
    if len(cards) != 4 or any(card.lower().endswith("6369") for card in cards):
        raise ValueError("Expected DHD's four compute GPUs")
    manifest = json.loads((args.openings/"manifest.json").read_bytes())
    cases = []
    for name in ("rank-0", "rank-1"):
        prompt = checked_prompt(name, args.reference, baseline, archive)
        reference = list(struct.unpack("<512i", (args.reference/(name+"-output.i32")).read_bytes()))
        pins = manifest["cases"][name]["file_sha256"]
        widths = []
        for step in range(2):
            received = []
            for rank in range(4):
                field = f"s{step}-r{rank}-emitted"
                data = (args.openings/name/field).read_bytes()
                if hashlib.sha256(data).hexdigest() != pins[field]:
                    raise ValueError("Changed stock opening capture")
                words = struct.unpack(f"<{len(data)//4}i", data)
                if len(words) != words[0]+1 or not 1 <= words[0] <= 4:
                    raise ValueError("Invalid stock opening width")
                received.append(words)
            start = 1+sum(widths)
            width = received[0][0]
            if any(row != received[0] for row in received) or list(received[0][1:]) != reference[start:start+width]:
                raise ValueError("Stock opening differs across ranks or from archived IDs")
            widths.append(width)
        cases.append((name, prompt, reference, widths))
    return baseline, lib, cli, cards, env, cases


def capture(args):
    baseline, lib, cli, cards, env, cases = inputs(args)
    if args.check:
        return dict(cards=cards, first_two_widths={case: widths for case, _, _, widths in cases})
    idle()
    inventory = subprocess.check_output(["nvidia-smi","--query-gpu=pci.bus_id,uuid,power.limit,driver_version",
                                         "--format=csv,noheader,nounits"],text=True)
    current, _ = benchmark_ranks(inventory, baseline)
    if current != cards:
        raise ValueError("Restored compute rank order differs from the matched configuration")
    args.output.mkdir()
    env.update(FLASH_GRAPH="1", FLASH_PFREP="1", FLASH_XRANK="1", FLASH_LK_LOG="1")
    result = dict(library_sha256=sha(lib), cli_sha256=sha(cli), rank_uuids=cards, cases={})
    for name, prompt, reference, widths in cases:
        path = args.output/(name+".log")
        errors = args.output/(name+".stderr")
        with path.open("x") as log, errors.open("x") as diagnostics:
            subprocess.run([cli,"--model",args.model,"--dev","0,1,2,3","--ctx","262144","--ids","@"+str(prompt),
                            "--k","3","--gen","512"],env=env,cwd=args.output,stdout=log,stderr=diagnostics,check=True)
        result["cases"][name] = opening_schedule(path.read_text()+"\n"+errors.read_text(),reference,widths)
        result["cases"][name]["log_sha256"] = sha(path)
        result["cases"][name]["stderr_sha256"] = sha(errors)
    data = json.dumps(result,indent=2)+"\n"
    temporary = args.output/"manifest.tmp"
    temporary.write_text(data)
    temporary.replace(args.output/"manifest.json")
    return {case:len(value["widths"]) for case,value in result["cases"].items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("runtime","launch","reference","baseline","openings","model","output"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--check",action="store_true",help="Validate pinned inputs without opening any GPU")
    print(json.dumps(capture(parser.parse_args()),indent=2))

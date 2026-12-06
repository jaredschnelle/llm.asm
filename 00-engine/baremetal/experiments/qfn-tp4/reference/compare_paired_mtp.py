"""Compare Linux Chevron MTP3 trials with completed two-boot, four-pass UEFI runs."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import struct

from paired_linux_baseline import benchmark_ranks, summarize
from prompt_schedule_reference import sha


def output_hash(words):
    if len(words) != 512:
        raise ValueError("expected 512 generated IDs")
    return hashlib.sha256(struct.pack("<512i", *words)).hexdigest()


def rates(prefills, decode_seconds, warm_seconds, warm_tokens):
    if (len(prefills) != 4 or not all(math.isfinite(v) and v > 0 for v in
            [*prefills, decode_seconds, warm_seconds]) or warm_seconds > decode_seconds
            or not 476 <= warm_tokens <= 479):
        raise ValueError("invalid matched phase samples")
    return dict(first_prefill_seconds=prefills[0], warm_prefill_tps=1094/statistics.median(prefills[1:]),
                decode_tps=511/decode_seconds, warm_decode_tps=warm_tokens/warm_seconds)


def linux_conditions(linux, config):
    if (config["length"] != 1094 or config["outputs"] != 2 or config.get("mtp_prefill_repetitions") != 4
            or not config.get("mtp_reply_timing") or linux["library_sha256"] != config["library_sha256"]
            or linux["prefill_repetitions"] != 4 or linux["prefix_cache"] or linux["batch_size"] != 1):
        raise ValueError("Linux baseline and verification configuration do not match")
    cases = []
    for case, name in enumerate(("rank-0", "rank-1")):
        expected = output_hash(config["mtp_reply_reference"][case])
        trials = [t for t in linux["trials"] if t["k"] == 3 and t["prompt"] == name]
        for t in trials:
            if (not t["matches_archive"] or t["output_sha256"] != expected or t["decode_tokens"] != 511
                    or t["prompt_sha256"] != config["prompt_sha256"][case]):
                raise ValueError(f"unmatched Linux trial for {name}")
            metrics = rates(t["prefill_seconds"], t["decode_seconds"], t["warm_decode_seconds"], t["warm_decode_tokens"])
            if any(not math.isclose(t[key], metrics[key]) for key in ("warm_prefill_tps", "decode_tps", "warm_decode_tps")):
                raise ValueError(f"inconsistent Linux timing for {name}")
        cases.append(expected)
    return cases


def read_guest(run, config_hash, order, expected, transport):
    if (run/"attempt-1.exit").read_text().strip() != "0":
        raise ValueError(f"guest did not exit successfully in {run}")
    ranks = [line.split() for line in (run/"guest-ranks.tsv").read_text().splitlines()]
    if ranks != [[str(i), f"0000:00:{5+i:02x}.0", f"0000:{bus}"] for i, bus in enumerate(order)]:
        raise ValueError(f"logical rank order differs in {run}")
    path = run/"boot-1.verification.json"
    report = json.loads(path.read_bytes())
    if (report["status"] != "pass" or report.get("verification_config_sha256") != config_hash
            or report["length"] != 1094 or report["outputs"] != 2
            or report.get("mtp_gather_transport") != transport or report["diagnostics"]
            or [b["boot"] for b in report["boots"]] != [1, 2]):
        raise ValueError(f"incomplete or incompatible verifier report in {run}")
    rows = []
    for boot in report["boots"]:
        if (boot["status"] != "pass" or boot["failures"] or boot["shards"] != 16
                or [p["case"] for p in boot["prompts"]] != [0, 1]):
            raise ValueError(f"missing verified prompts in {run}, boot {boot['boot']}")
        for case, prompt in enumerate(boot["prompts"]):
            if output_hash(prompt["mtp_reply_ids"]) != expected[case]:
                raise ValueError(f"reply differs in {run}, boot {boot['boot']}, prompt {case}")
            phase = prompt["mtp_phase"]
            if phase["prompt_tokens"] != 1094 or phase["decode_tokens"] != 511:
                raise ValueError("incorrect phase token counts")
            metrics = rates(phase["prefill_seconds"], phase["decode_s"], phase["warm_decode_s"], phase["warm_decode_tokens"])
            if not math.isclose(metrics["warm_prefill_tps"], phase["warm_prefill_tps"]):
                raise ValueError("inconsistent guest warm prefill rate")
            rows.append(dict(boot=boot["boot"], prompt=f"rank-{case}", metrics=metrics,
                             openings=phase["openings"], extra_final_step_tokens=phase["extra_final_step_tokens"],
                             warm_decode_tokens=phase["warm_decode_tokens"]))
    return dict(run=run.name, serial_sha256=sha(run/"boot-1.serial"), report_sha256=sha(path), rows=rows)


def include_november(report, linux, config, expected):
    path = Path(__file__).resolve().parents[1]/"recipes/batched-prefill/evidence/4a-november-mtp3.json"
    archive = json.loads(path.read_bytes())
    ranks, _ = benchmark_ranks("\n".join(linux["inventory"]), linux)
    if (archive["model"] != linux["model"] or archive["library_sha256"] != linux["library_sha256"]
            or set(archive["rank_uuids"]) != set(ranks)):
        raise ValueError("November model runtime or GPU identities differ")
    for case, name in enumerate(("rank-0", "rank-1")):
        hashes = archive["prompts"][name]
        if (hashes["prompt_sha256"] != config["prompt_sha256"][case]
                or hashes["output_sha256"] != expected[case]):
            raise ValueError(f"November prompt or response differs for {name}")

    report["november"] = dict(archive_sha256=sha(path), date_eastern=archive["date_eastern"],
                             rank_uuids=archive["rank_uuids"], current_rank_uuids=ranks,
                             samples_per_condition=archive["samples_per_prompt_and_transport"],
                             timing=archive["timing"])
    for row in report["comparisons"]:
        metrics = row["metrics"]
        row["november_server"] = {}
        for mode, arm in archive["transports"].items():
            sample = arm["samples"][row["prompt"]]
            # The server timed one prefill. Keep each guest prefill definition explicit.
            server_prefill = sample["server_prefill_tps"]
            server_decode = sample["server_decode_tps"]
            first = archive["prompt_tokens"] / metrics["first_prefill_seconds"]["uefi"]["median"]
            row["november_server"][mode] = dict(
                prefill_transport=arm["observed_prefill_transport"], server_prefill_tps=server_prefill,
                server_decode_tps=server_decode, uefi_first_prefill_over_server=first/server_prefill,
                uefi_warm_prefill_over_server=metrics["warm_prefill_tps"]["uefi"]["median"]/server_prefill,
                uefi_decode_over_server=metrics["decode_tps"]["uefi"]["median"]/server_decode,
            )


def linux_step_counts(trial):
    # Older paired reports kept the stock CLI step count in its original log line.
    steps = None
    for line in trial.get("speculation", []):
        match = re.match(r"^MTP k=3 \(device loop\): (\d+) steps,", line)
        if match:
            steps = int(match[1])
            break
    return dict(trial=trial["trial"], device_loop_steps=steps,
                extra_final_step_tokens=trial["extra_final_step_tokens"],
                warm_decode_tokens=trial["warm_decode_tokens"])


def compare(linux_path, config_path, runs, november=False):
    linux = json.loads(linux_path.read_bytes())
    config = json.loads(config_path.read_bytes())
    expected = linux_conditions(linux, config)
    baseline = {row["prompt"]: row for row in summarize(linux) if row["k"] == 3}
    config_hash = sha(config_path)
    guests = [read_guest(run, config_hash, linux["logical_pci_order"], expected, config["mtp_gather_transport"])
              for run in runs]
    if not guests or len({r["serial_sha256"] for r in guests}) != len(guests):
        raise ValueError("expected distinct physical run serials")
    comparisons = []
    for boot in (1, 2):
        for name, reference in baseline.items():
            rows = [r["metrics"] for g in guests for r in g["rows"] if r["boot"] == boot and r["prompt"] == name]
            metrics = {}
            for key, linux_values in reference["metrics"].items():
                values = [r[key] for r in rows]
                med = statistics.median(values)
                metrics[key] = dict(linux=linux_values, uefi=dict(min=min(values), median=med, max=max(values)),
                                    uefi_over_linux=med/linux_values["median"])
            comparisons.append(dict(boot=boot, prompt=name, linux_trials=reference["trials"],
                                    uefi_trials=len(rows), metrics=metrics))
    report = dict(linux_sha256=sha(linux_path), verification_config_sha256=config_hash,
                logical_pci_order=linux["logical_pci_order"], uefi_transport=config["mtp_gather_transport"],
                linux_prefill_transports={name:r["prefill_transport_counts"] for name,r in baseline.items()},
                linux_step_counts={name: [linux_step_counts(t) for t in linux["trials"]
                                          if t["prompt"] == name and t["k"] == 3] for name in baseline},
                decode_timing=dict(
                    tokens_after_prefill_seed=511,
                    linux_device_loop_end="The last spec_step has synchronized, including drafts for a following step.",
                    uefi_end="All four ranks have agreed on the last accepted output. The reply ends before the next draft chain.",
                    linux_warm_start="The next loop iteration starts after at least 32 output tokens beyond the seed.",
                    uefi_warm_start="The ranks agree on the first acceptance that reaches at least 32 output tokens beyond the seed."),
                runs=guests, comparisons=comparisons)
    if november:
        include_november(report, linux, config, expected)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("linux", type=Path, help="paired_linux_baseline results.json")
    parser.add_argument("config", type=Path, help="assigned four-pass verification.json")
    parser.add_argument("runs", nargs="+", type=Path, help="completed physical pair-vfio directories")
    parser.add_argument("--november", action="store_true", help="include original November 6 server rates for both transports")
    args = parser.parse_args()
    print(json.dumps(compare(args.linux, args.config, args.runs, args.november), indent=2, allow_nan=False))

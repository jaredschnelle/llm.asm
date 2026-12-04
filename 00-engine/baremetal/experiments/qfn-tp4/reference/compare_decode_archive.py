"""Compare two raw little-endian token streams with archived stock server traces."""
import argparse
import hashlib
import json
from pathlib import Path
import struct


def compare(traces, runs):
    archive = [json.loads(line) for line in traces.read_text().splitlines()]
    manifest = json.loads((runs / "reference.json").read_text())["cases"]
    result = {}
    for name in ("rank-0", "rank-1"):
        rows = [row for row in archive if row["fixture"] == name and row["rep"] >= 0]
        if not rows:
            raise ValueError(f"no archived measurements for {name}")
        observed_bytes = (runs / f"{name}-output.i32").read_bytes()
        got = struct.unpack("<512i", observed_bytes)
        expected = tuple(rows[0]["trace"]["token_ids"])
        expected_sha = hashlib.sha256(struct.pack("<512i", *expected)).hexdigest()
        got_sha = hashlib.sha256(observed_bytes).hexdigest()
        if got_sha != manifest[name]["output_sha256"]:
            raise ValueError(f"observed stream digest mismatch: {name}")
        for row in rows:
            if (tuple(row["trace"]["token_ids"]) != expected or row["output_ids_sha256"] != expected_sha
                    or row["trace"]["prompt_ids_sha256"] != manifest[name]["prompt_sha256"]):
                raise ValueError(f"archive trace or prompt mismatch: {name}")
        index = next((i for i in range(512) if got[i] != expected[i]), 512)
        result[name] = dict(matching_prefix=index, total=512, observed_sha256=got_sha,
                            archive_sha256=expected_sha)
        if index < 512:
            result[name].update(first_difference_one_based=index + 1, expected=expected[index], observed=got[index])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("traces", "runs", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    results = compare(args.traces, args.runs)
    with args.output.open("x") as file:
        json.dump(results, file, indent=2)
        file.write("\n")
    for name, outcome in results.items():
        print(f"{name}: {outcome['matching_prefix']}/512 leading tokens matched")
    raise SystemExit(0 if all(r["matching_prefix"] == 512 for r in results.values()) else 1)

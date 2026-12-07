"""Summarize the two-boot DHD decode-edge diagnostic in calibrated wall time."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from statistics import median


BOOT = b"M0 EFI x64 / boot-device filesystem"
WIDTHS = (2560 * 4, 4 * 2560 * 4)
EDGES = {4 * src + dst for src in range(4) for dst in range(4) if src != dst}
CALIBRATION = rb"FOUR calibration cycles=([\dA-F]{16}) pm_ticks=([\dA-F]{16})"
TIMING = rb"FOUR timing edge=([\dA-F]{16}) bytes=([\dA-F]{16}) cycles=((?: [\dA-F]{16})+)\r?$"
VERIFIED = rb"FOUR decode verified edge=([\dA-F]{16}) bytes=([\dA-F]{16}) PASS\r?$"


def summarize_boot(data):
    calibration = re.findall(CALIBRATION, data)
    if len(calibration) != 1:
        raise ValueError("Expected one ACPI PM timer calibration")
    cycles, ticks = (int(field, 16) for field in calibration[0])
    if cycles <= 0 or not 178978 <= ticks < 2**24:
        raise ValueError("Invalid ACPI PM timer sample")
    hz = cycles * 3579545 / ticks
    expected = {(edge, width) for edge in EDGES for width in WIDTHS}
    checked = [(int(e, 16), int(w, 16)) for e, w in re.findall(VERIFIED, data, re.M)]
    if set(checked) != expected or len(checked) != len(expected):
        raise ValueError("Expected one verified destination per edge and decode width")
    samples = {}
    for edge_hex, width_hex, raw in re.findall(TIMING, data, re.M):
        key = (int(edge_hex, 16), int(width_hex, 16))
        if key[1] not in WIDTHS:
            continue
        values = [int(value, 16) for value in raw.split()]
        if key in samples or len(values) != 11 or min(values) <= 0:
            raise ValueError(f"Invalid timing samples for {key}")
        samples[key] = values
    if samples.keys() != expected:
        raise ValueError("Incomplete timing matrix")
    widths = {}
    for width in WIDTHS:
        medians = {f"{e // 4}->{e % 4}": median(samples[e, width]) * 1e6 / hz
                   for e in sorted(EDGES)}
        total_ms = sum(medians.values()) / 1000
        widths[width] = {
            "measured_median_us_by_directed_edge": medians,
            "estimated_serial_exchange_ms_per_collective": total_ms,
            "estimated_exchange_ms_for_96_target_collectives": 96 * total_ms,
        }
    return {"tsc_hz": hz, "samples_per_edge_after_warmup": 11, "width_bytes": widths}


def summarize(data):
    boots = data.split(BOOT)[1:]
    if len(boots) != 2 or b"ACPI S5 shutdown" not in boots[-1]:
        raise ValueError("Expected two boots and a guest shutdown")
    return {"serial_sha256": hashlib.sha256(data).hexdigest(),
            "boots": [summarize_boot(boot) for boot in boots]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("serial", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.serial.read_bytes()), indent=2))

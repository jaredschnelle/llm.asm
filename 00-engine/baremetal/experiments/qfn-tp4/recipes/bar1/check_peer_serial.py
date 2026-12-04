"""Check both UEFI boots of a BAR1 diagnostic and report exactly what ran."""
import argparse
import re
from pathlib import Path


BOOT = b"M0 EFI x64 / boot-device filesystem"
END = b"QFN PEER diagnostic complete"
POSITIVE_ALIAS = b"QFN PEER reported BAR1 matched owner canary"
REPORTS = {
    POSITIVE_ALIAS: "matched owner canary",
    b"QFN PEER static window query unavailable": "query unavailable",
    b"QFN PEER static window disabled": "static mapping disabled",
}
OWNER = re.compile(rb"QFN PEER owner rank ([13]) PASS canary, both translations and unmapped guards")
FB_TABLES = re.compile(rb"QFN PEER owner rank ([13]) PASS owner canary and framebuffer-backed tables")
TARGET = re.compile(rb"QFN PEER static window target ([13])")
EDGE = re.compile(rb"QFN PEER issuing rank=([0-9A-F]{16}) target=([0-9A-F]{16})")
OP = re.compile(rb"QFN PEER operation=([0-9A-F]{16}) PASS 1024 words and both guards")


def check_boot(data, mode):
    if data.count(END) != 1:
        raise ValueError("missing or duplicate diagnostic terminator")
    body = data.split(END)[0]
    if any(marker in body for marker in (b"QFN PEER owner layout FAILED", b"static window check FAILED",
                                         b"FAILED transfer", b"BAR1 restore FAILED", b"private test window bound",
                                         b"owner mapping unavailable")):
        raise ValueError("failed test or unexpected change to the BAR binding")
    if mode in ("owner", "tables"):
        pattern = FB_TABLES if mode == "tables" else OWNER
        if pattern.findall(body) != [b"3", b"1"] or OP.search(body):
            raise ValueError("expected both owner layout checks in order")
        if mode == "tables":
            return ["rank 3 framebuffer-backed tables verified", "rank 1 framebuffer-backed tables verified"]
        return ["rank 3 owner pages verified", "rank 1 owner pages verified"]

    if mode == "window":
        events = TARGET.split(body)
        if events[1::2] != [b"3", b"1"] or OP.search(body):
            raise ValueError("expected the two static window queries")
        results = []
        for rank, section in zip(events[1::2], events[2::2]):
            matches = [status for marker, status in REPORTS.items() for _ in range(section.count(marker))]
            if len(matches) != 1:
                raise ValueError(f"ambiguous static window result for rank {rank.decode()}")
            results.append(f"rank {rank.decode()} {matches[0]}")
        return results

    events = EDGE.split(body)
    links = [(int(src, 16), int(dst, 16)) for src, dst in zip(events[1::3], events[2::3])]
    if links != [(1, 3), (3, 1)]:
        raise ValueError("missing or reordered peer directions")
    results = []
    for (issuer, target), section in zip(links, events[3::3]):
        prefix, sep, transfers = section.partition(POSITIVE_ALIAS)
        if not sep or OP.search(prefix) or POSITIVE_ALIAS in transfers or any(
            marker in section for marker in REPORTS if marker != POSITIVE_ALIAS
        ):
            raise ValueError("missing or conflicting owner alias evidence before peer DMA")
        if [int(op, 16) for op in OP.findall(transfers)] != [0, 1]:
            raise ValueError(f"expected one checked pull and push on {issuer} to {target}")
        results.append(f"issuer {issuer} target {target} SM pull and push passed")
    return results


def check(data, mode):
    sections = data.split(BOOT)
    if len(sections) != 3:
        raise ValueError("expected exactly two UEFI boots")
    results = []
    for number, (section, shutdown) in enumerate(zip(sections[1:], (b"m0> reboot", b"ACPI S5 shutdown")), 1):
        if shutdown not in section.partition(END)[2]:
            raise ValueError(f"missing guest exit on boot {number}")
        results.append(check_boot(section, mode))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("owner", "tables", "window", "transfer"))
    parser.add_argument("serial", type=Path)
    args = parser.parse_args()
    for boot, results in enumerate(check(args.serial.read_bytes(), args.mode), 1):
        for result in results:
            print(f"boot {boot} {result}")

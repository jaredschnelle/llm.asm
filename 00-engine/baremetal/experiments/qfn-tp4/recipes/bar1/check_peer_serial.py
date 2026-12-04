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
HEAP_TARGET = re.compile(rb"QFN PEER BAR1 heap target ([13])")
RESERVE_TARGET = re.compile(rb"QFN PEER BAR1 reservation target ([13])")
ALIAS_TARGET = re.compile(rb"QFN PEER BAR1 alias target ([13])")
RESERVED = re.compile(rb"QFN PEER BAR1 reserved offset=([0-9A-F]{16}) size=([0-9A-F]{16})")
HEAP_STATS = re.compile(rb"QFN PEER BAR1 heap total=([0-9A-F]{16}) free=([0-9A-F]{16})"
                        rb" largest offset=([0-9A-F]{16}) largest size=([0-9A-F]{16})")


def check_heap(body):
    events = HEAP_TARGET.split(body)
    if events[1::2] != [b"3", b"1"]:
        raise ValueError("missing or reordered BAR1 heap queries")
    results = []
    for rank, section in zip(events[1::2], events[2::2]):
        release = section.count(b"QFN PEER BAR1 VAS reference released")
        denied = section.count(b"QFN PEER BAR1 VAS reference unavailable")
        unsupported = section.count(b"QFN PEER BAR1 heap query unavailable")
        stats = HEAP_STATS.findall(section)
        if denied + unsupported + len(stats) != 1 or release != 1 - denied or b"cleanup FAILED" in section:
            raise ValueError("ambiguous BAR1 heap result or incomplete VAS release")
        outcome = "reference unavailable" if denied else "reference acquired and released, heap query unavailable"
        if stats:
            total, free, offset, size = (int(word,16) for word in stats[0])
            if size > free or free > total or offset + size > 1 << 64:
                raise ValueError("inconsistent allocator statistics")
            outcome = f"total {total:#x}, free {free:#x}, largest block at {offset:#x} of size {size:#x}"
        results.append(f"rank {rank.decode()} {outcome}")
    return results


def check_reservation(body):
    events = RESERVE_TARGET.split(body)
    if events[1::2] != [b"3", b"1"]:
        raise ValueError("expected one virtual reservation attempt on each target")
    results = []
    for rank, section in zip(events[1::2], events[2::2]):
        lines = [line.strip() for line in section.splitlines() if line.strip().startswith(b"QFN PEER BAR1")]
        vas_free = b"QFN PEER BAR1 VAS reference released"
        denied = b"QFN PEER BAR1 reservation unavailable"
        if lines == [denied, vas_free] or lines == [b"QFN PEER BAR1 VAS reference unavailable"]:
            obj = b"50A0" if lines[0] == denied else b"90F1"
            status = re.findall(rb"fn=000000000000" + obj + rb" rmSt=([0-9A-F]{16})", section)
            if len(status) != 1 or not int(status[0], 16):
                raise ValueError("missing firmware refusal status for this object")
            kind = "reservation" if lines[0] == denied else "address-space reference"
            result = f"{kind} declined with status {int(status[0], 16):#x}"
        else:
            actual = RESERVED.fullmatch(lines[0]) if lines else None
            if not actual or lines[1:] != [b"QFN PEER BAR1 reservation released", vas_free]:
                raise ValueError("incomplete reservation or incorrect release order")
            offset, size = (int(value, 16) for value in actual.groups())
            if offset % 4096 or size % 4096 or size < 8192 or offset + size > 1 << 64:
                raise ValueError("invalid returned BAR1 reservation bounds")
            result = f"reserved and released {size} bytes at BAR1 offset {offset:#x}"
        results.append(f"rank {rank.decode()} {result}")
    return results


def check_alias(body):
    events = ALIAS_TARGET.split(body)
    if events[1::2] != [b"3", b"1"] or OP.search(body):
        raise ValueError("expected two owner-only CPU alias tests")
    results = []
    prefix = b"QFN PEER BAR1 "
    release = [b"reservation released", b"VAS reference released"]
    for rank, section in zip(events[1::2], events[2::2]):
        lines = [line[len(prefix):] for line in section.splitlines() if line.startswith(prefix)]
        if not lines or lines.pop(0) != b"owner pages verified":
            raise ValueError("missing owner-page verification")
        status_patterns = []
        if lines == [b"VAS reference unavailable"]:
            outcome = "BAR1 reference declined"
            status_patterns = [rb"fn=00000000000090F1 rmSt="]
        elif lines == [b"reservation unavailable", b"VAS reference released"]:
            outcome = "BAR1 VA reservation declined"
            status_patterns = [rb"fn=00000000000050A0 rmSt="]
        else:
            match = RESERVED.fullmatch(prefix + lines.pop(0)) if lines else None
            if not match or int(match[1], 16) % 4096 or int(match[2], 16) != 8192:
                raise ValueError("missing exact two-page reservation")
            if lines == [b"backing allocation unavailable", *release]:
                outcome = "backing allocation declined"
                status_patterns = [rb"fn=0000000000000040 rmSt=", rb"fn=0000000000000067 res="]
            elif lines and lines[0] == b"backing object verified":
                remaining = [line for line in lines[1:] if not line.startswith(b"map status=")]
                if remaining == [b"owner map unavailable", b"backing object released", *release]:
                    outcome = "mapping declined"
                    status_patterns = [rb"QFN PEER BAR1 map status=", rb"fn=000000000000000E res="]
                elif lines[1:] == [b"owner object mapped", b"CPU matched two 8192-byte generations",
                                   b"owner mapping released", b"backing object released", *release]:
                    outcome = "CPU alias verified with two 8192-byte generations"
                else:
                    raise ValueError("missing mapping evidence or incorrect release order")
            else:
                raise ValueError("unexpected framebuffer backing response or incomplete cleanup")
        if status_patterns:
            statuses = re.findall(b"(?:" + b"|".join(status_patterns) + rb")([0-9A-F]{16})", section)
            if len(statuses) != 1 or int(statuses[0], 16) in (0, 0xDEADBEEF):
                raise ValueError("missing explicit firmware refusal status")
            outcome += f" with status {int(statuses[0], 16):#x}"
        results.append(f"rank {rank.decode()} {outcome}")
    return results


def check_views(body):
    events = ALIAS_TARGET.split(body)
    if events[1::2] != [b"3", b"1"] or OP.search(body):
        raise ValueError("expected CPU-only tests on both targets")
    results = []
    field = rb"([0-9A-F]{16})"
    prefix = b"QFN PEER BAR1 "
    tail = [b"backing object released", b"reservation released", b"VAS reference released"]
    for rank, section in zip(events[1::2], events[2::2]):
        lines = [line[len(prefix):] for line in section.splitlines() if line.startswith(prefix)]
        pci = re.fullmatch(rb"PCI base=" + field + rb" bytes=" + field, lines.pop(0)) if lines else None
        if not pci or not all(int(word,16) for word in pci.groups()):
            raise ValueError("missing enumerated PCI aperture")
        limit = int(pci[2],16)
        report = lines.pop(0) if lines else b""
        rm = re.fullmatch(rb"RM bytes=" + field, report)
        def status(pattern, before):
            part = section.partition(prefix + before)[0]
            matches = re.findall(pattern + field, part)
            if len(matches) != 1 or int(matches[0],16) in (0,0xDEADBEEF):
                raise ValueError("missing explicit firmware status")
            return int(matches[0],16)
        if rm:
            aperture = f"RM aperture {int(rm[1],16)} bytes"
            limit = min(limit, int(rm[1],16))
        elif report == b"no matching RM BAR entry":
            aperture, limit = "RM returned no matching BAR", 0
        elif report == b"aperture query unavailable":
            code = status(rb"fn=(?:0000000020801803 rmSt|000000000000004C res)=", report)
            aperture = f"RM aperture query unavailable ({code:#x})"
        else:
            raise ValueError("incomplete aperture report")
        if lines == [b"VAS reference unavailable"]:
            outcome = f"VAS declined ({status(rb'fn=00000000000090F1 rmSt=',lines[0]):#x})"
        elif lines == [b"reservation unavailable", b"VAS reference released"]:
            outcome = f"reservation declined ({status(rb'fn=00000000000050A0 rmSt=',lines[0]):#x})"
        else:
            va = RESERVED.fullmatch(prefix + lines.pop(0)) if lines else None
            if not va or int(va[1],16)%4096 or int(va[2],16) != 24576:
                raise ValueError("invalid reservation for two views")
            if lines == [b"backing allocation unavailable", *tail[1:]]:
                code = status(rb"fn=(?:0000000000000040 rmSt|0000000000000067 res)=",lines[0])
                outcome = f"backing declined ({code:#x})"
            else:
                if not lines or lines.pop(0) != b"backing object verified" or lines[-3:] != tail:
                    raise ValueError("missing backing object or incomplete release")
                ops = lines[:-3]
                in_bounds = int(va[1],16) + 24576 <= limit
                if ops == [b"views outside aperture report"] and not in_bounds:
                    outcome = "views outside known aperture, no map attempted"
                elif in_bounds and ops == [b"writer mapped", b"reader mapped",
                        b"CPU views matched two 8192-byte generations", b"reader unmapped", b"writer unmapped"]:
                    outcome = "two CPU views matched both generations"
                else:
                    filtered = [op for op in ops if not re.fullmatch(rb"map status=" + field,op)]
                    writer = filtered == [b"writer map declined"]
                    reader = filtered == [b"writer mapped", b"reader map declined", b"writer unmapped"]
                    if not in_bounds or not (writer or reader):
                        raise ValueError("incomplete map, verification or unmap sequence")
                    name = b"writer" if writer else b"reader"
                    code = status(rb"(?:fn=000000000000000E res=|QFN PEER BAR1 map status=)",name + b" map declined")
                    outcome = f"{name.decode()} map declined ({code:#x})"
        results.append(f"rank {rank.decode()}, {aperture}, {outcome}")
    return results


def check_placement(body):
    end = b"QFN PEER backing controls finished on both targets"
    if body.count(end) != 1 or b"QFN PEER backing control FAILED" in body:
        raise ValueError("incomplete framebuffer placement controls")
    ranks = re.split(rb"QFN PEER backing target=([0-9A-F]{16})", body.split(end)[0])
    if [int(rank, 16) for rank in ranks[1::2]] != [1, 3]:
        raise ValueError("expected both targets in discovery order")
    results = []
    for rank, section in zip(ranks[1::2], ranks[2::2]):
        checks = re.split(rb"QFN PEER backing bounded=([0-9A-F]{16}) requested=([0-9A-F]{16})", section)
        base = re.findall(rb"QFN PEER backing scratch base=([0-9A-F]{16})", checks[0])
        if len(base) != 1 or int(base[0], 16) % 65536:
            raise ValueError("missing aligned scratch range")
        lower = int(base[0], 16)
        cases = [(int(b,16), int(s,16)) for b,s in zip(checks[1::3], checks[2::3])]
        if cases != [(0,8192), (0,65536), (1,8192), (1,65536)]:
            raise ValueError("expected two sizes with each placement policy")
        for (bounded, requested), record in zip(cases, checks[3::3]):
            # The last check precedes later, unrelated GPU initialisation RPCs.
            lines = [line for line in record.splitlines() if line.startswith(b"QFN PEER backing ")]
            if lines == [b"QFN PEER backing unavailable"]:
                statuses = re.findall(rb"fn=(?:0000000000000040 rmSt|0000000000000067 res)=([0-9A-F]{16})",
                                      record.partition(lines[0])[0])
                if len(statuses) != 1 or int(statuses[0],16) in (0, 0xDEADBEEF):
                    raise ValueError("no explicit allocation refusal")
                outcome = f"declined with firmware status {int(statuses[0],16):#x}"
            else:
                match = re.fullmatch(rb"QFN PEER backing offset=([0-9A-F]{16}) size=([0-9A-F]{16})",
                                     lines[0]) if lines else None
                if not match or lines[1:] != [b"QFN PEER backing released"]:
                    raise ValueError("partial allocation or missing release")
                offset, size = (int(field,16) for field in match.groups())
                if offset % 4096 or size % 4096 or size < requested or offset + size >= 1 << 64:
                    raise ValueError("invalid backing span")
                if bounded and not (lower <= offset and offset + size <= lower + 0x200000):
                    raise ValueError("allocation escaped requested range")
                outcome = f"granted and released {size} bytes at {offset:#x}"
            scope = "2 MiB range" if bounded else "unrestricted"
            results.append(f"rank {int(rank,16)} {scope}, {requested} bytes: {outcome}")
    return results


def check_boot(data, mode):
    if data.count(END) != 1:
        raise ValueError("missing or duplicate diagnostic terminator")
    body = data.split(END)[0]
    if any(marker in body for marker in (b"QFN PEER owner layout FAILED", b"static window check FAILED",
                                         b"FAILED transfer", b"BAR1 restore FAILED", b"private test window bound",
                                         b"owner mapping unavailable")):
        raise ValueError("failed test or unexpected change to the BAR binding")
    if mode == "heap":
        return check_heap(body)
    if mode == "reserve":
        return check_reservation(body)
    if mode == "alias":
        return check_alias(body)
    if mode == "views":
        return check_views(body)
    if mode == "placement":
        return check_placement(body)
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
    parser.add_argument("mode", choices=("owner", "tables", "heap", "reserve", "alias", "views", "placement", "window", "transfer"))
    parser.add_argument("serial", type=Path)
    args = parser.parse_args()
    for boot, results in enumerate(check(args.serial.read_bytes(), args.mode), 1):
        for result in results:
            print(f"boot {boot} {result}")

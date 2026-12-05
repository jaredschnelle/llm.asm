"""Check each firmware projection report and require an orderly reboot and shutdown."""
from pexpect import EOF


def check_boot(guest, attention=False, cache=False, scores=False):
    errors = [b"QFN MTP PROJECTION FAILED", b"PAIR FAILED", b"QFN EXPERT DISK FAILED", b"m0> ", EOF]
    if guest.expect_exact([b"ExitBootServices OK", *errors]) != 0:
        raise RuntimeError("Projection guest failed before ExitBootServices")
    report = b"QFN MTP ATTENTION PROJECTIONS PASS rank=" if attention else b"QFN MTP PROJECTION PASS rank="
    if cache:
        report = b"QFN MTP CACHE PASS rank="
    # Check each device as it comes up so slow initialization cannot consume
    # the timeout for every rank and the first projection combined.
    for rank in range(4):
        marker = f"PAIR rank={rank:016X} guest BDF={(5+rank)*8:016X}".encode()
        if guest.expect_exact([marker, *errors]) != 0:
            raise RuntimeError(f"Missing physical rank {rank} at its assigned guest slot")
        if guest.expect_exact([b"*** M2 PASS: 256/256", *errors]) != 0:
            raise RuntimeError(f"Local compute and DMA bring-up failed for rank {rank}")
    score_report=b"QFN MTP FOUR-RANK ATTENTION PASS rows="
    for rank in range(4):
        for rows in range(1, 5):
            if guest.expect_exact([report, score_report, *errors]) != 0:
                raise RuntimeError(f"Missing projection result for rank {rank}, rows {rows}")
            pattern = rb"^([0-9A-F]{16}) rows=([0-9A-F]{16})\r?\n"
            if guest.expect([pattern, *errors]) != 0:
                raise RuntimeError("Malformed projection result")
            observed = tuple(int(v, 16) for v in guest.match.groups())
            if observed != (rank, rows):
                raise RuntimeError(f"Expected rank {rank}, rows {rows}; got {observed}")
    if scores:
        for rows in range(1,5):
            if guest.expect_exact([score_report, report, *errors])!=0:
                raise RuntimeError(f"Missing four-rank attention result for {rows} rows")
            if guest.expect([rb"^([0-9A-F]{16})\r?\n", *errors])!=0 or int(guest.match.group(1),16)!=rows:
                raise RuntimeError(f"Invalid four-rank attention result for {rows} rows")
    if guest.expect_exact([b"m0> ", report, score_report, *errors[:3], EOF]) != 0:
        raise RuntimeError("Unexpected report after the final projection")


def verify_projection(guest, attention=False, cache=False, scores=False):
    check_boot(guest, attention, cache, scores)
    guest.send(b"reboot\r")
    check_boot(guest, attention, cache, scores)

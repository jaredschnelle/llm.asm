"""Require all twelve full-cache attention calls in order on each physical guest boot."""
from pexpect import EOF

BOUND = b"QFN MTP FULL CACHE BOUNDS PASS 48 rank calls"
PASS = b"QFN MTP FULL CACHE SCORES PASS call="
ERRORS = [b"QFN MTP FULL CACHE BOUNDS FAILED", b"QFN MTP FULL CACHE SCORES FAILED",
          b"PAIR FAILED", b"QFN MTP EMBEDDINGS FAILED", b"m0> ", EOF]


def check(guest):
    def expect(item):
        if guest.expect_exact([item, *ERRORS])!=0:
            raise RuntimeError(f"Missing dense guest marker {item!r}")
    expect(b"ExitBootServices OK")
    expect(b"QFN MTP EMBEDDINGS PASS 4 resident rows")
    expect(BOUND)
    for rank in range(4):
        expect(f"PAIR rank={rank:016X} guest BDF={(rank+5)*8:016X}".encode())
        expect(b"*** M2 PASS: 256/256")
    for index in range(12):
        expect(PASS)
        if guest.expect([rb"^([0-9A-F]{16})\r?\n",*ERRORS])!=0 or int(guest.match.group(1),16)!=index:
            raise RuntimeError("Missing or out-of-order full-cache attention call")
    if guest.expect_exact([b"m0> ",PASS,*ERRORS[:4],EOF])!=0:
        raise RuntimeError("Unexpected full-cache verification result")


def verify_projection(guest):
    check(guest)
    guest.send(b"reboot\r")
    check(guest)

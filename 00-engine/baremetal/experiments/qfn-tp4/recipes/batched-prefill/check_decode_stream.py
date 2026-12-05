"""Check contiguous four-rank greedy outputs against the November fixtures."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct

from check_batch_mixer import BOOT
from check_decode_row import verify_row


def reference_streams(directory, prompt_file, capture_manifest, count):
    if not 3 <= count <= 512:
        raise ValueError("stream length must be between 3 and 512 tokens")
    archive = json.loads((directory / "november-reference.json").read_text())
    if archive["library_sha256"] != capture_manifest["library_sha256"]:
        raise ValueError("the archive and decode capture used different libraries")
    padded = prompt_file.read_bytes()
    if len(padded) != 2 * 1536 * 4:
        raise ValueError("unexpected staged prompt buffer")
    prompts = b"".join(padded[i*1536*4:(i*1536+1094)*4] for i in range(2))
    if hashlib.sha256(prompts).hexdigest() != archive["prompt_ids_sha256"]:
        raise ValueError("staged prompt IDs differ from the archived inputs")
    streams = []
    for case in ("rank-0", "rank-1"):
        raw = (directory / f"{case}-output.i32").read_bytes()
        if hashlib.sha256(raw).hexdigest() != archive["cases"][case]["output_sha256"]:
            raise ValueError(f"{case}: archived output digest mismatch")
        tokens = struct.unpack("<512i", raw)
        recorded = capture_manifest["cases"][case]
        if tokens[:2] != (recorded["input_token"], recorded["next_token"]):
            raise ValueError(f"{case}: first two outputs differ from the decode capture")
        streams.append(tokens[:count])
    return streams


def verify_stream(data, streams):
    verify_row(data)
    check_tokens(data.split(BOOT)[1:], streams, 1093)


def check_tokens(boots, streams, first_position):
    expected = [
        (first_position + offset, rank, token)
        for tokens in streams
        for offset, token in enumerate(tokens)
        for rank in range(4)
    ]
    pattern = re.compile(rb"QFN GREEDY position=([0-9A-F]{16}) rank=([0-9A-F]{16}) next token=([0-9A-F]{16})")
    for boot_id, boot in enumerate(boots, 1):
        observed = []
        for line in boot.splitlines():
            if line.startswith(b"QFN GREEDY position="):
                match = pattern.fullmatch(line)
                if not match:
                    raise ValueError(f"boot {boot_id}: malformed token line {line!r}")
                pos, rank, token = (int(item, 16) for item in match.groups())
                if pos >= first_position:
                    observed.append((pos, rank, token))
        if len(observed) != len(expected):
            raise ValueError(f"boot {boot_id}: expected {len(expected)} outputs across ranks, saw {len(observed)}")
        for got, want in zip(observed, expected):
            if got != want:
                raise ValueError(f"boot {boot_id}: expected position, rank and token {want}, saw {got}")


def verify_fast_stream(data, report, manifest):
    if report["status"] != "pass" or len(report["boots"]) != 2:
        raise ValueError("A passing two-boot final-logit report is required")
    streams = [p["tokens"] for p in manifest["prompts"]]
    count = report["outputs"]
    if (manifest["length"] != report["length"] or manifest["outputs"] != count or
            len(streams) != 2 or any(len(s) != count for s in streams)):
        raise ValueError("Reference and guest stream lengths differ")
    boots = []
    for segment in data.split(b"VERIFY READY gpa=")[1:]:
        boot, complete, _ = segment.partition(b"VERIFY COMPLETE")
        if not complete:
            if b"VERIFY DIAGNOSTIC STOP" in boot and b"depth=0000000000000031" not in boot:
                continue
            raise ValueError("An output verification boot did not complete")
        boots.append(boot)
    if len(boots) != 2:
        raise ValueError(f"Expected two output verification boots, saw {len(boots)}")
    check_tokens(boots, streams, report["length"]-1)
    return count


def expect_continuation(guest, marker, failures):
    prefix = b"QFN BATCH FIRST prompt="
    if not marker.startswith(prefix):
        return
    prompt = int(marker[len(prefix):].split(None, 1)[0], 16)
    streams = json.loads(Path(__file__).with_name("stream-expected.json").read_text())
    for offset, token in enumerate(streams[prompt][1:], 1):
        for rank in range(4):
            label = f"QFN GREEDY position={1093+offset:016X} rank={rank:016X} next token=".encode()
            if guest.expect_exact([label, b"QFN DECODE ROW FAILED", b"QFN SECOND FAILED", b"QFN BATCH FAILED", *failures]):
                raise RuntimeError(f"Batched mixer failed before prompt {prompt}, output {offset+1}, rank {rank}")
            guest.expect(rb"([^\r\n]*)\r?\n")
            observed = guest.match.group(1)
            if observed != f"{token:016X}".encode():
                raise RuntimeError(f"Batched mixer failed on prompt {prompt}, output {offset+1}, rank {rank}: expected {token}, observed {observed!r}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("serial", type=Path)
    parser.add_argument("--final-logit-reference", type=Path, help="stock capture manifest for a fast verification run")
    args = parser.parse_args()
    data = args.serial.read_bytes()
    if args.final_logit_reference:
        report = json.loads(args.serial.with_suffix(".verification.json").read_text())
        count = verify_fast_stream(data, report, json.loads(args.final_logit_reference.read_text()))
    else:
        streams = json.loads(Path(__file__).with_name("stream-expected.json").read_text())
        verify_stream(data, streams)
        count = len(streams[0])
    print(f"PASS {count} outputs per prompt on every rank of both boots")

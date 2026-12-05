"""Check the stock prefill-to-first-opening handoff against its prompt and emitted seed."""
import hashlib
import math
import re
import struct
import subprocess
from array import array

SYMBOLS = (
    "_ZN5flash6Worker13prefill_batchEPKiiiPK13__nv_bfloat16PiS2_bS6_",
    "_ZN5flash6Worker17prefill_batch_mtpEPKiiiPi",
    "_ZN5flash6Worker11forward_mtpEPKiiibPi",
)


def check_link(cli, capture):
    caller = subprocess.check_output(["objdump", "-R", cli], text=True)
    callee = subprocess.check_output(["nm", "-D", "--defined-only", capture], text=True)
    for name in SYMBOLS:
        if not re.search(r"JUMP_SLOT\s+" + name + r"(?:@|$)", caller, re.M):
            raise ValueError(f"The matched CLI does not call {name}")
        if not re.search(r" T " + name + "$", callee, re.M):
            raise ValueError(f"The capture library does not define {name}")


def validate(folder, opening, prompt, first_token):
    length = len(prompt)
    if length != 1094:
        raise ValueError("Expected the matched full prompt")
    hashes = {}
    common = {}
    def read(rank, pos, field, size):
        suffix = f"p{pos}-{field}"
        name = f"r{rank}-{suffix}"
        raw = (folder / name).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if len(raw) != size or common.setdefault(suffix, digest) != digest:
            raise ValueError(f"Wrong length or rank disagreement in {name}")
        hashes[name] = digest
        return raw

    def integers(rank, pos, field, count):
        return list(struct.unpack(f"<{count}i", read(rank, pos, field, count * 4)))

    def carry(rank, pos, field):
        row = read(rank, pos, field, 40960)
        values = array("f", row)
        if not any(values) or not all(map(math.isfinite, values)):
            raise ValueError(f"Invalid carry at {rank}, {pos}, {field}")
        return row

    windows = []
    all_positions = prompt[1:] + [first_token]
    for rank in range(4):
        pos = 0
        while pos < length:
            count, last, prediction, fallback = integers(rank, pos, "batch", 4)
            end = pos + count
            if not 1 <= count <= length - pos or last != int(end == length) or fallback not in (0, 1):
                raise ValueError(f"Invalid prefill window at {pos}")
            if prediction != (first_token if last else -1):
                raise ValueError("Prefill head and first archived token differ")
            if integers(rank, pos, "tokens", count) != prompt[pos:end]:
                raise ValueError("Prefill received a different prompt")
            expected = all_positions[pos:end]
            supplied = expected[:-1] + [-1] if last else expected
            if integers(rank, pos, "shifted", count) != supplied:
                raise ValueError(f"Wrong shifted draft input at {pos}")
            if fallback and integers(rank, pos, "fallback-input", count) != expected:
                raise ValueError("Separate draft prefill received a different shifted prompt")
            if rank == 0:
                windows.append(dict(position=pos, rows=count, separate_draft_pass=bool(fallback)))
            if last:
                draft, = integers(rank, pos, "draft", 1)
                previous = carry(rank, pos, "carry")
            pos = end
        proposals = [draft]
        for pos in (length, length + 1):
            source, produced = integers(rank, pos, "chain-ids", 2)
            if source != proposals[-1] or carry(rank, pos, "chain-input") != previous:
                raise ValueError(f"Broken draft chain at {pos}")
            previous = carry(rank, pos, "chain-output")
            proposals.append(produced)
        # The opening verifier also checks these stock fields independently.
        prefix = f"s0-r{rank}-pre-"
        for field, expected in (("v", [first_token, *proposals]), ("pos", [length, 0]), ("history", prompt[-2:])):
            if (opening / (prefix + field)).read_bytes() != struct.pack(f"<{len(expected)}i", *expected):
                raise ValueError(f"First opening did not inherit {field}")
        if any(not 0 <= token < 248320 for token in proposals):
            raise ValueError("Invalid draft token")
    if set(hashes) != {p.name for p in folder.iterdir()}:
        raise ValueError("Unexpected prefill handoff record")
    return dict(windows=windows, first_prediction=first_token, proposals=proposals,
                shifted_prompt_rows=length, chained_positions=[length,length+1], file_sha256=hashes)

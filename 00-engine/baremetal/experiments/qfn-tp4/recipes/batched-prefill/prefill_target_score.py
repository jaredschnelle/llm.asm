"""Pack the rank split policy for the guest and stock target score partials for the host."""
import hashlib
import struct
from pathlib import Path

PARTIAL_BYTES = 4 * 24 * (256 + 2) * 4


def install(build, capture, stock, length):
    from target_sparse_references import read_target_scores
    from verify_mtp_full_scores import source

    policies = []
    records = bytearray()
    for case in ("rank-0", "rank-1"):
        ranks = bytearray()
        for rank in range(4):
            def read(field, size):
                return source(capture / case, stock["cases"][case]["file_sha256"],
                              f"s0-r{rank}-qsa3-{field}", size)
            if struct.unpack("<i", read("position", 4))[0] != length:
                raise ValueError("Target score reference starts at the wrong position")
            splits, partial = read_target_scores(rank, read)
            ranks.extend(struct.pack("<4I", splits, 2048, rank * 512, 512))
            records.extend(partial)
        policies.append(ranks)
    if policies[0] != policies[1]:
        raise ValueError("Rank split policy changed between target prompts")
    (build / "s2_score_policy.bin").write_bytes(policies[0])
    path = build / "s2_target_score.ref"
    path.write_bytes(records)
    return str(path.resolve()), hashlib.sha256(records).hexdigest()


def references(config):
    raw = Path(config["target_score_file"]).read_bytes()
    if len(raw) != 8 * PARTIAL_BYTES or hashlib.sha256(raw).hexdigest() != config["target_score_sha256"]:
        raise ValueError("Invalid target causal score reference")
    view = memoryview(raw)
    for case in range(2):
        for rank in range(4):
            start = (case * 4 + rank) * PARTIAL_BYTES
            descriptor = (case, config["ffn_length"], 159, rank, 1, PARTIAL_BYTES)
            yield descriptor, "target causal score partials", 4, view[start:start+PARTIAL_BYTES]


OUTPUT_FIELDS = ((160, "attention-output", 4*1536*2, 2), (161, "output-partial", 4*2560*4, 4))


def install_output(build, capture, stock, length):
    from verify_mtp_full_scores import source

    records = bytearray()
    for case in ("rank-0", "rank-1"):
        hashes = stock["cases"][case]["file_sha256"]
        for rank in range(4):
            prefix = f"s0-r{rank}-qsa3-"
            if struct.unpack("<i", source(capture/case, hashes, prefix+"position", 4))[0] != length:
                raise ValueError("Target output reference starts at the wrong position")
            for _, field, size, _ in OUTPUT_FIELDS:
                records.extend(source(capture/case, hashes, prefix+"p0-"+field, size))
    path = build/"s2_target_output.ref"
    path.write_bytes(records)
    return str(path.resolve()), hashlib.sha256(records).hexdigest()


def output_references(config):
    raw = Path(config["target_output_file"]).read_bytes()
    total = 8 * sum(size for _, _, size, _ in OUTPUT_FIELDS)
    if len(raw) != total or hashlib.sha256(raw).hexdigest() != config["target_output_sha256"]:
        raise ValueError("Invalid target attention output reference")
    offset = 0
    view = memoryview(raw)
    for case in range(2):
        for rank in range(4):
            for tag, field, size, word in OUTPUT_FIELDS:
                descriptor = (case, config["ffn_length"], tag, rank, 1, size)
                yield descriptor, "target "+field, word, view[offset:offset+size]
                offset += size

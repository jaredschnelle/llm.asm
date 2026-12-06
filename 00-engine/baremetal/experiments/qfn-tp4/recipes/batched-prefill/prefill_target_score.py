"""Pack the rank split policy for the guest and stock target score partials for the host."""
import hashlib
import struct
from pathlib import Path

PARTIAL_BYTES = 4 * 24 * (256 + 2) * 4


def install(build, capture, stock, length, *, second=False):
    from target_sparse_references import read_target_scores
    from verify_mtp_full_scores import source

    policies = []
    records = bytearray()
    for case in ("rank-0", "rank-1"):
        ranks = bytearray()
        for rank in range(4):
            hashes=stock["cases"][case]["file_sha256"]
            def read(field,size):
                return source(capture/case,hashes,f"s{int(second)}-r{rank}-qsa3-{field}",size)
            position=length
            if second:
                width=1+int.from_bytes(source(capture/case,hashes,f"s0-r{rank}-accepted",4),"little")
                if width not in range(1,5) or (rank and width!=first_width):
                    raise ValueError("Ranks disagree on the accepted sparse score window")
                first_width=width
                position+=width
            if struct.unpack("<i",read("position",4))[0] != position:
                raise ValueError("Target score reference starts at the wrong position")
            splits, partial = read_target_scores(rank, read)
            ranks.extend(struct.pack("<4I", splits, 2048, rank * 512, 512))
            records.extend(partial)
        policies.append(ranks)
    if policies[0] != policies[1]:
        raise ValueError("Rank split policy changed between target prompts")
    policy="s2_next_score_policy.bin" if second else "s2_score_policy.bin"
    (build/policy).write_bytes(policies[0])
    path=build/("s2_next_score.ref" if second else "s2_target_score.ref")
    path.write_bytes(records)
    return str(path.resolve()), hashlib.sha256(records).hexdigest()


def references(config):
    yield from _score_references(config, "target_score", 159, "target causal score partials")


def next_score_references(config):
    yield from _score_references(config,"next_score",275,"second target causal score partials")


def draft_score_references(config):
    yield from _score_references(config, "accepted_score", 194, "four-row draft causal score partials")


def followup_score_references(config):
    yield from _score_references(config, "followup_score", 229, "one-row draft causal score partials", rows=1)


def _score_references(config, key, depth, label, rows=4):
    size = rows * (PARTIAL_BYTES // 4)
    raw = Path(config[key+"_file"]).read_bytes()
    if len(raw) != 8 * size or hashlib.sha256(raw).hexdigest() != config[key+"_sha256"]:
        raise ValueError(f"Invalid {label} reference")
    view = memoryview(raw)
    for case in range(2):
        for rank in range(4):
            start = (case * 4 + rank) * size
            descriptor = (case, config["ffn_length"], depth, rank, 1, size)
            yield descriptor, label, 4, view[start:start+size]


OUTPUT_FIELDS = ((160, "attention-output", 4*1536*2, 2), (161, "output-partial", 4*2560*4, 4))


def install_output(build, capture, stock, length, *, second=False):
    if second:
        return _install_output(build,capture,stock,length,"qsa3-position","qsa3-p0-","s2_next_output.ref",second=True)
    return _install_output(build,capture,stock,length,"qsa3-position","qsa3-p0-","s2_target_output.ref")


def install_draft_output(build, capture, stock, length):
    return _install_output(build,capture,stock,length,"p0-pos","p0-","ad_output.ref")


def install_followup_output(build,capture,stock,length):
    return _install_output(build,capture,stock,length,"p1-pos","p1-","nx_output.ref",rows=1)


def _install_output(build,capture,stock,length,position,prefix_field,filename,rows=4,*,second=False):
    from verify_mtp_full_scores import source

    records = bytearray()
    for case in ("rank-0", "rank-1"):
        hashes = stock["cases"][case]["file_sha256"]
        for rank in range(4):
            prefix = f"s{int(second)}-r{rank}-"
            expected = length
            if rows == 1 or second:
                accepted, = struct.unpack("<i", source(capture/case, hashes, f"s0-r{rank}-accepted", 4))
                if second and rank and first_accepted != accepted:
                    raise ValueError("Second-window attention ranks disagree on the accepted width")
                first_accepted = accepted
                if not 0 <= accepted < 4:
                    raise ValueError("Invalid opening acceptance for attention output")
                expected += accepted + 1
            if struct.unpack("<i", source(capture/case, hashes, prefix+position, 4))[0] != expected:
                raise ValueError("Attention output reference starts at the wrong position")
            for _, field, size, _ in OUTPUT_FIELDS:
                records.extend(source(capture/case, hashes, prefix+prefix_field+field, rows*(size//4)))
    path = build/filename
    path.write_bytes(records)
    return str(path.resolve()), hashlib.sha256(records).hexdigest()


def output_references(config):
    yield from _output_references(config,"target_output","target",160)


def next_output_references(config):
    yield from _output_references(config,"next_output","second target",276)


def draft_output_references(config):
    yield from _output_references(config,"accepted_output","four-row draft",195)


def followup_output_references(config):
    yield from _output_references(config,"followup_output","one-row draft",230,rows=1)


def _output_references(config,key,label,first,rows=4):
    raw = Path(config[key+"_file"]).read_bytes()
    total = 8 * rows * sum(size//4 for _, _, size, _ in OUTPUT_FIELDS)
    if len(raw) != total or hashlib.sha256(raw).hexdigest() != config[key+"_sha256"]:
        raise ValueError(f"Invalid {label} attention output reference")
    offset = 0
    view = memoryview(raw)
    for case in range(2):
        for rank in range(4):
            for tag, field, full_size, word in OUTPUT_FIELDS:
                size = rows * (full_size//4)
                descriptor = (case, config["ffn_length"], first+tag-160, rank, 1, size)
                yield descriptor, label+" "+field, word, view[offset:offset+size]
                offset += size


def install_draft_score(build, capture, stock, length, *, followup=False):
    from verify_mtp_full_scores import source

    rows = 1 if followup else 4
    stage = "nx" if followup else "ad"
    splits = []
    records = bytearray()
    for case in ("rank-0", "rank-1"):
        hashes = stock["cases"][case]["file_sha256"]
        for rank in range(4):
            prefix = f"s0-r{rank}-p{int(followup)}-"
            position, = struct.unpack("<i", source(capture/case, hashes, prefix+"pos", 4))
            first, last, count, *flags = struct.unpack("<7i", source(capture/case, hashes, prefix+"score-layout", 28))
            expected_position = length
            if followup:
                accepted, = struct.unpack("<i", source(capture/case, hashes, f"s0-r{rank}-accepted", 4))
                if not 0 <= accepted < 4:
                    raise ValueError("Invalid opening acceptance for the followup score")
                expected_position += accepted + 1
            if position != expected_position or (first, last) != (rank*6, (rank+1)*6):
                raise ValueError(f"Wrong draft score position or rank in {case}, rank {rank}")
            if not 1 <= count <= 8 or flags != [0, 0, 1, 0]:
                raise ValueError(f"Unsupported draft score kernel configuration in {case}, rank {rank}")
            splits.append(count)
            records.extend(source(capture/case, hashes, prefix+"softmax-part", rows*(PARTIAL_BYTES//4)))
    (build/f"{stage}_score_splits.bin").write_bytes(struct.pack("<8I", *splits))
    path = build/f"{stage}_score.ref"
    path.write_bytes(records)
    return str(path.resolve()), hashlib.sha256(records).hexdigest()

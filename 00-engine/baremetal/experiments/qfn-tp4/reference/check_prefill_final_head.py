"""Verify the observed prefill draft head using its actual input and the pinned W8 vocabulary shards."""
import hashlib
import struct

from verify_mtp_head import ACT, N, check_scores, cpu_scores, global_ids, local_pairs, shards


def verify_balanced_head(read,mixer,expected_token,media):
    pairs,gathered,outputs=[],[],[]
    common = None
    max_error = 0.0

    for rank,(weights, mapping) in enumerate(shards(media)):
        source = mixer(rank)
        if source != read(rank, "head-input", ACT) or (common is not None and common != source):
            raise ValueError(f"Head input differs from the replicated mixer result on rank {rank}")
        common = source
        if read(rank, "map", N*4) != mapping:
            raise ValueError(f"Unexpected balanced vocabulary map on rank {rank}")
        raw = read(rank, "logits", N*4)
        predicted = cpu_scores(weights,source)
        max_error = max(max_error,check_scores(predicted,raw))
        pair = read(rank, "pair", 8)
        cpu_winner = local_pairs(predicted.astype("<f4",copy=False).tobytes(),mapping)[4:]
        if local_pairs(raw,mapping) != pair or cpu_winner != pair[4:]:
            raise ValueError(f"Local draft head winner mismatch on rank {rank}")
        pairs.append(pair)
        gathered.append(read(rank, "gathered", 32))
        outputs.append(read(rank, "id", 4))
    if any(table != b"".join(pairs) for table in gathered):
        raise ValueError("Gathered draft winners differ across ranks")
    token, = struct.unpack("<i",global_ids(pairs))
    if any(struct.unpack("<i",out)[0] != token for out in outputs) or token != expected_token:
        raise ValueError("Draft prediction does not match the prefill handoff")
    return dict(token=token,rank_logits=N,compared_logits=4*N,max_cpu_logit_error=max_error,
                input_sha256=hashlib.sha256(common).hexdigest())


def validate(folder, carry, handoff, media):
    errors = sorted(folder.glob("*-error"))
    if errors:
        raise ValueError("; ".join(f"{p.name}: {p.read_text()}" for p in errors))
    hashes = {}
    def read(rank, field, size):
        name = f"r{rank}-{field}"
        raw = (folder/name).read_bytes()
        if len(raw) != size:
            raise ValueError(f"Invalid final head extent at {name}")
        hashes[name] = hashlib.sha256(raw).hexdigest()
        return raw

    def mixer(rank):
        residual = read(rank, "residual", 40960)
        if (hashlib.sha256(residual).hexdigest() != carry["row_sha256"] or
                read(rank, "carry", 40960) != residual):
            raise ValueError(f"Final mixer residual or carry differs on rank {rank}")
        return read(rank, "mixed", ACT)

    row=verify_balanced_head(read,mixer,handoff["proposals"][0],media)
    if set(hashes) != {f.name for f in folder.iterdir()}:
        raise ValueError("Unexpected final draft head capture files")
    return dict(**row,file_sha256=hashes)

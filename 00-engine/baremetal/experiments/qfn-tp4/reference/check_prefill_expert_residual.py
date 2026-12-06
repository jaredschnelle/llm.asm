"""Compare observed post-expert stock residuals with an independent four-rank replay."""
import hashlib

import numpy as np

from check_prefill_attention_residual import validate_collectives
from check_prefill_expert_partials import H, SAMPLE


def checked_file(folder, receipt, name):
    data = (folder / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != receipt["file_sha256"].get(name):
        raise ValueError(f"Changed producer capture {name}")
    return data


def validate(folder, expert_folder, expert, ffn_folder, ffn, length, reducer, scratch):
    partials, inputs = {}, {}
    for part in expert["partitions"]:
        rank, pos, rows = (part[key] for key in ("rank", "position", "rows"))
        prefix = f"r{rank}-p{pos}-"
        tokens = np.frombuffer(checked_file(expert_folder, expert, prefix+"tokens"), "<i4")
        samples = np.frombuffer(checked_file(expert_folder, expert, prefix+"samples"), SAMPLE)
        if len(tokens) != part["sampled_rows"] or len(tokens) != len(samples):
            raise ValueError(f"Invalid expert sample count at {prefix}")
        for token, sample in zip(tokens, samples, strict=True):
            key = rank, int(token)
            if key in partials or not pos <= token < pos + rows:
                raise ValueError(f"Invalid expert token at {prefix}")
            partials[key] = sample["partial"].tobytes()

    for tile in ffn["tiles"]:
        rank = tile["rank"]
        prefix = f"r{rank}-p{tile['unit_position']}-"
        before, inject = (checked_file(ffn_folder, ffn, prefix+name) for name in ("input", "inj"))
        if len(before) != 2*4*H*4 or len(inject) != 2*4*4:
            raise ValueError(f"Invalid FFN capture extents at {prefix}")
        for i, token in enumerate((tile["first"], tile["last"])):
            pair = before[i*16*H:(i+1)*16*H], inject[i*16:(i+1)*16]
            if inputs.setdefault((rank,token), pair) != pair:
                raise ValueError(f"Conflicting FFN producer at {prefix}")

    def check_partials(rank, pos, rows, values, indices):
        for token, index in indices.items():
            if partials.get((rank, token)) != values[index]:
                raise ValueError(f"Expert partial mismatch or missing producer at rank {rank}, token {token}")
        return len(indices)

    def check_input(rank, token, before, injection):
        if inputs.get((rank, token)) != (before, injection):
            raise ValueError(f"FFN residual or injection mismatch at rank {rank}, token {token}")

    result = validate_collectives(folder,length,reducer,scratch,check_partials,check_input)
    for unit in result["units"]:
        unit["expert_partial_checks"] = unit.pop("projection_endpoint_checks")
    return result

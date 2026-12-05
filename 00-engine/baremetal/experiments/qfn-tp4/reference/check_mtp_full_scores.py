"""Exercise full-prompt replay inputs without reserving a compute GPU."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

from check_mtp_step_trace import write_case
from trace_mtp_steps import FIRST, PROMPT, validate
from verify_mtp_full_scores import PLANES, local_cache, phases, poison_future, weights_for
from verify_sparse_attention import plan


def striped_cache():
    # Repeated periods, a nonzero ownership start, and distinct bytes in every plane.
    layout = [8, 2, 2, 0]
    high = PROMPT + 8
    positions = [p for p in range(high) if (p % 8) in (2, 3)]

    def row(p, plane, width):
        return hashlib.sha256(struct.pack("<2i", p, plane)).digest()[:width] * (width // 32 or 1)

    planes = [[row(p, i, width) for p in positions] for i, (_, width) in enumerate(PLANES)]
    prefix = {name: b"".join(raw for p, raw in zip(positions, plane) if p < PROMPT)
              for (name, _), plane in zip(PLANES, planes)}
    overlay = b"".join(b"".join(cell) for p, cell in zip(positions, zip(*planes)) if p >= FIRST)
    cache, actual = local_cache(prefix, overlay, layout, high)
    assert actual == positions and cache == b"".join(b"".join(plane) for plane in planes)
    for cutoff in (FIRST-1, PROMPT, high-2, high):
        expected = b"".join(raw if p <= cutoff else bytes([255])*len(raw)
                            for plane in planes for p, raw in zip(positions, plane))
        assert poison_future(cache, positions, cutoff) == expected
    broken = bytes([overlay[0] ^ 1]) + overlay[1:]
    try:
        local_cache(prefix, broken, layout, high)
    except ValueError:
        pass
    else:
        raise AssertionError("Changed prompt overlap accepted")
    raw = bytes(plan(2, layout[:3]))
    assert struct.unpack_from("<3i", raw, 88) == tuple(layout[:3])
    return len(positions)


def check(reference, weights):
    receipts = {}
    for case in ("rank-0", "rank-1"):
        ids = list(struct.unpack("<512i", (reference / (case+"-output.i32")).read_bytes()))
        prompt = list(map(int, (reference / (case+".ids")).read_text().strip().split(",")))
        log = "generated: "+" ".join(map(str, ids[:9]))+"\n"
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            write_case(folder, ids, prompt)
            # Distinguish senders, call indices, row offsets and local head offsets.
            for f in folder.glob("*-prepared-q-*"):
                step, rank, call = (int(piece[1:]) for piece in f.name.split("-")[:3])
                t = int(f.name.rsplit("-", 1)[1])
                f.write_bytes(struct.pack("<f", 1+1000*step+100*rank+10*call+t)*1536)
            receipt = validate(folder, log, ids, prompt, require_history=True, require_partials=True)
            calls = list(phases(folder, receipt))
            assert [(p,m) for _,p,m,_ in calls] == [(1094,4),(1096,1),(1097,1),(1096,4),(1099,1),(1100,1)]
            for name, pos, m, ranks in calls:
                step, call = (int(piece[1:]) for piece in name.split("-"))
                assert len(ranks) == 4 and ranks[3]["positions"] == []
                assert ranks[3]["cache"] == bytes([255])*1040
                for rank, entry in enumerate(ranks):
                    for t in range(m):
                        local = struct.pack("<f", 1+1000*step+100*rank+10*call+t)*1536
                        before = 6144*rank
                        expected = bytes([255])*before + local + bytes([255])*(28*1024-before-6144)
                        assert entry["owners"][t*6144:(t+1)*6144] == local
                        assert entry["query"][t*28*1024:(t+1)*28*1024] == expected
            target = folder/"s0-r0-p0-score-layout"
            raw = target.read_bytes()
            target.write_bytes(raw[:8]+bytes(4)+raw[12:])
            for rehash in (False, True):
                if rehash:
                    receipt["file_sha256"][target.name] = hashlib.sha256(target.read_bytes()).hexdigest()
                try:
                    list(phases(folder, receipt))
                except ValueError:
                    pass
                else:
                    raise AssertionError("Invalid hash or split count accepted")
            # Revalidate both preceding trace formats from independent file sets.
            counts = []
            for patterns in (("*-score-layout","*-softmax-part"),
                             ("*-prefix-*","*-qkv-projection","*-attention-output","*-output-partial","*-prepared-q-*")):
                for pattern in patterns:
                    for path in folder.glob(pattern):
                        path.unlink()
                counts.append(len(validate(folder, log, ids, prompt)["file_sha256"]))
            assert counts == [596,456]
            receipts[case] = dict(calls=len(calls), ranks_per_call=4, causal_rows=sum(m*4 for _,_,m,_ in calls),
                                  legacy_files=counts)
    return dict(execution="directed CPU input reconstruction", cases=receipts,
                irregular_stripe_rows=striped_cache(), projection_weight_bytes=sum(map(len,weights_for(weights))),
                physical_stock_replay="pending")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("weights", type=Path)
    args = p.parse_args()
    print(json.dumps(check(args.reference,args.weights),indent=2))

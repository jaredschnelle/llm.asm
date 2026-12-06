"""Exercise the stock interposer with a queued CPU collective and independent producer rows."""
import hashlib
import subprocess

import numpy as np

from check_prefill_attention_residual import endpoints
from check_prefill_expert_partials import H, SAMPLE
from check_prefill_expert_residual import validate


def check(driver, root, reducer):
    results = {}
    for length in (64, 1094):
        cut = 32 if length == 64 else 1024
        folder = root / f"expert-residual-{length}"
        subprocess.run([driver, "--expert-residual", folder, str(length), "ok"], check=True)
        producers = root / f"producers-{length}"
        producers.mkdir()
        expert = dict(file_sha256={}, partitions=[])
        ffn = dict(file_sha256={}, tiles=[])

        def save(name, data, receipt):
            (producers / name).write_bytes(data)
            receipt["file_sha256"][name] = hashlib.sha256(data).hexdigest()

        units = ((0, cut, False), (cut, length-cut, True))
        tokens = sorted({t for pos,rows,owned in units for rank in range(4)
                         for t in endpoints(pos,rows,rank,owned)})
        for rank in range(4):
            samples = np.zeros(len(tokens), SAMPLE)
            for i, token in enumerate(tokens):
                samples["partial"][i] = token % 16 + rank
            prefix = f"r{rank}-p0-"
            save(prefix+"samples", samples.tobytes(), expert)
            save(prefix+"tokens", np.asarray(tokens, "<i4").tobytes(), expert)
            expert["partitions"].append(dict(rank=rank, position=0, rows=length, sampled_rows=len(tokens)))
            for pos, rows, owned in units:
                prefix = f"r{rank}-p{pos}-"
                first,last = endpoints(pos,rows,rank,owned)
                data = np.repeat(np.array([first%31,last%31], "<f4"), 4*H)
                save(prefix+"input", data.tobytes(), ffn)
                save(prefix+"inj", np.full(8, 2, "<f4").tobytes(), ffn)
                ffn["tiles"].append(dict(rank=rank, unit_position=pos, first=first, last=last))

        def replay():
            return validate(folder, producers, expert, producers, ffn, length, reducer, root)

        report = replay()
        counts = [unit["expert_partial_checks"] for unit in report["units"]]
        assert counts == [8,32]
        results[str(length)] = dict(rank_partial_rows=sum(counts),
                                    residual_words=sum(u["residual_words"] for u in report["units"]))
        if length == 64:
            corruptions = (("partials", "Expert partial mismatch"), ("before", "FFN residual"),
                           ("inject", "FFN residual"), ("after", "Residual mismatch"))
            for suffix, reason in corruptions:
                path = folder / f"r2-p{cut}-{suffix}"
                original = path.read_bytes()
                try:
                    path.write_bytes(original[:-4]+np.float32(1234).tobytes())
                    try:
                        replay()
                    except ValueError as e:
                        if reason not in str(e):
                            raise
                    else:
                        raise AssertionError(f"Accepted corrupt {suffix}")
                finally:
                    path.write_bytes(original)
    faults = ("wrong-injection","wrong-partial","unfinished","declined","copy-error","unavailable-storage")
    for fault in faults:
        folder = root / f"expert-residual-{fault}"
        subprocess.run([driver, "--expert-residual", folder, "64", fault], check=True)
        assert len(list(folder.glob("*-error"))) == 4
    return dict(lengths=results, corrupt_receipts=4, observer_faults=list(faults))

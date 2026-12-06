"""Compare Chevron's captured short-row FFN mixer with an FP64 CPU replay."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from check_prefill_chain_ffn import validate
from check_prefill_expert_residual import checked_file
from pack_hyper import H, LOW, ROWS, RW, STREAMS
from verify_mtp_router import bf16, unpack_w8_tiles


def unpack_mixer(bundle):
    # Offsets and scale formats follow pack_hyper.pack_block for mtp-mlp.
    if hashlib.sha256(bundle).hexdigest() != "8aabf5563d8540f3c1dac6e0a48d0186fcce1cba6bbc1a7631dbf745696ae569":
        raise ValueError("Expected the stock draft FFN mixer weights")
    norm = bf16(bundle[:20480]).reshape(STREAMS, H).astype(np.float64)
    q, scales = unpack_w8_tiles(bundle[20480:3461120], bundle[3461120:3514880], RW)
    down = (q * scales.astype(np.float64)[:, :, None]).reshape(ROWS, RW)
    # Up tiles interleave four residual streams per output feature and use FP16 scales.
    q = np.frombuffer(bundle[3514880:6791680], "i1").reshape(RW//16, LOW//32, 8, 4, 2, 2, 2, 2)
    q = q.transpose(0, 6, 2, 1, 4, 5, 3, 7).reshape(RW, LOW//64, 64)
    scales = np.frombuffer(bundle[6791680:], "<f2").reshape(RW//16, LOW//64, 16)
    scales = scales.transpose(0, 2, 1).reshape(RW, LOW//64).astype(np.float64)
    return norm, down, (q * scales[:, :, None]).reshape(RW, LOW)


def sigmoid(values):
    return 1 / (1 + np.exp(-values))


def replay(capture, weights):
    manifest = json.loads((capture/"manifest.json").read_bytes())
    norm, down, up = unpack_mixer(weights.read_bytes())
    col = np.arange(H)
    xh_order = (col & ~63) | (col & 1) | ((col >> 2) & 14) | ((col & 6) << 3)
    reports = []
    for case in ("rank-0", "rank-1"):
        state = manifest["cases"][case]
        source = state["prefill_chain_ffn"]
        folder = capture/(case+"-prefill-chain-ffn")
        if validate(folder, capture/(case+"-prefill-chain-residual"), state["prefill_chain_residual"]) != source:
            raise ValueError(f"FFN capture changed for {case}")
        for pos in source["positions"]:
            def replicas(field):
                copies = [checked_file(folder, source, f"r{rank}-p{pos}-{field}") for rank in range(4)]
                if any(raw != copies[0] for raw in copies[1:]):
                    raise ValueError(f"Rank disagreement for {case} position {pos}, {field}")
                return copies[0]

            residual = np.frombuffer(replicas("residual"), "<f4").reshape(STREAMS, H).astype(np.float64)
            inv_rms = 1 / np.sqrt(np.mean(residual**2, axis=1) + 1e-6)
            inputs = residual.astype("<f2").astype(np.float64) * inv_rms[:, None]
            z = (down @ inputs.ravel()) / STREAMS
            hidden = (z[:LOW] * sigmoid(z[:LOW])).astype("<f2").astype(np.float64)
            gates = sigmoid((up @ hidden).reshape(H, STREAMS))
            mixed = ((gates.T * residual * inv_rms[:, None] * (1 + norm)).sum(axis=0) / STREAMS)
            injection = 2 * sigmoid(z[LOW:LOW+STREAMS])

            x_ref = np.frombuffer(replicas("x"), "<u2")
            xh_ref = np.frombuffer(replicas("xh"), "<f2")[xh_order]
            injection_ref = np.frombuffer(replicas("injection"), "<f4")
            bits = mixed.astype("<f4").view("<u4")
            x = ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype("<u2")
            xh = (np.clip(mixed, -2047, 2047) / 16).astype("<f2")
            if not all(np.isfinite(a).all() for a in (mixed, injection, injection_ref, xh_ref, bf16(x_ref.tobytes()))):
                raise ValueError(f"Nonfinite output for {case} position {pos}")
            # Ordered integer encodings also give the right distance across signed zero.
            def ordered(words):
                magnitude = words & 0x7fff
                return np.where(words & 0x8000, -magnitude.astype(np.int32), magnitude)
            ulps = np.abs(ordered(xh.view("<u2")) - ordered(xh_ref.view("<u2")))
            reports.append(dict(prompt=case, position=pos, gate_values=STREAMS,
                                injection_max_abs=float(np.max(np.abs(injection - injection_ref))),
                                bf16_values=H, bf16_exact=int(np.sum(x == x_ref)),
                                fp16_values=H, fp16_exact=int(np.sum(xh.view("<u2") == xh_ref.view("<u2"))),
                                fp16_max_ulp=int(ulps.max())))
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("weights", type=Path)
    args = parser.parse_args()
    print(json.dumps(replay(args.capture, args.weights), indent=2))

"""Compare Chevron's captured short-row FFN or final mixer with an FP64 CPU replay."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from check_prefill_chain_ffn import validate as validate_ffn
from check_prefill_chain_final_mixer import validate as validate_final
from verify_mtp_final import DRAFT_SHA
from check_prefill_expert_residual import checked_file
from pack_hyper import H, LOW, ROWS, RW, STREAMS
from verify_mtp_router import bf16, unpack_w8_tiles


def unpack_mixer(bundle, *, final=False):
    # Offsets and scale formats follow pack_hyper.pack_block for mtp-mlp.
    expected = DRAFT_SHA if final else "8aabf5563d8540f3c1dac6e0a48d0186fcce1cba6bbc1a7631dbf745696ae569"
    if hashlib.sha256(bundle).hexdigest() != expected:
        raise ValueError("Unexpected stock draft mixer weights")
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


def captured_rows(capture, manifest, final):
    stage, parent, validate = (("final-mixer", "carry", validate_final) if final else ("ffn", "residual", validate_ffn))
    for case in ("rank-0", "rank-1"):
        state = manifest["cases"][case]
        source = state["prefill_chain_"+stage.replace("-", "_")]
        folder = capture/(case+"-prefill-chain-"+stage)
        if validate(folder, capture/(case+"-prefill-chain-"+parent), state["prefill_chain_"+parent]) != source:
            raise ValueError(f"{stage} capture changed for {case}")
        for pos in source["positions"]:
            def replicas(field):
                copies = [checked_file(folder, source, f"r{rank}-p{pos}-{field}") for rank in range(4)]
                if any(raw != copies[0] for raw in copies[1:]):
                    raise ValueError(f"Rank disagreement for {case} position {pos}, {field}")
                return copies[0]

            fields = ("residual","x","xh") if final else ("residual","x","xh","injection")
            yield case,pos,None,{field:replicas(field) for field in fields}


def accepted_rows(capture, manifest):
    from verify_mtp_full_scores import source

    # All four ranks carry the same four rows after the attention all-reduce.
    lengths = {"residual":STREAMS*H*4,"inject":STREAMS*4,"x":H*2,"xh":H*2}
    for case in ("rank-0","rank-1"):
        state = manifest["cases"][case]
        folder = capture/case
        hashes = state["file_sha256"]
        pos = state["steps"][0]["draft_positions"][0]
        def replicas(field, size):
            values = [source(folder,hashes,f"s0-r{rank}-p0-{field}",size) for rank in range(4)]
            if any(raw != values[0] for raw in values[1:]):
                raise ValueError(f"Rank disagreement for {case} position {pos}, {field}")
            return values[0]
        if int.from_bytes(replicas("pos",4),"little",signed=True) != pos:
            raise ValueError(f"Wrong four-row opening position for {case}")
        data = {field:replicas("ffn-"+field,4*width) for field,width in lengths.items()}
        for row in range(4):
            fields = {"injection" if field=="inject" else field: data[field][row*width:(row+1)*width]
                      for field,width in lengths.items()}
            yield case,pos,row,fields


def replay(capture, weights, *, final=False, accepted=False):
    if final and accepted:
        raise ValueError("The four-row opening uses the draft FFN mixer")
    manifest = json.loads((capture/"manifest.json").read_bytes())
    norm, down, up = unpack_mixer(weights.read_bytes(), final=final)
    col = np.arange(H)
    xh_order = (col & ~63) | (col & 1) | ((col >> 2) & 14) | ((col & 6) << 3)
    rows = accepted_rows(capture,manifest) if accepted else captured_rows(capture,manifest,final)
    reports = []
    for case,pos,row,fields in rows:
        residual = np.frombuffer(fields["residual"], "<f4").reshape(STREAMS, H).astype(np.float64)
        inv_rms = 1 / np.sqrt(np.mean(residual**2, axis=1) + 1e-6)
        inputs = residual.astype("<f2").astype(np.float64) * inv_rms[:, None]
        z = (down @ inputs.ravel()) / STREAMS
        hidden = (z[:LOW] * sigmoid(z[:LOW])).astype("<f2").astype(np.float64)
        gates = sigmoid((up @ hidden).reshape(H, STREAMS))
        mixed = ((gates.T * residual * inv_rms[:, None] * (1 + norm)).sum(axis=0) / STREAMS)

        x_ref = np.frombuffer(fields["x"], "<u2")
        xh_ref = np.frombuffer(fields["xh"], "<f2")[xh_order]
        bits = mixed.astype("<f4").view("<u4")
        x = ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype("<u2")
        xh = (np.clip(mixed, -2047, 2047) / 16).astype("<f2")
        if not all(np.isfinite(a).all() for a in (mixed, xh_ref, bf16(x_ref.tobytes()))):
            raise ValueError(f"Nonfinite output for {case} position {pos}")
        # Ordered integer encodings also give the right distance across signed zero.
        def ordered(words):
            magnitude = words & 0x7fff
            return np.where(words & 0x8000, -magnitude.astype(np.int32), magnitude)
        ulps = np.abs(ordered(xh.view("<u2")) - ordered(xh_ref.view("<u2")))
        gate_report = {}
        if not final:
            injection = 2 * sigmoid(z[LOW:LOW+STREAMS])
            injection_ref = np.frombuffer(fields["injection"], "<f4")
            if not np.isfinite(injection).all() or not np.isfinite(injection_ref).all():
                raise ValueError(f"Nonfinite injection for {case} position {pos}")
            gate_report = dict(gate_values=STREAMS, injection_max_abs=float(np.max(np.abs(injection - injection_ref))))
        report = dict(prompt=case, position=pos, **gate_report,
                            bf16_values=H, bf16_exact=int(np.sum(x == x_ref)),
                            fp16_values=H, fp16_exact=int(np.sum(xh.view("<u2") == xh_ref.view("<u2"))),
                            fp16_max_ulp=int(ulps.max()))
        if row is not None:
            report.update(row=row, bf16_max_ulp=int(np.abs(ordered(x)-ordered(x_ref)).max()))
        reports.append(report)
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("weights", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--accepted", action="store_true", help="replay the four-row FFN mixer after draft acceptance")
    mode.add_argument("--final", action="store_true", help="replay the chained draft final mixer")
    args = parser.parse_args()
    print(json.dumps(replay(args.capture, args.weights, final=args.final, accepted=args.accepted), indent=2))

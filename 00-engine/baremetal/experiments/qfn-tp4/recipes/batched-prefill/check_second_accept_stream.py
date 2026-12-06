"""Compare two consecutive acceptance records with the stock kernel and archived output."""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

from prefill_target_trunk import accept_references, next_window_references, references
from verify_mtp_accept import host_kernel_lib


def check(image, stock_source, archive):
    cfg = json.loads((image / "reload/verification.json").read_bytes())["projection_samples"]
    length = cfg["ffn_length"]
    second_windows = [struct.unpack("<6i", row) for key, _, _, row in next_window_references(cfg)
                      if key[2:4] == (256, 0)]
    windows = [cfg["opening_windows"], second_windows]
    targets, records = [], []
    for second in (False, True):
        targets.append({(k[0], k[3]): struct.unpack("<4i", buf)
                        for k, _, _, buf in references(cfg, second=second) if k[2] == (282 if second else 177)})
        records.append({(k[0], k[3]): bytes(buf) for k, _, _, buf in accept_references(cfg, second=second)})
    pins = json.loads((archive / "november-reference.json").read_bytes())["cases"]
    results = []
    with TemporaryDirectory() as temp:
        stock = host_kernel_lib(stock_source, Path(temp))
        for case in range(2):
            name = f"rank-{case}"
            output = (archive / f"{name}-output.i32").read_bytes()
            assert len(output) == 512 * 4
            assert hashlib.sha256(output).hexdigest() == pins[name]["output_sha256"]
            for rank in range(4):
                seed = windows[0][case][2]
                reply = [seed]
                history = tuple(windows[0][case][:2])
                pos, advance = length, 0
                for opening in range(2):
                    window = windows[opening][case]
                    assert tuple(window[:2]) == history and window[2] == reply[-1]
                    state = (ct.c_int32 * 16)(*window[2:], pos, advance, -1, -1, *history,
                                               *([-1] * 5), 0x7ac0ffee)
                    ids = (ct.c_int32 * 4)(*targets[opening][case, rank])
                    def region(word):
                        return ct.cast(ct.byref(state, 4 * word), ct.POINTER(ct.c_int32))
                    stock.k_accept(region(0), ids, 3, region(4), region(6), region(7), region(8), region(10))
                    assert struct.pack("<12i", *state[4:]) == records[opening][case, rank]
                    pos, advance = state[4:6]
                    assert advance == state[10] == state[7] + 1 and 1 <= advance <= 4
                    history = tuple(state[8:10])
                    reply.extend(state[11:11 + advance])
                    assert pos == length + len(reply) - 1
                    assert struct.pack(f"<{len(reply)}i", *reply) == output[:4 * len(reply)]
                if rank == 0:
                    results.append(dict(case=case, positions_consumed=pos-length, next_position=pos,
                                        emitted_including_prefill=reply, archive_sha256=hashlib.sha256(output).hexdigest()))
    return dict(cases=results, rank_records_checked=16, guest_execution=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("image", "stock_source", "archive"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.image, args.stock_source, args.archive), indent=2))

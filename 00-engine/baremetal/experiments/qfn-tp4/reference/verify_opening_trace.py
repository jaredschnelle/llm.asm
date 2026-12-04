"""Verify the diagnostic build against the stock four-token run on all 48 layers."""
import argparse
import hashlib
from pathlib import Path


def verify(original, traced, ple):
    stock = original.read_bytes()
    if len(stock) != 48*4*10240*4 or (traced/"opening.f32").read_bytes() != stock:
        raise ValueError("the diagnostic run changed a layer output")
    expected = ple.read_bytes()
    if len(expected) != 4*10240*4:
        raise ValueError("invalid PLE residual shape")
    for rank in range(4):
        if (traced/f"trace/L01-r{rank}-after-ple.bin").read_bytes() != expected:
            raise ValueError(f"layer 1 PLE differs on rank {rank}")
    print("All 48 layers match the stock CLI on four opening tokens.")
    print("Layer 1 PLE matches all 40,960 reference words on all four GPUs.")
    print("Opening residual SHA-256", hashlib.sha256(stock).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock_dump", type=Path)
    parser.add_argument("diagnostic_run", type=Path)
    parser.add_argument("ple_residual", type=Path)
    args = parser.parse_args()
    verify(args.stock_dump, args.diagnostic_run, args.ple_residual)

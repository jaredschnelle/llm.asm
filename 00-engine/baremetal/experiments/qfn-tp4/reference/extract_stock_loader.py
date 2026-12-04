"""Reuse the installed Chevron loader's scalar host loops in the independent CUDA comparison."""
from pathlib import Path
import hashlib
import sys

source=Path(sys.argv[1]).read_text()
start=source.index("            const bf16* nw = B(st, pre + \"hc_norm.weight\");")
stop=source.index("            w.uq = (uint4*)dalloc(qb.size());",start)
body=source[start:stop]
line="            w.fd = load_w8(HCD_ROWS, RW, {{dh.data(), RW, HCD_ROWS, RW, 0, 0}}, this, A, st_);"
if body.count(line)!=1: raise ValueError("Fused loader changed")
Path(sys.argv[2]).write_text(body.replace(line,"            verify_down(dh);"))
print("Pinned host arithmetic SHA256",hashlib.sha256(body.encode()).hexdigest())

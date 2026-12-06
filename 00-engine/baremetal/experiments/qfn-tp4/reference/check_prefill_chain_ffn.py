"""Check the row consumed by each stock draft MoE against its validated residual."""
import hashlib
import numpy as np

from check_prefill_expert_residual import checked_file
from verify_mtp_final import check_precisions


def validate(folder,residual_folder,residual):
    rows=[(r["position"],r["rank"]) for r in residual["rows"]]
    if len(rows)!=8 or rows!=[(p,r) for p in (rows[0][0],rows[0][0]+1) for r in range(4)]:
        raise ValueError("Incomplete chained residual producers")
    positions=[rows[0][0],rows[4][0]]
    hashes={}
    for pos in positions:
        replicas={}
        for rank in range(4):
            prefix=f"r{rank}-p{pos}-"
            def read(field,size):
                path=folder/(prefix+field)
                raw=path.read_bytes()
                if len(raw)!=size or raw!=replicas.setdefault(field,raw):
                    raise ValueError(f"Wrong size or rank disagreement at {path.name}")
                hashes[path.name]=hashlib.sha256(raw).hexdigest()
                return raw
            if read("residual",40960)!=checked_file(residual_folder,residual,prefix+"after"):
                raise ValueError(f"Wrong chained FFN input at {prefix}")
            if not np.isfinite(np.frombuffer(read("injection",16),"<f4")).all():
                raise ValueError(f"Nonfinite chained FFN injection at {prefix}")
            check_precisions(read("x",5120),read("xh",5120))
    if set(hashes)!={p.name for p in folder.iterdir()}:
        raise ValueError("Unexpected chained FFN observation")
    return dict(positions=positions,rank_rows=len(rows),file_sha256=hashes)

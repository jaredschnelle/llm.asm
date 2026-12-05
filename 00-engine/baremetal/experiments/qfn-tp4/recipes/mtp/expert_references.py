"""Bind draft expert comparisons to the stock router, residual, and kernel variants."""
import json
from pathlib import Path

from cache_references import sha


def pack_experts(build, receipt, router, residual):
    here=Path(__file__).parent
    pins=json.loads((here/"expert-check.json").read_bytes())["kernels"]
    for name in ("experts_gu.sass","decode_dn32.sass"):
        if sha((build/name).read_bytes())!=pins[name]["sha256"]:
            raise ValueError(f"Unexpected draft expert kernel {name}")
    entries=["align 8, db 0","me_refs:"]
    if receipt is None:
        (build/"me_refs.inc").write_text("\n".join(entries+["    times 16 dq 0"])+"\n")
        return dict(hardware_references=False)
    meta=json.loads(receipt.read_bytes())
    routes=json.loads(router.read_bytes())["jobs_per_rank"]
    job_path=router.parent/"jobs/jobs.json"
    jobs=json.loads(job_path.read_bytes())
    extent=json.loads((here/"router-check.json").read_bytes())["compact_media"]["draft_expert_extent_sha256"]
    if (meta["kernels"]!=pins or meta["kernel_variant"]!="DN32" or meta["matched_ordered_general_kernel"] is not True
            or meta["router_receipt_sha256"]!=sha(router.read_bytes()) or meta["residual_receipt_sha256"]!=sha(residual.read_bytes())
            or meta["job_receipt_sha256"]!=sha(job_path.read_bytes()) or meta["draft_expert_extent_sha256"]!=extent
            or jobs["router_receipt_sha256"]!=sha(router.read_bytes()) or jobs["expert_extent_sha256"]!=extent
            or jobs["jobs_per_rank"]!=routes or [c["rank"] for c in meta["archived_four_rank_controls"]]!=list(range(4))):
        raise ValueError("Unmatched draft expert capture")
    fields=set()
    bodies=[]
    for m in range(1,5):
        for rank in range(4):
            n=routes[str(m)][rank]
            if n!=meta["jobs_per_case"][f"{m}-{rank}"] or not 1<=n<=2*(10*m+1):
                raise ValueError("Expert job count differs from the router")
            label=f"me_ref_{m}_{rank}"
            entries.append(f"    dd {label}-me_refs,{n}")
            body=bytearray()
            for tag,size in (("act.f16",n*m*128*2),("down.f32",m*2560*4),("down-eight.f32",m*2560*4)):
                key=f"rows-{m}/rank-{rank}-{tag}"
                raw=(receipt.parent/key).read_bytes()
                if len(raw)!=size or sha(raw)!=meta["output_sha256"][key]:
                    raise ValueError(f"Invalid draft expert output {key}")
                fields.add(key)
                if tag!="down-eight.f32":
                    body.extend(raw)
            (build/(label+".bin")).write_bytes(body)
            bodies.append(f'{label}: incbin "build/{label}.bin"')
    if fields!=set(meta["output_sha256"]):
        raise ValueError("Unexpected draft expert output fields")
    (build/"me_refs.inc").write_text("\n".join(entries+bodies)+"\n")
    return dict(hardware_references=True,checked_fields=len(fields),receipt_sha256=sha(receipt.read_bytes()))

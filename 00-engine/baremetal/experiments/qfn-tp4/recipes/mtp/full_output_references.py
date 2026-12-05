"""Prepare the post-expert residual, selected carry, mixer and distributed draft-head references."""
import hashlib
import json
import struct
from pathlib import Path
from tempfile import TemporaryDirectory

from draft_head_references import CARRY_SHA256, verify_head_kernels
from verify_mtp_full_residual import compile_reducer,replay_case
from verify_mtp_full_scores import source
from verify_mtp_head import global_ids


def emit_output(build,calls):
    table=bytearray();payload=bytearray()
    for rows,selected,total,final,carry,x,xh,pairs,ids in calls:
        if not 0<=selected<rows or rows not in (1,4) or len(pairs)!=4:
            raise ValueError("Invalid draft output geometry")
        if final[selected*40960:(selected+1)*40960]!=carry or global_ids(pairs)!=ids:
            raise ValueError("Selected carry or distributed draft IDs differ")
        table.extend(struct.pack("<I",selected))
        for raw,n in zip((total,final,carry,x,xh,*pairs,ids),
                         (rows*10240,rows*40960,40960,rows*5120,rows*5120,*([rows*8]*4),rows*4),strict=True):
            if len(raw)!=n:raise ValueError("Unexpected draft output field size")
            table.extend(struct.pack("<I",len(payload)));payload.extend(raw)
    if len(table)!=12*44:raise ValueError("Expected twelve draft output calls")
    (build/"md_output_calls.bin").write_bytes(table);(build/"md_output_blob.bin").write_bytes(payload)
    return dict(calls=12,selected_rows=[v[1] for v in calls],table_sha256=hashlib.sha256(table).hexdigest(),
                payload_sha256=hashlib.sha256(payload).hexdigest(),payload_bytes=len(payload))


def pack_output(build,trace,cases,receipt=None):
    verify_head_kernels(build)
    if hashlib.sha256((build/"mx_copy.sass").read_bytes()).hexdigest()!=CARRY_SHA256:
        raise ValueError("Unexpected stock draft carry kernel")
    replay=json.loads(receipt.read_bytes()) if receipt is not None else None
    calls=[]
    with TemporaryDirectory() as temp:
        root=Path(temp);reducer=compile_reducer(root)
        for case in ("rank-0","rank-1"):
            meta=cases[case];folder=trace/case;dest=root/case;dest.mkdir()
            if not meta.get("output_fields"):raise ValueError("Missing matched draft outputs")
            results=replay_case(folder,meta,reducer,dest)
            for result in results:
                step=result["step"];j=result["call"];m=result["rows"]
                def read(rank,name,n):
                    return source(folder,meta["file_sha256"],f"s{step}-r{rank}-p{j}-{name}",n)
                def common(name,n):
                    data=read(0,name,n)
                    if any(read(r,name,n)!=data for r in range(1,4)):raise ValueError("Rank disagreement for "+name)
                    return data
                sel=meta["steps"][step]["accepted"] if j==0 else 0
                if j==0:
                    for rank in range(4):
                        raw=source(folder,meta["file_sha256"],f"s{step}-r{rank}-accepted",4)
                        if struct.unpack("<i",raw)!=(sel,):raise ValueError("Acceptance observation differs from receipt")
                if replay is not None:
                    observed=replay["cases"][case][3*step+j]
                    for kind in ("step","call","rows","position","expert_sum_sha256","final_residual_sha256"):
                        if result[kind]!=observed[kind]:raise ValueError("Mismatched post-expert replay "+kind)
                total=(dest/f"s{step}-p{j}-experts/sum.f32").read_bytes()
                calls.append((m,sel,total,common("final",40960*m),common("carry",40960),common("head-x",5120*m),
                              common("head-xh",5120*m),[read(r,"head-pair",8*m) for r in range(4)],common("ids",4*m)))
    return emit_output(build,calls)

"""Bind the twelve draft FFN calls to the four-rank trace and numerical replay."""
import hashlib
import json
import struct

from score_references import verify_residual_kernels
from verify_mtp_full_scores import source


FIELDS=(("combined",40960),("attention-inject",16),("attention-sum",10240),
        ("ffn-residual",40960),("ffn-inject",16),("ffn-x",5120),("ffn-xh",5120))


def pack_full_residual(build,folder,cases,trace_hash=None,receipt=None):
    verify_residual_kernels(build)
    replay=None
    if receipt is not None:
        raw=receipt.read_bytes()
        replay=json.loads(raw)
        if (replay["trace_sha256"]!=trace_hash or replay["stock_ffn_mixer"]!="CUDA on 8c4c" or
                set(replay["cases"])!={"rank-0","rank-1"}):
            raise ValueError("Unmatched stock FFN mixer replay")
    table=bytearray()
    payload=bytearray()
    for case in ("rank-0","rank-1"):
        meta=cases[case]
        if not meta.get("ffn_fields") or len(meta["steps"])!=2:
            raise ValueError("Missing FFN trace inputs")
        calls=replay["cases"][case] if replay else None
        if calls is not None and len(calls)!=6:
            raise ValueError("Incomplete residual replay")
        for step,state in enumerate(meta["steps"]):
            for j,(pos,m) in enumerate(zip(state["draft_positions"],(4,1,1),strict=True)):
                hashes={}
                for field,width in FIELDS:
                    first=None
                    for rank in range(4):
                        key=f"s{step}-r{rank}-p{j}-{field}"
                        data=source(folder/case,meta["file_sha256"],key,m*width)
                        if first is None:first=data
                        elif data!=first:raise ValueError("FFN rank replicas differ for "+field)
                    table.extend(struct.pack("<I",len(payload)))
                    payload.extend(first)
                    hashes[field]=hashlib.sha256(first).hexdigest()
                if calls is not None:
                    result=calls[3*step+j]
                    if ((result["step"],result["call"],result["position"],result["rows"])!=(step,j,pos,m) or
                            result["attention_sum_sha256"]!=hashes["attention-sum"] or
                            result["ffn_residual_sha256"]!=hashes["ffn-residual"] or
                            result["ffn_mixer_sha256"]!={k:hashes[k] for k in ("ffn-inject","ffn-x","ffn-xh")}):
                        raise ValueError("Wrong draft residual or mixer replay for "+case)
    (build/"md_res_calls.bin").write_bytes(table)
    (build/"md_res_blob.bin").write_bytes(payload)
    return dict(calls=12,table_sha256=hashlib.sha256(table).hexdigest(),
                payload_sha256=hashlib.sha256(payload).hexdigest(),bytes=len(payload),
                mixer_receipt_sha256=hashlib.sha256(raw).hexdigest() if replay else None)

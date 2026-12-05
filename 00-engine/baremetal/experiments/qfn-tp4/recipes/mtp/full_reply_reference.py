"""Pack independently pinned answer IDs for the two stock requests."""
import hashlib
import json
from pathlib import Path
import struct

PINS=Path(__file__).resolve().parents[1]/"batched-prefill/evidence/fast-512-chevron-reference.json"


def pack(build,archive):
    pins=json.loads(PINS.read_bytes())
    data=bytearray()
    digests=[]
    for request,prompt in enumerate(pins["prompts"]):
        raw=(archive/f"rank-{request}-output.i32").read_bytes()
        digest=hashlib.sha256(raw).hexdigest()
        ids=list(map(int,(archive/f"rank-{request}.ids").read_text().strip().split(",")))
        prompt_digest=hashlib.sha256(struct.pack(f"<{len(ids)}i",*ids)).hexdigest()
        if (prompt["case"]!=request or len(ids)!=1094 or prompt_digest!=prompt["prompt_ids_sha256"]
                or len(raw)!=2048 or digest!=prompt["output_ids_le_i32_sha256"]):
            raise ValueError(f"Wrong Chevron prompt or expected reply for request {request}")
        digests.append(digest)
        data.extend(raw)
    if len(data)!=4096:
        raise ValueError("Expected two complete replies")
    (build/"rr_expected.bin").write_bytes(data)
    return dict(seed="archived post-prefill state",prompt_tokens=1094,output_words=512,
                expected_sha256=digests,verification="newly committed words and complete reply")

"""Assemble bounded inputs and readback-only comparisons for sparse layer 3."""
import json
from pathlib import Path


def stage_sparse_data(build,kernels,run,hyper):
    for name in ("qs_prep.sass","qs_index.sass","qs_attention.sass","qs_combine.sass",
                 "qs_index_cb2.bin","qs_launch.inc","L03-norms.bin"):
        (build/name).symlink_to(kernels/name)
    (build/"qs_mixer.bin").symlink_to(hyper/"L03-attn.bin")
    packed=Path("/mnt/llm-experiments/staging/qfn-qsa-pack-BQV20Q/packed-sm86")
    manifest=json.loads((packed/"manifest.json").read_text())
    def matrix(name):
        import hashlib
        b=(packed/name).read_bytes()
        if hashlib.sha256(b).hexdigest()!=manifest[name]["sha256"]:
            raise ValueError(name)
        return b
    old=(build/"qsa_input_ranks.bin").read_bytes()
    for r in range(4):
        qkv=matrix(f"L03-r{r}-qkv.bin")
        off=r*(len(qkv)+65536)
        if old[off:off+len(qkv)]!=qkv:
            raise ValueError("existing QKV packing differs")
    index=matrix("L03-index.bin")
    if (build/"qsa_index.bin").read_bytes()[:len(index)]!=index:
        raise ValueError("existing index packing differs")
    (build/"qs_out_weights.bin").write_bytes(b"".join(matrix(f"L03-r{r}-out.bin") for r in range(4)))
    fields=(("attn-x",20480),("attn-xh",20480),("attn-inj",64),("qsa-proj",65536),
            ("qsa-index",10240),*((f"qsa-q-row{t}",6144) for t in range(4)),
            ("qsa-index-query",8192),("qsa-index-tail",2048),("qsa-softmax-part",4*24*258*4),
            ("qsa-combined",12288),("qsa-part",40960))
    def trace(r,name,size):
        b=(run/"trace"/f"L03-r{r}-{name}.bin").read_bytes()
        if len(b)!=size:
            raise ValueError((r,name,len(b),size))
        return b
    inc=[]
    with (build/"qs_refs.bin").open("xb") as f:
        for r in range(4):
            for name,n in fields:
                if r==0:
                    inc.append(f"%define REF_{name.upper().replace('-','_')} {f.tell()}")
                f.write(trace(r,name,n))
    inc.append(f"%define QS_REF_STRIDE {sum(n for _,n in fields)}")
    (build/"qs_fields.inc").write_text("\n".join(inc)+"\n")
    cache=(("qsa-k",2048),("qsa-v",2048),("qsa-ks",32),("qsa-vs",32),("qsa-index-pooled",256))
    (build/"qs_cache_ref.bin").write_bytes(b"".join(trace(0,name,n) for name,n in cache))

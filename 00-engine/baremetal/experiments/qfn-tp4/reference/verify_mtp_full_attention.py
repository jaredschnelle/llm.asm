"""Check the attention mixer, QKV and index projections at every matched MTP3 call."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from verify_mtp_chain_attention import STOCK
from verify_mtp_chain_projection import RESIDUAL
from verify_mtp_full_scores import source, verify_trace_binary
from verify_mtp_residual import checked, idle, same, sha


def attention_calls(trace,meta):
    for case in ("rank-0","rank-1"):
        hashes=meta["cases"][case]["file_sha256"]
        for step in range(2):
            for j,m in enumerate((4,1,1)):
                label=f"{case}/s{step}-p{j}"
                fields={}
                replicated_kv=None
                def read(rank,name,width):
                    return source(trace/case,hashes,f"s{step}-r{rank}-p{j}-{name}",m*width)
                for rank in range(4):
                    for field,name,width in (("mixed/x.bf16","attention-input",5120),
                                             ("mixed/inject.f32","attention-inject",16),
                                             ("combined","combined",RESIDUAL)):
                        data=read(rank,name,width)
                        same(fields.setdefault(field,data),data,label+" "+name+" replicas")
                    qkv=read(rank,"qkv-projection",16384)
                    vectors=np.frombuffer(qkv,"<f4").reshape(m,4096)
                    if not np.isfinite(vectors).all():raise ValueError("Nonfinite QKV at "+label)
                    # The first 3,072 values are local Q and gate. K and V are replicated.
                    kv=vectors[:,3072:].tobytes()
                    if rank:same(kv,replicated_kv,label+" K/V replicas")
                    else:replicated_kv=kv
                    fields[f"attention/MTP-r{rank}-qkv.f32"]=qkv
                    index=read(rank,"index-projection",2560)
                    if rank:same(index,fields["attention/MTP-r0-index.f32"],label+" index replicas")
                    fields[f"attention/MTP-r{rank}-index.f32"]=index
                yield label,m,fields


def match_projection(projection,receipt,label,m,combined):
    entry=receipt["calls"][label]
    same(entry["rows"],m,label+" projection width")
    path=projection.parent/label/"stock"/f"rows-{m}"/"draft-residual.f32"
    actual=checked(path,m*RESIDUAL,entry["stock_sha256"]["draft-residual.f32"])
    same(actual,combined,label+" projected mixer input")
    same(hashlib.sha256(actual).hexdigest(),entry["traced_combined_sha256"],label+" projection receipt")
    return path


def compare_outputs(folder,rows,fields):
    hashes={}
    for key,value in fields.items():
        if key=="combined":continue
        group,name=key.split("/")
        result=checked(folder/group/f"rows-{rows}"/name,len(value))
        same(result,value,key+" versus stock trace")
        hashes[key]=hashlib.sha256(result).hexdigest()
    return hashes


def run(a):
    manifest=a.trace/"manifest.json";trace_hash=sha(manifest)
    meta=json.loads(manifest.read_bytes());verify_trace_binary(a.trace,meta,require_output=True)
    same(meta["library_sha256"],"32f03d3f29b273acafa904a7473b4c90a0eab4a35d8ed21dc4444b8ddd5a54ae","Chevron library")
    same(meta["environment"],"stock Linux eager MTP3","matched trace")
    same([u[-4:] for u in meta["ranks"]],["8bb7","8c4c","c77d","d09c"],"rank order")
    proj_hash=sha(a.projection);receipt=json.loads(a.projection.read_bytes())
    same(receipt["execution"],"stock CUDA on 8c4c","numerical projection replay")
    same(receipt["trace_sha256"],trace_hash,"matched projection trace")
    same(sha(a.cubin),STOCK,"stock mixer cubin")
    if a.output.exists():raise FileExistsError(a.output)
    calls=list(attention_calls(a.trace,meta))
    same(set(receipt["calls"]),{k for k,_,_ in calls},"projection call set")
    for label,m,fields in calls:match_projection(a.projection,receipt,label,m,fields["combined"])
    idle()
    with TemporaryDirectory(dir=a.output.parent) as temp:
        work=Path(temp);dest=work/"capture";dest.mkdir()
        entries={}
        for label,m,fields in calls:
            # Each verifier also runs smaller widths for the four-row opening.
            # Supply prefixes of the exact matched opening residual to those controls.
            src=work/"inputs"/label
            for w in range(1,m+1):
                sub=src/f"rows-{w}";sub.mkdir(parents=True)
                (sub/"draft-residual.f32").write_bytes(fields["combined"][:w*RESIDUAL])
            out=dest/label;out.mkdir(parents=True)
            suffix="-single" if m==1 else ""
            subprocess.run([a.mixer,"--mtp-attention"+suffix,a.model,a.hyper,a.cubin,src,"0000:81:00.0",out/"mixed"],check=True)
            subprocess.run([a.attention,"--mtp-qsa-rows"+suffix,a.model,a.weights,out/"mixed","0000:81:00.0",out/"attention"],check=True)
            entries[label]=dict(rows=m,output_sha256=compare_outputs(out,m,fields))
        same((sha(manifest),sha(a.projection)),(trace_hash,proj_hash),"unchanged source receipts")
        result=dict(execution="stock CUDA on 8c4c",trace_sha256=trace_hash,projection_sha256=proj_hash,
                    stock_cubin_sha256=STOCK,mixer_sha256=sha(a.mixer),attention_sha256=sha(a.attention),calls=entries)
        (dest/"attention.json").write_text(json.dumps(result,indent=2)+"\n");dest.rename(a.output)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("trace","projection","mixer","attention","model","hyper","weights","cubin","output"):
        p.add_argument(key,type=Path)
    run(p.parse_args())

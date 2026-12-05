"""Capture one stock attention mixer and four rank projections per selected draft row."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from verify_mtp_residual import checked, idle, same, sha


CASES = tuple(f"rows-{m}/selected-{row}" for m in range(1,5) for row in range(m))
OUTPUTS = {"mixed": {"x.bf16":5120, "xh.f16":5120, "inject.f32":16},
           "attention": {f"MTP-r{r}-{suffix}.f32":size for r in range(4)
                         for suffix,size in (("qkv",16384),("index",2560))}}
STOCK = "221759a4708a8acf34cba3fdcd93ac0b6ea440d93cabab6abbfdb397d69ce603"


def validate_inputs(receipt):
    digest = sha(receipt)
    meta = json.loads(receipt.read_bytes())
    same(meta["execution"], "stock CUDA", "chained projection execution")
    same(meta["stock_cubin_sha256"], STOCK, "stock projection cubin")
    same(set(meta["cases"]), set(CASES), "selected projection rows")
    residuals = {}
    for key in CASES:
        name = "draft-residual.f32"
        data = checked(receipt.parent/key/"stock/rows-1"/name,40960)
        same(hashlib.sha256(data).hexdigest(), meta["output_sha256"][key+"/"+name], key+"/"+name)
        if not np.isfinite(np.frombuffer(data,"<f4")).all():
            raise ValueError(f"Non-finite projection at {key}")
        residuals[key] = data
    return digest, residuals


def check_outputs(directory):
    hashes = {}
    for group, fields in OUTPUTS.items():
        folder = directory/group/"rows-1"
        same({p.name for p in folder.iterdir()}, set(fields), str(folder))
        for name,size in fields.items():
            data = checked(folder/name,size)
            if name.endswith(".bf16"):
                finite = (np.frombuffer(data,"<u2") & 0x7f80) != 0x7f80
            else:
                dtype = "<f2" if name.endswith(".f16") else "<f4"
                finite = np.isfinite(np.frombuffer(data,dtype))
            if not finite.all():
                raise ValueError(f"Non-finite attention value at {folder/name}")
            hashes[group+"/"+name] = hashlib.sha256(data).hexdigest()
    return hashes


def capture(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    digest,residuals = validate_inputs(args.projection)
    same(sha(args.cubin),STOCK,"stock mixer cubin")
    idle()
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        work = Path(tmp)
        dest = work/"result"
        outputs = {}
        for key, data in residuals.items():
            case = dest/key
            case.mkdir(parents=True)
            # Pass the exact validated bytes to the stock mixer.
            src = work/key/"inputs"
            (src/"rows-1").mkdir(parents=True)
            (src/"rows-1/draft-residual.f32").write_bytes(data)
            subprocess.run([args.mixer,"--mtp-attention-single",args.model,args.hyper_pack,
                            args.cubin,src,args.bus,case/"mixed"],check=True)
            subprocess.run([args.attention,"--mtp-qsa-rows-single",args.model,args.attn_pack,
                            case/"mixed",args.bus,case/"attention"],check=True)
            outputs.update({key+"/"+field:h for field,h in check_outputs(case).items()})
        same(sha(args.projection),digest,"projection receipt changed during capture")
        record = dict(execution="stock CUDA",bdf=args.bus,logical_ranks=4,
                      projection_sha256=digest, stock_cubin_sha256=STOCK,
                      mixer_binary_sha256=sha(args.mixer), attention_binary_sha256=sha(args.attention),
                      output_sha256=outputs)
        (dest/"chain-attention.json").write_text(json.dumps(record,indent=2)+"\n")
        dest.rename(args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("projection","mixer","attention","model","hyper_pack","attn_pack","cubin","output"):
        parser.add_argument(field,type=Path)
    parser.add_argument("bus")
    capture(parser.parse_args())

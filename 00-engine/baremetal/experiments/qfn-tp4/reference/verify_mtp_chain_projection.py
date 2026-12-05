"""Project each selected draft token with its matching carried residual as a one-row call."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from pack_qfn_deltanet import Tensors
from verify_mtp_residual import checked, idle, same, sha

WIDTH = 2560
RESIDUAL = 4 * WIDTH * 4
OUTPUT = {"embedding-norm.bf16":WIDTH*2, "hidden-norm.bf16":4*WIDTH*2,
          "embedding-projection.f32":WIDTH*4, "hidden-projection.f32":RESIDUAL,
          "draft-residual.f32":RESIDUAL}


def verify(args):
    post_hash, final_hash, head_hash = [sha(p) for p in (args.post, args.final, args.head)]
    post, final, head = [json.loads(p.read_bytes()) for p in (args.post, args.final, args.head)]
    same(final["expert_residual_sha256"], post_hash, "residual and final mixer provenance")
    same(head["final_mixer_sha256"], final_hash, "draft head and final mixer provenance")
    if args.output.exists():
        raise FileExistsError(args.output)
    physical = args.command == "capture"
    if physical:
        expected = ("221759a4708a8acf34cba3fdcd93ac0b6ea440d93cabab6abbfdb397d69ce603",
                    "ffb864816393023a95865f373f27367b0b6486ef677dc10d4ae3613f8811eb3d")
        same((sha(args.stock_cubin),sha(args.text_cubin)),expected,"stock and text CUDA modules")
        idle()
    with TemporaryDirectory(dir=args.output.parent) as directory:
        dest = Path(directory)/"chain"
        dest.mkdir()
        checkpoint = Tensors(args.model/"base.safetensors")
        table = None
        try:
            table = checkpoint.array("model.language_model.embed_tokens.weight","BF16")
            if table.shape != (248320,WIDTH):
                raise ValueError("Unexpected vocabulary shape")
            result = {}
            output_hashes = {}
            for m in range(1,5):
                token_key = f"rows-{m}/ids.i32"
                ids = struct.unpack(f"<{m}i",checked(args.head.parent/token_key,4*m,head["output_sha256"][token_key]))
                residual_key = f"rows-{m}/residual.f32"
                raw = checked(args.post.parent/residual_key,RESIDUAL*m,post["output_sha256"][residual_key])
                if not np.isfinite(np.frombuffer(raw,"<f4")).all():
                    raise ValueError("Invalid carried residual")
                for row, token in enumerate(ids):
                    if not 0 <= token < len(table):
                        raise ValueError("Invalid selected draft token")
                    key = f"rows-{m}/selected-{row}"
                    inputs = dest/key/"inputs"
                    inputs.mkdir(parents=True)
                    files = {"tokens.i32":struct.pack("<i",token), "embedding.bf16":table[token].tobytes(),
                             "target-residual.f32":raw[row*RESIDUAL:(row+1)*RESIDUAL]}
                    result[key] = {"token":token,"input_sha256":{}}
                    for name, data in files.items():
                        (inputs/name).write_bytes(data)
                        result[key]["input_sha256"][name] = hashlib.sha256(data).hexdigest()
                    cmd = [args.program, "--single-row"]
                    if physical:
                        out = dest/key/"stock"
                        cmd.extend((args.model, inputs, args.stock_cubin, args.text_cubin, args.bdf, out))
                    else:
                        cmd.extend(("--check-inputs", args.model, inputs))
                    subprocess.run(cmd, check=True)
                    if physical:
                        for name, size in OUTPUT.items():
                            path = out/"rows-1"/name
                            data = checked(path,size)
                            output_hashes[f"{key}/{name}"] = hashlib.sha256(data).hexdigest()
        finally:
            del table
            checkpoint.data.close()
        same([sha(p) for p in (args.post,args.final,args.head)], [post_hash,final_hash,head_hash],
             "source receipts changed during capture")
        record = dict(post_expert_sha256=post_hash, final_mixer_sha256=final_hash, draft_head_sha256=head_hash,
                      projection_binary_sha256=sha(args.program), cases=result, output_sha256=output_hashes,
                      execution="stock CUDA" if physical else "CPU checkpoint and row validation")
        if physical:
            record.update(stock_cubin_sha256=sha(args.stock_cubin),text_cubin_sha256=sha(args.text_cubin),bdf=args.bdf)
        (dest/"chain-projection.json").write_text(json.dumps(record,indent=2)+"\n")
        dest.rename(args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command",required=True)
    for mode in ("check-inputs", "capture"):
        sub = modes.add_parser(mode)
        for name in ("program","model","post","final","head","output"):
            sub.add_argument(name,type=Path)
        if mode == "capture":
            sub.add_argument("stock_cubin",type=Path)
            sub.add_argument("text_cubin",type=Path)
            sub.add_argument("bdf")
    verify(parser.parse_args())

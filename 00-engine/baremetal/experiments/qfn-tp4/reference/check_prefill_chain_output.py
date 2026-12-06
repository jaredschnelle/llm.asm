"""Bind each stock W8 projection to its independently captured gated BF16 row."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

from check_prefill_expert_residual import checked_file


def validate(folder, combine_folder, combine):
    keys = [(row["position"], row["rank"]) for row in combine["rows"]]
    if len(keys) != 8 or keys != [(pos, rank) for pos in (keys[0][0], keys[0][0]+1) for rank in range(4)]:
        raise ValueError("Incomplete chained projection producers")
    hashes, rows = {}, []
    for pos, rank in keys:
        prefix = f"r{rank}-p{pos}-"
        def read(name, size):
            path = folder / (prefix+name)
            raw = path.read_bytes()
            if len(raw) != size:
                raise ValueError(f"Wrong byte count at {path.name}")
            hashes[path.name] = hashlib.sha256(raw).hexdigest()
            return raw
        grid = struct.unpack("<7I", read("geometry", 28))
        if grid[:3] != (160,1,1) or grid[3] not in range(32,257,32) or grid[4:] != (1,1,0):
            raise ValueError(f"Invalid W8 launch geometry at {prefix}")
        if read("input",3072) != checked_file(combine_folder,combine,prefix+"combined"):
            raise ValueError(f"Wrong W8 input at {prefix}")
        if not np.isfinite(np.frombuffer(read("output",10240),"<f4")).all():
            raise ValueError(f"Nonfinite W8 output at {prefix}")
        rows.append(dict(position=pos,rank=rank,block_threads=grid[3]))
    if set(hashes) != {p.name for p in folder.iterdir()}:
        raise ValueError("Unexpected chained output observation")
    return dict(rows=rows, rank_rows=len(rows), file_sha256=hashes)


def replay(image,capture):
    """Compare each captured W8 output with a float64 matvec on the staged weights."""
    from verify_mtp_router import bf16, unpack_w8_tiles

    config=json.loads((image/"reload/verification.json").read_bytes())
    manifest=(capture/"manifest.json").read_bytes()
    if hashlib.sha256(manifest).hexdigest()!=config["projection_samples"]["stock_manifest_sha256"]:
        raise ValueError("Stock capture differs from the staged projection reference")
    stock=json.loads(manifest)
    if stock.get("environment")!="stock Linux eager MTP3" or set(stock["cases"])!={"rank-0","rank-1"}:
        raise ValueError("Expected the matched two-prompt stock capture")
    pins=json.loads((Path(__file__).resolve().parents[1]/"recipes/mtp/attention-weights.json").read_bytes())
    packed=(image/"firmware/build/po_weights.bin").read_bytes()
    width,rows=1536,2560
    qbytes=rows*width
    size=qbytes+rows*(width//128)*2
    if len(packed)!=4*size:
        raise ValueError("Expected four complete W8 projection shards")
    errors=[]
    for rank in range(4):
        shard=packed[rank*size:(rank+1)*size]
        if hashlib.sha256(shard).hexdigest()!=pins[f"MTP-r{rank}-out.bin"]["sha256"]:
            raise ValueError(f"Unexpected attention projection weights for rank {rank}")
        quant,scales=unpack_w8_tiles(shard[:qbytes],shard[qbytes:],width)
        matrix=(quant.astype(np.float64)*scales[:,:,None]).reshape(rows,width)
        for case,state in stock["cases"].items():
            for pos in (config["length"],config["length"]+1):
                prefix=f"r{rank}-p{pos}-"
                combine=checked_file(capture/(case+"-prefill-chain-combine"),state["prefill_chain_combine"],prefix+"combined")
                folder=capture/(case+"-prefill-chain-output")
                received=checked_file(folder,state["prefill_chain_output"],prefix+"input")
                observed=checked_file(folder,state["prefill_chain_output"],prefix+"output")
                if received!=combine or len(combine)!=2*width or len(observed)!=4*rows:
                    raise ValueError(f"Wrong captured projection buffers at {case} {prefix}")
                prediction=matrix@bf16(combine).astype(np.float64)
                actual=np.frombuffer(observed,"<f4")
                if not np.isfinite(prediction).all() or not np.allclose(prediction,actual,atol=config["atol"],rtol=config["rtol"]):
                    raise ValueError(f"Projection differs from independent W8 replay at {case} {prefix}")
                errors.append(dict(case=case,rank=rank,position=pos,values=rows,
                                   max_absolute_error=float(np.max(np.abs(prediction-actual)))))
    return errors


if __name__=="__main__":
    parser=argparse.ArgumentParser(description="Replay the four rank-local draft output projections from a matched capture.")
    parser.add_argument("image",type=Path)
    parser.add_argument("capture",type=Path)
    args=parser.parse_args()
    print(json.dumps(replay(args.image,args.capture),indent=2))

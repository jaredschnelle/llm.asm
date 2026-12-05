"""Pack layer-three prefill keys and values into the four-rank UEFI decode cache layout."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from verify_mtp_cache import ROWS, encode_fp8

MANIFEST="d4e2076fcf05b080ed2c31f416e7b4ddbe89f56387560b20952ff3a6a8a53f17"
WIDTHS=(512,512,8,8)


def tensor(folder,offset,plans,rank,name,shape):
    data=(folder/f"r{rank}-{offset}-{name}.f32").read_bytes()
    if hashlib.sha256(data).hexdigest()!=plans[rank]["fields"][name+".f32"]:
        raise ValueError("Mismatched archived "+name)
    return np.frombuffer(data,"<f4").reshape(shape)


def pack(capture):
    raw=(capture/"sparse-fields.json").read_bytes()
    if hashlib.sha256(raw).hexdigest()!=MANIFEST:
        raise ValueError("Unexpected Chevron layer-three capture")
    cases=json.loads(raw)["cases"];packed=bytearray();used=[]
    for case in ("rank-0","rank-1"):
        folder=capture/case
        ranks=[bytearray(ROWS*sum(WIDTHS)) for _ in range(4)]
        counts=[0]*4
        for offset,n in ((0,512),(512,512),(1024,70)):
            plans=cases[case][str(offset)]
            replicas={p["fields"]["prepared.f32"] for p in plans}
            if len(replicas)!=1:raise ValueError("Stock prepared KV replicas differ")
            prepared=tensor(folder,offset,plans,0,"prepared",(n,28,256))
            keys,values=prepared[:,24:26],prepared[:,26:28]
            for rank in range(4):
                proj=tensor(folder,offset,plans,rank,"qkv",(n,4096))
                if proj[:,3584:].tobytes()!=values.tobytes():
                    raise ValueError("Prepared V differs from the rank projection")
            # The matched prefill has a 2,048-position period, 512 positions per rank.
            rank=(offset%2048)//512
            local=(offset//2048)*512+(offset%512)
            if local!=counts[rank] or local+n>512:raise ValueError("Invalid owned prefill range")
            k,ks=encode_fp8(keys);v,vs=encode_fp8(values)
            base=0
            for plane,width in zip((k,v,ks,vs),WIDTHS):
                start=base+local*width
                ranks[rank][start:start+n*width]=plane.tobytes()
                base+=ROWS*width
            counts[rank]+=n
        used.append(counts);packed.extend(b"".join(ranks))
    return bytes(packed),used


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    image,used=pack(args.capture)
    with args.output.open("xb") as f:f.write(image)
    print(json.dumps(dict(execution="CPU packing of archived stock prefill operands",layer=3,
        valid_rows_by_prompt_and_rank=used,slots_per_rank=ROWS,plane_bytes_per_row=WIDTHS,
        bytes=len(image),sha256=hashlib.sha256(image).hexdigest()),indent=2))

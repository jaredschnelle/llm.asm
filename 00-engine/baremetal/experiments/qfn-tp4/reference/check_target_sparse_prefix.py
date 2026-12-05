"""Compare the packed target cache with NVIDIA's host FP8 conversion and independent offsets."""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np


def check_index(capture, library):
    from target_sparse_index import PIN, prefill_tails

    convert = library.index_rows
    convert.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_void_p]
    convert.restype = None
    tails = prefill_tails(capture)
    pins = json.loads(PIN.read_bytes())["prefill_tail_sha256"]
    ranks = 0
    for case, expected in tails.items():
        if hashlib.sha256(expected).hexdigest() != pins[case]:
            raise ValueError("Pinned target index ring differs from the archived keys")
        for rank in range(4):
            ring = np.full((32, 128), np.nan, dtype="<f4")
            for start, count in ((0, 512), (512, 512), (1024, 70)):
                field = capture / case / f"r{rank}-{start}-index.f32"
                rows = np.fromfile(field, "<f4").reshape(count, 640)
                convert(rows.ctypes.data, count, start, ring.ctypes.data)
            if ring.tobytes() != expected:
                raise ValueError(f"BF16 index ring mismatch for {case} rank {rank}")
            ranks += 1
    return dict(oracle="NVIDIA host BF16 conversion",rank_rings=ranks,
                compared_bytes=ranks*32*128*4,rows_per_rank=1094)


def check(capture,image,cuda):
    with TemporaryDirectory() as tmp:
        shared=Path(tmp)/"oracle.so"
        subprocess.run(["c++","-O2","-shared","-fPIC","-std=c++17","-I"+str(cuda/"include"),
                        Path(__file__).with_suffix(".cpp"),"-o",shared],check=True)
        library=ct.CDLL(str(shared))
        index_result=check_index(capture,library)
        convert=library.row
        convert.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_int]
        convert.restype=None
        expected=np.zeros((2,4,516*1040),dtype="u1")
        for i,case in enumerate(("rank-0","rank-1")):
            for offset in (0,512,1024):
                path=capture/case/f"r0-{offset}-prepared.f32"
                rows=np.fromfile(path,"<f4").reshape(min(512,1094-offset),28,256)
                for index,row in enumerate(rows):
                    pos=offset+index
                    owner=(pos%2048)//512
                    slot=(pos//2048)*512+pos%512
                    convert(row.ctypes.data,expected[i,owner].ctypes.data,slot,516)
    actual=np.fromfile(image,dtype="u1").reshape(expected.shape)
    differences=(actual!=expected)
    if differences.any():
        raise ValueError(f"Different cache bytes {differences.sum()}, first location {np.argwhere(differences)[0]}")
    return dict(oracle="NVIDIA host E4M3 conversion with independent plane and rank offsets",live_rows=2188,
                fp8_values=2188*1024,scale_words=2188*4,all_cache_bytes=int(expected.size),mismatches=0,index_ring=index_result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture",type=Path)
    p.add_argument("image",type=Path)
    p.add_argument("--cuda",type=Path,default=Path("/usr/local/cuda"))
    args=p.parse_args()
    print(json.dumps(check(args.capture,args.image,args.cuda),indent=2))

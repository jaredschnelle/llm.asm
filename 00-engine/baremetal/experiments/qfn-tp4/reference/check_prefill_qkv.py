"""Verify the stock rank-local QKV observations collected inside draft prefill attention."""
import hashlib
import re
import struct

import numpy as np


def verify_launches(raw, rows, input_width=2560, output_width=4096):
    tiles = output_width//16
    gemm_rows = 64 if output_width>=4096 else 32
    ops = []
    cursor = 0
    prepare = None
    for line in raw.decode("ascii").splitlines():
        parts = line.split()
        if len(parts) != 10:
            raise ValueError("Incomplete W8 launch record")
        kernel = parts[0]
        gx, gy, gz, bx, by, bz, shared, first, count = map(int,parts[1:])
        shape = gx, gy, bx, shared
        if min(shape[:3]) <= 0 or (gz,by,bz) != (1,1,1):
            raise ValueError(f"Invalid W8 launch dimensions for {kernel}")
        op = dict(kernel=kernel,grid=[gx,gy,gz],block=[bx,by,bz],dynamic_shared=shared,
                  first_row=first,rows=count)
        if first == -1:
            if count or prepare is not None:
                raise ValueError("Unexpected W8 preparation sequence")
            if "k_x_to_r8" in kernel:
                prepare = "quant",shape
            elif "xpack_kernel" in kernel:
                prepare = "pack",shape
            else:
                raise ValueError(f"Unknown W8 preparation kernel {kernel}")
        else:
            if first!=cursor or count<1 or count>rows-cursor:
                raise ValueError("Gap, overlap or wrong destination in W8 projection")
            if "k_rows_q" in kernel:
                valid = (count>=64 and prepare==("quant",(count,1,input_width//16,0)) and
                         shape==((count+127)//128,output_width//128,256,101376))
            elif f"k_rows_gemmILb1ELi{gemm_rows}E" in kernel:
                valid = prepare is None and shape==(output_width//64,(count+gemm_rows-1)//gemm_rows,128,0)
            elif "k_rows_gemvILb1ELi4ELi4E" in kernel:
                valid = prepare is None and shape==(tiles,(count+31)//32,128,0)
            elif "gemv_w8_kernel" in kernel:
                valid = count<=8 and prepare is None and (gx,gy,shared)==(tiles,1,0) and bx%32==0 and bx<=256
            elif "gemv_w8p_kernel" in kernel or "gemv_w8s_kernel" in kernel:
                nt=(count+7)//8
                valid = (9<=count<=64 and prepare==("pack",(input_width//256*nt,1,256,0)) and
                         f"kernelILi{nt}E" in kernel)
                if "gemv_w8p_kernel" in kernel:
                    valid = valid and nt<=4 and (gx,gy,shared)==(tiles,1,0) and bx%32==0 and bx<=256
                else:
                    template=re.search(r"gemv_w8s_kernelILi\d+ELi(4|8)ELi1ELi(2|3)E",kernel)
                    if not template:
                        valid=False
                    else:
                        warps,stages=map(int,template.groups())
                        valid = (valid and (warps==8 or nt>4) and stages==(3 if nt<=5 else 2) and
                                 shape==(tiles//warps,1,32*warps,0))
            else:
                valid=False
            if not valid:
                raise ValueError(f"Unexpected stock W8 kernel or geometry at row {first}: {kernel}")
            prepare = None
            cursor += count
        ops.append(op)
    if cursor!=rows or prepare is not None:
        raise ValueError("Incomplete W8 projection")
    return ops


def kv_columns(raw, rows, label):
    if len(raw)!=rows*4096*4:
        raise ValueError(f"Wrong QKV row size at {label}")
    vectors=np.frombuffer(raw,"<f4").reshape(rows,4096)
    if not np.isfinite(vectors).all():
        raise ValueError(f"Nonfinite QKV at {label}")
    # Q and gate occupy the first 3,072 columns. The final 1,024 hold K and V.
    return vectors[:,3072:].tobytes()


def validate_qkv(folder, inputs):
    hashes = {}
    def read(name):
        raw=(folder/name).read_bytes()
        hashes[name]=hashlib.sha256(raw).hexdigest()
        return raw
    tiles=[]
    replicas={}
    matched=0
    for chunk in inputs["tiles"]:
        rank,pos,n=(chunk[k] for k in ("rank","position","rows"))
        prefix=f"r{rank}-p{pos}-"
        if read(prefix+"layout")!=struct.pack("<3i",1,6*rank,6*(rank+1)):
            raise ValueError(f"Invalid QKV call count or query-head range for {prefix}")
        log=read(prefix+"launches")
        ops=verify_launches(log,n)
        raw=read(prefix+"qkv")
        kv=kv_columns(raw,min(2,n),prefix)
        # Different stock algorithms can round the same dot product differently.
        # Compare replicas sharing the identical dispatch and verified BF16 input.
        input_hash=inputs["file_sha256"][prefix+"x"]
        group=(pos,n,log,input_hash)
        if group in replicas:
            if kv!=replicas[group]:
                raise ValueError(f"Draft K/V replicas differ at {prefix}")
            matched+=min(2,n)
        else:
            replicas[group]=kv
        tiles.append(dict(rank=rank,position=pos,rows=n,fields=["qkv"],launches=ops,
                          input_sha256=input_hash,query_heads=[6*rank,6*(rank+1)]))
    if set(hashes)!={p.name for p in folder.iterdir()}:
        raise ValueError("Unexpected draft QKV output files")
    return dict(tiles=tiles,file_sha256=hashes,compared_kv_rank_rows=matched,
                sampled_rank_rows=sum(min(2,t["rows"]) for t in tiles))

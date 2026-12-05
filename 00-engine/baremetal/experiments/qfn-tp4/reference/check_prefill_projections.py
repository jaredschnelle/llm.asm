"""Verify the rank coverage, shifted inputs, and FP32 addition in the stock FC observation."""
import hashlib
import re

import numpy as np


def validate_projections(folder, prompt, prediction):
    shifted = prompt[1:] + [prediction]
    owners = [set() for _ in prompt]
    scopes = [set() for _ in prompt]
    hashes = {}
    replicas = {}
    tiles = []
    sampled = 0
    for path in sorted(folder.glob("*-ids")):
        match = re.fullmatch(r"r([0-3])-p(0|[1-9][0-9]*)-ids",path.name)
        if not match:
            raise ValueError(f"Invalid projection record {path.name}")
        rank, pos = map(int,match.groups())
        prefix = path.name[:-3]
        def read(field):
            p = folder/(prefix+field)
            data = p.read_bytes()
            hashes[p.name] = hashlib.sha256(data).hexdigest()
            return data
        raw = read("ids")
        n = len(raw)//4
        if not 1 <= n <= len(prompt)-pos or len(raw)!=n*4 or np.frombuffer(raw,"<i4").tolist()!=shifted[pos:pos+n]:
            raise ValueError(f"Shifted inputs differ at {prefix}")
        lines = read("launches").decode("ascii").splitlines()
        if not lines or lines[0] not in ("owned","replicated") or len(lines)<5:
            raise ValueError(f"Incomplete projection launch sequence at {prefix}")
        scope = lines[0]
        launches = []
        cursors={"embedding":0,"hidden":0}
        for line in lines[1:]:
            parts = line.split()
            if len(parts)!=11:
                raise ValueError(f"Invalid launch geometry at {prefix}")
            symbol = parts[0]
            geo = list(map(int,parts[1:8]))
            if min(geo[:6])<1 or geo[6]<0:
                raise ValueError(f"Empty launch at {prefix}")
            op=dict(kernel=symbol,grid=geo[:3],block=geo[3:6],dynamic_shared=geo[6])
            kind=parts[8]
            offset,count=map(int,parts[9:])
            if kind in cursors:
                if offset!=cursors[kind] or count<1:
                    raise ValueError(f"Gap or duplicate FC result at {prefix}")
                cursors[kind]+=count
                op.update(product=kind,first_row=offset,rows=count)
            elif (kind,offset,count)!=("none",-1,0):
                raise ValueError(f"Unexpected matrix destination at {prefix}")
            launches.append(op)
        if cursors!={"embedding":n,"hidden":4*n}:
            raise ValueError(f"Incomplete projected row coverage at {prefix}")
        prep, comb = launches[0],launches[-1]
        if ("k_mtp_prep" not in prep["kernel"] or prep["grid"]!=[n,5,1] or prep["block"]!=[256,1,1]
                or "k_mtp_comb" not in comb["kernel"] or comb["grid"]!=[n,1,1] or comb["block"]!=[512,1,1]):
            raise ValueError(f"Invalid projection boundaries at {prefix}")
        products = [op for op in launches[1:-1] if any(k in op["kernel"] for k in ("gemv_w8","k_rows_gemm","k_rows_q","k_rows_gemv"))]
        if len(products)<2:
            raise ValueError(f"Missing FC matrix launches at {prefix}")
        for i in range(pos,pos+n):
            if rank in owners[i]:
                raise ValueError(f"Overlapping projection tiles at {prefix}")
            owners[i].add(rank)
            scopes[i].add(scope)
        sample_count = min(2,n)
        values = {}
        for name,width,item in (("en",2560,2),("hn",10240,2),("fe",2560,4),("fh",10240,4),("combined",10240,4)):
            blob=read(name)
            if len(blob)!=sample_count*width*item:
                raise ValueError(f"Incomplete sampled tensor {prefix}{name}")
            if item==2:
                bf=np.frombuffer(blob,"<u2")
                if np.any((bf&0x7f80)==0x7f80):
                    raise ValueError(f"Nonfinite normalized input at {prefix}")
            else:
                values[name]=np.frombuffer(blob,"<f4").reshape(sample_count,-1,2560)
                if not np.isfinite(values[name]).all():
                    raise ValueError(f"Nonfinite FC result at {prefix}")
        expected=np.add(values["fe"],values["fh"],dtype=np.float32)
        if expected.tobytes()!=values["combined"].tobytes():
            raise ValueError(f"Combined rows differ from the two stock FC outputs at {prefix}")
        if scope=="replicated":
            signature=tuple(hashes[prefix+key] for key in ("en","hn","fe","fh","combined","launches"))
            if replicas.setdefault((pos,n),signature)!=signature:
                raise ValueError(f"Replicated projections differ at {prefix}")
        tiles.append(dict(rank=rank,position=pos,rows=n,scope=scope,launches=launches))
        sampled+=sample_count
    for i,(ranks,scope) in enumerate(zip(owners,scopes)):
        if not ((scope=={"owned"} and len(ranks)==1) or (scope=={"replicated"} and len(ranks)==4)):
            raise ValueError(f"Missing or conflicting rank coverage at prompt row {i}")
    layouts=[{(t["position"],t["rows"]) for t in tiles if t["rank"]==r and t["scope"]=="replicated"} for r in range(4)]
    if any(layout!=layouts[0] for layout in layouts[1:]):
        raise ValueError("Replicated projection tiles have different boundaries")
    if set(hashes)!={p.name for p in folder.iterdir()}:
        raise ValueError("Unexpected projection record files")
    return dict(prompt_rows=len(prompt),sampled_rank_rows=sampled,
                sampled_combined_fp32_words=sampled*10240,tiles=tiles,file_sha256=hashes)

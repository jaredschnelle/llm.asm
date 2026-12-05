"""Verify expert XH provenance, replay its INT8 quantization, and index rank-local down outputs."""
import hashlib

import numpy as np

from verify_mtp_router import rank_map

H=2560
SAMPLE=np.dtype([("xh","<u2",H),("quant","i1",H),("scales","<f4",(H//64,2)),("partial","<f4",H)])
PATHS={1:"floating-point",2:"fixed-point",3:"ordered-slots"}


def quantize(xh):
    """Replay the stock SM86 FMUL by rounded 1/127, scale truncation and RNE conversion."""
    values=np.asarray(xh,dtype="<u2").view("<f2").astype("<f4").reshape(-1,H//64,64)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite packed expert input")
    peak=np.abs(values).max(axis=2)
    scale=(peak*np.float32(1/127)).view("<u4")
    scale=(scale&np.uint32(0xfffffffc)).view("<f4")
    scale[peak==0]=1
    inverse=np.ones_like(scale)/scale
    inverse[peak==0]=0
    ints=np.rint(values*inverse[:,:,None]).astype("i1")
    packed=ints.reshape(-1,H//4,4)[:,:,[0,2,1,3]].reshape(-1,H)
    sx=scale*np.float32(16)
    return packed,np.stack((sx,sx*np.float32(-12582912)),axis=2)


def validate(folder,mixer_folder,mixer,router,jobs):
    errors=sorted(folder.glob("*-error"))
    if errors:
        raise ValueError("; ".join(f"{p.name}: {p.read_text()}" for p in errors))
    # The packed producer may belong to a different rank after the SP gather.
    # Replicated calls which only emitted BF16 have no independent XH receipt.
    producers={}
    known={(c["rank"],c["position"]):c for c in mixer["calls"]}
    for tile in mixer["tiles"]:
        rank,pos=tile["rank"],tile["unit_position"]
        if not known[rank,tile["call_position"]]["packed"]:
            continue
        key=f"r{rank}-p{pos}-xh"
        raw=(mixer_folder/key).read_bytes()
        if len(raw)!=2*H*2 or hashlib.sha256(raw).hexdigest()!=mixer["file_sha256"][key]:
            raise ValueError("Changed packed FFN producer at "+key)
        for t,row in zip((tile["first"],tile["last"]),(raw[:H*2],raw[H*2:])):
            if producers.setdefault(t,row)!=row:
                raise ValueError(f"Packed producers differ at token {t}")
    hashed,replicas,cases={},{},[]
    def read(key):
        raw=(folder/key).read_bytes()
        hashed[key]=hashlib.sha256(raw).hexdigest()
        return raw
    plan={(p["rank"],p["position"]):p for p in jobs["partitions"]}
    for part in router["partitions"]:
        pos,n,tokens=part["position"],part["rows"],part["tokens"]
        for rank in range(4):
            prefix=f"r{rank}-p{pos}-"
            layout=read(prefix+"layout")
            if len(layout)!=28: raise ValueError("Invalid expert layout at "+prefix)
            version,r,p,m,mode,tile,act=map(int,np.frombuffer(layout,"<i4"))
            job=plan.get((rank,pos))
            if (version,r,p,m)!=(1,rank,pos,n) or mode not in PATHS or not job or job["rows"]!=n:
                raise ValueError("Expert layout differs from jobs at "+prefix)
            max_local=int((rank_map(rank)>=0).reshape(513,5).sum(axis=1).max())
            if mode==3:
                valid_down=job["inverse_slots"] and tile in (1,2) and act==n*11*max_local
            else:
                valid_down=not job["inverse_slots"] and tile==0 and act==0
            if not valid_down:
                raise ValueError("Expert down path differs from routing slots at "+prefix)
            if read(prefix+"tokens")!=np.asarray(tokens,"<i4").tobytes():
                raise ValueError("Expert samples missed a router endpoint at "+prefix)
            data=read(prefix+"samples")
            if len(data)!=len(tokens)*SAMPLE.itemsize: raise ValueError("Wrong expert tensor extent at "+prefix)
            rows=np.frombuffer(data,SAMPLE)
            packed,scales=quantize(rows["xh"])
            if rows["quant"].tobytes()!=packed.tobytes() or rows["scales"].tobytes()!=scales.tobytes():
                raise ValueError("Expert quantized bytes or scales differ at "+prefix)
            if not np.isfinite(rows["partial"]).all():
                raise ValueError("Nonfinite rank-local expert output at "+prefix)
            checked=0
            for t,row in zip(tokens,rows,strict=True):
                raw=row["xh"].tobytes()
                if t in producers:
                    if raw!=producers[t]: raise ValueError(f"Expert input differs from FFN producer at token {t}")
                    checked+=1
                if replicas.setdefault(t,raw)!=raw: raise ValueError(f"Rank input disagreement at token {t}")
            cases.append(dict(rank=rank,position=pos,rows=n,down=PATHS[mode],tile=tile,sampled_rows=len(tokens),
                              packed_producer_rows=checked,partial_sha256=hashlib.sha256(rows["partial"].tobytes()).hexdigest()))
    if set(plan)!={(p["rank"],p["position"]) for p in cases} or not cases or set(hashed)!={p.name for p in folder.iterdir()}:
        raise ValueError("Incomplete or unexpected expert partial capture")
    return dict(partitions=cases,file_sha256=hashed)

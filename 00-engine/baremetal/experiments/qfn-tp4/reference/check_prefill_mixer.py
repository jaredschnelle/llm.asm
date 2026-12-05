"""Validate sparse draft HCA samples against the independently checked FC tile ownership."""
import hashlib
import numpy as np

from verify_mtp_final import check_precisions


def launch_family(ops, rows):
    """Recognize the stock batched pf2 path and preserve other observed geometries."""
    down=[i for i,op in enumerate(ops) if "k_hcd_pf2" in op["kernel"]]
    if not down:
        if any("k_hcu_pf2" in op["kernel"] or "k_hc_mid_pf" in op["kernel"] for op in ops):
            raise ValueError("Incomplete batched mixer launch sequence")
        return "other"
    stages=ops[down[0]:]
    converted=len(stages)==5
    expected=[("k_hcd_pf2",[3,16,(rows+31)//32],224)]
    if converted:
        expected.extend([("k_fx_to_f",[256,1,1],256),("k_fx_to_f",[64,1,1],256)])
    y=stages[-1]["grid"][1]
    if not 1<=y<=(rows+31)//32:
        raise ValueError("Invalid mixer up-projection grid")
    expected.extend([("k_hc_mid_pf",[rows,1,1],352),("k_hcu_pf2",[80,y,1],256)])
    if len(down)!=1 or len(expected)!=len(stages):
        raise ValueError("Incomplete batched mixer launch sequence")
    for (symbol,grid,threads),op in zip(expected,stages):
        if symbol not in op["kernel"] or (op["grid"],op["block"],op["dynamic_shared"])!=(grid,[threads,1,1],0):
            raise ValueError(f"Unexpected launch for {symbol}")
    return "pf2-fixed-point" if converted else "pf2-floating-point"


def validate_mixer(folder, projections):
    hashes={}
    replicas={}
    tiles=[]
    for tile in projections["tiles"]:
        rank,pos,n,scope=(tile[k] for k in ("rank","position","rows","scope"))
        prefix=f"r{rank}-p{pos}-"
        def read(field):
            path=folder/(prefix+field)
            raw=path.read_bytes()
            hashes[path.name]=hashlib.sha256(raw).hexdigest()
            return raw
        lines=read("launches").decode("ascii").splitlines()
        if len(lines)<2:
            raise ValueError(f"Missing mixer launches at {prefix}")
        label,*fields=lines[0].split()
        if label!="outputs" or fields not in (["inj","x","xh"],["x","xh"],["inj","x"],["x"]):
            raise ValueError(f"Unexpected mixer output list at {prefix}")
        ops=[]
        for line in lines[1:]:
            parts=line.split()
            if len(parts)!=8:
                raise ValueError(f"Incomplete mixer geometry at {prefix}")
            geo=list(map(int,parts[1:]))
            if min(geo[:6])<=0 or geo[6]<0:
                raise ValueError(f"Invalid mixer geometry at {prefix}")
            ops.append(dict(kernel=parts[0],grid=geo[:3],block=geo[3:6],dynamic_shared=geo[6]))
        family=launch_family(ops,n)
        if scope=="owned" and (family=="other" or "k_hcd_pf2" not in ops[0]["kernel"]):
            raise ValueError(f"Unexpected rank-owned mixer dispatch at {prefix}")
        data={}
        for field in fields:
            raw=read(field)
            if len(raw)!=min(n,2)*(16 if field=="inj" else 5120):
                raise ValueError(f"Short mixer {field} at {prefix}")
            if field=="x":
                if np.any((np.frombuffer(raw,"<u2")&0x7f80)==0x7f80):
                    raise ValueError(f"Nonfinite BF16 input at {prefix}")
            elif not np.isfinite(np.frombuffer(raw,"<f4" if field=="inj" else "<f2")).all():
                raise ValueError(f"Nonfinite mixer {field} at {prefix}")
            data[field]=raw
        if "xh" in data:
            check_precisions(data["x"],data["xh"])
        if scope=="replicated":
            signature=tuple((f,hashes[prefix+f]) for f in ["launches",*fields])
            if replicas.setdefault((pos,n),signature)!=signature:
                raise ValueError(f"Replicated mixer results differ at {prefix}")
        tiles.append(dict(rank=rank,position=pos,rows=n,scope=scope,family=family,fields=fields,launches=ops))
    if set(hashes)!={p.name for p in folder.iterdir()}:
        raise ValueError("Unexpected mixer files")
    return dict(sampled_rank_rows=projections["sampled_rank_rows"],tiles=tiles,file_sha256=hashes)

"""Validate the stock draft job lists using the complete four-rank routing decisions."""
from collections import Counter
import hashlib
import struct

import numpy as np

from check_prefill_router import SAMPLE
from verify_batch_experts import expected_jobs
from verify_mtp_router import rank_map


def validate(folder, router_folder, router):
    errors=sorted(folder.glob("*-error"))
    if errors:
        raise ValueError("; ".join(f"{p.name}: {p.read_text()}" for p in errors))
    hashes,replicas,reports={},{},[]

    def read(key):
        raw=(folder/key).read_bytes()
        hashes[key]=hashlib.sha256(raw).hexdigest()
        return raw

    for part in router["partitions"]:
        pos,n=part["position"],part["rows"]
        for rank in range(4):
            prefix=f"r{rank}-p{pos}-"
            def array(field,count,dtype="<i4"):
                raw=read(prefix+field)
                if len(raw)!=count*4:
                    raise ValueError(f"Wrong size for {prefix+field}")
                return np.frombuffer(raw,dtype)
            version,r,p,m,bound,count,inv=map(int,array("layout",7))
            if (version,r,p,m)!=(1,rank,pos,n) or not 0<=count<=bound or inv not in (0,1):
                raise ValueError(f"Invalid expert job layout at {prefix}")
            placement=array("map",513*5)
            if not np.array_equal(placement,rank_map(rank)):
                raise ValueError(f"Expert placement differs at {prefix}")
            ids=array("ids",10*n).reshape(n,10)
            gw=array("gates",10*n,"<u4").reshape(n,10)
            shared=array("shared",n,"<u4")
            if np.any((ids<0)|(ids>=512)) or np.any(np.diff(np.sort(ids,axis=1),axis=1)==0):
                raise ValueError(f"Invalid routed experts at {prefix}")
            wf,sf=gw.view("<f4"),shared.view("<f4")
            if (not np.isfinite(wf).all() or not np.isfinite(sf).all() or np.any((wf<0)|(wf>1)) or
                np.any((sf<0)|(sf>1)) or np.any(abs(wf.sum(axis=1)-1)>1e-5)):
                raise ValueError(f"Invalid router gates at {prefix}")
            digest=tuple(hashes[prefix+key] for key in ("ids","gates","shared"))
            if replicas.setdefault(pos,digest)!=digest:
                raise ValueError(f"Rank routing decisions differ at {prefix}")

            key=prefix+"samples"
            raw=(router_folder/key).read_bytes()
            if hashlib.sha256(raw).hexdigest()!=router["file_sha256"][key] or len(raw)!=len(part["tokens"])*SAMPLE.itemsize:
                raise ValueError(f"Changed verified router endpoints at {prefix}")
            endpoints=np.frombuffer(raw,SAMPLE)
            index=np.array(part["tokens"])-pos
            if (ids[index].tobytes()!=endpoints["ids"].tobytes() or gw[index].tobytes()!=endpoints["weights"].tobytes()
                or shared[index].tobytes()!=endpoints["shared"].tobytes()):
                raise ValueError(f"Jobs consumed different router endpoints at {prefix}")

            # k_jobs_pf fills each expert's row list with atomics. Row/weight
            # pairs may arrive in a different order on each rank.
            groups=np.where(placement>=0,np.arange(513*5),-1)
            rows,expected,activation=expected_jobs(ids.ravel(),gw.ravel(),shared,groups)
            observed=array("jobs",count*5).reshape(-1,5)
            if len(expected)!=count or not np.array_equal(observed,np.asarray(expected).reshape(-1,5)):
                raise ValueError(f"Wrong expert, token span or activation span at {prefix}")
            tokens=array("tokens",11*n)
            weights=array("weights",11*n,"<u4")
            inverse=array("inverse",10*n).reshape(n,10) if inv else None
            cursor=0
            for e,entries in enumerate(rows):
                stop=cursor+len(entries)
                pairs=list(zip(tokens[cursor:stop],weights[cursor:stop]))
                if e==512:
                    matches=pairs==entries
                else:
                    matches=Counter(pairs)==Counter(entries)
                if not matches:
                    raise ValueError(f"Expert {e} token/weight pairs differ at {prefix}")
                if inverse is not None and entries and e!=512:
                    token,k=np.where(ids==e)
                    slots=inverse[token,k]
                    if not np.any(placement[5*e:5*e+5]>=0):
                        valid=(slots==-1).all()
                    else:
                        valid=((slots>=cursor)&(slots<stop)).all() and np.array_equal(tokens[slots],token)
                    if not valid:
                        raise ValueError(f"Expert {e} inverse slot differs at {prefix}")
                cursor=stop
            reports.append(dict(position=pos,rows=n,rank=rank,jobs=count,grid_bound=bound,activation_rows=activation,
                                weighted_rows=cursor,inverse_slots=bool(inv)))
    if set(hashes)!={p.name for p in folder.iterdir()} or not reports:
        raise ValueError("Incomplete or unexpected draft expert job capture")
    return dict(partitions=reports,file_sha256=hashes)

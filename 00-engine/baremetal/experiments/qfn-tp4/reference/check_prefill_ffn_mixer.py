"""Join stock prefill FFN mixer calls to their four-rank attention residual producers."""
import hashlib
import struct

import numpy as np

from check_prefill_mixer import launch_family
from verify_mtp_final import check_precisions


def validate(folder, residual_folder, residual):
    errors = sorted(folder.glob("*-error"))
    if errors:
        raise ValueError("; ".join(f"{p.name}: {p.read_text()}" for p in errors))
    hashes, calls, replicas, tiles = {}, {}, {}, []

    def read(name):
        raw = (folder/name).read_bytes()
        hashes[name] = hashlib.sha256(raw).hexdigest()
        return raw

    for unit in residual["units"]:
        pos, n, owned = (unit[k] for k in ("position","rows","own_rows"))
        for rank in range(4):
            prefix = f"r{rank}-p{pos}-"
            raw = read(prefix+"layout")
            if len(raw)!=32:
                raise ValueError(f"Incomplete FFN mixer receipt at {prefix}")
            version,r,start,m,scope,call_pos,call_rows,packed = struct.unpack("<8i",raw)
            first = pos+(n*rank//4 if owned else 0)
            stop = pos+(n*(rank+1)//4 if owned else n)
            if ((version,r,start,m,scope)!=(1,rank,pos,n,int(owned)) or packed not in (0,1) or
                    call_pos<0 or call_rows<1 or call_pos+call_rows>residual["prompt_length"] or
                    not call_pos<=first<stop<=call_pos+call_rows or
                    (owned and (call_pos,call_rows)!=(first,stop-first))):
                raise ValueError(f"FFN consumer extent differs from reduction at {prefix}")
            key=(rank,call_pos)
            if key not in calls:
                name=f"r{rank}-c{call_pos}-launches"
                ops=[]
                for line in read(name).decode("ascii").splitlines():
                    parts=line.split()
                    if len(parts)!=8:
                        raise ValueError(f"Incomplete FFN mixer launch at {name}")
                    dims=list(map(int,parts[1:]))
                    if min(dims[:6])<=0 or dims[6]<0:
                        raise ValueError(f"Invalid FFN launch geometry at {name}")
                    ops.append(dict(kernel=parts[0],grid=dims[:3],block=dims[3:6],dynamic_shared=dims[6]))
                family=launch_family(ops,call_rows)
                if not family.startswith("pf2-") or "k_hcd_pf2" not in ops[0]["kernel"] or len(ops) not in (3,5):
                    raise ValueError(f"Unsupported stock FFN mixer dispatch at {name}")
                calls[key]=dict(rank=rank,position=call_pos,rows=call_rows,owned=owned,packed=bool(packed),
                                family=family,launches=ops,next_row=call_pos)
            call=calls[key]
            if ((call["rows"],call["owned"],call["packed"],call["next_row"])!=
                    (call_rows,owned,bool(packed),first)):
                raise ValueError(f"Inconsistent FFN call coverage at {prefix}")
            call["next_row"]=stop
            original=prefix+"after"
            before=read(prefix+"input")
            if (len(before)!=2*40960 or hashlib.sha256(before).hexdigest()!=residual["file_sha256"][original]
                    or before!=(residual_folder/original).read_bytes()):
                raise ValueError(f"FFN input differs from the accepted post-attention residual at {prefix}")
            inj=read(prefix+"inj")
            x=read(prefix+"x")
            if (len(inj)!=32 or not np.isfinite(np.frombuffer(inj,"<f4")).all() or len(x)!=10240 or
                    ((np.frombuffer(x,"<u2") & 0x7f80)==0x7f80).any()):
                raise ValueError(f"Invalid FFN mixer output at {prefix}")
            xh=read(prefix+"xh") if packed else b""
            if packed:
                check_precisions(x,xh)
            if not owned:
                signature=(call_pos,call_rows,call["launches"],before,inj,x,xh)
                if replicas.setdefault(pos,signature)!=signature:
                    raise ValueError(f"Replicated FFN mixer output differs at position {pos}")
            tiles.append(dict(rank=rank,unit_position=pos,first=first,last=stop-1,call_position=call_pos))
    for call in calls.values():
        if call.pop("next_row")!=call["position"]+call["rows"]:
            raise ValueError("Incomplete FFN mixer consumer")
    if not calls or set(hashes)!={p.name for p in folder.iterdir()}:
        raise ValueError("Missing or unexpected FFN mixer capture files")
    return dict(calls=list(calls.values()),tiles=tiles,file_sha256=hashes,sampled_rank_rows=2*len(tiles))

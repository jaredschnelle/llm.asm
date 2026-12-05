"""Verify the endpoint rows of the three query slots consumed by each stock prefill rank."""
import hashlib
import struct

import numpy as np


def validate_received(folder, prepared_folder, prepared):
    hashes,tiles={},[]
    owners={(t["rank"],t["position"]):t for t in prepared["tiles"]}
    if len(owners)!=len(prepared["tiles"]):
        raise ValueError("Duplicate prepared query tile")
    matched=local_differences=0
    send_rounds={}

    def read(name):
        data=(folder/name).read_bytes()
        hashes[name]=hashlib.sha256(data).hexdigest()
        return data

    def encode(raw,mode):
        values=np.frombuffer(raw,"<f4")
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite prepared query")
        if mode==1:
            return raw
        with np.errstate(over="ignore"):
            packed=(values*np.float32(1/16)).astype("<f2")
        if not np.isfinite(packed).all():
            raise ValueError("FP16 query exchange overflow")
        return packed.tobytes()

    for t in prepared["tiles"]:
        rank,pos,rows=(t[k] for k in ("rank","position","rows"))
        prefix=f"r{rank}-p{pos}-"
        raw=read(prefix+"layout")
        if len(raw)!=56:
            raise ValueError(f"Incomplete query receive receipt at {prefix}")
        valid,mode,n,before,after,slot,*flags=struct.unpack("<14I",raw)
        if (valid!=1 or mode not in (1,2,3) or n!=1 or rows<=8 or rows>512 or
                after!=(before+1)%2**32 or slot!=after%2 or
                t["peer_query_mask"]!=((15^(1<<rank)) if mode==3 else 0)):
            raise ValueError(f"Unverified stock query exchange at {prefix}")
        sender=("8k_qxsend","10k_qxsend16","11k_qxlocal16")[mode-1]
        sender=f"_ZN5flash{sender}EPKfiNS_4XchgENS_4PlanE"
        kernel=f"_ZN5flash14k_qsa_attn_tc2ILi2ELb{int(mode!=1)}EEEvPKfPKhS4_S2_S2_PKiNS_7AttnDstENS_4PlanENS_4XchgEiS6_NS_5KvMapE"
        expected_log=[f"{sender} 3 {min(16,(rows+3)//4)} 1 256 1 1 0 main",
                      f"{kernel} 12 {(rows+31)//32} 1 128 1 1 50688 main"]
        if read(prefix+"launches").decode("ascii").splitlines()!=expected_log:
            raise ValueError(f"Unexpected query producer or attention consumer dispatch at {prefix}")
        # A sent payload must be consumed on the same ring generation and
        # with the same precision on each of the four participating ranks.
        signature=(mode,after if mode!=3 else None)
        if send_rounds.setdefault(pos,signature)!=signature:
            raise ValueError(f"Ranks disagree about the query exchange at {prefix}")
        different=0
        for owner in range(4):
            if owner==rank:
                continue
            if flags[owner]!=after or flags[4+owner]!=after:
                raise ValueError(f"Stale query receive flag for owner {owner} at {prefix}")
            if (owner,pos) not in owners or owners[owner,pos]["rows"]!=rows:
                raise ValueError(f"Missing matching owner chunk at {prefix}")
            name=f"r{owner}-p{pos}-prepared-q"
            own=(prepared_folder/name).read_bytes()
            if (len(own)!=2*6144 or
                    hashlib.sha256(own).hexdigest()!=prepared["file_sha256"][name]):
                raise ValueError(f"Prepared owner query changed at {name}")
            expected=encode(own,mode)
            received=read(prefix+f"received-{owner}")
            if mode==3:
                local=read(prefix+f"local-{owner}")
                if len(local)!=len(own) or encode(local,mode)!=received:
                    raise ValueError(f"Local packed query differs at {prefix}owner {owner}")
            elif received!=expected:
                raise ValueError(f"Received query differs from sending owner {owner} at {prefix}")
            width=6144 if mode==1 else 3072
            for off in (0,width):
                if received[off:off+width]==expected[off:off+width]:
                    matched+=1
                else:
                    different+=1
        local_differences+=different
        tiles.append(dict(rank=rank,position=pos,rows=rows,producer=("send-f32","send-f16","local-f16")[mode-1],
                          ring_slot=slot,sequence=after,local_rows_different_from_owner=different))
    if set(hashes)!={p.name for p in folder.iterdir()}:
        raise ValueError("Unexpected query receive capture files")
    return dict(tiles=tiles,file_sha256=hashes,receiver_rows=6*len(tiles),
                rows_matching_packed_owner=matched,local_rows_different_from_owner=local_differences)

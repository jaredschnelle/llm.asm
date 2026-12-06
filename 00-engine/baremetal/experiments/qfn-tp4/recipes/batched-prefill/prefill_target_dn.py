"""Verify the first four-row target DeltaNet against the stock opening."""
import hashlib
from pathlib import Path

FIELDS=((138,"history-in",30720),(139,"state-in",786432),(140,"partial",40960),
        (141,"conv-pending",40960),(142,"rec-pending",49536))


LAYER0_FIELDS=((143,"exit",163840),(144,"route",160),(145,"partial",40960))


LAYER3_FIELDS=tuple((tag+19,field,size) for tag,field,size in LAYER0_FIELDS)


PLE_FIELDS=((146,"seed",9*40960),(147,"exit",4*40960),(148,"pending",4*40960),(149,"history",9*40960))


STAGES = {
    "qsa3": ("target_sparse_projection", ((153,"p0-qkv-projection",4*4096*4),(154,"p0-index-projection",4*640*4)), "target sparse projection"),
    "next_layer3": ("next_layer3", tuple((tag+116,field,n) for tag,field,n in LAYER3_FIELDS), "second target layer three"),
    "next_layer0": ("next_layer0", tuple((t+119,f,n) for t,f,n in LAYER0_FIELDS), "second target layer zero"),
    "next_ple1": ("next_ple", tuple((t+118,f,n) for t,f,n in PLE_FIELDS if f!="seed"), "second target PLE"),
    "next_prefix2": ("next_prefix", ((268,"exit",4*40960),), "second target layer-two exit"),
    "next_dn0": ("next_dn", ((259,"partial",40960),(260,"conv-pending",40960),(261,"rec-pending",49536)), "second target DeltaNet"),
    "dn0": ("target_dn", FIELDS, "target DeltaNet"),
    "layer3": ("target_layer3", LAYER3_FIELDS, "target layer three"),
    "layer0": ("target_layer0", LAYER0_FIELDS, "target layer zero"),
    "ple1": ("target_ple", PLE_FIELDS, "target PLE"),
    "trunk_index": ("trunk_history", tuple((164+slot,f"layer-{4*slot+3}",16384+129*256) for slot in range(1,12)), "target trunk index"),
    "index3": ("target_history", ((151,"ring",16384),(152,"pool",129*256)), "target sparse history"),
    "prefix2": ("target_prefix", ((150,"exit",4*40960),), "target layer-two exit"),
}


def install(build,capture,stock,*,layer0=False,ple=False,stage="dn0"):
    from verify_mtp_full_scores import source
    stem="ple1" if ple else "layer0" if layer0 else stage
    prefix,fields,_=STAGES[stem]
    path=build/("s2_"+prefix+".ref")
    capture_step, capture_stem = (1,stem.removeprefix("next_")) if stem.startswith("next_") else (0,stem)
    packed=bytearray()
    for case in range(2):
        name=f"rank-{case}"
        replicas={}
        for rank in range(4):
            for _,field,size in fields:
                data=source(capture/name,stock["cases"][name]["file_sha256"],f"s{capture_step}-r{rank}-{capture_stem}-{field}",size)
                replicated=(capture_stem in ("ple1","prefix2") or capture_stem in ("layer0","layer3") and field in ("exit","route")
                            or stem=="qsa3" and field=="p0-index-projection")
                if replicated and replicas.setdefault(field,data)!=data:
                    raise ValueError(f"Stock {stem} {field} differs between ranks for {name}")
                if stem=="ple1" and field=="history" and data!=replicas["seed"]:
                    raise ValueError("First target opening modified committed PLE history")
                if stem=="next_ple1" and field=="history":
                    hashes=stock["cases"][name]["file_sha256"]
                    row=40960
                    position=source(capture/name,hashes,f"s1-r{rank}-pre-pos",8)
                    width=int.from_bytes(position[4:],"little")
                    accepted=int.from_bytes(source(capture/name,hashes,f"s0-r{rank}-accepted",4),"little")
                    history=source(capture/name,hashes,f"s0-r{rank}-ple1-history",9*row)
                    pending=source(capture/name,hashes,f"s0-r{rank}-ple1-pending",4*row)
                    if width not in (1,2,3,4) or width!=accepted+1 or data!=history[width*row:]+pending[:width*row]:
                        raise ValueError("Second PLE history differs from the committed first-window prefix")
                packed.extend(data)
    path.write_bytes(packed)
    return str(path.resolve()),hashlib.sha256(packed).hexdigest()


def references(config,*,layer0=False,ple=False,stage="dn0"):
    stem="ple1" if ple else "layer0" if layer0 else stage
    prefix,fields,label=STAGES[stem]
    data=Path(config[prefix+"_file"]).read_bytes()
    if len(data)!=8*sum(size for _,_,size in fields) or hashlib.sha256(data).hexdigest()!=config[prefix+"_sha256"]:
        raise ValueError(f"Invalid {label} references")
    view=memoryview(data)
    offset=0
    for case in range(2):
        for rank in range(4):
            for depth,field,size in fields:
                yield (case,config["ffn_length"],depth,rank,1,size),label+" "+field,(1 if stem=="trunk_index" else 2 if field=="pool" else 4),view[offset:offset+size]
                offset+=size

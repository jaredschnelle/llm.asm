"""Verify the first four-row target DeltaNet against the stock opening."""
import hashlib
from pathlib import Path

FIELDS=((138,"history-in",30720),(139,"state-in",786432),(140,"partial",40960),
        (141,"conv-pending",40960),(142,"rec-pending",49536))


LAYER0_FIELDS=((143,"exit",163840),(144,"route",160),(145,"partial",40960))


PLE_FIELDS=((146,"seed",9*40960),(147,"exit",4*40960),(148,"pending",4*40960),(149,"history",9*40960))


def install(build,capture,stock,*,layer0=False,ple=False):
    from verify_mtp_full_scores import source
    stem,fields=("layer0",LAYER0_FIELDS) if layer0 else ("dn0",FIELDS)
    path=build/("s2_target_layer0.ref" if layer0 else "s2_target_dn.ref")
    if ple:
        stem,fields,path="ple1",PLE_FIELDS,build/"s2_target_ple.ref"
    packed=bytearray()
    for case in range(2):
        name=f"rank-{case}"
        replicas={}
        for rank in range(4):
            for _,field,size in fields:
                data=source(capture/name,stock["cases"][name]["file_sha256"],f"s0-r{rank}-{stem}-{field}",size)
                if (ple or layer0 and field in ("exit","route")) and replicas.setdefault(field,data)!=data:
                    raise ValueError(f"Stock {stem} {field} differs between ranks for {name}")
                if ple and field=="history" and data!=replicas["seed"]:
                    raise ValueError("First target opening modified committed PLE history")
                packed.extend(data)
    path.write_bytes(packed)
    return str(path.resolve()),hashlib.sha256(packed).hexdigest()


def references(config,*,layer0=False,ple=False):
    prefix,fields,label=("target_layer0",LAYER0_FIELDS,"target layer zero") if layer0 else ("target_dn",FIELDS,"target DeltaNet")
    if ple:
        prefix,fields,label="target_ple",PLE_FIELDS,"target PLE"
    data=Path(config[prefix+"_file"]).read_bytes()
    if len(data)!=8*sum(size for _,_,size in fields) or hashlib.sha256(data).hexdigest()!=config[prefix+"_sha256"]:
        raise ValueError(f"Invalid {label} references")
    view=memoryview(data)
    offset=0
    for case in range(2):
        for rank in range(4):
            for depth,field,size in fields:
                yield (case,config["ffn_length"],depth,rank,1,size),label+" "+field,4,view[offset:offset+size]
                offset+=size

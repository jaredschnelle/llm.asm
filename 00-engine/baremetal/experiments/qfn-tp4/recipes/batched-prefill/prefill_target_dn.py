"""Verify the first four-row target DeltaNet against the stock opening."""
import hashlib
from pathlib import Path

FIELDS=((138,"history-in",30720),(139,"state-in",786432),(140,"partial",40960),
        (141,"conv-pending",40960),(142,"rec-pending",49536))


def install(build,capture,stock):
    from verify_mtp_full_scores import source
    path=build/"s2_target_dn.ref"
    packed=bytearray()
    for case in range(2):
        name=f"rank-{case}"
        for rank in range(4):
            for _,field,size in FIELDS:
                packed.extend(source(capture/name,stock["cases"][name]["file_sha256"],f"s0-r{rank}-dn0-{field}",size))
    path.write_bytes(packed)
    return str(path.resolve()),hashlib.sha256(packed).hexdigest()


def references(config):
    data=Path(config["target_dn_file"]).read_bytes()
    if len(data)!=8*sum(size for _,_,size in FIELDS) or hashlib.sha256(data).hexdigest()!=config["target_dn_sha256"]:
        raise ValueError("Invalid target DeltaNet references")
    view=memoryview(data)
    offset=0
    for case in range(2):
        for rank in range(4):
            for depth,field,size in FIELDS:
                yield (case,config["ffn_length"],depth,rank,1,size),"target DeltaNet "+field,4,view[offset:offset+size]
                offset+=size

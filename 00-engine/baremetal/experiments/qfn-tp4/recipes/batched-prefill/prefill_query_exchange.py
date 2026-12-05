"""Stage the owner query transfers and authenticated receive-side endpoint samples."""
import hashlib
import json
from pathlib import Path
import struct

HEADER=struct.Struct("<6I")


def install(build, kernels, capture, stock, length):
    from check_prefill_query_receive import validate_received
    if stock.get("prefill_query_receive_errors"):
        raise ValueError("Stock query receive validation failed")
    recipe=Path(__file__).resolve().parents[1]/"mtp/prefill-query-pack-kernel.json"
    pin=json.loads(recipe.read_bytes())["kernels"]["mtp_prefill_query_pack"]
    code=(kernels/"mtp_prefill_query_pack.sass").read_bytes()
    if hashlib.sha256(code).hexdigest()!=pin["sha256"]:
        raise ValueError("Draft query pack kernel changed")
    plan=[]
    samples=[]
    for case in range(2):
        name=f"rank-{case}"
        observed=stock["cases"][name]
        folder=capture/(name+"-prefill-query-receive")
        report=validate_received(folder,capture/(name+"-prefill-prepared"),observed["prefill_prepared"])
        if report!=observed.get("prefill_query_receive"):
            raise ValueError("Stock query receive observations changed")
        if report["local_rows_different_from_owner"]:
            raise ValueError("Owner exchange differs from the captured locally recomputed queries")
        cursors=[0]*4
        for t in sorted(report["tiles"],key=lambda t:(t["position"],t["rank"])):
            rank,pos,rows=t["rank"],t["position"],t["rows"]
            window=pos//512*512
            offset=pos-window
            if pos!=cursors[rank] or rows>min(length-pos,512-offset):
                raise ValueError("Invalid query exchange window coverage")
            cursors[rank]+=rows
            size=6144 if t["producer"]=="send-f32" else 3072
            plan.extend([f"    dd {case},{window},{rank},{rows},{size},0",
                         f"    dq PP_HEADS+{offset*28672+rank*6144},QR_SLOTS+{(rank*512+offset)*6144}"])
            for owner in range(4):
                if owner==rank:
                    continue
                field=f"r{rank}-p{pos}-received-{owner}"
                data=(folder/field).read_bytes()
                if len(data)!=2*size or hashlib.sha256(data).hexdigest()!=report["file_sha256"][field]:
                    raise ValueError(f"Invalid query receive sample {name}/{field}")
                for i,token in enumerate((pos,pos+rows-1)):
                    addr=(owner*512+offset)*6144+(token-pos)*size
                    samples.append(((case,window,rank,token,65+owner,size,addr),data[i*size:(i+1)*size]))
        if cursors!=[length]*4:
            raise ValueError("Incomplete draft query transfer coverage")
    reads=bytearray()
    refs=bytearray()
    for header,row in sorted(samples,key=lambda s:s[0]):
        case,window,rank,token,depth,size,_=header
        reads.extend(struct.pack("<7I",*header))
        refs.extend(HEADER.pack(case,token,depth,rank,1,size)+row)
    (build/"qr_reads.bin").write_bytes(reads)
    (build/"qr_exchange.inc").write_text("\n".join(plan)+"\n")
    (build/"qr_pack.sass").write_bytes(code)
    (build/"qr_kernel.inc").write_text(f'%define QR_REGS {pin["registers"]}\n%define QR_SHARED {pin["shared_bytes"]}\n')
    path=build/"qr_samples.ref"
    path.write_bytes(refs)
    return str(path.resolve()),hashlib.sha256(refs).hexdigest()


def references(config):
    raw=Path(config["query_file"]).read_bytes()
    if not raw or hashlib.sha256(raw).hexdigest()!=config["query_sha256"]:
        raise ValueError("Corrupt query receive reference")
    view=memoryview(raw)
    offset=0
    while offset<len(view):
        if len(view)-offset<HEADER.size:
            raise ValueError("Short query receive header")
        header=HEADER.unpack_from(view,offset)
        case,pos,depth,rank,rows,size=header
        offset+=HEADER.size
        if (case>=2 or rank>=4 or not 65<=depth<=68 or depth-65==rank or rows!=1 or
                size not in (3072,6144) or size>len(view)-offset):
            raise ValueError("Invalid query receive reference")
        yield header,f"query from rank {depth-65}",size//1536,view[offset:offset+size]
        offset+=size

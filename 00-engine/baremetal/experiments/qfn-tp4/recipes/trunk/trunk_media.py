"""Append immutable per-layer packets to the verified, read-only expert disk."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import zlib


DN_PARAMS = (("weight-ab",163840),("weight-conv",20480),("weight-A",48),
             ("weight-dt",48),("weight-norm",256),("step",4),("accepted",4))
DN_REFS = (("attn-x",20480),("attn-xh",20480),("attn-inj",64),("dn-proj",65536),
           ("dn-ab",384),("dn-conv",40960),("dn-recurrent",24576),("dn-normalized",12288),("dn-part",40960))
FM_REFS = (("attn-sum",40960),("mlp-r",163840),("mlp-inj",64),("mlp-x",20480),
           ("mlp-xh",20480),("expert-ids",160),("expert-weights",160),("expert-shared",16),
           ("job-count",4),("expert-part",40960),("expert-sum",40960))
QS_REFS = (("attn-x",20480),("attn-xh",20480),("attn-inj",64),("qsa-proj",65536),
           ("qsa-index",10240),*((f"qsa-q-row{t}",6144) for t in range(4)),
           ("qsa-index-query",8192),("qsa-index-tail",2048),("qsa-softmax-part",4*24*258*4),
           ("qsa-combined",12288),("qsa-part",40960))
QS_CACHE = (("qsa-k",2048),("qsa-v",2048),("qsa-ks",32),("qsa-vs",32),("qsa-index-pooled",256))
EXPERT_CAPACITY = 1+49*2565*990


def checked(path,size=None,digest=None):
    raw=path.read_bytes()
    if (size is not None and len(raw)!=size) or (digest and hashlib.sha256(raw).hexdigest()!=digest):
        raise ValueError(f"unexpected size or SHA-256: {path}")
    return raw


def placement(raw):
    slots=sorted((slot,g) for g,slot in enumerate(struct.unpack("<2565i",raw)) if slot>=0)
    if not 0<len(slots)<=642 or any(i!=slot for i,(slot,g) in enumerate(slots)):
        raise ValueError("invalid local expert placement")
    keys=[g for _,g in slots]
    return struct.pack("<I",len(keys))+raw+struct.pack("<642i",*(keys+[-1]*(642-len(keys)))),keys


def pack(a):
    dest=a.dest.resolve()
    dest.mkdir()
    hyper=json.loads((a.mixer/"manifest.json").read_text())
    dn=json.loads((a.dn/"manifest.json").read_text())["matrices"]
    sparse=json.loads((a.qsa/"manifest.json").read_text())
    residual=checked(a.run/"opening.f32",48*163840)
    ext=a.experts.resolve()
    desc=(ext/"experts.vmdk").read_text().splitlines()
    extent_lines=[l for l in desc if l.startswith("RW ")]
    if sum(int(l.split()[1]) for l in extent_lines)!=EXPERT_CAPACITY:
        raise ValueError("unexpected expert disk capacity")
    for name in {l.split('"')[1] for l in extent_lines}:
        if Path(name).name!=name:
            raise ValueError(name)
        (dest/name).symlink_to((ext/name).resolve(strict=True))
    meta=[]
    layouts={}
    maximum=0
    sector=EXPERT_CAPACITY
    for layer in ([0] if a.layer_zero_only else range(1,48)):
        tag=f"L{layer:02d}"
        is_sparse=layer%4==3
        def field(rank,name,size):
            return checked(a.run/"trace"/f"{tag}-r{rank}-{name}.bin",size)
        def matrix(name):
            filename=f"{tag}-{name}.bin"
            return checked(a.qsa/filename,digest=sparse[filename]["sha256"])
        data=bytearray(512)
        layout={}
        def add(key,body):
            data.extend(bytes(-len(data)%512))
            layout[key]=(len(data),len(body))
            data.extend(body)
        for name,phase in (("attn_mix","attn"),("fm_mix","mlp")):
            key=f"{tag}-{phase}"
            add(name,checked(a.mixer/(key+".bin"),6894080,hyper[key]["sha256"]))
        if a.packed is None:
            router = field(0,"router-q",528*2560) + field(0,"router-s",528*2560//64)
        else:
            router = checked(a.packed / f"{tag}-router.bin", 528 * (2560 + 2560 // 64))
        add("fm_router",router)
        maps=bytearray()
        owners=[]
        refs=bytearray()
        for r in range(4):
            packed,keys=placement(field(r,"group-map",2565*4))
            maps.extend(packed)
            owners.extend(keys)
            refs.extend(b"".join(field(r,k,n) for k,n in FM_REFS))
            refs.extend(residual[layer*163840:(layer+1)*163840])
        if sorted(owners)!=list(range(2565)):
            raise ValueError(f"{tag} placement is incomplete")
        add("fm_maps",maps)
        add("fm_refs",refs)
        if is_sparse:
            add("qs_norm",checked(a.norms/f"{tag}-norms.bin",1536))
            add("qs_qkv",b"".join(matrix(f"r{r}-qkv") for r in range(4)))
            add("qs_index",matrix("index"))
            add("qs_out",b"".join(matrix(f"r{r}-out") for r in range(4)))
            add("qs_refs",b"".join(field(r,k,n) for r in range(4) for k,n in QS_REFS))
            add("qs_cache",b"".join(field(0,k,n) for k,n in QS_CACHE))
        else:
            if any(field(r,"step",4)!=b"\x01\x00\x00\x00" or field(r,"accepted",4)!=bytes(4) for r in range(4)):
                raise ValueError("unexpected sequence state")
            add("dn_params",b"".join(field(r,k,n) for r in range(4) for k,n in DN_PARAMS))
            add("dn_refs",b"".join(field(r,k,n) for r in range(4) for k,n in DN_REFS))
            weights=bytearray()
            for r in range(4):
                for m,size,qsize in (("in",5406720,5242880),("out",2027520,1966080)):
                    item=dn[f"{tag}-r{r}-dn_{m}"]
                    if item["scale_offset"]!=qsize:
                        raise ValueError(item)
                    weights.extend(checked(a.dn/item["file"],size,item["sha256"]))
            add("dn_weights",weights)
        data.extend(bytes(-len(data)%512))
        struct.pack_into("<8sIIII",data,0,b"QFNTRNK1",1,layer,int(is_sparse),len(data))
        for key,entry in layout.items():
            if layouts.setdefault(key,entry)!=entry:
                raise ValueError(f"{tag} inconsistent offset/size for {key}")
        filename=f"opening-{tag}.bin"
        (dest/filename).write_bytes(data)
        meta.append(dict(layer=layer,sector=sector,bytes=len(data),crc32=zlib.crc32(data),
                         sha256=hashlib.sha256(data).hexdigest()))
        extent_lines.append(f'RW {len(data)//512} FLAT "{filename}" 0')
        sector+=len(data)//512
        maximum=max(maximum,len(data))
    # A single attached read-only disk preserves the expert sectors and queue.
    lines=[l for l in desc if not l.startswith(("RW ","ddb."))]
    (dest/"trunk.vmdk").write_text("\n".join(lines+extent_lines+['ddb.adapterType = "ide"'])+"\n")
    constants=[f"%define TR_{k.upper()} {v[0]}" for k,v in layouts.items()]
    constants += [f"%define TR_CAPACITY {sector}",f"%define TR_BUFFER_SIZE {maximum}"]
    (dest/"tr_constants.inc").write_text("\n".join(constants)+"\n")
    (dest/"tr_records.inc").write_text("".join(
        f"    dd {m['sector']},{m['bytes']},0x{m['crc32']:08x},{m['layer']}\n" for m in meta))
    (dest/"packets.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(f"{len(meta)} immutable packets, {sum(m['bytes'] for m in meta)} bytes, {maximum}-byte working window.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("run","mixer","dn","qsa","norms","experts","dest"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--packed", type=Path, help="Use the offline checkpoint router weights")
    parser.add_argument("--layer-zero-only", action="store_true", help="Build the reusable layer 0 packet")
    pack(parser.parse_args())

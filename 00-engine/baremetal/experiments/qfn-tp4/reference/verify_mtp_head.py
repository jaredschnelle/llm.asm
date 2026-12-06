"""Verify the balanced draft vocabulary on stock head inputs, then capture draft logits."""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

import numpy as np

from check_head_reference import check as check_trunk
from verify_mtp_router import cpu_w8_block
from verify_mtp_final import ACT, H, RECIPES, archived, checked, idle, same, sha

RANKS=4
N=16384
VOCAB=248320
QSIZE=N*H
GEMV="1b2a617d9de50b1a597032a33e29961d8f0f2da5a10ad802592cbeee79bcf3ee"
OPS="0cf3c0b376de078907f8a0a345ac92a430cf13ae877234a53fb45bbbfeb412a9"


@contextmanager
def draft_fields(media):
    layout=json.loads((media/"draft-layout.json").read_bytes())
    descriptor=media/"draft.vmdk"
    valid=json.loads((RECIPES/"mtp/media-verification.json").read_bytes())
    same(sha(descriptor),valid["descriptor_sha256"],"draft disk descriptor")
    extents=[ln.split() for ln in descriptor.read_text().splitlines() if ln.startswith("RW ")]
    last=extents[-1]
    same(last[2:],["FLAT",'"draft-weights.bin"',"0"],"final disk extent")
    base=sum(int(row[1]) for row in extents[:-1])
    same(base,layout["base_sectors"],"draft disk base")
    def read(disk,name,size,digest):
        field=layout["fields"][name]
        same((field["bytes"],field["sha256"]),(size,digest),name)
        off=(field["sector"]-base)*512
        if off<0 or off+size>int(last[1])*512:
            raise ValueError(f"Head field outside disk extent: {name}")
        disk.seek(off);v=disk.read(size)
        same(hashlib.sha256(v).hexdigest(),digest,name)
        return v
    with (media/"draft-weights.bin").open("rb") as disk:
        yield lambda name,size,digest: read(disk,name,size,digest)


def shards(media):
    pins=json.loads((RECIPES/"mtp/balanced-head-weights.json").read_bytes())["ranks"]
    with draft_fields(media) as read:
        for rank in range(RANKS):
            pin=pins[rank]
            same((pin["rank"],pin["rows"],pin["columns"]),(rank,N,H),"balanced rank geometry")
            prefix=f"MTP-r{rank}-head"
            yield read(prefix+".w8",QSIZE+QSIZE//64,pin["sha256"]), read(prefix+"-map.bin",N*4,pin["map_sha256"])


def local_pairs(raw,mapping):
    logits=np.frombuffer(raw,"<f4").reshape(-1,N)
    if not np.isfinite(logits).all():
        raise ValueError("Nonfinite balanced head logit")
    indices=logits.argmax(axis=1)  # Local ties use the first weight row, before mapping.
    ids=np.frombuffer(mapping,"<i4")
    return b"".join(struct.pack("<fi",v[i],ids[i]) for v,i in zip(logits,indices))


def global_ids(pairs):
    rows=[list(struct.iter_unpack("<fi",p)) for p in pairs]
    if len(rows)!=4 or len({len(r) for r in rows})!=1:
        raise ValueError("Unbalanced rank pairs")
    return b"".join(struct.pack("<i",max(group,key=lambda p:(p[0],-p[1]))[1]) for group in zip(*rows))


def cpu_scores(weights,source):
    predicted=np.empty((len(source)//ACT,N),dtype="<f4")
    for start in range(0,N,256):
        stop=start+256
        quant=memoryview(weights)[start*H:stop*H]
        scale=memoryview(weights)[QSIZE+start*H//64:QSIZE+stop*H//64]
        predicted[:,start:stop]=cpu_w8_block(quant,scale,source,2)
    return predicted


def check_scores(predicted,raw):
    target=np.frombuffer(raw,"<f4").reshape(predicted.shape)
    error=float(np.max(np.abs(predicted-target)))
    if not np.isfinite(error) or error>2e-5*max(1.,float(np.max(np.abs(target)))):
        raise ValueError(f"CPU two-warp replay exceeds the logit tolerance: {error}")
    return error


def cpu_control(weights,source,logits):
    pairs=[]
    largest=0.
    for (w,mapping),raw in zip(weights,logits):
        predicted=cpu_scores(w,source)
        largest=max(largest,check_scores(predicted,raw))
        pairs.append(local_pairs(predicted.tobytes(),mapping))
    return list(struct.unpack("<4i",global_ids(pairs))),largest


def archive(args,weights):
    same((sha(args.gemv),sha(args.ops)),(GEMV,OPS),"pinned head cubins")
    _,source=archived(args.trunk)
    control=check_trunk(args.trunk)
    by_id=np.empty((4,VOCAB),dtype="<f4")
    for rank in range(4):
        prefix=args.trunk/"trace"/f"L48-r{rank}-head"
        ids=np.fromfile(str(prefix)+"-map.bin",dtype="<i4")
        logits=np.fromfile(str(prefix)+"-logits.bin",dtype="<f4").reshape(4,VOCAB//4)
        by_id[:,ids]=logits
    mapped=np.concatenate([np.frombuffer(idx,"<i4") for _,idx in weights])
    if mapped.min()<0 or mapped.max()>=VOCAB or len(np.unique(mapped))!=4*N:
        raise ValueError("Invalid global draft token map")
    logits=[by_id[:,np.frombuffer(idx,"<i4")].tobytes() for _,idx in weights]
    pairs=[local_pairs(v,idx) for v,(_,idx) in zip(logits,weights)]
    ids=list(struct.unpack("<4i",global_ids(pairs)))
    direct=mapped[np.argmax(by_id[:,mapped],axis=1)]
    if not np.all(by_id[np.arange(4),direct]==by_id[np.arange(4),ids]):
        raise ValueError("Distributed selection missed the maximum")
    ties=np.zeros((1,N),dtype="<f4");ties[0,1]=ties[0,1024]=1.
    reversed_map=np.arange(N-1,-1,-1,dtype="<i4").tobytes()
    same(local_pairs(ties.tobytes(),reversed_map),struct.pack("<fi",1.,N-2),"local row tie")
    same(global_ids([struct.pack("<fi",2.,i) for i in (88,9,12,41)]),struct.pack("<i",9),"global ID tie")
    predicted,error=cpu_control(weights,source,logits)
    same(predicted,ids,"CPU draft head choices on archived inputs")
    return dict(cpu_two_warp_ids=predicted,cpu_vs_archived_max_abs=error,draft_tokens=4*N,reference_logits=4*4*N,trunk_ids=control["greedy_ids"],draft_subset_ids=ids,
                disk_bytes_verified=sum(len(w)+len(idx) for w,idx in weights),
                control_warps=1,stock_draft_warps=2,local_and_global_ties_checked=True),source,logits


class StockHead:
    def __init__(self,args):
        from verify_boundary import Device,call
        call("cuInit",0)
        self.dev=d=Device("0000:81:00.0")
        d.load(args.gemv,{"project":"14gemv_w8_kernelE"})
        d.load(args.ops,{"local":"19argmax_local_kernelE","global":"19argmax_final_kernelE"})
        for key,size in (("x",4*ACT),("log",4*N*4+16),("pairs",4*8+16),("all",4*4*8),("ids",4*4+16)):
            d.alloc(key,size)

    def score(self,x,mapping,warps,tiled=False):
        from verify_boundary import U
        d=self.dev;m=len(x)//ACT
        d.put("x",x);poison=b"\xff"*(4*N*4+16);d.put("log",poison)
        tiles=N//2 if tiled else N
        for start in range(0,N,tiles):
            d.kernel("project",(tiles//16,1),32*warps,U(d.mem["w"]+start*H),
                     U(d.mem["w"]+QSIZE+start*H//64),H,"x",H,U(d.mem["log"]+start*4),N,m)
        buf=d.get("log",len(poison))
        same(buf[m*N*4:],poison[m*N*4:],"logit bounds");raw=buf[:m*N*4]
        d.put("pairs",b"\xff"*(4*8+16))
        d.kernel("local",(m,1),1024,"log",N,0,"pairs","map")
        pairs=local_pairs(raw,mapping)
        same(d.get("pairs",48),pairs+b"\xff"*(48-m*8),"local pair and guard")
        return raw,pairs

    def finish(self,pairs):
        d=self.dev
        ids=global_ids(pairs);m=len(ids)//4
        d.put("all",b"".join(pairs));d.put("ids",b"\xff"*32)
        d.kernel("global",(1,1),32,"all",4,m,"ids")
        same(d.get("ids",32),ids+b"\xff"*(32-len(ids)),"global IDs and guard")
        return ids


def capture(args,weights,source,control):
    if args.output.exists():raise FileExistsError(args.output)
    digest=sha(args.receipt);meta=json.loads(args.receipt.read_bytes())
    if meta["trunk_archive"]!="bit-identical BF16 on all four ranks" or meta["row_counts"]!=[1,2,3,4]:
        raise ValueError("Final mixer capture lacks matching trunk control")
    inputs={}
    for m in range(1,5):
        for tag,count in (("",m),("prefill-",1)):
            key=f"rows-{m}/{tag}x.bf16"
            inputs[m,tag]=checked(args.receipt.parent/key,count*ACT,meta["output_sha256"][key])
        same(inputs[m,"prefill-"],inputs[m,""][-ACT:],"final mixer prefill row")
    idle()
    stock=StockHead(args);groups={case:[] for case in inputs}
    archive_pairs=[];max_delta=0.;draft_cpu_error=0.
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        out=Path(tmp)/"head";out.mkdir();hashes={}
        def save(key,raw):
            f=out/key;f.parent.mkdir(exist_ok=True);f.write_bytes(raw);hashes[key]=sha(f)
        for rank,(w,mapping) in enumerate(weights):
            stock.dev.put("w",w);stock.dev.put("map",mapping)
            # Compare the full-head reduction order to reindexed archived logits.
            raw,_=stock.score(source,mapping,1)
            same(raw,control[rank],"archived target-head subset")
            raw,pairs=stock.score(source,mapping,2)
            delta=float(np.max(np.abs(np.frombuffer(raw,"<f4")-np.frombuffer(control[rank],"<f4"))))
            max_delta=max(max_delta,delta);archive_pairs.append(pairs)
            for m in range(1,5):
                for tag in ("","prefill-"):
                    case=m,tag
                    raw,pairs=stock.score(inputs[case],mapping,2)
                    draft_cpu_error=max(draft_cpu_error,check_scores(cpu_scores(w,inputs[case]),raw))
                    same(stock.score(inputs[case],mapping,2,True),(raw,pairs),"tiled two-warp draft head")
                    prefix=f"rows-{m}/{tag}r{rank}-"
                    if tag=="": full=raw
                    else: same(raw,full[-N*4:],"prefill logits versus last decode row")
                    save(prefix+"logits.f32",raw);save(prefix+"pairs.bin",pairs);groups[case].append(pairs)
        selected=stock.finish(archive_pairs)
        for (m,tag),pairs in groups.items():
            save(f"rows-{m}/{tag}ids.i32",stock.finish(pairs))
        same(sha(args.receipt),digest,"final mixer receipt changed")
        record=dict(final_mixer_sha256=digest,output_sha256=hashes,rank_rows=N,stock_warps=2,
                    archived_one_warp="bit-identical on all four shards",two_warp_tiled="bit-identical",
                    archived_two_warp_ids=list(struct.unpack("<4i",selected)),archived_two_warp_max_abs=max_delta,
                    draft_cpu_max_abs=draft_cpu_error,
                    reference_transport="CPU gather of four logical ranks on 8c4c",physical_four_card_uefi="pending")
        (out/"draft-head.json").write_text(json.dumps(record,indent=2)+"\n");out.rename(args.output)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="mode",required=True)
    for mode in ("audit","capture"):
        c=sub.add_parser(mode)
        for arg in ("gemv","ops","trunk","media")+(("receipt","output") if mode=="capture" else ()):
            c.add_argument(arg,type=Path)
    a=p.parse_args();w=list(shards(a.media));record,src,logits=archive(a,w)
    if a.mode=="audit":print(json.dumps(record,indent=2))
    else:capture(a,w,src,logits)

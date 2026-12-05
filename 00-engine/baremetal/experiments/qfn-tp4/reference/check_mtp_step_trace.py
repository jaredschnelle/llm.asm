"""Exercise the trace validator with partial acceptance and deliberate cache/state faults."""
import argparse
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

from trace_mtp_steps import FIRST, PROMPT, ROW, KV_ROW, TAIL_ROW, TAIL_ROWS, owned, validate


def ints(*items):
    return struct.pack(f"<{len(items)}i",*items)


def write_case(out, archive, prompt, *, ffn=False,routes=False,experts=False,output=False):
    pos=PROMPT
    bad=lambda x:(x+1)%248320
    v=[archive[0],archive[1],bad(archive[2]),archive[3]]
    history=prompt[-2:]
    commit=70
    # Positive scales for the four previously committed prompt positions.
    data=bytes(1024)+struct.pack("<4f",1,1,1,1)
    kv={p:data for p in range(FIRST,PROMPT)}
    tail=bytearray(TAIL_ROWS*TAIL_ROW)
    for step,a in enumerate((1,2)):
        base=pos-PROMPT
        target=archive[base+1:base+5]
        draft=[archive[base+a+2],archive[base+a+3],bad(archive[base+a+4])]
        fields={"pre-v":ints(*v),"pre-pos":ints(pos,commit),"pre-history":ints(*history),
                "accepted":ints(a),"emitted":ints(a+1,*target[:a+1])}
        commit=a+1;history=(history+v[:commit])[-2:]
        v=[target[a],*draft];new=pos+commit
        fields.update({"post-pos":ints(new,commit),"post-history":ints(*history),"post-v":ints(*v)})
        per=[{} for _ in range(4)]
        plans=[[2048,r*512,512,0] for r in range(4)]
        if step==0:
            for rank,plan in enumerate(plans):
                rows=[p for p in range(PROMPT) if owned(plan,p)]
                for key,part in (("k",data[:512]),("v",data[512:1024]),("ks",data[1024:1032]),("vs",data[1032:])):
                    per[rank]["prefix-"+key]=part*len(rows)
                per[rank]["prefix-pool"]=bytes(256*sum(p%4==3 for p in rows))
        carry=None
        for j,(p,m) in enumerate(((pos,4),(new,1),(new+1,1))):
            k=f"p{j}-"
            fields[k+"pos"]=ints(p);sel=a if j==0 else 0
            ids=[51]*m;ids[sel]=draft[j]
            fields[k+"tokens"]=ints(*(target if j==0 else [draft[j-1]]))
            fields[k+"ids"]=ints(*ids)
            fields[k+"input"]=carry if j else bytes(ROW*m)
            final=b"".join(struct.pack("<f",16*step+4*j+i+1)*(ROW//4) for i in range(m))
            fields[k+"combined"]=final;fields[k+"final"]=final
            fields[k+"carry"]=carry=final[sel*ROW:(sel+1)*ROW]
            fields[k+"attention-input"]=bytes(5120*m);fields[k+"attention-inject"]=bytes(16*m)
            if output:
                fields[k+"head-xh"]=struct.pack("<e",2.)*(m*2560)
                for rank in range(4):
                    per[rank][k+"head-pair"]=b"".join(
                        struct.pack("<fi",4. if rank==(step+j+t)%4 else float(rank),
                                    tok if rank==(step+j+t)%4 else bad(tok)) for t,tok in enumerate(ids))
            if routes:
                import numpy as np
                from verify_mtp_router import job_rows
                lg=np.zeros((m,528),"<f4")
                for row in range(m):
                    lg[row,((step*71+j*19+row*13+np.arange(10))%512)]=np.arange(1,11)
                ids=np.argsort(-lg[:,:512],axis=1,kind="stable")[:,:10].astype("<i4")
                w=np.exp(np.arange(10,0,-1,dtype="<f8")-10);w=(w/w.sum()).astype("<f4")
                fields[k+"route-logits"]=lg.tobytes();fields[k+"route-ids"]=ids.tobytes()
                fields[k+"route-weights"]=w.tobytes()*m;fields[k+"route-shared"]=struct.pack("<f",0.5)*m
                for rank in range(4):
                    keys,_,values=job_rows(rank,ids.tobytes(),fields[k+"route-weights"],fields[k+"route-shared"])
                    per[rank][k+"job-count"]=ints(len(keys))
                    per[rank][k+"job-weights"]=values.tobytes()
                    if experts:
                        active=(values!=0).astype("<f2")*(rank+1)
                        per[rank][k+"expert-act"]=np.repeat(active[:,:,None],128,axis=2).tobytes()
            if ffn:
                # Each rank contributes a distinct exact integer. The two collective
                # updates cancel, so the existing expected final carry stays valid.
                fields[k+"attention-inject"]=struct.pack("<4f",1,2,-1,0.5)*m
                fields[k+"ffn-inject"]=fields[k+"attention-inject"]
                fields[k+"attention-sum"]=struct.pack("<f",10.)*(m*2560)
                fields[k+"ffn-residual"]=b"".join(
                    struct.pack("<f",16*step+4*j+t+1+10*gate)*2560
                    for t in range(m) for gate in (1,2,-1,0.5))
                fields[k+"ffn-x"]=struct.pack("<H",0x3f80)*(m*2560)
                fields[k+"ffn-xh"]=struct.pack("<e",1.)*(m*2560)
                fields[k+"head-x"]=struct.pack("<H",0x4000)*(m*2560)
            def snapshot(tag):
                fields[k+"tail-"+tag]=bytes(tail)
                for rank,plan in enumerate(plans):
                    per[rank][k+"kv-"+tag]=b"".join(kv[i] for i in sorted(kv) if owned(plan,i))
            snapshot("in")
            index=bytearray()
            for i in range(m):
                x=2**(step+j+i)
                tailrow=struct.pack("<f",x)*128
                at=(p+i)%TAIL_ROWS*TAIL_ROW
                tail[at:at+TAIL_ROW]=tailrow
                index.extend(bytes(512*4)+tailrow)
                fields[k+f"prepared-kv-{i}"]=struct.pack("<1024f",*([x]*512+[-x]*512))
                kv[p+i]=b"\x7e"*512+b"\xfe"*512+struct.pack("<4f",*([x/448]*4))
            fields[k+"index-projection"]=bytes(index)
            for rank in range(4):
                per[rank][k+"qkv-projection"]=b"".join(bytes(3584*4)+fields[k+f"prepared-kv-{t}"][2048:] for t in range(m))
                per[rank][k+"score-layout"]=ints(rank*6,(rank+1)*6,8,0,0,1,0)
                rows=[]
                for t in range(m):
                    count=sum(owned(plans[rank],vpos) for vpos in range(p+t+1))
                    rows.append((bytes(1024)+struct.pack("<ff",0. if count else -float("inf"),float(count)))*24)
                per[rank][k+"softmax-part"]=b"".join(rows)
                per[rank][k+"attention-output"]=bytes(m*3072)
                per[rank][k+"output-partial"]=struct.pack("<f",rank+1)*(m*2560) if ffn else bytes(m*10240)
                if ffn:per[rank][k+"expert-part"]=struct.pack("<f",-(rank+1))*(m*2560)
                for t in range(m):per[rank][k+f"prepared-q-{t}"]=bytes(6144)
            snapshot("out")
        for rank in range(4):
            for key,value in {**fields,**per[rank],"layout":ints(*plans[rank])}.items():
                (out/f"s{step}-r{rank}-{key}").write_bytes(value)
        pos=new


def check(reference):
    fail=[("s0-r0-accepted",0),("s1-r0-pre-history",0),("s1-r0-pre-v",4),
          ("s0-r0-p1-pos",0),("s0-r0-p1-tokens",0),("s0-r0-p1-input",31),
          ("s0-r0-p0-carry",0),("s0-r0-post-v",12),("s0-r2-p1-kv-out",0),
          ("s0-r2-p2-kv-in",0),("s0-r0-p0-tail-out",0),("s0-r0-p1-index-projection",512*4+3),
          ("s0-r2-p0-prepared-kv-0",3),("s0-r2-p0-kv-out",4*KV_ROW+1024)]
    fail.extend([("s0-r2-prefix-v",66*512),("s0-r1-prefix-ks",3),
                 ("s0-r0-prefix-k",0),("s0-r3-p1-qkv-projection",3584*4)])
    fail.extend([("s1-r2-p1-score-layout",12),("s0-r3-p1-softmax-part",4)])
    fail.extend([("s1-r2-p1-ffn-residual",1),("s0-r0-p1-attention-sum",0),
                 ("s1-r0-p2-ffn-xh",0),("s0-r0-p0-head-x",0)])
    fail.extend([("s0-r2-p0-route-ids",0),("s1-r3-p0-route-shared",2),("s0-r1-p0-job-count",0),("s1-r2-p1-job-weights",0)])
    # Flip an inactive row of the first selected group to a nonzero subnormal.
    fail.append(("s0-r0-p0-expert-act",256))
    fail.extend([("s0-r0-p0-head-pair",4),("s1-r0-p2-head-xh",0)])
    coverage={}
    for case in ("rank-0","rank-1"):
        ids=list(struct.unpack("<512i",(reference/(case+"-output.i32")).read_bytes()))
        prompt=list(map(int,(reference/(case+".ids")).read_text().strip().split(",")))
        log="generated: "+" ".join(map(str,ids[:9]))+"\n"
        with TemporaryDirectory() as tmp:
            folder=Path(tmp);write_case(folder,ids,prompt,ffn=True,routes=True,experts=True,output=True)
            good=validate(folder,log,ids,prompt)
            for name,offset in fail:
                p=folder/name;raw=p.read_bytes();changed=bytearray(raw);changed[offset]^=1
                if name.endswith("prefix-k"):changed[offset]=127
                if name.endswith("prefix-ks"):changed[:4]=bytes(4)
                p.write_bytes(changed)
                try:
                    validate(folder,log,ids,prompt)
                except ValueError:
                    pass
                else:
                    raise AssertionError("Accepted bad trace "+name)
                p.write_bytes(raw)
            coverage[case]=dict(files=len(good["file_sha256"]),steps=len(good["steps"]),rejected_faults=len(fail))
    return dict(execution="directed CPU file fixtures with archived prompts",cases=coverage,physical_stock_trace="pending")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("reference",type=Path)
    print(json.dumps(check(p.parse_args().reference),indent=2))

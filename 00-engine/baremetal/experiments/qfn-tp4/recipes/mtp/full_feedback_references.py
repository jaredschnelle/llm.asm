"""Build guarded reference states for two consecutive MTP3 steps in each prompt."""
import hashlib
import json
from pathlib import Path
import struct

from feedback_cases import PAD, WORDS
from verify_mtp_full_scores import source


def step_states(state, targets, heads):
    """Apply the stock scalar rules independently of the guest's four device kernels."""
    if len(targets)!=4 or list(map(len,heads))!=[4,1,1]:
        raise ValueError("Unexpected speculative step width")
    before=state.copy()
    state[4:8]=targets
    accepted=next((i for i in range(3) if state[i+1]!=targets[i] or targets[i] in (248044,248046)),3)
    count=accepted+1
    state[11]=state[8]
    state[8:10]=[state[8]+count,count]
    state[13]=accepted
    state[15:17]=(state[15:17]+state[:count])[-2:]
    state[19:20+count]=[count,*targets[:count]]
    snapshots=[]
    for j,ids in enumerate(heads):
        if j:
            before=state.copy()
            state[11]=state[8]+j-1
        ready=state.copy()
        state[25+j]=ids[0 if j else accepted]
        if j==2:
            state[:4]=[targets[accepted],*state[25:28]]
        snapshots.append((before,ready,state.copy()))
    return snapshots


def write_feedback(build,records):
    if len(records)!=12:raise ValueError("Expected twelve feedback calls")
    raw=b"".join(struct.pack("<32i",*s) for call in records for s in call)
    (build/"md_feedback.bin").write_bytes(raw)
    return dict(calls=12,seeded_requests=2,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def pack_feedback(build,trace,cases):
    records=[]
    for case in ("rank-0","rank-1"):
        state=[PAD]*WORDS
        for step in range(len(cases[case]["steps"])):
            def read(name,count):
                def rank(r):
                    key=f"s{step}-r{r}-{name}"
                    return source(trace/case,cases[case]["file_sha256"],key,count*4)
                raw=rank(0)
                if any(rank(r)!=raw for r in range(1,4)):raise ValueError("Feedback replicas differ for "+name)
                return list(struct.unpack(f"<{count}i",raw))
            def compare(actual,reference,name):
                if actual!=reference:raise ValueError(f"Feedback mismatch at {case} step {step} {name}")
            for region,field in ((slice(0,4),"pre-v"),(slice(8,10),"pre-pos"),(slice(15,17),"pre-history")):
                expected=read(field,region.stop-region.start)
                if step==0:state[region]=expected
                else:compare(state[region],expected,field)
            targets=read("p0-tokens",4)
            heads=[read(f"p{j}-ids",m) for j,m in enumerate((4,1,1))]
            snapshots=step_states(state,targets,heads)
            compare([state[13]],read("accepted",1),"acceptance")
            compare(state[19:20+state[9]],read("emitted",1+state[9]),"emitted")
            compare(state[:4],read("post-v",4),"next proposals")
            compare(state[8:10],read("post-pos",2),"position")
            compare(state[15:17],read("post-history",2),"history")
            for j,(_,ready,_) in enumerate(snapshots):
                compare([ready[11]],read(f"p{j}-pos",1),"draft position")
                if j:compare([ready[24+j]],read(f"p{j}-tokens",1),"chained input")
            records.extend(snapshots)
    return write_feedback(build,records)


def install_feedback_kernels(build,directory):
    pins=json.loads(Path(__file__).with_name("accept-check.json").read_bytes())["kernels"]
    for name in ("accept","draft0","setpos","next"):
        path=build/f"mv-{name}.sass"
        raw=(directory/"next.sass").read_bytes() if name=="next" else path.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=pins[name]["sha256"]:
            raise ValueError("Unexpected stock feedback kernel "+name)
        if name=="next":path.write_bytes(raw)

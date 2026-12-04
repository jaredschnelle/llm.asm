from pathlib import Path
import hashlib
import json
import struct
import sys

measure, prompt_file, output=map(Path,sys.argv[1:])
prompts=prompt_file.read_bytes()
assert len(prompts)==2188*4
saved=json.loads((measure/"expected-prompts.json").read_text())
profiles={}
for profile in ("stock0","stock3"):
    rows=[json.loads(l) for l in (measure/(profile+".jsonl")).read_text().splitlines()]
    result={}
    for name in ("rank-0","rank-1"):
        observed=set()
        for row in rows:
            if row["fixture"]!=name or row["rep"]<0: continue
            trace=row["trace"]
            assert trace["prompt_ids_sha256"]==saved[name]["prompt_ids_sha256"]
            ids=trace["token_ids"]
            assert len(ids)==trace["completion_tokens"]==512
            raw=struct.pack("<512I",*ids)
            assert hashlib.sha256(raw).hexdigest()==row["output_ids_sha256"]
            observed.add(raw)
        assert len(observed)==1
        result[name]=observed.pop()
    profiles[profile]=result
assert profiles["stock0"]==profiles["stock3"]
with output.open("xb") as f:
    for i,name in enumerate(("rank-0","rank-1")):
        raw=prompts[i*1094*4:(i+1)*1094*4]
        assert hashlib.sha256(raw).hexdigest()==saved[name]["prompt_ids_sha256"]
        f.write(raw); f.write(profiles["stock0"][name])
        print(name,"512 matching Linux drafting-off and MTP3 output IDs",hashlib.sha256(profiles["stock0"][name]).hexdigest())

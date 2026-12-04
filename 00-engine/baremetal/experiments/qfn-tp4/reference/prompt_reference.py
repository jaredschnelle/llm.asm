"""Recreate both saved prompts and prepare independent reference data for the OVMF reader."""
from pathlib import Path
import hashlib
import json
import struct
import sys
from jinja2 import Environment
from tokenizers import Tokenizer

model, measure, disk, out = map(Path,sys.argv[1:])
out.mkdir()
catalog=json.loads((disk/"catalog.json").read_text())
fixtures=json.loads((measure/"fixtures.json").read_text())
saved=json.loads((measure/"expected-prompts.json").read_text())
jinja=Environment(trim_blocks=True,lstrip_blocks=True,extensions=["jinja2.ext.loopcontrols"])
template=jinja.from_string((model/"chat_template.jinja").read_text())
tokenizer=Tokenizer.from_file(str(model/"tokenizer.json"))
embed=catalog["model.language_model.embed_tokens.weight"]
assert embed["kind"]==2 and embed["shape"]==[248320,2560]
with Path(embed["source"]).open("rb") as f, (out/"embeddings.bf16").open("xb") as gold, (out/"prompt-ids.i32").open("xb") as ids:
    for name in ("rank-0","rank-1"):
        body=fixtures[name]["body"]
        text=template.render(messages=body["messages"],tools=None,add_generation_prompt=True,**body["chat_template_kwargs"])
        tokens=tokenizer.encode(text,add_special_tokens=False).ids
        raw=struct.pack(f"<{len(tokens)}I",*tokens)
        assert len(tokens)==saved[name]["prompt_tokens"]==1094
        assert hashlib.sha256(text.encode()).hexdigest()==saved[name]["rendered_sha256"]
        assert hashlib.sha256(raw).hexdigest()==saved[name]["prompt_ids_sha256"]
        ids.write(raw)
        for token in tokens:
            assert 0 <= token < embed["shape"][0]
            f.seek(embed["offset"]+token*5120)
            row=f.read(5120)
            assert len(row)==5120
            gold.write(row)
        print(name,len(tokens),hashlib.sha256(raw).hexdigest())
# Check both ends of every tensor and packed range, including n-gram and MTP.
# Position and name lookup come from firmware; expected bytes are read from original files.
with (out/"probes.bin").open("xb") as probes:
    for spec in sorted(catalog.values(),key=lambda x:x["id"]):
        n=spec["bytes"]; width=min(n,32)
        with open(spec["source"],"rb") as f:
            f.seek(spec["offset"]); first=f.read(width)
            f.seek(spec["offset"]+n-width); last=f.read(width)
        assert len(first)==len(last)==width
        probes.write(struct.pack("<QQ",int(spec["id"],16),n)+first.ljust(32,b"\0")+last.ljust(32,b"\0"))
(out/"constants.inc").write_text(f'%define QFN_EMBED_ID 0x{embed["id"]}\n%define QFN_COUNT {len(catalog)}\n')
print("Prompt embedding reference bytes",(out/"embeddings.bf16").stat().st_size)

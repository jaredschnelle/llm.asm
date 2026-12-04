"""Pack checked owner and expert rows in prompt order for firmware comparison."""
import argparse
import hashlib
import json
from pathlib import Path

from prompt_schedule_reference import sha
from verify_batch_router import FIELDS, prefix


def prepare(capture, out):
    owners = json.loads((capture/"owners.json").read_text())
    if owners["layer"] != 1:
        raise ValueError("expected layer-one owners")
    out.mkdir()
    cases = {}
    for name in ("rank-0","rank-1"):
        case = out/name
        case.mkdir()
        records = owners["cases"][name]
        ranks = [dict(rank=r,fields={},segments={"moe":[[0,1094,1094]],"ple":[[0,1094,1094]]}) for r in range(4)]
        widths = {field:width for field,width in FIELDS.values()}
        widths.update({"ff-input.bf16":5120,"expert-partial.f32":10240})
        for field,width in widths.items():
            for r in (range(4) if field=="expert-partial.f32" else [0]):
                source = case/f"r{r}-0-{field}"
                with source.open("xb") as stream:
                    for off in (0,512,1024):
                        stream.write(prefix(capture/name,records,field,width,off,r if field=="expert-partial.f32" else None))
                ranks[r]["fields"][field] = sha(source)
                if field!="expert-partial.f32":
                    for other in ranks[1:]:
                        other["fields"][field] = ranks[0]["fields"][field]
        field,stage = "layer-exit.f32","next"
        path = case/f"r0-0-{field}"
        with path.open("xb") as out_rows:
            for unit,(offset,n) in enumerate(records["geometry"][stage]):
                if out_rows.tell()!=offset*40960:
                    raise ValueError("noncontiguous residual capture")
                for rank in range(4):
                    data = (capture/name/f"{stage}-r{rank}-u{unit}-residual.f32").read_bytes()
                    record = records["units"][stage][str(unit)][str(rank)]
                    if (len(data)!=40960*(n*(rank+1)//4-n*rank//4) or
                            hashlib.sha256(data).hexdigest()!=record["residual.f32"]):
                        raise ValueError("invalid owner residual")
                    out_rows.write(data)
        if path.stat().st_size!=1094*40960:
            raise ValueError("short layer exit")
        digest = sha(path)
        for rank in ranks:
            rank["fields"][field] = digest
        cases[name] = ranks
    (out/"layer-exit.json").write_text(json.dumps(dict(layer=1,library_sha256=owners["library_sha256"],
        owner_sha256=sha(capture/"owners.json"),cases=cases),indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    prepare(args.capture,args.out)

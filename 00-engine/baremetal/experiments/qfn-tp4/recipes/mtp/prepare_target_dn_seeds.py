"""Prepare the 36-layer target DeltaNet seed descriptors using the matched Chevron capture."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import zlib

from target_dn_references import HIST, MATRIX, open_prefill_state

MANIFEST_SHA256="4c791c9a27736d71a127a2cf695d6ab3bbf133f7aceb59d50d729e2ec80a41e7"
LAYERS=tuple(layer for layer in range(48) if layer%4!=3)


def records(rows,read,cases):
    # [prompt][rank][DeltaNet slot], each record contains the little-endian
    # LBA and CRC32 of the convolution history followed by the recurrent matrix.
    if len(rows)!=8:
        raise ValueError("Expected two prompts with four rank tables each")
    table=bytearray()
    for prompt,case in enumerate(("rank-0","rank-1")):
        hashes=cases[case]["sha256"]
        for rank in range(4):
            row=rows[4*prompt+rank]
            if len(row)!=3+2*len(LAYERS):
                raise ValueError("Unexpected number of prefill sectors per rank")
            for slot,layer in enumerate(LAYERS):
                for field,size,lba in zip(("history","state"),(HIST,MATRIX),row[3+2*slot:5+2*slot]):
                    data=read(lba,size)
                    name=f"l{layer}-r{rank}-{field}.f32"
                    if hashlib.sha256(data).hexdigest()!=hashes[name]:
                        raise ValueError(f"Prefill state mismatch for {case}/{name} at sector {lba}")
                    table.extend(struct.pack("<II",lba,zlib.crc32(data)))
    return bytes(table)


def prepare(guest,descriptor,manifest):
    raw=manifest.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=MANIFEST_SHA256:
        raise ValueError("Unexpected matched 1094-token capture")
    with open_prefill_state(guest/"firmware/build",descriptor) as (rows,read):
        return records(rows,read,json.loads(raw)["cases"])


def install(guest,disk,manifest,trace,cases):
    from verify_mtp_full_scores import source
    seeds=prepare(guest,disk,manifest)
    build=guest/"firmware/build"
    expected=json.loads(manifest.read_bytes())["cases"]
    refs=bytearray()
    for case in ("rank-0","rank-1"):
        if trace:
            hashes=cases[case]["file_sha256"]
            for rank in range(4):
                for layer in (1,2):
                    for field,size in (("history",HIST),("state",MATRIX)):
                        raw=source(trace/case,hashes,f"s0-r{rank}-dn{layer}-{field}-in",size)
                        if hashlib.sha256(raw).hexdigest()!=expected[case]["sha256"][f"l{layer}-r{rank}-{field}.f32"]:
                            raise ValueError("Four-row trace differs from target prefill seed")
        for step in (0,1):
            n=4*40960
            if trace:
                replicas=[source(trace/case,hashes,f"s{step}-r{r}-prefix2-exit",n) for r in range(4)]
                if any(raw!=replicas[0] for raw in replicas[1:]):
                    raise ValueError("Rank disagreement in layer-two exit")
                refs.extend(replicas[0])
            else:
                refs.extend(bytes(n))
    (build/"tz_seeds.bin").write_bytes(seeds)
    (build/"tz_exits.bin").write_bytes(refs)
    return dict(last_layer=2,reference="matched stock MTP3" if trace else "absent-device control",
                seed_table_sha256=hashlib.sha256(seeds).hexdigest(),reference_bytes=len(refs),
                reference_sha256=hashlib.sha256(refs).hexdigest())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("guest","disk","manifest","output"):parser.add_argument(name,type=Path)
    args=parser.parse_args()
    table=prepare(args.guest,args.disk,args.manifest)
    with args.output.open("xb") as out:out.write(table)
    print(json.dumps(dict(execution="model disk compared with archived stock CUDA hashes",
        layers=len(LAYERS),prompts=2,ranks=4,tensors=2*4*len(LAYERS)*2,
        seed_bytes=2*4*len(LAYERS)*(HIST+MATRIX),table_bytes=len(table),
        table_sha256=hashlib.sha256(table).hexdigest()),indent=2))

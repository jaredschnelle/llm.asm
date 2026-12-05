"""Pack the stock draft router outputs and rank-local job lists for one fenced read per launch."""
import json
import struct
from pathlib import Path

from cache_references import sha

GROUP_BYTES = 506880
JOBS = 205
STRIDE = 32
SUBFIELDS = (0, 327680, 337920, 501760)
FIELDS = (("logits.f32", 528*4), ("ids.i32", 40), ("weights.f32", 40), ("shared.f32", 4))
# The first sixteen bytes guard the end of the split partials. Leave guards after every output.
LAYOUT = (("counter", 4), ("log", 4*528*4), ("ids", 4*40), ("weights", 4*40),
          ("shared", 4*4), ("jobs", JOBS*32), ("jw", JOBS*STRIDE*4), ("nj", 4))


def router_layout():
    offsets = {}
    size = 16
    for name, length in LAYOUT:
        size = (size+15) & ~15
        offsets[name] = size
        size += length+16
    return offsets,size


def encode_route(offsets,size,m,rank,fields,count,weights):
    expected = bytearray([0xa5])*size
    def put(name, raw):
        start = offsets[name]
        expected[start:start+len(raw)] = raw
    for name, raw in zip(("log","ids","weights","shared"), fields):
        put(name, raw)
    ids = list(struct.iter_unpack("<10i",fields[1]))
    if any(len(set(row)) != 10 or min(row)<0 or max(row)>=512 for row in ids):
        raise ValueError("Invalid top-10 IDs")
    selected = {e for row in ids for e in row} | {512}
    keys = [k for k in range(rank,2565,4) if k//5 in selected]
    n = len(keys)
    if n!=count or not 1<=n<=2*(10*m+1) or len(weights)!=4*n*m:
        raise ValueError("Invalid rank-local job count or weight rows")
    local=[k//4 for k in keys]
    for j,k in enumerate(keys):
        for t,row in enumerate(ids):
            e=k//5
            w=fields[3][4*t:4*t+4] if e==512 else bytes(4)
            if e in row:
                i=t*10+row.index(e)
                w=fields[2][4*i:4*i+4]
            if weights[4*(j*m+t):4*(j*m+t+1)] != w:
                raise ValueError("Job weight differs from the selected expert weight")
        start=offsets["jw"]+j*STRIDE*4
        expected[start:start+m*4]=weights[4*j*m:4*(j+1)*m]
    put("nj",struct.pack("<I",n))
    put("counter",bytes(4))
    return expected,keys,local


def render_reference(build,label,offsets,expected,local):
    n=len(local)
    bodies=[]
    path=label+".bin"
    (build/path).write_bytes(expected)
    bodies.append(f'{label}: incbin "build/{path}",0,{offsets["jobs"]}')
    for slot in local:
        ptrs = [f"BJ_GROUPS+{slot*GROUP_BYTES+v}" for v in SUBFIELDS]
        bodies.append("    dq "+",".join(ptrs))
    bodies.append(f'    incbin "build/{path}",{offsets["jobs"]+32*n}')
    return bodies


def pack_router(build, receipt, residual):
    here = Path(__file__).parent
    pins = json.loads((here/"router-check.json").read_bytes())["harness"]
    code = sha((build/"expert_router.sass").read_bytes())
    if code != pins["router_sass_sha256"]:
        raise ValueError("Unexpected stock router kernel")
    offsets,size=router_layout()
    asm = [f"%define MT_{k.upper()} (MT_RESULT+{v})" for k, v in offsets.items()]
    asm.extend([f"%define MT_BYTES {size}", "align 4, db 0", "mt_refs:"])
    bodies = []
    used = set()
    if receipt:
        record = json.loads(receipt.read_bytes())
        weight = json.loads((here/"router-weights.json").read_bytes())["files"]["MTP-router.bin"]["sha256"]
        if (record["residual_receipt_sha256"] != sha(residual.read_bytes()) or record["logical_ranks"] != 4
                or record["weights_sha256"] != weight or record["stock_cubin"] != pins["stock_cubin_sha256"]
                or record["route_code_sha256"] != code
                or record["archived_layer0_logits_and_layers_0_47_routes"] != "matched"):
            raise ValueError("Router capture does not match the stock residual, weights, or kernel")

    for m in range(1,5):
        for rank in range(4):
            if not receipt:
                asm.append("    dd 0")
                continue
            def read(name, size):
                key = f"rows-{m}/{name}"
                data = (receipt.parent/key).read_bytes()
                if len(data) != size or sha(data) != record["output_sha256"][key]:
                    raise ValueError(f"Invalid router field {key}")
                used.add(key)
                return data
            fields=[read(name,m*width) for name,width in FIELDS]
            n=record["jobs_per_rank"][str(m)][rank]
            prefix=f"rank-{rank}-"
            expected,keys,local=encode_route(offsets,size,m,rank,fields,n,read(prefix+"job-weights.f32",4*n*m))
            if (read(prefix+"keys.i32",4*n)!=struct.pack(f"<{n}i",*keys) or
                    read(prefix+"local.i32",4*n)!=struct.pack(f"<{n}i",*local)):
                raise ValueError("Job order differs from the rank placement")
            label=f"mt_ref_{m}_{rank}"
            asm.append(f"    dd {label}-mt_refs")
            bodies.extend(render_reference(build,label,offsets,expected,local))
    if receipt and used != set(record["output_sha256"]):
        raise ValueError("Unexpected stock router fields")
    (build/"mt_refs.inc").write_text("\n".join(asm+bodies)+"\n")
    return dict(receipt_sha256=sha(receipt.read_bytes()) if receipt else None,
                reference_fields=len(used), guarded_read_bytes=size, route_code_sha256=code)

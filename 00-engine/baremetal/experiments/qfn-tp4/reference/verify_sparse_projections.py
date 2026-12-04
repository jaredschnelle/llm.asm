"""Replay the three stock sparse-attention projections from the guest checkpoint."""
import argparse
import json
from pathlib import Path
import re
import struct

from prompt_schedule_reference import idle, sha
from verify_boundary import Device, U, call


def run(capture, packet, constants, cubin):
    fields=json.loads((capture/"sparse-fields.json").read_text())
    plans=json.loads((capture/"sparse-launches.json").read_text())
    layer=fields["layer"]
    weights=packet.read_bytes()
    if (struct.unpack_from("<8sIIII",weights)!=(b"QFNTRNK1",1,layer,1,len(weights)) or
            any(fields[k]!=plans[k] for k in ("library_sha256","cli_sha256","launch_sha256"))):
        raise ValueError("sparse capture, schedule or layer packet differs")
    offsets={k:int(v) for k,v in re.findall(r"^%define (TR_QS_\w+) (\d+)$",constants.read_text(),re.M)}
    idle()
    call("cuInit",0)
    device=Device("0000:81:00.0")
    device.load(cubin,{"quant":"k_x_to_r8","matrix":"k_rows_qE","index":"k_rows_gemmILb0ELi32E"})
    call("cuFuncSetAttribute",device.ops["matrix"],8,101376)
    guard=bytes([0xa5])*16
    for name,windows in fields["cases"].items():
        schedule={(r["position"],r["rank"]):r["launches"] for r in plans["cases"][name] if r["layer"]==layer}
        for off in (0,512,1024):
            rows=min(512,1094-off)
            for rank,record in enumerate(windows[str(off)]):
                ops=schedule[off,rank]
                if len(ops)!=20 or record["projection_width"]!=4096 or record["heads"]!=[rank*6,rank*6+6]:
                    raise ValueError("unsupported stock projection shape")
                def data(field):
                    path=capture/name/f"r{rank}-{off}-{field}"
                    if sha(path)!=record["fields"][field]:
                        raise ValueError(path)
                    return path.read_bytes()
                def launch(op,index,*args):
                    plan=ops[index]
                    if plan["grid"][2]!=1 or plan["block"][1:]!=[1,1]:
                        raise ValueError("unsupported launch dimensions")
                    device.kernel(op,tuple(plan["grid"][:2]),plan["block"][0],*args,shared=plan["dynamic_shared"])
                def check(field,n):
                    got=device.get("y",rows*n*4)
                    expected=data(field)
                    if got!=expected:
                        bad=next(i for i,(x,y) in enumerate(zip(got,expected,strict=True)) if x!=y)//4
                        raise ValueError(f"{name} pos {off} rank {rank} {field} word {bad} differs")
                    if device.get("y",len(guard),len(got))!=guard:
                        raise ValueError(f"{field} output guard changed")
                def w8(inputs,field,k,n,base,index):
                    start=offsets[base]+rank*(k*n+k*n//64)
                    device.put("w",weights[start:start+k*n])
                    device.put("scales",weights[start+k*n:start+k*n+k*n//64])
                    device.put("x",inputs)
                    device.put("packed",bytes(rows*k))
                    device.put("qs",bytes(rows*k//16))
                    device.put("y",bytes(rows*n*4)+guard)
                    launch("quant",index,"x",k,k,"packed","qs")
                    launch("matrix",index+1,"w","scales",k,n,"packed","qs","y",n,rows)
                    check(field,n)
                hidden=data("x.bf16")
                w8(hidden,"qkv.f32",2560,4096,"TR_QS_QKV",0)
                start=offsets["TR_QS_INDEX"]
                device.put("index_w",weights[start:start+640*2560*2])
                device.put("y",bytes(rows*640*4)+guard)
                launch("index",2,"index_w",U(0),2560,640,"x",2560,"y",640,rows)
                check("index.f32",640)
                w8(data("combined.bf16"),"partial.f32",1536,2560,"TR_QS_OUT",18)
            print(f"{name}, position {off}: {rows} rows, all four QKV, index and output projections matched",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("capture","packet","constants","cubin"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    run(args.capture,args.packet,args.constants,args.cubin)

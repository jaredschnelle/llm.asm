"""Replay the batched layer-one n-gram injection using the guest weight packet."""
import argparse
import ctypes as C
import json
from pathlib import Path

from prompt_schedule_reference import idle, sha
from verify_boundary import Device, U, call


H, RW = 2560, 10240
GUARD = bytes([0xd7])*16


def run(a):
    reference = json.loads((a.capture/"ple.json").read_text())
    schedule = json.loads(a.schedule.read_text())
    if reference["library_sha256"] != schedule["library_sha256"]:
        raise ValueError("PLE schedule and fields were collected with different runtimes")
    idle()
    call("cuInit",0)
    d = Device("0000:81:00.0")
    weights = a.weights.read_bytes()
    cursor = 0
    for key,size in (("key_q",RW*H//2),("key_s",RW*H//64),("value_q",H*H//2),("value_s",H*H//64),
                     ("nk",RW*2),("nq",RW*2),("nc",RW*2),("cw",RW*4*2)):
        d.put(key,weights[cursor:cursor+size])
        cursor += size
    if cursor != len(weights):
        raise ValueError("unexpected PLE weight packet length")
    for offset in (0,512,1024):
        ops = schedule["windows"][str(offset)]
        rows = min(512,1094-offset)
        if (len(ops)!=6 or ops[0]!=ops[2] or ops[0]["grid"]!=[rows,1,1] or
                "x_to_i8_kernel" not in ops[0]["symbol"] or "k_ple_gate" not in ops[4]["symbol"]
                or "k_ple_conv" not in ops[5]["symbol"]):
            raise ValueError(f"unexpected stock injection schedule at {offset}")
        d.load(a.gemm,{f"quant{offset}":ops[0]["symbol"],f"key{offset}":ops[1]["symbol"],
                       f"value{offset}":ops[3]["symbol"]})
    d.load(a.flash,{"gate":ops[4]["symbol"],"conv":ops[5]["symbol"]})
    for case,windows in reference["cases"].items():
        d.put("history",bytes(9*RW*4)+GUARD)
        for offset in (0,512,1024):
            fields = windows[str(offset)]
            rows = min(512,1094-offset)
            ops = schedule["windows"][str(offset)]

            def tensor(field,size):
                path = a.capture/case/f"{offset}-{field}"
                if path.stat().st_size!=size or sha(path)!=fields[field]:
                    raise ValueError(f"changed reference {path}")
                return path.read_bytes()

            def check(key,field,size):
                expected = tensor(field,size)+GUARD
                got = d.get(key,len(expected))
                if got!=expected:
                    pos=next(i for i,(x,y) in enumerate(zip(got,expected)) if x!=y)
                    raise ValueError(f"{case} offset {offset}: {field} differs at byte {pos}")

            d.put("input",tensor("ngram.bf16",rows*H*2))
            d.put("residual",tensor("entry.f32",rows*RW*4)+GUARD)
            check("history","entry-history.f32",9*RW*4)
            for key,size in (("packed",rows*H),("records",((rows+15)//16)*16*640),
                             ("key",rows*RW*4),("value",rows*H*4),("gate",rows*RW*4),
                             ("normalized",rows*RW*4),("pending",32*RW*4)):
                d.put(key,bytes([0xa5])*size+GUARD)
            d.put("counter",bytes(4)+GUARD)
            d.put("commit",bytes(4)+GUARD)
            d.put("scratch",GUARD)
            for i,(key,n) in enumerate((("key",RW),("value",H))):
                d.kernel(f"quant{offset}",(rows,1),256,"input",H,H,"packed","records","counter",1)
                op=ops[1+2*i]
                plan=op["plan"]
                if plan["parts"]!=1:
                    raise ValueError(f"unsupported split projection: {op}")
                d.kernel(f"{key}{offset}",tuple(op["grid"][:2]),256,key+"_q",key+"_s",n,H,
                         "packed","records",rows,key,n,C.c_bool(False),"counter","scratch",
                         plan["full"],plan["parts"],plan["group"],U(0),U(0),C.c_bool(False),
                         shared=op["dynamic_shared"])
                check(key,key+".f32",rows*n*4)
            d.kernel("gate",(4,rows),256,"key","value","residual","nk","nq","nc","gate","normalized")
            check("gate","gate.f32",rows*RW*4)
            check("normalized","normalized.f32",rows*RW*4)
            d.kernel("conv",(40,1),256,"gate","normalized","cw","history","pending","commit","residual",
                     rows,C.c_bool(True))
            check("residual","exit.f32",rows*RW*4)
            check("history","history.f32",9*RW*4)
            for key,size in (("packed",rows*H),("records",((rows+15)//16)*16*640),
                             ("counter",4),("scratch",0),("pending",32*RW*4),("commit",4)):
                if d.get(key,16,size)!=GUARD:
                    raise ValueError(f"{case} offset {offset}: {key} guard changed")
            print(f"{case} offset {offset}: {rows} key, value, gate and residual rows and live convolution history matched",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("capture","schedule","weights","gemm","flash"):
        p.add_argument(key,type=Path)
    run(p.parse_args())

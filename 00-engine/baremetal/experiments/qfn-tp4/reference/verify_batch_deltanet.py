"""Replay the first stock batched DeltaNet on an isolated Linux GPU using the guest's weights."""
import argparse
import ctypes as C
import json
from pathlib import Path
import re
import struct

from prompt_schedule_reference import sha
from verify_boundary import P, U, call
from verify_batch_projection import run


class DeltaShape(C.Structure):
    _fields_ = [("nk", C.c_int), ("nv", C.c_int), ("v2k", C.c_int*64), ("ab_pad", C.c_int),
                ("ab_splits", C.c_int), ("ab_rows", C.c_int), ("lazy_t", C.c_int)]


def replay(args):
    packet = args.packet.read_bytes()
    layer = json.loads((args.reference/"deltanet.json").read_text()).get("layer",0)
    if struct.unpack_from("<8sIIII", packet) != (b"QFNTRNK1",1,layer,0,len(packet)):
        raise ValueError(f"incorrect packet for DeltaNet layer {layer}")
    constants = {k: int(v) for k,v in re.findall(r"^%define (TR_DN_\w+) (\d+)$",
                                                  args.constants.read_text(), re.M)}
    library_sha=sha(args.library)
    lib=C.CDLL(str(args.library.resolve()))
    chunk=lib._Z15dn_core_chunkedPKfiRK10DeltaShapeS0_S0_PfmPKiiS4_P11CUstream_stibPK8DnConvIn
    chunk.argtypes=[P,C.c_int,C.POINTER(DeltaShape),P,P,P,C.c_size_t,P,C.c_int,P,P,C.c_int,C.c_bool,P]
    chunk.restype=None
    def forward(d, report, case, rank):
        ops = report["launches"]
        rankdata = report["cases"][case][rank]
        rows, ch, vcols = rankdata["rows"],2560,1536
        start_op = 2 if rows==70 else 3
        body = ops[start_op:]
        if len(body) != 11:
            raise ValueError("unexpected recurrent launch count")
        if not d.ops.get("gate"):
            # The stock constructor opts in to per-block shared memory above 48 KiB.
            lib._Z13dn_chunk_initv()
            d.load(args.flash, {k: body[i]["symbol"] for k,i in (("gate",0),("compact",1),("conv",2),
                   ("hist",3),("commit",4),("qk",5),("norm",8))})
            d.load(args.cubin, {"quantize":body[9]["symbol"], "outgemm":body[10]["symbol"]})
        if library_sha != report["library_sha256"]:
            raise ValueError("wrong stock chunked DeltaNet runtime")
        weights = constants["TR_DN_PARAMS"] + rank*184680
        for key,n in (("abw",163840),("cw",20480),("A",48),("dt",48),("normw",256),("step",4),("accepted",4)):
            d.put(key, packet[weights:weights+n])
            weights += n
        x = args.reference / case / f"r{rank}-x.bf16"
        if sha(x) != rankdata["fields"]["x.bf16"]:
            raise ValueError(x)
        d.put("x", x.read_bytes())
        sizes={"gatepad":rows*32*4, "gate24":rows*24*4, "history":3*ch*4, "pending":32*ch*4,
               "cv":rows*ch*4, "state":12*128*128*4, "recpend":2*17*12*258*4, "qkbuf":rows*2*4*128*4,
               "gb":rows*24*4, "rec":rows*vcols*4, "ab":rows*vcols*2, "part":rows*2560*4, "zero":4,
               "outpack":rows*vcols, "outrecords":((rows+15)//16*16)*(vcols//128)*8*4}
        guard=b"\xe7"*16
        for key,n in sizes.items():
            initial = bytes(n)
            field = f"entry-{key}.f32"
            if key in ("history","state") and field in rankdata["fields"]:
                path = args.reference/case/f"r{rank}-{field}"
                if path.stat().st_size != n or sha(path) != rankdata["fields"][field]:
                    raise ValueError(f"unverified chunk entry state: {path}")
                initial = path.read_bytes()
            d.put(key, initial + guard)
        def check(key, field):
            gold=args.reference/case/f"r{rank}-{field}"
            if sha(gold)!=rankdata["fields"][field] or gold.stat().st_size!=sizes[key]:
                raise ValueError(gold)
            wanted=gold.read_bytes()+guard
            got=d.get(key,len(wanted))
            if got!=wanted:
                off=next(i for i,(x,y) in enumerate(zip(got,wanted)) if x!=y)
                raise ValueError(f"{case} rank {rank} {field} differs at byte {off}")
        d.kernel("gate",tuple(body[0]["grid"][:2]),256,"abw",U(0),2560,"x",2560,"gatepad",32,rows)
        d.kernel("compact",tuple(body[1]["grid"][:2]),256,"gatepad","gate24",rows,24,32)
        check("gate24","ab-gates.f32")
        d.kernel("conv",tuple(body[2]["grid"][:2]),256,"output",4096,ch,"cw","history","pending","accepted","cv",rows)
        d.kernel("hist",(10,1),256,"output",4096,ch,"history","pending","accepted",rows)
        check("history","history.f32")
        check("cv","convolution.f32")
        k0,k1=rankdata["key_heads"]
        v0,v1=rankdata["value_heads"]
        if (k1-k0,v1-v0)!=(4,12):
            raise ValueError("unexpected rank")
        d.kernel("commit",(12,16),128,"cv",ch,4,12,k0,v0,"gate24","A","dt","state","recpend",
                 "accepted","step","rec",0,C.c_bool(True))
        d.kernel("qk",(rows,5),128,"cv",ch,4,12,k0,v0,"gate24","A","dt","qkbuf","gb")
        check("qkbuf","qk.f32")
        check("gb","decay-beta.f32")
        shape=DeltaShape(nk=4,nv=12,ab_pad=12,ab_splits=1,ab_rows=rows)
        for h in range(12):
            shape.v2k[h]=(v0+h)//3-k0
        chunk(d.mem["cv"],ch,C.byref(shape),d.mem["qkbuf"],d.mem["gb"],d.mem["state"],0,d.mem["zero"],
              rows,d.mem["rec"],None,0,False,None)
        error=lib.cudaGetLastError()
        if error:
            raise RuntimeError(f"stock chunk launch returned CUDA error {error}")
        call("cuCtxSynchronize")
        check("state","state.f32")
        check("rec","recurrent.f32")
        d.kernel("norm",(12,rows),128,"rec",U(d.mem["output"]+ch*4),4096,"normw",12,U(0),vcols,"ab")
        check("ab","normalized.bf16")
        start=constants["TR_DN_WEIGHTS"]+rank*(5406720+2027520)+5406720
        d.put("outq",packet[start:start+1966080])
        d.put("outs",packet[start+1966080:start+2027520])
        d.kernel("quantize",(rows,1),256,"ab",vcols,vcols,"outpack","outrecords","counter",1)
        grid = tuple(body[10]["grid"][:2])
        d.kernel("outgemm",grid,256,"outq","outs",2560,vcols,"outpack","outrecords",rows,"part",2560,
                 C.c_bool(False),"counter","scratch",grid[0],1,8,U(0),U(0),C.c_bool(False),
                 shared=body[10]["dynamic_shared"])
        check("part","partial.f32")
        print(f"{case} rank {rank}: gates, convolution, history, normalized Q/K, decay, state, recurrent output, "
              "BF16 projection input and FP32 local output match",flush=True)
    run(args,after_projection=forward)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("reference","quant","weights","cubin","flash","packet","constants","library"):
        parser.add_argument(key,type=Path)
    replay(parser.parse_args())

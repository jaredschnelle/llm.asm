"""Check the assembled draft output projection's uploads, launch parameters and row offsets."""
import argparse
from collections import Counter
import ctypes as ct
import hashlib
import json
from pathlib import Path
import struct
import tempfile

from check_prefill_gather import assemble
from check_prefill_qkv_replay import WRAPPER
from check_projection_replay import QMD_CONTROL, macro
from projection_replay import GEMM, GEMM_SHA256, QUANT, ROWS_Q

X, WEIGHTS, PACK, SCALES, RESULT = (i << 32 for i in range(32,37))
WEIGHT_BYTES = 3993600
QUANT_BYTES = 3932160
DMA_BYTES = 2621440
SELECT = ct.CFUNCTYPE(None,ct.c_uint32)
COPY = ct.CFUNCTYPE(ct.c_int,ct.c_uint64,ct.c_uint64,ct.c_uint32)
LAUNCH = ct.CFUNCTYPE(ct.c_int)


def check(image, capture, nasm):
    fw = image / "firmware"
    driver = fw / "drivers/nvidia_ga10x"
    length = json.loads((image/"reload/verification.json").read_bytes())["length"]
    reports = json.loads((capture/"manifest.json").read_bytes())["cases"]
    pins = json.loads((Path(__file__).resolve().parents[1]/"mtp/attention-weights.json").read_bytes())
    constants = dict(PC_WIDTH=2560,BP_ROWS=512,PC_DMA_BYTES=DMA_BYTES,BP_X=X,PA_OUTPUT=RESULT,
                     PC_EMBED_WEIGHT=WEIGHTS,PC_PACK=PACK,PC_SCALES=SCALES,BJ_PART=RESULT+512*10240)
    src = "".join(f"%define {key} {val}\n" for key,val in constants.items())
    for file,name in (("ga10x_dn_rec.inc","rec_ptr"),("ga10x_dn_rec.inc","rec_launch_shape"),
                      ("ga10x_batch_deltanet.inc","bd_max_shared"),("mtp_prefill_fc.inc","pc_w8a8"),
                      ("mtp_prefill_replay.inc","pc_gemm_rows")):
        src += macro(driver/file,name)
    upload = (driver/"mtp_prefill_mixer.inc").read_text().split("pm_upload:\n",1)[1].split("\n    ret\n",1)[0]
    src += QMD_CONTROL + "\nsection .text\npm_upload:\n" + upload + "\n    ret\n"
    src += WRAPPER.replace("jmp pv_window","jmp po_window").replace(
        '%include "drivers/nvidia_ga10x/mtp_prefill_qkv.inc"',
        'pc_w8_gemm: incbin "build/pc_w8_gemm.sass"\npc_w8_gemm_end:\n'
        '%include "drivers/nvidia_ga10x/mtp_prefill_attention_projection.inc"')
    kernels = {QUANT:("4182d4b3a9d69f114e7bd8c58708aa77a47f7baaf0c8dc874683f3f8a5fa6f2e",27,9344),
               ROWS_Q:("2703edc49e937bf4129488030cfd002eaf441651788fe65802d3748504ca5c17",230,102400),
               GEMM:(GEMM_SHA256,93,18432)}
    counts = Counter()
    with tempfile.TemporaryDirectory() as tmp:
        lib = assemble(fw,Path(tmp)/"projection",src,nasm)
        lib.run.argtypes = [ct.c_uint32,ct.c_uint32,SELECT,COPY,LAUNCH]
        desc = ct.addressof(ct.c_char.in_dll(lib,"descriptor"))
        bounce = ct.addressof(ct.c_char.in_dll(lib,"vf_buffer"))

        def exercise(case,start,fault=None):
            events = []
            tiles = reports[f"rank-{case}"]["prefill_attention_output"]["tiles"]
            for rank in range(4):
                for off in range(0,WEIGHT_BYTES,DMA_BYTES):
                    events.append(("weights",rank,(off,min(DMA_BYTES,WEIGHT_BYTES-off))))
                for tile in tiles:
                    pos=tile["position"]
                    if tile["rank"]!=rank or not start<=pos<start+512:
                        continue
                    launches=tile["launches"]
                    for i,op in enumerate(launches):
                        product=launches[i+1] if op["kernel"]==QUANT else op
                        events.append((op["kernel"],rank,(pos-start+product["first_row"],product["rows"],op)))
            active=-1
            calls=[]
            errors=[]
            bank=bytearray(WEIGHT_BYTES)
            @SELECT
            def select(rank):
                nonlocal active
                active=rank
            @COPY
            def upload(dst,source,size):
                try:
                    kind,rank,(off,expected)=events[len(calls)]
                    assert (kind,rank,dst,source,size)==("weights",active,WEIGHTS+off,0x1100000000,expected)
                    calls.append(kind)
                    if len(calls)-1==fault:
                        return 0
                    bank[off:off+size]=ct.string_at(bounce,size)
                    if off+size==WEIGHT_BYTES:
                        assert hashlib.sha256(bank).hexdigest()==pins[f"MTP-r{rank}-out.bin"]["sha256"]
                    return 1
                except Exception as exc:
                    errors.append(repr(exc));return 0
            @LAUNCH
            def launch():
                try:
                    name,rank,(first,rows,op)=events[len(calls)]
                    assert rank==active and 0<=first<=512-rows
                    data=ct.string_at(desc,0x300)
                    assert struct.unpack_from("<2I",data,48)==tuple(op["grid"][:2])
                    assert struct.unpack_from("<6I",data,256)==tuple(op["block"]+op["grid"])
                    n,regs,shared=(ct.c_uint32*3).in_dll(lib,"metadata")
                    program=ct.string_at(ct.c_void_p.in_dll(lib,"code").value,n)
                    assert (hashlib.sha256(program).hexdigest(),regs,shared)==kernels[name]
                    if name==QUANT:
                        fmt="<QIIQQ"
                        args=(X+first*3072,1536,1536,PACK,SCALES)
                    elif name==ROWS_Q:
                        assert struct.unpack_from("<I",data,68)[0]>>18&63==26
                        fmt="<QQIIQQQII"
                        args=(WEIGHTS,WEIGHTS+QUANT_BYTES,1536,2560,PACK,SCALES,RESULT+first*10240,2560,rows)
                    else:
                        assert name==GEMM
                        fmt="<QQIIQI4xQII"
                        args=(WEIGHTS,WEIGHTS+QUANT_BYTES,1536,2560,X+first*3072,1536,RESULT+first*10240,2560,rows)
                    assert struct.unpack_from(fmt,data,0x260)==args
                    calls.append(name)
                    return int(len(calls)-1!=fault)
                except Exception as exc:
                    errors.append(repr(exc));return 0
            passed=lib.run(case,start,select,upload,launch)
            assert not errors,(len(calls),errors)
            assert passed==int(fault is None) and len(calls)==(len(events) if fault is None else fault+1)
            return calls

        tested=set()
        for case in range(2):
            for start in range(0,length,512):
                calls=exercise(case,start)
                counts.update(calls)
                for kind in dict.fromkeys(calls):
                    if kind in tested:
                        continue
                    tested.add(kind)
                    last=len(calls)-1-calls[::-1].index(kind)
                    exercise(case,start,last)
                    assert exercise(case,start)==calls
    return dict(prompt_tokens=length,weight_transfers=counts["weights"],quantizations=counts[QUANT],
                quantized_products=counts[ROWS_Q],bf16_products=counts[GEMM],successful_retries=len(tested),
                physical_execution=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("image","capture","nasm"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    print(json.dumps(check(args.image.resolve(),args.capture.resolve(),args.nasm),indent=2))

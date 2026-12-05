"""Exercise the guest's real send/combine descriptors and staged DMA routing on CPU banks."""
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

PART, SEND, RECV, CTRL, OUTPUT, GATE = (i << 32 for i in range(32, 38))
RAM = 0x1100000000
STRIDE = 512 * 6 * 258 * 4
SELECT = ct.CFUNCTYPE(None, ct.c_uint32)
COPY = ct.CFUNCTYPE(ct.c_int, ct.c_uint64, ct.c_uint64, ct.c_uint32)
LAUNCH = ct.CFUNCTYPE(ct.c_int)


def check(image, capture, nasm):
    fw = image / "firmware"
    driver = fw / "drivers/nvidia_ga10x"
    length = json.loads((image/"reload/verification.json").read_bytes())["length"]
    reports = json.loads((capture/"manifest.json").read_bytes())["cases"]
    pins = json.loads((Path(__file__).resolve().parents[1]/"mtp/prefill-combine-kernels.json").read_bytes())["kernels"]
    constants = dict(PA_ROW=24768, PA_OUTPUT=PART, BSA_SEND=SEND, BSA_RECV=RECV, BSA_CTRL=CTRL,
                     BSA_STRIDE=STRIDE, BSA_COMBINED=3072, BP_X=OUTPUT, BG_OUTPUT=GATE,
                     PC_DMA_BYTES=2621440, BJ_GU_CODE=SEND+4*STRIDE, BP_ROWS=512, M2_VA_QMD=0x88000000)
    src = "".join(f"%define {k} {v}\n" for k,v in constants.items())
    sparse = driver/"ga10x_batch_sparse_attention.inc"
    for file, name in ((driver/"ga10x_dn_rec.inc","rec_ptr"),(driver/"ga10x_dn_rec.inc","rec_launch_shape"),
                       (sparse,"bsa_stack"),(sparse,"bsa_module_globals"),(sparse,"bsa_xchg"),(sparse,"bsa_plan")):
        src += macro(file,name)
    src += '%macro gpu_addr 2\n    lea %1,[%2]\n%endmacro\n%include "build/px_kernel.inc"\n'
    src += QMD_CONTROL.replace("0x300/8","0x400/8")
    code = (driver/"mtp_prefill_combine.inc").read_text()
    sparse_text = sparse.read_text()
    body = ('callback pm_upload,copy_to_bank\npp_layout: incbin "build/pp_layout.bin"\n' +
            sparse_text[sparse_text.index("bsa_initial:"):sparse_text.index("bsa_qflags:")] + code)
    wrapper = WRAPPER.replace("jmp pv_window","jmp px_window").replace("descriptor: resb 0x300",
        "m2_qmd_buf: resb 0x1600\ndescriptor: resb 0x400")
    marker = '%include "drivers/nvidia_ga10x/mtp_prefill_qkv.inc"'
    counts = Counter()

    def exercise(lib, case, window, chunks, fail=None):
        expected = []
        for pos, rows, mode in chunks:
            wire = 6*(132 if mode=="fp16" else 258)*4
            burst_rows = constants["PC_DMA_BYTES"] // wire
            for sender in range(4):
                expected.append(("init",sender,()))
                expected.append(("send",sender,(pos,rows,mode)))
                for dest in range(4):
                    if sender==dest:
                        continue
                    for first in range(0,rows,burst_rows):
                        size = min(burst_rows,rows-first)*wire
                        route = pos,sender,dest,first
                        expected.append(("read",sender,(RAM,SEND+dest*STRIDE+first*wire,size,route)))
                        expected.append(("write",dest,(RECV+sender*STRIDE+first*wire,RAM,size,route)))
            for dest in range(4):
                expected.extend([("ready",dest,()),("watchdog",dest,()),("combine",dest,(pos,rows,mode))])
        active = -1
        calls = []
        errors = []
        bounce = None
        arrived = set()
        descriptor = ct.addressof(ct.c_uint8.in_dll(lib,"descriptor"))

        def operation():
            op, rank, args = expected[len(calls)]
            assert rank==active,(op,rank,active)
            calls.append(op)
            return op,args

        @SELECT
        def select(rank):
            nonlocal active
            active=rank

        @COPY
        def copy(dst, source, size):
            nonlocal bounce
            try:
                op,args=operation()
                if op in ("init","ready","watchdog"):
                    assert (dst,size)==((CTRL+128,24) if op=="watchdog" else (CTRL,40))
                    words=struct.unpack("<"+"I"*(size//4),ct.string_at(source,size))
                    assert words==((0,)*6 if op=="watchdog" else ((2 if op=="ready" else 0,)*4+(1,)+(0,)*5))
                else:
                    assert op in ("read","write") and (dst,source,size)==args[:3]
                    assert 0<size<=2621440
                    if op=="read":
                        bounce=args[3]
                    else:
                        assert bounce==args[3] and bounce not in arrived
                        arrived.add(bounce)
                        bounce=None
                return int(len(calls)-1!=fail)
            except Exception as exc:
                errors.append(repr(exc));return 0

        @LAUNCH
        def launch():
            try:
                op,(pos,rows,mode)=operation()
                assert op in ("send","combine")
                precision="16" if mode=="fp16" else "32"
                pin=pins[op+precision]
                size,regs,shared=(ct.c_uint32*3).in_dll(lib,"metadata")
                code=ct.string_at(ct.c_void_p.in_dll(lib,"code").value,size)
                assert hashlib.sha256(code).hexdigest()==pin["sha256"]
                assert (size,regs,shared)==(pin["code_bytes"],pin["registers"],1152 if op=="combine" else 1024)
                data=ct.string_at(descriptor,0x400)
                grid=(3,min(16,(rows+3)//4)) if op=="send" else (6,rows)
                assert struct.unpack_from("<2I",data,48)==grid
                assert struct.unpack_from("<6I",data,256)==(256,1,1,*grid,1)
                assert struct.unpack_from("<I",data,200)==(128,)
                assert struct.unpack_from("<Q",data,0x128)==(0x1000000,)
                args=data[0x260:]
                off=pos-window
                assert struct.unpack_from("<QI",args)==(PART+off*24768,rows)
                if op=="send":
                    xchg,plan=0x10,0x68
                    recv=tuple(SEND+i*STRIDE-active*STRIDE for i in range(4))
                    assert struct.unpack_from("<I",args,0xd0)==(0,)
                else:
                    xchg,plan=0x30,0x88
                    recv=(RECV,)*4
                    assert struct.unpack_from("<QI",args,0x10)==(GATE+off*16384,4096)
                    assert struct.unpack_from("<QI",args,0x20)==(OUTPUT+off*3072,1536)
                    assert struct.unpack_from("<I",args,0xf0)==(1536,)
                    for owner in range(4):
                        if owner!=active:
                            wire = 6*(132 if mode=="fp16" else 258)*4
                            for first in range(0,rows,constants["PC_DMA_BYTES"]//wire):
                                assert (pos,owner,active,first) in arrived
                    assert struct.unpack_from("<I",data,160)==(0x88001400,)
                    assert struct.unpack_from("<I",data,80)[0] & (1<<4)
                assert struct.unpack_from("<11Q",args,xchg)==recv+(CTRL,)*4+(CTRL+16,CTRL+20,CTRL+24)
                assert struct.unpack_from("<2I",args,plan)==(active,4)
                assert struct.unpack_from("<2I",args,plan+72)==(6*active,6*active+6)
                assert struct.unpack_from("<3I",args,plan+88)==tuple(reports[f"rank-{case}"]["layouts"][active][:3])
                return int(len(calls)-1!=fail)
            except Exception as exc:
                errors.append(repr(exc));return 0

        ok=lib.run(case,window,select,copy,launch)
        assert not errors,(len(calls),errors)
        assert ok==int(fail is None) and len(calls)==(len(expected) if fail is None else fail+1)
        return calls

    with tempfile.TemporaryDirectory() as tmp:
        def library(name, text):
            lib=assemble(fw,Path(tmp)/name,src+wrapper.replace(marker,text),nasm)
            lib.run.argtypes=[ct.c_uint32,ct.c_uint32,SELECT,COPY,LAUNCH]
            return lib
        lib=library("guest",body)
        for case in range(2):
            tiles=reports[f"rank-{case}"]["prefill_attention_output"]["tiles"]
            for window in range(0,length,512):
                chunks=sorted((t["position"],t["rows"],t["partial_exchange"]) for t in tiles
                              if t["rank"]==0 and window<=t["position"]<window+512)
                counts.update(exercise(lib,case,window,chunks))
        edge=library("edge",body.replace('incbin "build/px_plan.bin"',
            'dd 0,0,0,512,6192\n dd 1,0,0,512,3168\n dd 1,512,0,1,6192'))
        retries=0
        for case,pos,rows,mode in ((0,0,512,"fp32"),(1,0,512,"fp16"),(1,512,1,"fp32")):
            chunks=[(pos,rows,mode)]
            seen=exercise(edge,case,pos,chunks)
            for kind in ("init","send","read","write","ready","watchdog","combine"):
                fault=len(seen)-1-seen[::-1].index(kind)
                exercise(edge,case,pos,chunks,fault)
                assert exercise(edge,case,pos,chunks)==seen
                retries+=1
    return dict(prompt_tokens=length,operations=dict(counts),edge_retries=retries,physical_execution=False)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("image","capture","nasm"):
        parser.add_argument(arg,type=Path)
    args=parser.parse_args()
    print(json.dumps(check(args.image.resolve(),args.capture.resolve(),args.nasm),indent=2))

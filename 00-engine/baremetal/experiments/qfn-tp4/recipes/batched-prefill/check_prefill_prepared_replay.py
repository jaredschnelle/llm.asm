"""Check the guest's rank selection, DMA uploads, and SM86 preparation descriptors on CPU."""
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


def check(image, capture, nasm):
    fw = image / "firmware"
    drivers = fw / "drivers/nvidia_ga10x"
    config = json.loads((image / "reload/verification.json").read_bytes())
    cases = json.loads((capture / "manifest.json").read_bytes())["cases"]
    recipe = Path(__file__).resolve().parents[1] / "mtp"
    kernel = json.loads((recipe / "prefill-prepare-kernel.json").read_bytes())["kernels"]["mtp_prefill_prepare"]
    norm_hash = json.loads((recipe / "cache-prep-check.json").read_bytes())["norm_sha256"]
    qkv = 0x2300000000
    heads = qkv + 16 * 1024**2
    norms = heads + 512 * 28672
    groups = 0x2028000000
    # Mirror the reserved target handoff allocations, including the alignment after IDs.
    cache = groups + 642*262144 + 4*40960 + 4096
    constants = dict(BP_ROWS=512, PC_DMA_BYTES=512*5120, M2_VA_SMOKE_VRAM=0x2000000000,
                     BJ_GROUPS=groups, BJ_MAX_GROUPS=642, VB_GROUP_BYTES=262144, BG_OUTPUT=qkv,
                     PP_HEADS=heads, BR_SUM=norms+4096, BP_X=0x2100000000, PI_OUTPUT=qkv+8*1024**2)
    src = "".join(f"%define {key} {value}\n" for key,value in constants.items())
    for name in ("rec_ptr", "rec_launch_shape"):
        src += macro(drivers/"ga10x_dn_rec.inc", name)
    upload = (drivers/"mtp_prefill_mixer.inc").read_text().split("pm_upload:\n",1)[1].split("\n    ret\n",1)[0]
    wrapper = WRAPPER.replace("jmp pv_window", "jmp pp_window").replace(
        '%include "drivers/nvidia_ga10x/mtp_prefill_qkv.inc"',
        'align 8\npv_plan:\n%include "build/pv_plan.inc"\npv_plan_end:\n'
        '%include "drivers/nvidia_ga10x/mtp_prefill_prepared.inc"')
    src += QMD_CONTROL + "\nsection .text\npm_upload:\n" + upload + "\n    ret\n" + wrapper
    select_type = ct.CFUNCTYPE(None,ct.c_uint32)
    copy_type = ct.CFUNCTYPE(ct.c_int,ct.c_uint64,ct.c_uint64,ct.c_uint32)
    launch_type = ct.CFUNCTYPE(ct.c_int)
    horizon = config["length"] + config.get("mtp_reply_budget", config["outputs"]) + 4
    counts = Counter()
    with tempfile.TemporaryDirectory() as temp:
        lib = assemble(fw,Path(temp)/"check",src,nasm)
        lib.run.argtypes = [ct.c_uint32,ct.c_uint32,select_type,copy_type,launch_type]
        desc = ct.addressof(ct.c_char.in_dll(lib,"descriptor"))
        dma = ct.addressof(ct.c_char.in_dll(lib,"vf_buffer"))
        def window(case,start,failure=None):
            expected = []
            report = cases[f"rank-{case}"]
            for rank,(period,first,width,_) in enumerate(report["layouts"]):
                capacity = max(1,sum(first<=p%period<first+width for p in range(horizon)))
                if start==0:
                    expected.append(("clear",rank,1040*capacity))
                expected.append(("norms",rank,1536))
                for tile in report["prefill_qkv"]["tiles"]:
                    pos,rows = tile["position"],tile["rows"]
                    if tile["rank"]==rank and start<=pos<start+512:
                        args = (qkv+(pos-start)*16384,norms,heads+(pos-start)*28672,cache,
                                rank,pos,period,first,width,capacity)
                        expected.append(("launch",rank,(rows,args)))
            called = []
            errors = []
            active = -1
            @select_type
            def select(rank):
                nonlocal active
                active=rank
            @copy_type
            def copy(dst,src,size):
                try:
                    op,rank,n = expected[len(called)]
                    assert (active,size,src)==(rank,n,0x1100000000)
                    raw = ct.string_at(dma,n)
                    if op=="clear":
                        assert dst==cache and raw==bytes(n)
                    else:
                        assert op=="norms" and dst==norms and hashlib.sha256(raw).hexdigest()==norm_hash
                    called.append(op)
                    return int(len(called)-1!=failure)
                except Exception as error:
                    errors.append(repr(error))
                    return 0
            @launch_type
            def launch():
                try:
                    op,rank,(rows,args) = expected[len(called)]
                    assert op=="launch" and rank==active
                    data = ct.string_at(desc,0x300)
                    assert struct.unpack_from("<2I",data,48)==(10,rows)
                    assert struct.unpack_from("<6I",data,256)==(256,1,1,10,rows,1)
                    assert struct.unpack_from("<QQQQ6i",data,0x260)==args
                    size,regs,shared = (ct.c_uint32*3).in_dll(lib,"metadata")
                    assert (size,regs,shared)==(kernel["code_bytes"],kernel["registers"],kernel["shared_bytes"])
                    code = ct.string_at(ct.c_void_p.in_dll(lib,"code").value,size)
                    assert hashlib.sha256(code).hexdigest()==kernel["sha256"]
                    called.append(op)
                    return int(len(called)-1!=failure)
                except Exception as error:
                    errors.append(repr(error))
                    return 0
            # Poison staging on every call to catch a skipped or truncated clear.
            ct.memset(dma,0xAD,512*5120)
            status = lib.run(case,start,select,copy,launch)
            assert not errors,errors
            assert status==int(failure is None)
            assert len(called)==(len(expected) if failure is None else failure+1)
            return called
        for case in range(2):
            for start in range(0,config["length"],512):
                counts.update(window(case,start))
        baseline = window(0,0)
        for op in ("clear","norms","launch"):
            window(0,0,max(i for i,v in enumerate(baseline) if v==op))
            assert window(0,0)==baseline
    return dict(prompt_tokens=config["length"], cache_clears=counts["clear"], norm_uploads=counts["norms"],
                preparation_launches=counts["launch"], retried_failures=3, physical_execution=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("image","capture","nasm"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    print(json.dumps(check(args.image.resolve(),args.capture.resolve(),args.nasm),indent=2))

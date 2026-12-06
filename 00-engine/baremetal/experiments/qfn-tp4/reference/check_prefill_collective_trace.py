"""Build the stock-ABI CPU fixture and check sparse draft collective readbacks."""
import argparse
import hashlib
from pathlib import Path
import json
import struct
import subprocess
from tempfile import TemporaryDirectory

from check_prefill_attention_residual import compile_reducer, validate


def projection_receipt(folder, length):
    tiles, hashes = [], {}
    for rank in range(4):
        for pos in range(0, length, 512):
            rows = min(512, length-pos)
            prefix = f"r{rank}-p{pos}-"
            layout = struct.unpack("<6i", (folder/(prefix+"layout")).read_bytes())
            if layout[:3] != (1, rank, rows):
                raise ValueError(f"Missing projected tile at {prefix}")
            key = prefix+"projected"
            hashes[key] = hashlib.sha256((folder/key).read_bytes()).hexdigest()
            tiles.append(dict(rank=rank, position=pos, rows=rows))
    return dict(tiles=tiles, file_sha256=hashes)


def check_ffn_modes(driver, root, reducer):
    from check_prefill_ffn_mixer import validate as validate_ffn

    modes = [(64,1,"owned"),(64,0,"no-xh"),(1094,0,"joined"),(1094,0,"separate"),(1094,1,"floating")]
    summary = {}
    for length,owned,mode in modes:
        folder=root/("ffn-"+mode)
        subprocess.run([driver, folder, str(length), str(owned), "ok", mode],check=True)
        residual_folder=folder/"collective"
        residual=validate(residual_folder,folder/"projection",projection_receipt(folder/"projection",length),
                          length,reducer,root)
        ffn_folder=folder/"ffn"
        report=validate_ffn(ffn_folder,residual_folder,residual)
        for t in report["tiles"]:
            prefix=f"r{t['rank']}-p{t['unit_position']}-"
            values=(t["first"],t["last"])
            assert (ffn_folder/(prefix+"inj")).read_bytes()==b"".join(struct.pack("<4f",*([v%7+1]*4)) for v in values)
            for field,base,scale in (("x",0x3f80,0x80),("xh",0x2c00,0x400)):
                path=ffn_folder/(prefix+field)
                if field=="xh" and mode=="no-xh":
                    assert not path.exists()
                    continue
                assert path.read_bytes()==b"".join(struct.pack("<H",base+(v%4)*scale)*2560 for v in values)
        if mode=="joined":
            assert len(report["calls"])==4 and all(c["rows"]==1094 for c in report["calls"])
        if mode=="separate":
            assert len(report["calls"])==8 and {c["rows"] for c in report["calls"]}=={1024,70}
        assert all(c["family"]==("pf2-floating-point" if mode=="floating" else "pf2-fixed-point") for c in report["calls"])
        summary[mode]=dict(calls=len(report["calls"]),endpoint_rows=report["sampled_rank_rows"])
        if mode=="joined":
            def reject(name,replacement,reason):
                path=ffn_folder/name
                original=path.read_bytes()
                try:
                    path.write_bytes(replacement)
                    try:validate_ffn(ffn_folder,residual_folder,residual)
                    except ValueError as exc:
                        if reason not in str(exc):raise
                    else: raise AssertionError(name+" accepted")
                finally:path.write_bytes(original)
            key="r1-p1024-input";raw=(ffn_folder/key).read_bytes()
            reject(key,raw[40960:]+raw[:40960],"post-attention residual")
            key="r2-p1024-xh";raw=(ffn_folder/key).read_bytes()
            reject(key,b"\x00\x7c"+raw[2:],"Nonfinite")
            key="r2-p1024-inj";raw=(ffn_folder/key).read_bytes()
            reject(key,raw[16:]+raw[:16],"Replicated")
            key="r3-c0-launches";raw=(ffn_folder/key).read_bytes()
            reject(key,raw.replace(b" 3 16 ",b" 2 16 "),"Unexpected launch")
    errors={"wrong-stream":"unexpected FFN mixer launch stream","wrong-residual":"matching post-attention",
            "wrong-count":"matching post-attention","wrong-scratch":"broken stock FFN mixer scratch dependency","wrong-output":"kernel or tensor binding",
            "missing-call":"before the FFN mixer consumed","missing-up":"Incomplete batched mixer"}
    for fault,reason in errors.items():
        folder=root/("ffn-"+fault)
        subprocess.run([driver,folder,"64","1","ok",fault],check=True)
        valid=validate(folder/"collective",folder/"projection",projection_receipt(folder/"projection",64),
                       64,reducer,root)
        try:validate_ffn(folder/"ffn",folder/"collective",valid)
        except ValueError as exc:
            if reason not in str(exc):raise
        else:raise AssertionError("accepted "+fault)
    return dict(cases=summary,observer_faults=list(errors),corrupt_receipts=4)


def check(runtime, root, ffn_mixer=False, router=False, jobs=False, experts=False):
    src = Path(__file__).with_suffix(".cpp")
    stub, driver = root/"control-stock.so", root/"control"
    flags = ["c++", "-O2", "-std=gnu++20", "-I"+str(runtime/"src/flash"),
             "-I"+str(runtime/"src"), "-isystem", "/usr/local/cuda/include"]
    subprocess.run([*flags, "-shared", "-fPIC", "-DQFN_STOCK_COLLECTIVE_STUB", src, "-o", stub], check=True)
    if experts:
        flags.append("-DQFN_CAPTURE_EXPERT_PARTIALS")
        jobs=True
    if jobs:
        flags.append("-DQFN_CAPTURE_JOBS")
        router=True
    if router:
        flags.append("-DQFN_CAPTURE_ROUTER")
        ffn_mixer=True
    if ffn_mixer:
        flags.append("-DQFN_CAPTURE_FFN_MIXER")
    subprocess.run([*flags, "-DQFN_PREFILL_QKV", "-DQFN_CAPTURE_ATTENTION_OUTPUT", "-DQFN_CAPTURE_ATTENTION_RESIDUAL",
                    src, "-rdynamic", "-Wl,--no-as-needed", stub, "-L/usr/local/cuda/lib64", "-lcupti", "-lcudart", "-ldl",
                    "-L"+str(runtime/"build"), "-Wl,-rpath,"+str(runtime/"build"), "-lqflash", "-o", driver], check=True)
    reducer = compile_reducer(root)
    cases = {}
    for length in (64, 1094):
        for owned in (0, 1):
            folder = root/f"case-{length}-{owned}"
            subprocess.run([driver, folder, str(length), str(owned), "ok"], check=True)
            projection = folder/"projection"
            report = validate(folder/"collective", projection, projection_receipt(projection, length),
                              length, reducer, root)
            cases[folder.name] = report["units"]
    faults = {"wrong-mixer":"do not match the draft mixer", "wrong-partial":"does not consume complete",
              "invalid-projection":"experts reached before attention capture", "declined":"stock declined",
              "late-expert":"experts reached before attention capture", "copy-error":"could not queue",
              "unavailable-storage":"could not allocate"}
    for fault, message in faults.items():
        folder = root/fault
        subprocess.run([driver, folder, "64", "1", fault], check=True)
        capture = folder/"collective"
        errors = [p.read_text() for p in sorted(capture.glob("*-error"))]
        if len(errors)!=4 or any(message not in error for error in errors):
            raise ValueError(f"Unexpected diagnostic for {fault}: {errors}")
        if fault=="declined" and (len(list(capture.glob("*-layout")))!=4 or list(capture.glob("*-after"))):
            raise ValueError("Declined collective produced a post-update receipt")
    disabled = root/"disabled"
    subprocess.run([driver, disabled, "64", "1", "disabled"], check=True)
    if any((disabled/"collective").iterdir()):
        raise ValueError("Disabled collector produced output")
    report=dict(execution="CPU stock-ABI fixture", cases=cases, rejected=list(faults), disabled=True)
    if ffn_mixer:
        report["ffn_mixer"]=check_ffn_modes(driver,root,reducer)
    if router:
        from check_prefill_router_fixture import check as check_router
        report["router"]=check_router(driver,root,reducer)
    if jobs:
        from check_prefill_jobs_fixture import check as check_jobs
        report["jobs"]=check_jobs(driver,root,reducer)
    if experts:
        from check_prefill_expert_fixture import check as check_experts
        report["expert_partials"]=check_experts(driver,root,reducer)
        from check_expert_residual_fixture import check as check_expert_residual
        report["expert_residual"]=check_expert_residual(driver,root,reducer)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("--ffn-mixer",action="store_true")
    parser.add_argument("--router",action="store_true")
    parser.add_argument("--jobs",action="store_true")
    parser.add_argument("--expert-partials",action="store_true")
    args = parser.parse_args()
    with TemporaryDirectory() as temp:
        print(json.dumps(check(args.runtime.resolve(), Path(temp),args.ffn_mixer,args.router,args.jobs,args.expert_partials), indent=2))

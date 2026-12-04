"""Check stock layer inputs on all four ranks throughout both full November prompts."""
import argparse
import json
import os
from pathlib import Path
import re
import struct
import subprocess

from prompt_schedule_reference import idle, sha


def run(a):
    archive = json.loads((a.reference/"november-reference.json").read_text())
    library = a.runtime/"build/libqflash.so"
    mixers = {offset:json.loads((path/"opening.json").read_text()) for offset,path in
              ((0,a.opening),(512,a.later/"mixer-512"),(1024,a.later/"mixer-1024"))}
    if (sha(library) != archive["library_sha256"] or sha(a.launch) != archive["launch_sha256"]
            or any(m["library_sha256"] != sha(library) or m["cli_sha256"] != sha(a.cli) for m in mixers.values())):
        raise ValueError("stock executable, library or launch differs from the openings")
    a.out.mkdir()
    so = a.out/"trace.so"
    src = a.runtime/"src/flash"
    subprocess.run(["c++","-O2","-shared","-fPIC","-std=gnu++20","-I"+str(src),"-I"+str(src.parent),
                    "-isystem","/usr/local/cuda/include",Path(__file__).with_suffix(".cpp"),"-L/usr/local/cuda/lib64",
                    "-lcudart","-ldl","-l:libcrypto.so.3","-o",so],check=True)
    prefixes = ("FLASH_","STARGATE_","CUDA_")
    env = {k:v for k,v in os.environ.items() if not k.startswith((*prefixes,"QE_"))}
    env.update({k:v for k,v in json.loads(a.launch.read_text())["env"].items() if k.startswith(prefixes)})
    env.update(FLASH_GRAPH="0",FLASH_COMM="ce",FLASH_MTP_K="0",LD_LIBRARY_PATH=str(library.parent))
    if f"libqflash.so => {library} " not in subprocess.check_output(["ldd",a.cli],env=env,text=True):
        raise ValueError("wrong stock library in the CLI")
    cases = {}
    expected = {(li,rank,off) for li in range(48) for rank in range(4) for off in mixers}
    for name in ("rank-0","rank-1"):
        idle()
        log = a.out/(name+".log")
        with log.open("x") as stream:
            subprocess.run([a.cli,"--model",a.model,"--dev","0,1,2,3","--ctx","262144","--ids",
                            "@"+str(a.reference/(name+".ids")),"--k","0","--gen","512"],cwd=a.out,
                           env=dict(env,LD_PRELOAD=str(so)),stdout=stream,stderr=subprocess.STDOUT,check=True)
        text = log.read_text()
        [ids] = re.findall(r"^generated: ([0-9 ]+)$",text,re.M)
        if struct.pack("<512i",*map(int,ids.split())) != (a.reference/(name+"-output.i32")).read_bytes():
            raise ValueError(f"{name}: generated tokens changed")
        records = {}
        for li,rank,off,n,x in re.findall(r"^PREFILL LAYER (\d+) (\d+) (\d+) (\d+) ([0-9a-f]{64})$",text,re.M):
            key = (int(li),int(rank),int(off))
            if key in records or key not in expected or int(n) != mixers[key[2]]["cases"][name]["rows"]:
                raise ValueError(f"unexpected layer input {key}")
            records[key] = x
        if set(records) != expected:
            raise ValueError(f"missing layer inputs: {sorted(expected-set(records))[:6]}")
        result = []
        for li in range(48):
            layer = {}
            for off in mixers:
                values = {records[li,rank,off] for rank in range(4)}
                if len(values) != 1:
                    raise ValueError(f"{name} layer {li}, offset {off}: ranks disagree")
                x = values.pop()
                opening = mixers[off]["cases"][name]["fields"]
                if li == 0 and x != opening["x.bf16"]:
                    raise ValueError(f"{name} opening at {off} differs from independent capture")
                layer[off] = dict(input_bf16=x)
            result.append(layer)
        cases[name] = result
        print(f"{name}: 48 layers, all three chunks, attention inputs identical on four ranks, 512 output IDs match",flush=True)
    (a.out/"layers.json").write_text(json.dumps(dict(library_sha256=sha(library),cli_sha256=sha(a.cli),
            launch_sha256=sha(a.launch),profiler_sha256=sha(so),cases=cases),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("runtime","launch","reference","model","cli","opening","later","out"):
        p.add_argument(key,type=lambda value:Path(value).resolve())
    run(p.parse_args())

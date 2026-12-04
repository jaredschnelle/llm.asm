"""Compare the guest's four-row opening plus single-row schedule with November prefill."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def idle():
    for scope, unit in (("--system", "dhd-uefi-pair.service"),
                        ("--user", "alexy-paired-campaign.service"), ("--user", "alexy-paired-t2.service")):
        if subprocess.check_output(["systemctl", scope, "show", "-p", "ActiveState", "--value", unit], text=True).strip() != "inactive":
            raise RuntimeError(f"{unit} owns DHD")
    if subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip():
        raise RuntimeError("compute context active")


def build(runtime, out):
    src = runtime/"src/flash"
    source = (src/"flash_main.cpp").read_text()
    start = source.index("    for (int i = pfp ? np : 0; i < np; i += MAXP)")
    stop = source.index("    if (use_mtp)\n", start)
    if "forward_mtp" in source[start:stop] or "const int d = mtp" not in source[start:stop]:
        raise ValueError("unexpected stock prefill loop")
    source = source[:start]+'''    for (int i = pfp ? np : 0; i < np;) {
        if (use_mtp) { fprintf(stderr,"short-row control requires drafting off\\n"); return 2; }
        int rows = std::min(i == 0 ? 4 : 1, np - i);
        std::vector<int> ch(prompt.begin()+i, prompt.begin()+i+rows);
        nxt = step2(ch, i, i + rows == np, true, -1);
        i += rows;
        printf("PROMPT row=%d next=%d\\n", i-1, nxt);
    }
'''+source[stop:]
    path = out/"flash_prompt.cpp"
    path.write_text(source)
    cli = out/"flash_prompt"
    cuda = Path("/usr/local/cuda")
    subprocess.run(["c++","-O3","-std=gnu++20","-DNDEBUG","-I"+str(src),"-I"+str(src.parent),
                    "-isystem",str(cuda/"include"),str(path),"-L"+str(runtime/"build"),
                    "-L"+str(cuda/"lib64"),"-Wl,-rpath,"+str(runtime/"build"),"-lqflash",
                    "-lcudart","-lcuda","-lpthread","-ldl","-o",cli],check=True)
    return cli


def run(args):
    out = args.destination.resolve()
    out.mkdir()
    runtime = args.runtime.resolve()
    lib = runtime/"build/libqflash.so"
    archive = json.loads((args.reference/"november-reference.json").read_text())
    if sha(lib) != archive["library_sha256"] or sha(args.launch) != archive["launch_sha256"]:
        raise ValueError("pinned November binary or launch differs")
    cli = build(runtime,out)
    settings = json.loads(args.launch.read_text())["env"]
    prefixes = ("FLASH_","STARGATE_","CUDA_")
    env = {k:v for k,v in os.environ.items() if not k.startswith((*prefixes,"QE_"))}
    env.update({k:v for k,v in settings.items() if k.startswith(prefixes)})
    env.update(LD_LIBRARY_PATH=str(lib.parent),FLASH_COMM="ce",FLASH_MTP_K="0")
    if f"libqflash.so => {lib} " not in subprocess.check_output(["ldd",cli],env=env,text=True):
        raise ValueError("CLI uses a different runtime")
    cases = {}
    for name in ("rank-0","rank-1"):
        prompt = (args.reference/(name+".ids")).resolve()
        ids = [int(t) for t in prompt.read_text().strip().split(",")]
        if len(ids) != 1094 or ids[:4] != [248045,846,198,74194]:
            raise ValueError("unexpected archived prompt")
        expected = list(struct.unpack("<512i",(args.reference/(name+"-output.i32")).read_bytes()))
        for schedule in ("batched","four_then_one"):
            idle()
            log = out/f"{name}-{schedule}.log"
            run_env = dict(env,FLASH_PF="1" if schedule=="batched" else "0")
            with log.open("x") as output:
                subprocess.run([cli,"--model",args.model.resolve(),"--dev","0,1,2,3","--ctx","262144",
                                "--ids","@"+str(prompt),"--k","0","--gen","512"],env=run_env,
                               cwd=out,stdout=output,stderr=subprocess.STDOUT,check=True)
            text = log.read_text()
            [line] = re.findall(r"^generated: ([0-9 ]+)$",text,re.M)
            actual = list(map(int,line.split()))
            if len(actual)!=512 or any(t<0 or t>=248320 for t in actual):
                raise ValueError("incomplete greedy output")
            first = next((i for i,(x,y) in enumerate(zip(expected,actual)) if x!=y),None)
            if schedule=="batched" and first is not None:
                raise ValueError(f"unmodified batched prefill differs from archive at {name} ID {first}")
            if schedule=="four_then_one":
                rows=[(int(i),int(t)) for i,t in re.findall(r"^PROMPT row=(\d+) next=(\d+)$",text,re.M)]
                if [i for i,t in rows]!=list(range(3,len(ids))) or rows[-1][1]!=actual[0]:
                    raise ValueError("missing or misordered prompt prediction")
                (out/f"{name}-prompt-predictions.i32").write_bytes(struct.pack(f"<{len(rows)}i",*(t for i,t in rows)))
            file=out/f"{name}-{schedule}.i32"
            file.write_bytes(struct.pack("<512i",*actual))
            cases[f"{name}/{schedule}"]=dict(tokens=512,sha256=sha(file),first_divergence=first,
                expected_at_divergence=None if first is None else expected[first],
                observed_at_divergence=None if first is None else actual[first])
            print(name,schedule,cases[f"{name}/{schedule}"],flush=True)
    (out/"schedule.json").write_text(json.dumps(dict(library_sha256=sha(lib),cli_sha256=sha(cli),
          source_sha256=sha(out/"flash_prompt.cpp"),launch_sha256=sha(args.launch),cases=cases),indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for field in ("runtime","launch","reference","model","destination"):
        parser.add_argument(field,type=Path)
    run(parser.parse_args())

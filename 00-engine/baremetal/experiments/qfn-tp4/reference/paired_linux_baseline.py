"""Measure the untraced Chevron side of the four-GPU Linux/UEFI comparison."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import struct
import subprocess

from prompt_schedule_reference import idle, sha


def build_timer(runtime, out):
    src=runtime/"src/flash"
    source=(src/"flash_main.cpp").read_text()
    anchors={
        '    if (nrep > 1) printf("prefill run': '    printf("PAIRED PREFILL %d %d %.9f\\n",rep,np,tp);\n',
    }
    for anchor,addition in anchors.items():
        if source.count(anchor)!=1:
            raise ValueError(f"unexpected stock CLI timing boundary {anchor}")
        source=source.replace(anchor,addition+anchor)
    start=source.index("    std::vector<int> gen_toks = {nxt};")
    end=source.index('    printf("generated:");',start)
    loop=source[start:end]
    first="    std::vector<int> gen_toks = {nxt};"
    loop=loop.replace(first,first+'''
    const double paired_start=secs();
    double paired_end=0, paired_warm=0;
    size_t paired_skipped=0;
    auto paired_mark=[&] {
        if (!paired_warm && gen_toks.size()>=33) {
            paired_skipped=gen_toks.size()-1;
            paired_warm=secs();
        }
    };''')
    for boundary,count in (("while ((int)gen_toks.size() < gen) {",2),("for (int g = 1; g < gen; g++) {",1)):
        if loop.count(boundary)!=count:
            raise ValueError("unexpected decode loop geometry")
        loop=loop.replace(boundary,boundary+"\n        paired_mark();")
    loop=loop.replace("const double el = secs() - t0s;","paired_end=secs(); const double el=paired_end-t0s;")
    source=source[:start]+loop+'''    if (!paired_end) paired_end=secs();
    printf("PAIRED DECODE %zu %.9f %zu %.9f\\n",gen_toks.size()-1,paired_end-paired_start,paired_skipped,paired_end-paired_warm);
'''+source[end:]
    wrapper=out/"timed_flash_main.cpp"
    wrapper.write_text(source)
    cli=out/"timed_flash"
    subprocess.run(["c++","-O3","-std=gnu++20","-DNDEBUG","-I"+str(src),"-I"+str(src.parent),
                    "-isystem","/usr/local/cuda/include",wrapper,"-L"+str(runtime/"build"),"-L/usr/local/cuda/lib64",
                    "-Wl,-rpath,"+str(runtime/"build"),"-lqflash","-lcudart","-lcuda","-lpthread","-ldl","-o",cli],check=True)
    return cli


def summarize(report):
    """Summarize independent processes without pooling prompts or decode modes."""
    summary = []
    for k in (0, 3):
        for prompt in ("rank-0", "rank-1"):
            runs = [r for r in report["trials"] if (r["k"], r["prompt"]) == (k, prompt)]
            if sorted(r["trial"] for r in runs) != list(range(report["independent_process_trials"])):
                raise ValueError(f"incomplete or duplicate trials for {prompt}, k={k}")
            paths = {}
            for run in runs:
                [line] = run["transport_lines"]
                path = line.split("transfers: ", 1)[1].partition(" (FLASH_COMM=")[0]
                paths[path] = paths.get(path, 0) + 1
            metrics = {
                "first_prefill_seconds": [r["prefill_seconds"][0] for r in runs],
                **{key: [r[key] for r in runs] for key in ("warm_prefill_tps", "decode_tps", "warm_decode_tps")},
            }
            summary.append(dict(
                prompt=prompt, k=k, trials=len(runs), archive_matches=sum(r["matches_archive"] for r in runs),
                output_hashes=sorted({r["output_sha256"] for r in runs}), prefill_transport_counts=paths,
                metrics={key: dict(min=min(vals), median=statistics.median(vals), max=max(vals))
                         for key, vals in metrics.items()},
            ))
    return summary


def measure(a):
    out=a.out
    out.mkdir()
    library=a.runtime/"build/libqflash.so"
    launch=json.loads(a.launch.read_text())["env"]
    archive=json.loads((a.reference/"november-reference.json").read_text())
    if sha(library)!=archive["library_sha256"] or sha(a.launch)!=archive["launch_sha256"]:
        raise ValueError("unexpected reference runtime or launch")
    cli=build_timer(a.runtime,out)
    prefixes=("FLASH_","STARGATE_","CUDA_")
    env={k:v for k,v in os.environ.items() if not k.startswith((*prefixes,"QE_","QFN_")) and k!="LD_PRELOAD"}
    env.update({k:v for k,v in launch.items() if k.startswith(prefixes)})
    inventory=subprocess.check_output(["nvidia-smi","--query-gpu=pci.bus_id,uuid,power.limit,driver_version",
        "--format=csv,noheader,nounits"],text=True)
    cards={line.split(", ")[0][-7:].lower():line.split(", ")[1:] for line in inventory.splitlines()}
    order=["84:00.0","81:00.0","83:00.0","82:00.0"]
    if any(float(cards[bus][1])!=225 for bus in order):
        raise ValueError("unexpected power limit on a benchmark card")
    env.update(CUDA_VISIBLE_DEVICES=",".join(cards[bus][0] for bus in order),LD_LIBRARY_PATH=str(library.parent),
               FLASH_COMM="auto",FLASH_GRAPH="1",FLASH_PREFIX_GB="0",FLASH_PFREP="4")
    if f"libqflash.so => {library} " not in subprocess.check_output(["ldd",cli],env=env,text=True):
        raise ValueError("timing CLI mapped another library")
    report=dict(library_sha256=sha(library),timed_cli_sha256=sha(cli),stock_main_sha256=sha(a.runtime/"src/flash/flash_main.cpp"),
                model=a.model.name,linux_boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                inventory=inventory.splitlines(),logical_pci_order=order,power_w=225,prefix_cache=False,
                context=262144,prefill_repetitions=4,independent_process_trials=a.trials,
                communication="auto",cuda_graphs=True,batch_size=1,trials=[])
    outlog=out/"results.json"
    for trial in range(a.trials):
        conditions=[(k,name) for k in (0,3) for name in ("rank-0","rank-1")]
        for k,name in conditions[::1 if trial%2==0 else -1]:
            idle()
            env["FLASH_MTP_K"]=str(k)
            path=a.reference/(name+".ids")
            prompt=[int(v) for v in path.read_text().strip().split(",")]
            if len(prompt)!=1094:
                raise ValueError(path)
            log=out/f"{name}-k{k}-trial{trial}.log"
            with log.open("x") as stream:
                subprocess.run([cli,"--model",a.model,"--dev","0,1,2,3","--ctx","262144",
                                "--ids","@"+str(path),"--k",str(k),"--gen","512"],cwd=out,env=env,
                               stdout=stream,stderr=subprocess.STDOUT,check=True)
            text=log.read_text()
            samples=[(int(i),int(n),float(t)) for i,n,t in re.findall(r"^PAIRED PREFILL (\d+) (\d+) ([\d.]+)$",text,re.M)]
            if [(i,n) for i,n,t in samples]!=[(i,1094) for i in range(4)] or min(t for _,_,t in samples)<=0:
                raise ValueError(f"incomplete prefill samples in {log}")
            [(n,t,skipped,warm)]=re.findall(r"^PAIRED DECODE (\d+) ([\d.]+) (\d+) ([\d.]+)$",text,re.M)
            [line]=re.findall(r"^generated: ([0-9 ]+)$",text,re.M)
            tokens=list(map(int,line.split()))
            if (int(n)!=len(tokens)-1 or not 512<=len(tokens)<=512+k or
                    not 32<=int(skipped)<=32+k or not 0<float(warm)<=float(t)):
                raise ValueError(f"incomplete generated stream in {log}")
            # Stock finishes the last speculative step. Only 512 outputs are requested.
            ids=struct.pack("<512i",*tokens[:512])
            item=dict(prompt=name,k=k,trial=trial,prompt_sha256=hashlib.sha256(struct.pack("<1094i",*prompt)).hexdigest(),
                      output_sha256=hashlib.sha256(ids).hexdigest(),matches_archive=ids==(a.reference/(name+"-output.i32")).read_bytes(),
                      prefill_seconds=[v for _,_,v in samples],warm_prefill_tps=1094/statistics.median(v for _,_,v in samples[1:]),
                      decode_tokens=511,extra_final_step_tokens=len(tokens)-512,decode_seconds=float(t),decode_tps=511/float(t),
                      warm_decode_tokens=511-int(skipped),warm_decode_seconds=float(warm),warm_decode_tps=(511-int(skipped))/float(warm),
                      transport_lines=[x for x in text.splitlines() if x.startswith("[comm]") and "transfer" in x],
                      speculation=[x for x in text.splitlines() if x.startswith("MTP k=")])
            report["trials"].append(item)
            outlog.write_text(json.dumps(report,indent=2)+"\n")
            print(f"{name} k={k} trial {trial}: {item['warm_prefill_tps']:.2f} prefill, {item['decode_tps']:.2f} decode tok/s; archive parity {item['matches_archive']}",flush=True)
    report["summary"] = summarize(report)
    outlog.write_text(json.dumps(report, indent=2) + "\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for field in ("runtime","launch","reference","model","out"):
        p.add_argument(field,type=lambda x:Path(x).resolve())
    p.add_argument("--trials",type=int,choices=range(1,11),default=5)
    measure(p.parse_args())

"""Capture the first native batch mixer and verify each instrumented request against November."""
import argparse
import json
import os
from pathlib import Path
import re
import struct
import subprocess

from prompt_schedule_reference import idle, sha


def build(runtime, out):
    source=runtime/"src/flash"
    # Profile the pinned library in the test CLI. Keep the original device
    # kernels, dispatch and worker initialization in that same library.
    symbol="_ZN5flash6Worker7hc_readERKNS_3HcWEib"
    reloc=subprocess.check_output(["readelf","-Wr",runtime/"build/libqflash.so"],text=True)
    if not any("JUMP_SLOT" in line and symbol in line for line in reloc.splitlines()):
        raise ValueError("the stock shared library has no dynamic hc_read call")
    capture=r'''            static thread_local bool captured_first = false;
            const char* dir = getenv("QFN_CAPTURE_BATCH");
            if (dir && !captured_first && &w == &L_[0].hca && inject) {
                const char* requested = getenv("QFN_BATCH_POSITION");
                if (requested) {
                    int position = -1;
                    CUDA_CHECK(cudaMemcpyAsync(&position, posd_, sizeof(position), cudaMemcpyDeviceToHost, st_));
                    CUDA_CHECK(cudaStreamSynchronize(st_));
                    if (position != std::atoi(requested)) return;
                }
                captured_first = true;
                auto save = [&](const char* name, const void* devptr, size_t bytes) {
                    std::vector<unsigned char> data(bytes);
                    CUDA_CHECK(cudaMemcpyAsync(data.data(), devptr, bytes, cudaMemcpyDeviceToHost, st_));
                    CUDA_CHECK(cudaStreamSynchronize(st_));
                    std::string path = std::string(dir) + "/r" + std::to_string(p_.rank) + "-" + name;
                    FILE* f = fopen(path.c_str(), "wbx");
                    if (!f || fwrite(data.data(), 1, bytes, f) != bytes || fclose(f)) {
                        fprintf(stderr, "batch trace write failed %s\n", path.c_str()); exit(2);
                    }
                };
                size_t n = static_cast<size_t>(m);
                save("residual.f32", R_, n*RW*4);
                save("down.f32", hu_, n*HC*HCD_ROWS*4);
                save("squares.f32", hss_, n*HC*4);
                save("hidden.f16", hh_pf_, n*LOWRANK*2);
                save("rinv.f32", rinv_pf_, n*HC*4);
                save("inject.f32", inj_, n*HC*4);
                save("x.bf16", x_, n*H*2);
                save("xh.f16", xh_, n*H*2);
                fprintf(stderr,"BATCH OPENING rank=%d rows=%d fixed_sums=%d up_y=%d\n",p_.rank,m,detpart_!=nullptr,1);
            }
'''
    path=out/"capture.cpp"
    path.write_text('''#include "flash.h"
#include <dlfcn.h>
#include <cstdlib>
#include <cstdio>
#include <vector>
#include <string>
namespace flash {
void Worker::hc_read(const HcW& w, int m, bool inject) {
    using Read = void (*)(Worker*, const HcW&, int, bool);
    static auto original = reinterpret_cast<Read>(dlsym(RTLD_NEXT, "'''+symbol+'''"));
    if (!original) { fprintf(stderr, "missing stock hc_read\\n"); std::abort(); }
    original(this, w, m, inject);
    if (m <= MAXM) return;
'''+capture+"\n}\n}\n")
    lib=out/"batch_profile.so"
    subprocess.run(["c++","-shared","-fPIC","-O2","-std=gnu++20","-I"+str(source),
                    "-I"+str(source.parent),"-isystem","/usr/local/cuda/include",path,
                    "-L/usr/local/cuda/lib64","-lcudart","-ldl","-o",lib],check=True)
    return lib


def run(a):
    out=a.destination.resolve()
    out.mkdir()
    runtime=a.runtime.resolve()
    archive=json.loads((a.reference/"november-reference.json").read_text())
    if sha(runtime/"build/libqflash.so")!=archive["library_sha256"] or sha(a.launch)!=archive["launch_sha256"]:
        raise ValueError("archive mismatch")
    lib=build(runtime,out)
    settings=json.loads(a.launch.read_text())["env"]
    prefixes=("FLASH_","STARGATE_","CUDA_")
    env={k:v for k,v in os.environ.items() if not k.startswith((*prefixes,"QE_"))}
    env.update({k:v for k,v in settings.items() if k.startswith(prefixes)})
    if settings.get("FLASH_HCU_Y","1")!="1" or settings.get("FLASH_HCPF","2")!="2":
        raise ValueError("unexpected stock prefill kernel configuration")
    env.update(FLASH_GRAPH="0",FLASH_COMM="ce",FLASH_MTP_K="0",LD_LIBRARY_PATH=str(runtime/"build"))
    env.pop("QFN_BATCH_POSITION",None)
    if a.position:
        env["QFN_BATCH_POSITION"] = str(a.position)
    cli=a.cli.resolve()
    pinned=runtime/"build/libqflash.so"
    if f"libqflash.so => {pinned} " not in subprocess.check_output(["ldd",cli],env=env,text=True):
        raise ValueError("incorrect stock library")
    results={}
    for name in ("rank-0","rank-1"):
        case=out/name
        case.mkdir()
        idle()
        log=case/"run.log"
        with log.open("x") as stream:
            subprocess.run([cli,"--model",a.model.resolve(),"--dev","0,1,2,3","--ctx","262144",
                            "--ids","@"+str((a.reference/(name+".ids")).resolve()),"--k","0","--gen","512"],
                           env=dict(env,QFN_CAPTURE_BATCH=str(case),LD_PRELOAD=str(lib)),cwd=case,
                           stdout=stream,stderr=subprocess.STDOUT,check=True)
        text=log.read_text()
        [line]=re.findall(r"^generated: ([0-9 ]+)$",text,re.M)
        ids=list(map(int,line.split()))
        if struct.pack("<512i",*ids)!=(a.reference/(name+"-output.i32")).read_bytes():
            raise ValueError(f"capturing the batch changed {name}'s November output")
        shapes=sorted(tuple(map(int,m)) for m in re.findall(r"BATCH OPENING rank=(\d+) rows=(\d+) fixed_sums=(\d+) up_y=(\d+)",text))
        if [m[0] for m in shapes]!=[0,1,2,3] or len({m[1:] for m in shapes})!=1:
            raise ValueError(f"unexpected captured ranks: {shapes}")
        _,rows,fixed,up_y=shapes[0]
        if rows != (70 if a.position == 1024 else 512):
            raise ValueError(f"unexpected mixer geometry at prompt position {a.position}")
        sizes={"residual.f32":40960,"down.f32":4*336*4,"squares.f32":16,"hidden.f16":640,
               "rinv.f32":16,"inject.f32":16,"x.bf16":5120,"xh.f16":5120}
        fields={}
        for field,stride in sizes.items():
            paths=[case/f"r{r}-{field}" for r in range(4)]
            if any(p.stat().st_size!=stride*rows for p in paths) or len({sha(p) for p in paths})!=1:
                raise ValueError(f"{name} ranks disagree on {field}")
            fields[field]=sha(paths[0])
        results[name]=dict(rows=rows,fixed=bool(fixed),up_y=up_y,output_tokens=len(ids),fields=fields)
        print(name,rows,"rows, all eight buffers match on four ranks, all 512 IDs match November",flush=True)
    (out/"opening.json").write_text(json.dumps(dict(library_sha256=sha(pinned),profiler_sha256=sha(lib),
           **({"position":a.position} if a.position else {}),
           cli_sha256=sha(cli),cases=results),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("runtime","launch","reference","model","cli","destination"):
        p.add_argument(name,type=Path)
    p.add_argument("--position", type=int, choices=(0,512,1024), default=0, help="capture the mixer at this absolute prompt position")
    run(p.parse_args())

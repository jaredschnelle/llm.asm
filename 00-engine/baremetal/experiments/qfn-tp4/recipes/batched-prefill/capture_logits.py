"""Capture reference logits and compact diagnostic fingerprints with the pinned Chevron CLI."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def capture(args):
    baseline = json.loads(args.baseline.read_text())
    archive = json.loads((args.reference/"november-reference.json").read_text())
    launch = json.loads(args.launch.read_text())
    lib = args.runtime/"build/libqflash.so"
    cli = args.baseline.parent/"timed_flash"
    if digest(lib)!=archive["library_sha256"] or digest(cli)!=baseline["timed_cli_sha256"] or digest(args.launch)!=archive["launch_sha256"]:
        raise ValueError("Stock runtime, CLI or launch manifest changed")
    if not (args.length in (64,1094) and 1<=args.outputs<=512):
        raise ValueError("Expected 64 or 1094 prompt tokens and 1–512 output rows")
    uuids={row.split(",")[0][-7:].lower():row.split(",")[1].strip() for row in baseline["inventory"]}
    cards=[uuids[bus] for bus in baseline["logical_pci_order"]]
    if len(set(cards))!=4 or any(card.endswith("6369") for card in cards):
        raise ValueError("Expected four distinct headless GPUs")
    env={k:v for k,v in os.environ.items() if not k.startswith(("CUDA_","FLASH_","STARGATE_","QE_","QFN_")) and k!="LD_PRELOAD"}
    env.update({k:v for k,v in launch["env"].items() if k.startswith(("CUDA_","FLASH_","STARGATE_"))})
    env.update(CUDA_VISIBLE_DEVICES=",".join(cards),LD_LIBRARY_PATH=str(lib.parent),FLASH_GRAPH="0",
               FLASH_PREFIX_GB="0",FLASH_MTP_K="0",FLASH_PFREP="1",FLASH_COMM="auto")
    if f"libqflash.so => {lib} " not in subprocess.check_output(["ldd",cli],env=env,text=True):
        raise ValueError("CLI loaded a different stock library")
    args.output.mkdir()
    meta=dict(version=1,length=args.length,outputs=args.outputs,rank_order=cards,shard=62080,
              library_sha256=digest(lib),prompts=[],files={})
    for case in range(2):
        active=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"],text=True).strip()
        online=subprocess.check_output(["nvidia-smi","--query-gpu=uuid","--format=csv,noheader"],text=True).splitlines()
        if active or any(online.count(card)!=1 for card in cards):
            raise RuntimeError("Four Linux GPUs are required, with no competing compute workload")
        folder=args.output/f"rank-{case}"
        folder.mkdir()
        ids=list(map(int,(args.reference/f"rank-{case}.ids").read_text().strip().split(",")))
        full=struct.pack("<1094i",*ids)
        hashes={t["prompt_sha256"] for t in baseline["trials"] if t["prompt"]==f"rank-{case}"}
        if hashes!={hashlib.sha256(full).hexdigest()}: raise ValueError("Wrong stock prompt")
        prompt=folder/"prompt.ids"
        prompt.write_text(",".join(map(str,ids[:args.length]))+"\n")
        logfile=folder/"run.log"
        with logfile.open("x") as log:
            subprocess.run([cli,"--model",args.model,"--dev","0,1,2,3","--ctx","262144","--ids","@"+str(prompt),
                            "--k","0","--gen",str(args.outputs)],cwd=folder,env=dict(env,LD_PRELOAD=":".join(str(p) for p in (args.tracer,args.geometry) if p),
                            QFN_VERIFY_CAPTURE=str(folder),QFN_VERIFY_LENGTH=str(args.length),QFN_VERIFY_OUTPUTS=str(args.outputs),
                            QFN_VERIFY_FINGERPRINTS="1"),
                           stdout=log,stderr=subprocess.STDOUT,check=True)
        outputs=re.findall(r"^generated: ([\d ]+)$",logfile.read_text(),re.M)
        if len(outputs)!=1: raise ValueError(f"{folder}: missing stock token stream")
        generated=list(map(int,outputs[0].split()))
        if len(generated)!=args.outputs: raise ValueError("Wrong stock output count")
        if args.length==1094:
            output_file=args.reference/f"rank-{case}-output.i32"
            if digest(output_file)!=archive["cases"][f"rank-{case}"]["output_sha256"] or tuple(generated)!=struct.unpack_from(f"<{args.outputs}i",output_file.read_bytes()):
                raise ValueError("Stock replay differed from the archived continuation")
        windows=[(i,min(512,args.length-i)) for i in range(0,args.length,512)]
        windows.extend((p,1) for p in range(args.length,args.length+args.outputs-1))
        expected={f"p{p}-n{n}-l{l}-r{r}.crc":n*4 for p,n in windows for l in range(48) for r in range(4)}
        for p in range(args.length-1,args.length-1+args.outputs):
            for r in range(4):
                expected[f"p{p}-r{r}.f32"]=62080*4
                expected[f"p{p}-n1-l48-r{r}.crc"]=4
        for k,n in expected.items():
            f=folder/k
            if f.stat().st_size!=n: raise ValueError(f"{f}: expected {n} bytes")
            meta["files"][f"rank-{case}/{k}"]=digest(f)
        meta["prompts"].append(dict(ids_sha256=hashlib.sha256(full[:args.length*4]).hexdigest(), tokens=generated))
        print(f"{args.length} tokens, prompt {case}: {generated[:8]}, verified {len(expected)} reference files",flush=True)
    (args.output/"manifest.json").write_text(json.dumps(meta,sort_keys=True)+"\n")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("runtime","launch","reference","baseline","model","tracer","output"):
        parser.add_argument(name,type=lambda v:Path(v).resolve())
    parser.add_argument("--length",type=int,required=True)
    parser.add_argument("--outputs",type=int,default=2)
    parser.add_argument("--geometry",type=Path,help="optional stock launch observer for bringing up a new shape")
    capture(parser.parse_args())

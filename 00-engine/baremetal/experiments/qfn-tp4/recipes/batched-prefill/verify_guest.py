"""Coordinate the four fenced DMA readbacks and compare against an independent stock capture."""
import array
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import socket
import struct
import sys
import time
import zlib

CAPACITY=512*5120
SHARD=62080
HEX=rb"([0-9a-fA-F]{16})"
READY=rb"VERIFY READY gpa="+HEX
CAL=rb"FOUR calibration cycles="+HEX+rb" pm_ticks="+HEX
DATA=rb"VERIFY DATA prompt="+HEX+rb" pos="+HEX+rb" depth="+HEX+rb" rank="+HEX+rb" rows="+HEX+rb" bytes="+HEX+rb" ticks="+HEX
TIME=rb"VERIFY TIME prompt="+HEX+rb" ticks="+HEX
STOP=rb"VERIFY DIAGNOSTIC STOP prompt="+HEX+rb" ticks="+HEX
FAIL=rb"(?:QFN BATCH FAILED|PAIR FAILED|REDUCE FAILED|m0> )"
CONFIG_KEYS=("length","outputs")
FINISH=b"VERIFY COMPLETE"

class GuestMemory:
    def __init__(self, directory):
        self.sock=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM)
        self.sock.settimeout(20)
        self.sock.connect(str(directory/"monitor.sock"))
        self.stream=self.sock.makefile("rwb")
        self.path=directory/"verification-tensor.bin"
        if "QMP" not in self.receive(): raise RuntimeError("Missing QMP greeting")
        self.command("qmp_capabilities")
    def receive(self):
        line=self.stream.readline()
        if not line: raise EOFError("QEMU monitor disconnected")
        return json.loads(line)
    def command(self,name,args=None):
        msg={"execute":name,"id":name}
        if args is not None: msg["arguments"]=args
        self.stream.write(json.dumps(msg).encode()+b"\n")
        self.stream.flush()
        while True:
            record=self.receive()
            if record.get("id")==name:
                if "error" in record: raise RuntimeError(record["error"])
                return record["return"]
    def tensor(self,gpa,size):
        if gpa%4096 or size<=0 or size>CAPACITY or gpa+CAPACITY>1<<32:
            raise ValueError("Invalid guest verification buffer")
        self.path.unlink(missing_ok=True)
        self.command("pmemsave",{"val":gpa,"size":size,"filename":str(self.path)})
        data=self.path.read_bytes()
        if len(data)!=size: raise ValueError("Incomplete DMA destination export")
        return data
    def close(self):
        self.stream.close()
        self.sock.close()

def expected_keys(length,outputs,depth):
    windows=([(p,1) for p in range(length-1,length-1+outputs)] if depth>=48 else
             [(p,min(512,length-p)) for p in range(0,length,512)]+[(p,1) for p in range(length,length+outputs-1)])
    return {(case,pos,rank,rows) for case in range(2) for pos,rows in windows for rank in range(4)}

def compare_logits(actual,reference,atol,rtol):
    if len(actual)!=SHARD*4 or len(reference)!=len(actual): raise ValueError("Incorrect logit shard size")
    if not all(math.isfinite(x) and x>=0 for x in (atol,rtol)): raise ValueError("Invalid tolerance")
    got=array.array("f"); want=array.array("f")
    got.frombytes(actual); want.frombytes(reference)
    if sys.byteorder!="little":
        got.byteswap(); want.byteswap()
    first=None
    maximum=0.0
    bad=0
    for i,(x,y) in enumerate(zip(got,want)):
        finite=math.isfinite(x) and math.isfinite(y)
        error=abs(x-y) if finite else None
        if finite: maximum=max(maximum,error)
        if not finite or error>atol+rtol*abs(y):
            bad+=1
            if first is None:
                first=dict(index=i,actual=x if math.isfinite(x) else str(x),expected=y if math.isfinite(y) else str(y))
    return dict(mismatches=bad,max_abs=maximum,bit_identical=actual==reference,first=first)

def compare_rows(actual,reference,rows):
    if len(actual)!=rows*5120 or len(reference)!=rows*4: raise ValueError("Invalid BF16 checkpoint")
    view=memoryview(actual)
    bad=[i for i,(crc,) in enumerate(struct.iter_unpack("<I",reference))
         if zlib.crc32(view[i*5120:(i+1)*5120])!=crc]
    return dict(mismatches=len(bad),first=bad[0] if bad else None)

class References:
    def __init__(self,config):
        self.root=Path(config["reference"])
        self.manifest=json.loads((self.root/"manifest.json").read_text())
        if self.manifest["version"]!=1 or self.manifest["shard"]!=SHARD or any(self.manifest[k]!=config[k] for k in CONFIG_KEYS):
            raise ValueError("Reference geometry differs from the compiled image")
        if (self.manifest["library_sha256"]!=config["library_sha256"] or
            [p["ids_sha256"] for p in self.manifest["prompts"]]!=config["prompt_sha256"] or
            [u[-4:] for u in self.manifest["rank_order"]]!=["8bb7","8c4c","c77d","d09c"]):
            raise ValueError("Wrong reference prompts, stock library, or physical rank order")
    def read(self,case,pos,rank,rows,depth):
        suffix=f"r{rank}.f32" if depth==49 else f"n{rows}-l{depth}-r{rank}.crc"
        name=f"rank-{case}/p{pos}-{suffix}"
        ref=(self.root/name).read_bytes()
        if hashlib.sha256(ref).hexdigest()!=self.manifest["files"][name]: raise ValueError(f"Corrupt reference {name}")
        return ref

def fields(guest):
    return tuple(int(v,16) for v in guest.match.groups())

def run_boot(guest,ram,config,refs,depth,events,target=None):
    need=expected_keys(config["length"],config["outputs"],depth)
    if (depth!=49)!=(target is not None):
        raise ValueError("A diagnostic replay requires the failing prompt and position")
    if target is not None:
        need={key for key in need if key[0]==target[0] and key[1]<=target[1]}
        if not need: raise ValueError("Empty diagnostic range")
    # The calibration immediately before READY applies to this guest TSC.
    pattern=[CAL,READY,FAIL]
    hz=None
    while True:
        hit=guest.expect(pattern,timeout=900)
        if hit==2: raise RuntimeError("Guest failed to initialize the verifier")
        if hit==1: break
        cycles,ticks=fields(guest)
        if min(cycles,ticks)<=0: raise ValueError("Invalid TSC calibration")
        hz=cycles*3579545/ticks
    if hz is None: raise RuntimeError("Missing calibrated clock")
    gpa,=fields(guest)
    if gpa%4096 or not 0<gpa<=2**32-CAPACITY: raise ValueError("Invalid coherent RAM address")
    guest.send(bytes([65+depth])+(str(target[0]).encode() if target is not None else b""))
    totals=[Counter(),Counter()]
    done=set()
    while True:
        hit=guest.expect([DATA,TIME,FINISH,FAIL],timeout=1200)
        if hit==3: raise RuntimeError("Guest stopped before completing verification")
        if hit==2: break
        if hit==1:
            case,ticks=fields(guest)
            if case not in (0,1) or case in done or any(k[0]==case for k in need):
                raise ValueError("Premature or duplicate prompt completion")
            done.add(case)
            totals[case]["forward_s"]=ticks/hz
            continue
        case,pos,actual_depth,rank,rows,size,ticks=fields(guest)
        key=case,pos,rank,rows
        if key not in need or actual_depth!=depth or size!=(SHARD*4 if depth==49 else rows*5120):
            raise ValueError(f"Unexpected verification tensor {key} at depth {actual_depth}")
        need.remove(key)
        ref=refs.read(*key,depth)
        start=time.perf_counter_ns()
        data=ram.tensor(gpa,size)
        copied=time.perf_counter_ns()
        diff=(compare_logits(data,ref,config["atol"],config["rtol"]) if depth==49 else compare_rows(data,ref,rows))
        end=time.perf_counter_ns()
        events.append(dict(case=case,pos=pos,rank=rank,rows=rows,depth=depth,**diff))
        t=totals[case]
        t["dma_s"]+=ticks/hz
        t["host_export_s"]+=(copied-start)/1e9
        t["host_compare_s"]+=(end-copied)/1e9
        t["dma_submissions"]+=1
        t["dma_bytes"]+=size
        if depth==49:
            t["max_logit_abs_error"]=max(t["max_logit_abs_error"],diff["max_abs"])
            t["bit_identical_shards"]+=int(diff["bit_identical"])
        elif diff["mismatches"] or not need:
            # End this replay as soon as the selected checkpoint decides this branch.
            guest.send(b"!")
            if guest.expect([STOP,FAIL],timeout=15)!=0: raise RuntimeError("Guest failed to stop the diagnostic")
            stopped,cycles=fields(guest)
            if stopped!=case: raise ValueError("Diagnostic stop for wrong prompt")
            t["forward_s"]=cycles/hz
            guest.expect_exact(b"m0> ",timeout=60)
            return [dict(t)]
        guest.send(b"+")
    if need or done!={0,1}: raise ValueError(f"Incomplete verification, missing {len(need)} tensors")
    guest.expect_exact(b"m0> ",timeout=60)
    return [dict(t) for t in totals]

def bisect_depth(mismatch):
    if mismatch(0): return {"first_bad_boundary":0,"last_matching_boundary":None}
    if not mismatch(48): return {"last_matching_boundary":48,"first_bad_boundary":"logits"}
    low,high=0,48
    while high-low>1:
        mid=(low+high)//2
        if mismatch(mid): high=mid
        else: low=mid
    return {"last_matching_boundary":low,"first_bad_boundary":high}

def verify(guest,directory,serial,configuration):
    cfg=json.loads(configuration.read_text())
    refs=References(cfg)
    ram=GuestMemory(directory)
    result=dict(status="running",length=cfg["length"],outputs=cfg["outputs"],atol=cfg["atol"],rtol=cfg["rtol"],boots=[],diagnostics=[])
    path=serial.with_suffix(".verification.json")
    def save():
        tmp=path.with_suffix(".partial")
        tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
        tmp.replace(path)
    try:
        for boot in (1,2):
            if boot==2: guest.send(b"reboot\r")
            events=[]
            timing=run_boot(guest,ram,cfg,refs,49,events)
            failures=[e for e in events if e["mismatches"]]
            result["boots"].append(dict(boot=boot,prompts=timing,shards=len(events),failures=failures))
            save()
            if failures:
                first=min(failures,key=lambda e:(e["case"],e["pos"],e["rank"]))
                def fails(depth):
                    guest.send(b"reboot\r")
                    records=[]
                    diag=run_boot(guest,ram,cfg,refs,depth,records,target=(first["case"],first["pos"]))
                    affected=[e for e in records if e["case"]==first["case"] and e["pos"]<=first["pos"] and e["mismatches"]]
                    result["diagnostics"].append(dict(depth=depth,first=affected[:1],timings=diag))
                    save()
                    return bool(affected)
                result["divergence_interval"]=bisect_depth(fails)
                raise ValueError(f"Final logits differ on prompt {first['case']}, position {first['pos']}, rank {first['rank']}")
        result["status"]="pass"
        print("PASS full-vocabulary logits on both guest boots",flush=True)
    except BaseException as exc:
        result.update(status="failed",error=str(exc))
        raise
    finally:
        save()
        ram.close()

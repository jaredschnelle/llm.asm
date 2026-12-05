"""Bind layer-three live cache snapshots to the independently reconstructed stock prefill."""
import hashlib
import json
from pathlib import Path
import struct

from trace_mtp_steps import FIRST, LIMIT, PROMPT, owned
from verify_mtp_full_scores import source

ROWS=516
WIDTHS=(512,512,8,8)
CACHE=ROWS*sum(WIDTHS)
CASE_NAMES=("rank-0","rank-1")
RECORD_BYTES=4*(6+4)*1024+4*640*4+CACHE
PIN=Path(__file__).resolve().parents[1]/"recipes/mtp/target-sparse-prefix-check.json"


def captured_seeds(trace,cases):
    seeds=bytearray()
    for case in CASE_NAMES:
        hashes=cases[case]["file_sha256"]
        for r in range(4):
            key=f"s0-r{r}-qsa3-"
            plan=struct.unpack("<4i",source(trace/case,hashes,key+"layout",16))
            if plan[:3]!=(2048,512*r,512) or plan[3] not in (0,1):
                raise ValueError("Wrong target cache owner layout")
            count=sum(owned(plan,p) for p in range(PROMPT))
            for name,width in zip(("k","v","ks","vs"),WIDTHS):
                seeds.extend(source(trace/case,hashes,key+"prefix-"+name,count*width))
                seeds.extend(bytes((ROWS-count)*width))
    if hashlib.sha256(seeds).hexdigest()!=json.loads(PIN.read_bytes())["sha256"]:
        raise ValueError("Captured target KV differs from the archived prepared keys and values")
    return seeds


def pack(seeds,trace,cases):
    if len(seeds)!=8*CACHE or hashlib.sha256(seeds).hexdigest()!=json.loads(PIN.read_bytes())["sha256"]:
        raise ValueError("Unexpected target layer-three KV seed")
    if trace and captured_seeds(trace,cases)!=seeds:
        raise ValueError("Target cache seed mismatch")
    refs=bytearray();positions=[]
    for prompt,case in enumerate(CASE_NAMES):
        high=PROMPT
        caches=[bytearray(seeds[i*CACHE:(i+1)*CACHE]) for i in range(prompt*4,prompt*4+4)]
        for step in (0,1):
            if not trace:
                positions.append(0)
                refs.extend(bytes(4*RECORD_BYTES))
                continue
            hashes=cases[case]["file_sha256"]
            p,=struct.unpack("<i",source(trace/case,hashes,f"s{step}-r0-qsa3-position",4))
            if not PROMPT<=p<=high or p+4>LIMIT:raise ValueError("Invalid target cache position")
            high=max(high,p+4);positions.append(p)
            for r,cache in enumerate(caches):
                key=f"s{step}-r{r}-qsa3-"
                def read(field,n):return source(trace/case,hashes,key+field,n)
                if struct.unpack("<i",read("position",4))!=(p,):raise ValueError("Rank position mismatch")
                for t in range(4):
                    refs.extend(read(f"p0-prepared-q-{t}",6*1024))
                    refs.extend(read(f"p0-prepared-kv-{t}",4*1024))
                refs.extend(read("p0-index-projection",4*640*4))
                plan=struct.unpack("<4i",read("layout",16))
                if plan[:3]!=(2048,512*r,512):raise ValueError("Wrong cache stripe")
                indices=[i for i in range(FIRST,high) if owned(plan,i)]
                interleaved=read("p0-kv-out",len(indices)*1040)
                for idx,i in enumerate(indices):
                    slot=(i//2048)*512+i%512
                    offset=idx*1040;base=0
                    for width in WIDTHS:
                        start=base+slot*width
                        row=interleaved[offset:offset+width]
                        if not p<=i<p+4 and row!=cache[start:start+width]:
                            raise ValueError("Unwritten target cache slot changed")
                        cache[start:start+width]=row
                        base+=ROWS*width;offset+=width
                refs.extend(cache)
    return bytes(refs),positions


def install(fw,seed_path,trace,cases):
    build=fw/"build"
    kernels={
        "qsa_w8.sass":"f3e01c3f6bdb2a66873f6c6c3cd8596c305026eb16ce5ef10bb30c79bd252e67",
        "gate.sass":"480a64351c2d018bb5c0c8a5d7d6d9120bbeeb83cdefa147934428fd4c2dcc12",
        "bs_prep.sass":"723565522d094b2086dc482629bbb44195fe37d8cf76e09f288e0b3b35cdf3f7",
    }
    for name,digest in kernels.items():
        if hashlib.sha256((build/name).read_bytes()).hexdigest()!=digest:
            raise ValueError(f"Unexpected target sparse kernel {name}")
    seeds=seed_path.read_bytes()
    refs,positions=pack(seeds,trace,cases)
    program=(fw/"drivers/nvidia_ga10x/ga10x_open_sparse.inc").read_bytes()
    if hashlib.sha256(program).hexdigest()!="b5de5308a9cf14e4176dae1f3aec8a230d9493a7bdd55713806c7b029d0feacd":
        raise ValueError("Unexpected four-row sparse projection program")
    code=program.decode().split("    qs_upload HC_W,[qs_mixer]",1)[1].split("    hc_launch qs_prep_code",1)[0]
    code="    qs_upload HC_W,[qs_mixer]"+code
    (fw/"target_sparse_forward.inc").write_text("\n".join(line for line in code.split("\n") if not line.strip().startswith("qs_check ")))
    (build/"tq_seeds.bin").write_bytes(seeds)
    (build/"tq_refs.bin").write_bytes(refs)
    (build/"tq_positions.bin").write_bytes(struct.pack("<4I",*positions))
    return dict(reference="matched stock MTP3" if trace else "absent-device control",reference_bytes=len(refs),
                seed_sha256=hashlib.sha256(seeds).hexdigest(),reference_sha256=hashlib.sha256(refs).hexdigest())

"""Check stock layer inputs on all four ranks throughout both full November prompts."""
import argparse
from array import array
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess

from prompt_schedule_reference import idle, sha


def verify_owners(text, folder, layers, layer, router=False):
    owner = {"residual.f32":40960,"inject.f32":16,"x.bf16":5120,"xh.f16":5120}
    widths = {"ffn":owner,"next":owner,"moe":{"ids.i32":40,"weights.f32":40,"shared.f32":4,"partial.f32":10240}}
    if layer == 1:
        widths["entry"] = {"inject.f32":16}
    if router:
        widths["router"] = {"x.bf16":5120,"logits.f32":528*4}
    records = {}
    for stage,rank,unit,rows,field,digest in re.findall(
            r"^OWNER (\w+) (\d+) (\d+) (\d+) ([a-z0-9.]+) ([0-9a-f]{64})$",text,re.M):
        rank,unit,rows = int(rank),int(unit),int(rows)
        if rank not in range(4) or rows <= 0 or field not in widths.get(stage,{}):
            raise ValueError(f"unexpected owner record {stage} {field}")
        path = folder/f"{stage}-r{rank}-u{unit}-{field}"
        if path.stat().st_size != rows*widths[stage][field] or sha(path) != digest:
            raise ValueError(path)
        fields = records.setdefault(stage,{}).setdefault(unit,{}).setdefault(rank,{})
        if field in fields or fields.get("rows",rows) != rows:
            raise ValueError(f"duplicate or inconsistent owner record {path}")
        fields.update(rows=rows)
        fields[field] = digest
    if set(records) != set(widths):
        raise ValueError("missing owner capture stage")
    geometry = {}
    for stage,units in records.items():
        offset = 0
        if stage != "entry" and sorted(units) != list(range(len(units))):
            raise ValueError(f"nonconsecutive {stage} units")
        spans = []
        for unit,ranks in sorted(units.items()):
            if set(ranks) != set(range(4)) or any(set(r) != set(widths[stage])|{"rows"} for r in ranks.values()):
                raise ValueError(f"missing {stage} unit {unit} rank or tensor")
            if stage in ("ffn","next","router"):
                rows = sum(rank["rows"] for rank in ranks.values())
                if any(ranks[i]["rows"] != rows*(i+1)//4-rows*i//4 for i in range(4)):
                    raise ValueError(f"owner row split at {stage} unit {unit}")
            else:
                rows = ranks[0]["rows"]
                if stage=="entry" and unit!=offset:
                    raise ValueError(f"unexpected layer-one entry at {unit}")
                for field in set(widths[stage])|{"rows"}:
                    count = len({r[field] for r in ranks.values()})
                    if (field=="partial.f32" and count<2) or (field!="partial.f32" and count!=1):
                        raise ValueError(f"unexpected rank agreement for {stage} {field}")
            spans.append((offset,rows))
            offset += rows
        if offset != 1094:
            raise ValueError(f"{stage} covered {offset} prompt rows")
        geometry[stage] = spans
    if geometry["ffn"] != geometry["next"]:
        raise ValueError("owner intervals changed across the expert reduction")
    if router and geometry["router"] != geometry["ffn"]:
        raise ValueError("router consumed different owner intervals")
    # The stock gather transmits column-permuted FP16, scaled by 1/16.
    # Rebuild the full BF16 tensor independently from the four owners.
    lut = array("H")
    for value in range(65536):
        half = struct.unpack("<e",struct.pack("<H",value))[0]
        word, = struct.unpack("<I",struct.pack("<f",half*16))
        lut.append(((word+0x7fff+((word>>16)&1))>>16)&0xffff)
    order = [(k&~63)|(k&1)|((k>>2)&14)|((k&6)<<3) for k in range(2560)]
    def convert(stage,rank,unit):
        packed = array("H")
        packed.frombytes((folder/f"{stage}-r{rank}-u{unit}-xh.f16").read_bytes())
        result = array("H")
        for start in range(0,len(packed),2560):
            result.extend(lut[packed[start+k]] for k in order)
        return result
    gathered = array("H")
    for unit in sorted(records["next"]):
        for rank in range(4):
            gathered.extend(convert("next",rank,unit))
            if router and hashlib.sha256(convert("ffn",rank,unit).tobytes()).hexdigest() != records["router"][unit][rank]["x.bf16"]:
                raise ValueError(f"router input differs at unit {unit} rank {rank}")
    for off,rows in ((0,512),(512,512),(1024,70)):
        digest = hashlib.sha256(gathered[off*2560:(off+rows)*2560].tobytes()).hexdigest()
        if digest != layers[layer+1][off]["input_bf16"]:
            raise ValueError(f"gathered layer {layer+1} input mismatch at {off}")
    return dict(geometry=geometry,units=records)


def verify_ple(text, folder, exit_capture, name):
    widths = {"ngram.bf16":5120,"entry.f32":40960,"key.f32":40960,"value.f32":10240,
              "gate.f32":40960,"normalized.f32":40960,"exit.f32":40960,
              "history.f32":40960,"entry-history.f32":40960}
    windows = {0:512,512:512,1024:70}
    records = {}
    for rank,offset,n,field,digest in re.findall(r"^PREFILL PLE (\d+) (\d+) (\d+) ([a-z0-9.-]+) ([0-9a-f]{64})$",text,re.M):
        key = (int(rank),int(offset),field)
        if key in records or int(n) != windows.get(key[1]) or field not in widths:
            raise ValueError(f"unexpected PLE record {key}")
        records[key] = digest
    expected = {(rank,off,field) for rank in range(4) for off in windows for field in widths}
    if set(records) != expected:
        raise ValueError(f"incomplete PLE capture for {name}")
    previous = hashlib.sha256(bytes(9*40960)).hexdigest()
    report = {}
    for off,n in windows.items():
        fields = {}
        for field,width in widths.items():
            path = folder/f"{off}-{field}"
            count = 9 if field.endswith("history.f32") else n
            hashes = {records[rank,off,field] for rank in range(4)}
            if path.stat().st_size != count*width or hashes != {sha(path)}:
                raise ValueError(f"PLE field differs between ranks at {path}")
            fields[field] = hashes.pop()
        layer_exit = exit_capture/name/f"r0-{off}-layer-exit.f32"
        if fields["entry.f32"] != sha(layer_exit) or fields["entry-history.f32"] != previous:
            raise ValueError(f"wrong entry residual or causal history at {name} offset {off}")
        previous = fields["history.f32"]
        report[off] = fields
    return report


def run(a):
    if a.sparse_internals and (a.sparse_layer is None or not a.sparse_launches):
        raise ValueError("sparse internals require a sparse layer and launch tracing")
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
    profiling = ["-DQFN_PLE_LAUNCHES","-Wl,-rpath,/usr/local/cuda/lib64","-lcupti"] if a.ple_launches or a.sparse_launches else []
    subprocess.run(["c++","-O2","-shared","-fPIC","-std=gnu++20","-I"+str(src),"-I"+str(src.parent),
                    "-isystem","/usr/local/cuda/include",Path(__file__).with_suffix(".cpp"),"-L/usr/local/cuda/lib64",
                    "-lcudart","-ldl","-l:libcrypto.so.3",*profiling,"-o",so],check=True)
    prefixes = ("FLASH_","STARGATE_","CUDA_")
    env = {k:v for k,v in os.environ.items() if not k.startswith((*prefixes,"QE_"))}
    env.update({k:v for k,v in json.loads(a.launch.read_text())["env"].items() if k.startswith(prefixes)})
    env.update(FLASH_GRAPH="0",FLASH_COMM="ce",FLASH_MTP_K="0",LD_LIBRARY_PATH=str(library.parent))
    if f"libqflash.so => {library} " not in subprocess.check_output(["ldd",a.cli],env=env,text=True):
        raise ValueError("wrong stock library in the CLI")
    cases = {}
    ple_cases = {}
    owners = {}
    sparse_cases = {}
    sparse_fields = {}
    launches = {}
    expected = {(li,rank,off) for li in range(48) for rank in range(4) for off in mixers}
    for name in ("rank-0","rank-1"):
        idle()
        log = a.out/(name+".log")
        run_env = dict(env,LD_PRELOAD=str(so))
        if a.sparse_launches:
            run_env["QFN_SPARSE_LAUNCHES"] = "1"
        if a.ple_exit_capture or a.attention_inputs or a.owner_layer is not None or a.sparse_layer is not None:
            folder = a.out/name
            folder.mkdir()
        if a.sparse_layer is not None:
            run_env.update(QFN_SPARSE_CAPTURE=str(folder),QFN_SPARSE_LAYER=str(a.sparse_layer))
            if a.sparse_internals:
                run_env["QFN_SPARSE_INTERNALS"] = "1"
        if a.owner_layer is not None:
            run_env.update(QFN_OWNER_CAPTURE=str(folder),QFN_OWNER_LAYER=str(a.owner_layer))
            if a.owner_router:
                run_env["QFN_OWNER_ROUTER"] = "1"
        if a.attention_inputs:
            run_env["QFN_ATTENTION_INPUTS"] = str(folder)
        if a.ple_exit_capture:
            run_env["QFN_PLE_CAPTURE"] = str(folder)
        with log.open("x") as stream:
            subprocess.run([a.cli,"--model",a.model,"--dev","0,1,2,3","--ctx","262144","--ids",
                            "@"+str(a.reference/(name+".ids")),"--k","0","--gen","512"],cwd=a.out,
                           env=run_env,stdout=stream,stderr=subprocess.STDOUT,check=True)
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
                if a.attention_inputs:
                    tensor = folder/f"L{li}-{off}.bf16"
                    rows = mixers[off]["cases"][name]["rows"]
                    if tensor.stat().st_size!=rows*5120 or sha(tensor)!=x:
                        raise ValueError(f"attention tensor differs at {tensor}")
                opening = mixers[off]["cases"][name]["fields"]
                if li == 0 and x != opening["x.bf16"]:
                    raise ValueError(f"{name} opening at {off} differs from independent capture")
                layer[off] = dict(input_bf16=x)
            result.append(layer)
        cases[name] = result
        if a.sparse_layer is not None:
            captured = {}
            for entry in re.findall(r"^SPARSE FIELD (\d+) (\d+) (\d+) (\d+) (\d+) (\d+) (\d+) (\S+) ([a-f0-9]{64})$",text,re.M):
                li,rank,off,n,q0,q1,ld = map(int,entry[:7])
                field,digest = entry[7:]
                widths={"x.bf16":5120,"qkv.f32":ld*4,"index.f32":640*4,
                        "combined.bf16":(q1-q0)*256*2,"partial.f32":10240}
                if a.sparse_internals:
                    widths.update({"prepared.f32":28*256*4, "attention.f32":24*258*4})
                if (li!=a.sparse_layer or rank not in range(4) or not 0<=q0<q1<=24 or ld<=0
                        or off not in mixers or n!=mixers[off]["cases"][name]["rows"] or field not in widths):
                    raise ValueError(f"unexpected sparse capture: {entry}")
                path=folder/f"r{rank}-{off}-{field}"
                if path.stat().st_size!=n*widths[field] or sha(path)!=digest:
                    raise ValueError(path)
                item=captured.setdefault((off,rank),dict(heads=[q0,q1],projection_width=ld,fields={}))
                if item["heads"]!=[q0,q1] or item["projection_width"]!=ld or field in item["fields"]:
                    raise ValueError(f"inconsistent sparse field {path}")
                item["fields"][field]=digest
            output={}
            for off in mixers:
                ranks=[captured[off,r] for r in range(4)]
                if (sorted(h for r in ranks for h in range(*r["heads"]))!=list(range(24)) or
                        any(len(r["fields"])!=(7 if a.sparse_internals else 5) or r["fields"]["x.bf16"]!=result[a.sparse_layer][off]["input_bf16"] for r in ranks)
                        or len({r["fields"]["partial.f32"] for r in ranks})<2):
                    raise ValueError(f"incomplete sparse output at {off}")
                output[off]=ranks
            sparse_fields[name]=output
        if a.sparse_launches:
            schedules = {}
            for line in text.splitlines():
                if not line.startswith("QSA LAUNCH "):
                    continue
                _,_,li,rank,off,phase,symbol,*dims = line.split()
                gx,gy,gz,bx,by,bz,shared = map(int,dims)
                key = (int(li),int(rank),int(off))
                if phase not in ("front","back") or min(gx,gy,gz,bx,by,bz)<1:
                    raise ValueError(f"unexpected sparse launch {line}")
                schedules.setdefault(key,[]).append(dict(phase=phase,symbol=symbol,
                    grid=[gx,gy,gz],block=[bx,by,bz],dynamic_shared=shared))
            expected_sparse = {(li,rank,off) for li in range(3,48,4) for rank in range(4) for off in mixers}
            if set(schedules)!=expected_sparse:
                raise ValueError("incomplete sparse-layer coverage")
            for key,operations in schedules.items():
                symbols = [op["symbol"] for op in operations]
                for kernel in ("qsa_prep","qsa_attn","qsa_comb"):
                    if not any(kernel in symbol for symbol in symbols):
                        raise ValueError(f"sparse window {key} missing {kernel}")
            sparse_cases[name] = [dict(layer=k[0],rank=k[1],position=k[2],launches=v)
                                  for k,v in sorted(schedules.items())]
            print(f"{name}: recorded {len(schedules)} sparse attention rank/windows",flush=True)
        if a.owner_layer is not None:
            owners[name] = verify_owners(text,folder,result,a.owner_layer,a.owner_router)
            print(f"{name}: all 1,094 owner rows reconstructed the next layer input",flush=True)
        if a.ple_exit_capture:
            ple_cases[name] = verify_ple(text,folder,a.ple_exit_capture,name)
        if a.ple_launches:
            groups = {}
            for line in text.splitlines():
                if not line.startswith("PLE LAUNCH "):
                    continue
                _,_,rank,offset,symbol,*numbers = line.split()
                gx,gy,gz,bx,by,bz,shared,full,parts,group = map(int,numbers)
                op = dict(symbol=symbol,grid=[gx,gy,gz],block=[bx,by,bz],dynamic_shared=shared)
                if "gemm_i8v_kernel" in symbol:
                    if min(full,parts,group) <= 0:
                        raise ValueError(f"invalid stock GEMM plan: {line}")
                    op["plan"] = dict(full=full,parts=parts,group=group)
                groups.setdefault((int(rank),int(offset)),[]).append(op)
            if set(groups) != {(rank,off) for rank in range(4) for off in mixers}:
                raise ValueError(f"incomplete PLE launch schedule for {name}")
            for off in mixers:
                ops = groups[0,off]
                if (len(ops)<4 or "k_ple_gate" not in ops[-2]["symbol"] or "k_ple_conv" not in ops[-1]["symbol"]
                        or any(groups[r,off]!=ops for r in range(4)) or launches.get(off,ops)!=ops):
                    raise ValueError(f"unexpected PLE kernels at {name} offset {off}")
                launches[off] = ops
        print(f"{name}: 48 layers, all three chunks, attention inputs identical on four ranks, 512 output IDs match",flush=True)
    (a.out/"layers.json").write_text(json.dumps(dict(library_sha256=sha(library),cli_sha256=sha(a.cli),
            launch_sha256=sha(a.launch),profiler_sha256=sha(so),cases=cases),indent=2)+"\n")
    if ple_cases:
        (a.out/"ple.json").write_text(json.dumps(dict(library_sha256=sha(library),cases=ple_cases),indent=2)+"\n")
    if owners:
        (a.out/"owners.json").write_text(json.dumps(dict(layer=a.owner_layer,library_sha256=sha(library),
            cli_sha256=sha(a.cli),launch_sha256=sha(a.launch),cases=owners),indent=2)+"\n")
    if sparse_cases:
        (a.out/"sparse-launches.json").write_text(json.dumps(dict(library_sha256=sha(library),
            cli_sha256=sha(a.cli),launch_sha256=sha(a.launch),cases=sparse_cases),indent=2)+"\n")
    if sparse_fields:
        (a.out/"sparse-fields.json").write_text(json.dumps(dict(layer=a.sparse_layer,library_sha256=sha(library),
            cli_sha256=sha(a.cli),launch_sha256=sha(a.launch),cases=sparse_fields),indent=2)+"\n")
    if launches:
        (a.out/"ple-launches.json").write_text(json.dumps(dict(library_sha256=sha(library),windows=launches),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("runtime","launch","reference","model","cli","opening","later","out"):
        p.add_argument(key,type=lambda value:Path(value).resolve())
    p.add_argument("--ple-exit-capture",type=lambda value:Path(value).resolve(),
                   help="also record the layer-one PLE and compare its entry residual to the layer-zero exit")
    p.add_argument("--ple-launches",action="store_true",help="record and cross-check the stock PLE CUDA launches")
    p.add_argument("--sparse-internals",action="store_true",help="save prepared Q/K/V and rank-local attention outputs")
    p.add_argument("--attention-inputs",action="store_true",
                   help="save the checked BF16 attention inputs once for each layer and window")
    p.add_argument("--owner-layer",type=int,choices=range(1,47),
                   help="check owner rows across this layer's expert block and the next attention input")
    p.add_argument("--owner-router",action="store_true",help="also record the owner-side quantized router input and logits")
    p.add_argument("--sparse-launches",action="store_true",help="record all sparse-attention forward and deferred kernels")
    p.add_argument("--sparse-layer",type=int,choices=range(3,48,4),help="save sparse projections and completed rank outputs")
    args = p.parse_args()
    if args.owner_router and args.owner_layer is None:
        p.error("--owner-router requires --owner-layer")
    run(args)

"""Verify the four-rank attention sum and residual, then capture the stock draft FFN mixer."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

from prompt_schedule_reference import idle, sha

H=2560
RANKS=range(4)
WIDTHS={"residual.f32":4*H*4,"inject.f32":4*4,"x.bf16":H*2,"xh.f16":H*2}
RECIPES=Path(__file__).resolve().parents[1]/"recipes"/"mtp"


def checked(path, size, digest=None):
    data=path.read_bytes()
    if len(data)!=size or (digest and hashlib.sha256(data).hexdigest()!=digest):
        raise ValueError(f"Unexpected size or hash for {path}")
    return data


def same(a,b,field):
    if a!=b:
        raise ValueError(f"Reference mismatch in {field}")


def reduce_rows(program,m,before,gates,partials,dest):
    subprocess.run([program,"--emit",str(m),before,gates,dest,*partials],check=True)


def trunk_inputs(run,layer,root):
    trace=run/"trace"
    def name(rank,field):
        return trace/f"L{layer:02}-r{rank}-{field}.bin"
    width=4*WIDTHS["residual.f32"]
    states=run/"opening.f32"
    if states.stat().st_size!=48*width:
        raise ValueError("Expected 48 captured trunk exits")
    with states.open("rb") as fp:
        fp.seek((layer-1)*width)
        before=root/"before.f32";before.write_bytes(fp.read(width))
    parts=[name(r,"qsa-part") for r in RANKS]
    for f in parts: checked(f,4*H*4)
    gates=[checked(name(r,"attn-inj"),4*16) for r in RANKS]
    for gate in gates[1:]:
        same(gate,gates[0],f"layer {layer} replicated attention injection")
    return before,name(0,"attn-inj"),parts,name


def arithmetic_controls(program,root):
    # Each column distinguishes a specific choice in the collective or residual update.
    # The two large opposite partials are exact BF16 powers of two.
    cases=[
        ("rank order",(2.**60,-2.**60,1.,1.),0.,1.,2.,2.),
        ("round each input",(1.+2.**-8,0.,0.,0.),0.,1.,1.,1.),
        ("tie rounds to even",(1.+3*2.**-8,0.,0.,0.),0.,1.,1.+2.**-6,1.+2.**-6),
        ("round sum",(1.,2.**-8,0.,0.),0.,1.,1.,1.),
        ("fused residual",(1.-2.**-8,0.,0.,0.),-1.,1.+2.**-23,1.-2.**-8,
         -2.**-8+2.**-23-2.**-31),
    ]
    def write(name,values):
        path=root/name
        path.write_bytes(struct.pack(f"<{len(values)}f",*values))
        return path
    parts=[write(f"part-{rank}",[cases[col%len(cases)][1][rank] for col in range(H)]) for rank in RANKS]
    # A single injection applies to a whole stream. Stream 0 uses the ordinary gate;
    # stream 1 tests fused rounding on every fifth column. The others detect gate mixups.
    scales=[1.,1.+2.**-23,-2.,0.5]
    gate=write("gate",scales)
    before=write("before",[cases[col%len(cases)][2] for _ in RANKS for col in range(H)])
    out=root/"directed"
    reduce_rows(program,1,before,gate,parts,out)
    sums=struct.unpack(f"<{H}f",(out/"sum.f32").read_bytes())
    residual=(out/"residual.f32").read_bytes()
    for i,(_,_,base,selected,expected_sum,expected_update) in enumerate(cases):
        same(sums[i],expected_sum,f"directed wire case {i}")
        for stream,scale in enumerate(scales):
            # All factors and addends in these five cases fit exactly in float64.
            exact=expected_update if scale==selected else base+scale*expected_sum
            start=4*(stream*H+i)
            same(residual[start:start+4],struct.pack("<f",exact),f"directed stream {stream} case {i}")
    # Reversing the producers must change the order-sensitive column.
    flipped=root/"reversed"
    reduce_rows(program,1,before,gate,list(reversed(parts)),flipped)
    same((flipped/"sum.f32").read_bytes()[:4],struct.pack("<f",0.),"reversed rank order")
    return [case[0] for case in cases]


def audit(program,run):
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        controls=arithmetic_controls(program,root)
        for layer in range(3,48,4):
            before,gates,parts,name=trunk_inputs(run,layer,root)
            for m in range(1,5):
                dest=root/f"{layer}-{m}"
                reduce_rows(program,m,before,gates,parts,dest)
                reduced=checked(dest/"sum.f32",m*H*4)
                residual=checked(dest/"residual.f32",m*WIDTHS["residual.f32"])
                for rank in RANKS:
                    for key,data,width in (("attn-sum",reduced,H*4),("mlp-r",residual,WIDTHS["residual.f32"])):
                        ref=checked(name(rank,key),4*width)
                        same(data,ref[:m*width],f"layer {layer} rank {rank} rows {m} {key}")
    return dict(directed_arithmetic_checks=controls,archived_sparse_layers=12,rank_copies_checked=4,row_prefixes=[1,2,3,4],
                distinct_residual_words_per_rank=12*4*4*H,distinct_reduced_words_per_rank=12*4*H)


def audit_expert_exits(program, run):
    """Reconstruct every four-row exit from the four archived local expert outputs."""
    width=4*WIDTHS["residual.f32"]
    archive=checked(run/"opening.f32",48*width,
                    "021e128d6726eee1710aa693571babdedd06a4a9d67ba3b294d10b80ae09c6e8")
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        for layer in range(48):
            def field(rank,name):
                return run/"trace"/f"L{layer:02d}-r{rank}-{name}.bin"
            for name,size in (("mlp-r",width),("mlp-inj",64),("expert-sum",4*H*4)):
                expected=checked(field(0,name),size)
                for rank in (1,2,3):
                    same(checked(field(rank,name),size),expected,f"layer {layer} rank {rank} {name}")
            parts=[field(rank,"expert-part") for rank in RANKS]
            for part in parts:
                checked(part,4*H*4)
            dest=root/str(layer)
            reduce_rows(program,4,field(0,"mlp-r"),field(0,"mlp-inj"),parts,dest)
            same((dest/"sum.f32").read_bytes(),field(0,"expert-sum").read_bytes(),f"layer {layer} expert sum")
            same((dest/"residual.f32").read_bytes(),archive[layer*width:(layer+1)*width],f"layer {layer} exit")
    return dict(execution="CPU collective and fused residual on archived four-token expert outputs",
                layers=48,rank_copies=4,summed_fp32_words=48*4*H,residual_fp32_words=48*width//4,
                archive_sha256=hashlib.sha256(archive).hexdigest(),mismatched_words=0)


def draft_files(ready,attention,output):
    handoff=json.loads(ready.read_bytes()); mix=json.loads(attention.read_bytes()); out=json.loads(output.read_bytes())
    proj=Path(handoff["capture"])
    if proj.resolve(strict=True)!=Path(mix["stock_reference"]).resolve(strict=True) or mix["logical_ranks"]!=4:
        raise ValueError("Draft projections and attention mixer came from different captures")
    meta=json.loads((Path(handoff["guest"])/"projection-build.json").read_bytes())
    scores=output.parent/"scores/scores.json"
    score=json.loads(scores.read_bytes())
    if (sha(scores)!=out["scores_sha256"] or score["attention_receipt_sha256"]!=sha(attention)
            or score["archived_layer_47"]!="matched" or out["archived_layer_47_output_projection"]!="matched"):
        raise ValueError("Output projection and attention receipts differ or lack their stock controls")
    result={}
    used=set()
    for m in range(1,5):
        base=f"rows-{m}/draft-residual.f32"
        gate=f"mixed/rows-{m}/inject.f32"
        before=proj/base
        inj=Path(mix["capture"])/gate
        checked(before,m*WIDTHS["residual.f32"],meta["reference_sha256"][base])
        checked(inj,m*16,mix["output_sha256"][gate])
        parts=[]
        for rank in RANKS:
            key=f"rows-{m}/r{rank}-output.f32"
            f=output.parent/"output"/key
            checked(f,m*H*4,out["stock_draft_output_sha256"][key])
            parts.append(f);used.add(key)
        result[m]=(before,inj,parts)
    if set(out["stock_draft_output_sha256"])!=used:
        raise ValueError("Unexpected output projection field set")
    return result


def split_mixer(blob,m):
    fields={}
    pos=0
    for name,width in WIDTHS.items():
        fields[name]=blob[pos:pos+m*width];pos+=m*width
    if len(blob)!=pos:
        raise ValueError("Incomplete stock feed-forward mixer capture")
    return fields


def stock_mixer(program,rows,weights,cubin,before,gate,ar):
    path=ar/"mixed.bin"
    subprocess.run([program,"--rows",str(rows),weights,cubin,before,gate,ar/"sum.f32",ar/"residual.f32",path],check=True)
    fields=split_mixer(path.read_bytes(),rows)
    same(fields["residual.f32"],(ar/"residual.f32").read_bytes(),"stock residual vs CPU")
    path.unlink()
    return fields


def capture(a):
    if a.output.exists():
        raise FileExistsError(a.output)
    inputs=draft_files(a.ready,a.attention,a.projected)
    pins=json.loads((RECIPES/"score-check.json").read_bytes())
    if sha(a.cubin)!=pins["kernels"]["stock"]:
        raise ValueError("Different stock flash cubin")
    # Both packed mixers were compared against the stock checkpoint loader and quantizer.
    weights={"L47-mlp.bin":"c888c75720f1a64dd827ecfcbd1ab0818b3de94b178dbca88334eea79a94967c",
             "mtp-mlp.bin":"8aabf5563d8540f3c1dac6e0a48d0186fcce1cba6bbc1a7631dbf745696ae569"}
    for name,digest in weights.items():
        checked(a.weights/name,6894080,digest)
    result=audit(a.reducer,a.trunk)
    idle()
    with TemporaryDirectory(dir=a.output.parent) as tmp:
        parent=Path(tmp); dest=parent/"capture"; dest.mkdir()
        before,gate,parts,name=trunk_inputs(a.trunk,47,parent)
        control=parent/"layer-47"
        reduce_rows(a.reducer,4,before,gate,parts,control)
        mixed=stock_mixer(a.mixer,4,a.weights/"L47-mlp.bin",a.cubin,before,gate,control)
        for field,key in (("residual.f32","mlp-r"),("inject.f32","mlp-inj"),("x.bf16","mlp-x"),("xh.f16","mlp-xh")):
            for rank in RANKS:
                same(mixed[field],name(rank,key).read_bytes(),f"archived layer 47 rank {rank} {key}")
        hashes={}
        for m,(before,gate,parts) in inputs.items():
            folder=dest/f"rows-{m}"
            reduce_rows(a.reducer,m,before,gate,parts,folder)
            fields=stock_mixer(a.mixer,m,a.weights/"mtp-mlp.bin",a.cubin,before,gate,folder)
            for key in ("inject.f32","x.bf16","xh.f16"):
                (folder/key).write_bytes(fields[key])
            for key in ("sum.f32",*WIDTHS):
                hashes[f"{folder.name}/{key}"]=sha(folder/key)
        result.update(output_sha256=hashes,projection_ready_sha256=sha(a.ready),output_receipt_sha256=sha(a.projected),
                      attention_receipt_sha256=sha(a.attention),weights=weights,stock_cubin=sha(a.cubin),
                      archived_layer_47_mixer="matched on all four archived ranks",draft_mixer_device="0000:81:00.0",
                      draft_collective="CPU replay of BF16 wire rounding and rank-ordered FP32 addition",
                      physical_uefi_draft="pending")
        (dest/"residual.json").write_text(json.dumps(result,indent=2)+"\n")
        dest.rename(a.output)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="command",required=True)
    for mode in ("audit","audit-expert-exits","capture"):
        cmd=commands.add_parser(mode)
        for key in ("reducer","trunk"):
            cmd.add_argument(key,type=Path)
        if mode=="capture":
            for key in ("mixer","cubin","weights","ready","attention","projected","output"):
                cmd.add_argument(key,type=Path)
    args=parser.parse_args()
    args.reducer=args.reducer.resolve(strict=True)
    if args.command=="audit-expert-exits":
        print(json.dumps(audit_expert_exits(args.reducer,args.trunk),indent=2))
    elif args.command=="audit":
        print(json.dumps(audit(args.reducer,args.trunk),indent=2))
    else:
        args.mixer=args.mixer.resolve(strict=True)
        capture(args)

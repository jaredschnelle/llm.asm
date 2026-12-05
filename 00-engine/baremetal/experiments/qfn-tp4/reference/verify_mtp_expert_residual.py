"""Check the post-expert residual and next draft-chain input with Chevron's four-rank wire arithmetic."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from verify_mtp_residual import H, RANKS, WIDTHS, checked, reduce_rows, same, sha

RW_BYTES=WIDTHS["residual.f32"]


def audit(reducer,trunk):
    exits=checked(trunk/"opening.f32",48*4*RW_BYTES)
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        for layer in range(48):
            def field(rank,tag): return trunk/"trace"/f"L{layer:02}-r{rank}-{tag}.bin"
            before=field(0,"mlp-r");gate=field(0,"mlp-inj")
            incoming=checked(before,4*RW_BYTES);weights=checked(gate,4*16)
            sum_ref=checked(field(0,"expert-sum"),4*H*4)
            for rank in (1,2,3):
                same(checked(field(rank,"mlp-r"),4*RW_BYTES),incoming,"replicated pre-expert residual")
                same(checked(field(rank,"mlp-inj"),64),weights,"replicated expert injection")
                same(checked(field(rank,"expert-sum"),4*H*4),sum_ref,"replicated expert sum")
            parts=[field(rank,"expert-part") for rank in RANKS]
            for p in parts: checked(p,4*H*4)
            offset=layer*4*RW_BYTES
            for m in range(1,5):
                folder=root/f"L{layer}-{m}"
                reduce_rows(reducer,m,before,gate,parts,folder)
                same(checked(folder/"sum.f32",m*H*4),sum_ref[:m*H*4],f"L{layer} rows {m} reduced FFN")
                same(checked(folder/"residual.f32",m*RW_BYTES),exits[offset:offset+m*RW_BYTES],
                     f"L{layer} rows {m} updated residual")
    return dict(layers=48,rank_partials_per_layer=4,row_counts=[1,2,3,4],
                distinct_sum_words=48*4*H,distinct_residual_words=48*4*RW_BYTES//4)


def emit(reducer,experts,residual,dest):
    if dest.exists(): raise FileExistsError(dest)
    e=json.loads(experts.read_bytes());r=json.loads(residual.read_bytes())
    if (e["residual_receipt_sha256"]!=sha(residual) or e["kernel_variant"]!="DN32"
            or e["matched_ordered_general_kernel"] is not True
            or r["archived_layer_47_mixer"]!="matched on all four archived ranks"):
        raise ValueError("Expert partials and pre-expert residual lack matching stock controls")
    with TemporaryDirectory(dir=dest.parent) as tmp:
        out=Path(tmp)/"capture";out.mkdir();hashes={}
        for m in range(1,5):
            prefix=f"rows-{m}"
            def source(path,record,tag,size):
                key=f"{prefix}/{tag}"
                file=path.parent/key
                checked(file,size,record["output_sha256"][key])
                return file
            parts=[source(experts,e,f"rank-{rank}-down.f32",m*H*4) for rank in RANKS]
            before=source(residual,r,"residual.f32",m*RW_BYTES)
            gate=source(residual,r,"inject.f32",m*16)
            folder=out/prefix
            reduce_rows(reducer,m,before,gate,parts,folder)
            updated=checked(folder/"residual.f32",m*RW_BYTES)
            checked(folder/"sum.f32",m*H*4)
            # Worker::mtp_core passes m-1 to k_copy_row when last_row is null.
            (folder/"chain-last.f32").write_bytes(updated[-RW_BYTES:])
            for name in ("sum.f32","residual.f32","chain-last.f32"):
                hashes[f"{prefix}/{name}"]=sha(folder/name)
        record=dict(experts_sha256=sha(experts),residual_sha256=sha(residual),output_sha256=hashes,
                    chain_input="default last row",collective="CPU replay of Chevron BF16 wire arithmetic",
                    native_guest="pending")
        (out/"expert-residual.json").write_text(json.dumps(record,indent=2)+"\n")
        out.rename(dest)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    modes=p.add_subparsers(dest="mode",required=True)
    for mode,names in (("audit",("reducer","trunk")),("emit",("reducer","experts","residual","output"))):
        cmd=modes.add_parser(mode)
        for name in names: cmd.add_argument(name,type=Path)
    a=p.parse_args()
    if a.mode=="audit": print(json.dumps(audit(a.reducer.resolve(),a.trunk),indent=2))
    else: emit(a.reducer.resolve(),a.experts,a.residual,a.output)

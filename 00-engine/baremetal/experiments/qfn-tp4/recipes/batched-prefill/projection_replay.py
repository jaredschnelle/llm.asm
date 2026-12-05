"""Compile validated Chevron FC launches into a rank-local UEFI dispatch table."""
from stage_full_prompt_state import stock_kernel, stock_kernels

GEMM="_ZN5flash11k_rows_gemmILb1ELi32EEEvPK5uint4PK13__nv_bfloat16iiS6_iPfii"
ROWS_Q="_ZN5flash8k_rows_qEPK5uint4PK13__nv_bfloat16iiPKaPK6float2Pfii"
QUANT="_ZN5flash9k_x_to_r8EPK13__nv_bfloat16iiPaP6float2"
PREP="_ZN5flash10k_mtp_prepEPK13__nv_bfloat16PKiPKfS2_S2_PS0_S7_"
COMBINE="_ZN5flash10k_mtp_combEPKfS1_Pf"
GEMM_SHA256="f696b9b2de2ff0ac0b6fc368d69bf8e92ed1b9cc7147352ef2ad611b99c28d4d"

GEMV_NAMESPACE="_ZN39_GLOBAL__N__39fc4bb9_7_gemv_cu_36207446"
GEMV=GEMV_NAMESPACE+"14gemv_w8_kernelEPK5uint4PK13__nv_bfloat16iS5_iPfii"
XPACK=GEMV_NAMESPACE+"12xpack_kernelEPK13__nv_bfloat16iiiiP5uint4b"
PACKED={n:GEMV_NAMESPACE+f"15gemv_w8p_kernelILi{n}EEEvPK5uint4PK13__nv_bfloat16iS3_Pfii" for n in (2,3,4)}
SMALL_KERNELS={
    GEMV:("gemv","f3e01c3f6bdb2a66873f6c6c3cd8596c305026eb16ce5ef10bb30c79bd252e67"),
    XPACK:("xpack","f8f7f2e46b1010bc10652fdba8b91fe183b2ce2fd203bec7a7a9311a55fa206e"),
    PACKED[2]:("packed2","854bf55a9628a2f782ab53cbe1cde7919a59abdeaa183b515c8e9205738e93e8"),
    PACKED[3]:("packed3","81c5d6fd85e282751611e770a2de000a4e854c83e935587b95086dc5cd33359d"),
    PACKED[4]:("packed4","0495145dc5fb66717412eff2fca4bafa9398d01c9725843ce2cf1df15577a66d"),
}


def geometry(op,name,grid,threads,shared=0):
    return (op["kernel"]==name and op["grid"]==grid and op["block"]==[threads,1,1]
            and op["dynamic_shared"]==shared)


def product_kind(op,prepare,where):
    count=op["rows"]
    if prepare is None:
        if geometry(op,GEMM,[40,(count+31)//32,1],128):
            return 1
        if 1<=count<=8 and geometry(op,GEMV,[160,1,1],160):
            return 4
    elif geometry(prepare,QUANT,[count,1,1],160) and geometry(op,ROWS_Q,[(count+127)//128,20,1],256,101376):
        return 2
    elif 9<=count<=32:
        tiles=(count+7)//8
        if geometry(prepare,XPACK,[10*tiles,1,1],256) and geometry(op,PACKED[tiles],[160,1,1],160):
            return 3+tiles
    raise ValueError(f"Unsupported {op['product']} kernel or geometry {op['kernel']} at {where}")


def compile_plan(reports):
    lines=[]
    for case,report in enumerate(reports):
        for tile in report["tiles"]:
            pos,n,rank=tile["position"],tile["rows"],tile["rank"]
            start=pos//512*512
            off=pos-start
            where=f"prompt {case}, rank {rank}, tile {pos}+{n}"
            if off+n>512:
                raise ValueError(f"Captured FC tile crosses a guest window at {where}")
            def record(kind,rows,src,weight,scale,dst):
                lines.extend((f"    dd {case},{start},{rank},{kind},{rows},0",
                              f"    dq {src},{weight},{scale},{dst}"))
            ops=tile["launches"]
            if not (geometry(ops[0],PREP,[n,5,1],256) and geometry(ops[-1],COMBINE,[n,1,1],512)):
                raise ValueError(f"Unsupported normalization or combine launch at {where}")
            i=1
            while i<len(ops)-1:
                prepare=None
                if ops[i]["kernel"] in (QUANT,XPACK):
                    prepare=ops[i]
                    i+=1
                op=ops[i]
                product=op.get("product")
                if product not in ("embedding","hidden"):
                    raise ValueError(f"Unmatched FC launch {op['kernel']} at {where}")
                kind=product_kind(op,prepare,where)
                count=op["rows"]
                base,weight,out,lanes=(("PW_EN","PC_EMBED_WEIGHT","PC_EMBED_FC",1) if product=="embedding" else
                                       ("PW_HN","PC_HIDDEN_WEIGHT","PC_HIDDEN_FC",4))
                row=off*lanes+op["first_row"]
                record(kind,count,f"{base}+{row*5120}",weight,weight+"+PC_QBYTES",f"{out}+{row*10240}")
                i+=1
            record(3,n,f"PC_EMBED_FC+{off*10240}",f"PC_HIDDEN_FC+{off*40960}",0,f"PC_COMBINED+{off*40960}")
    return "\n".join(lines)+"\n"


def install(build,library,reports):
    plan=compile_plan(reports)
    (build/"pc_w8_gemm.sass").write_bytes(stock_kernel(library,GEMM,GEMM_SHA256))
    used={op["kernel"] for report in reports for tile in report["tiles"] for op in tile["launches"]}
    pins={sym:digest for sym,(_,digest) in SMALL_KERNELS.items() if sym in used}
    include=[]
    if pins:
        for sym,code in stock_kernels(library,"gemv.sm_86.cubin",pins).items():
            label=SMALL_KERNELS[sym][0]
            filename=f"pc_{label}.sass"
            (build/filename).write_bytes(code)
            include.extend((f"%define PC_USE_{label.upper()} 1","align 128,db 0",
                            f'pc_{label}: incbin "build/{filename}"',f"pc_{label}_end:"))
    (build/"pc_small_kernels.inc").write_text("\n".join(include)+"\n")
    (build/"pc_replay_plan.inc").write_text(plan)

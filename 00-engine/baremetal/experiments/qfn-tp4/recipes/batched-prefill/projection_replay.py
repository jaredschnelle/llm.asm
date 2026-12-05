"""Compile validated Chevron FC launches into a rank-local UEFI dispatch table."""
from stage_full_prompt_state import stock_kernel

GEMM="_ZN5flash11k_rows_gemmILb1ELi32EEEvPK5uint4PK13__nv_bfloat16iiS6_iPfii"
ROWS_Q="_ZN5flash8k_rows_qEPK5uint4PK13__nv_bfloat16iiPKaPK6float2Pfii"
QUANT="_ZN5flash9k_x_to_r8EPK13__nv_bfloat16iiPaP6float2"
PREP="_ZN5flash10k_mtp_prepEPK13__nv_bfloat16PKiPKfS2_S2_PS0_S7_"
COMBINE="_ZN5flash10k_mtp_combEPKfS1_Pf"
GEMM_SHA256="f696b9b2de2ff0ac0b6fc368d69bf8e92ed1b9cc7147352ef2ad611b99c28d4d"


def geometry(op,name,grid,threads,shared=0):
    return (op["kernel"]==name and op["grid"]==grid and op["block"]==[threads,1,1]
            and op["dynamic_shared"]==shared)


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
                quant=None
                if ops[i]["kernel"]==QUANT:
                    quant=ops[i]
                    i+=1
                op=ops[i]
                product=op.get("product")
                if product not in ("embedding","hidden"):
                    raise ValueError(f"Unmatched FC launch {op['kernel']} at {where}")
                count=op["rows"]
                if quant is None and geometry(op,GEMM,[40,(count+31)//32,1],128):
                    kind=1
                elif (quant is not None and geometry(quant,QUANT,[count,1,1],160)
                      and geometry(op,ROWS_Q,[(count+127)//128,20,1],256,101376)):
                    kind=2
                else:
                    raise ValueError(f"Unsupported {product} kernel or geometry {op['kernel']} at {where}")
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
    (build/"pc_replay_plan.inc").write_text(plan)

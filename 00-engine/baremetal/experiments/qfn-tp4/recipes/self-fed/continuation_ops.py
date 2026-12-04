"""Instantiate the guest's opening operators for one ordinary row and live layer state."""


def change(text, old, new):
    if text.count(old) != 1:
        raise ValueError(old)
    return text.replace(old, new)


def section(root, file, start, end):
    s = (root / file).read_text()
    return s[s.index(start):s.index(end,s.index(start)+len(start))]


def moe(d):
    reduce = section(d,"ga10x_open_moe.inc","fm_reduce:","; r12d=rank")
    reduce = reduce.replace("fm_reduce:", "ct_reduce:").replace("SUM_STRIDE","RED_ROW_BYTES")
    reduce = change(reduce,"    mov edi,4","    mov edi,1")
    mixer = section(d,"ga10x_hc_input.inc","ffn_dispatch:","ffn_mixer:")
    mixer = mixer.replace("ffn_dispatch:", "ct_ffn:")
    for a in ("0x180","0x1a8"):
        mixer = change(mixer,f"mov dword [rdi+{a}],4",f"mov dword [rdi+{a}],1")
    mixer = change(mixer,"hc_mid_end,40,1024,4,1","hc_mid_end,40,1024,1,1")
    router = section(d,"ga10x_expert_router.inc","rt_dispatch:","ga10x_expert_router:")
    router = change(router,"rt_dispatch:","ct_router:")
    router = change(router,"mov dword [rdi+0x178],4","mov dword [rdi+0x178],1")
    expert = section(d,"ga10x_expert_compute.inc","xp_dispatch:","ga10x_expert_compute:")
    expert = change(expert,"xp_dispatch:","ct_expert:")
    expert = change(expert,"mov dword [rdi+0x188],4","mov dword [rdi+0x188],1")
    expert = change(expert,"mov dword [rdi+0x180],4","mov dword [rdi+0x180],1")
    flush = section(d,"ga10x_layer_exit.inc","exit_flush:","ga10x_layer_exit:")
    flush = flush.replace("exit_flush:","ct_flush:").replace("exit_write_end,22,0,4,1","exit_write_end,22,0,1,1")
    fm = section(d,"ga10x_open_moe.inc","fm_layer:","fm_layer_label:")
    fm = fm.replace("fm_layer:","ct_moe:").replace("call fm_reduce","call ct_reduce")
    fm = fm.replace("call ffn_dispatch","call ct_ffn").replace("call rt_dispatch","call ct_router")
    fm = fm.replace("call xp_dispatch","call ct_expert").replace("call exit_flush","call ct_flush")
    start = fm.index("    imul eax,r12d,FM_RANK_BYTES")
    end = fm.index("    fm_check", start)
    fm = fm[:start]+"    ct_ref r15,r12d\n    add r15,CT_FM_START\n"+fm[end:]
    start = fm.index("    imul eax,r12d,FM_RANK_BYTES")
    end = fm.index("    fm_check", start)
    fm = fm[:start]+"    ct_ref r15,r12d\n    add r15,CT_FM_START+CT_FM_EXPERT_SUM\n"+fm[end:]
    fm = fm.replace("SUM_STRIDE","RED_ROW_BYTES").replace("4*HC_ROW","HC_ROW")
    fm = fm.replace("HC_INJ,64","HC_INJ,16").replace(",QFN_X_BYTES",",QFN_X_BYTES/4")
    fm = fm.replace("RT_IDS,40*4","RT_IDS,10*4").replace("RT_WEIGHT,40*4","RT_WEIGHT,10*4").replace("RT_SHARED,4*4","RT_SHARED,4")
    fm = change(fm,"    show32 fm_rank,r12d\n    say fm_pass\n","")
    return "\n".join((reduce,mixer,router,expert,flush,fm))


def ple(d):
    op = section(d,"ga10x_live_ple.inc","%macro lp_projection","ga10x_live_ple:")
    op = op.replace("lp_projection","ct_lp_projection").replace("lp_dispatch:","ct_ple_dispatch:")
    op = op.replace("lp_pack_end,16,0,40,1","lp_pack_end,16,0,10,1")
    op = op.replace("lp_gate_end,40,1024,4,4","lp_gate_end,40,1024,4,1")
    for arg in ("0x194","0x170","0x198"):
        op = change(op,f"mov dword [rdi+{arg}],4",f"mov dword [rdi+{arg}],1")
    return "\n".join(line for line in op.splitlines() if not line.strip().startswith("hc_check "))+"\n"


def sparse(d):
    src = (d / "ga10x_sparse_boundary.inc").read_text()
    prep = src[src.index("    imul eax,r13d,QSA_QBYTES"):src.index("    qs_upload BS_POS")]
    attention = src[src.index("    hc_launch bs_attention"):src.index("    show32 bs_label,r13d")]
    op = """ct_sparse:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    xor r13d,r13d
.prep:
    mov edi,r13d
    call red_select
    ct_ref r15,r13d
    call ct_expand_kv
    test eax,eax
    jz .failed
    qs_upload HC_W,[tr_slab+TR_ATTN_MIX],6894080
    call dc_hc_mixer
    test eax,eax
    jz .failed
    hc_check HC_X,[r15+CT_QS_ATTN_X],5120
    hc_check HC_XH,[r15+CT_QS_ATTN_XH],5120
    hc_check HC_INJ,[r15+CT_QS_ATTN_INJ],16
    qs_upload QS_NORM,[tr_slab+TR_QS_NORM],1536
""" + prep + """    qs_upload BS_COUNT,[bs_dense_count],4
    inc r13d
    cmp r13d,4
    jb .prep
    xor r13d,r13d
.attention:
    mov edi,r13d
    call red_select
    ct_ref r15,r13d
""" + attention + """    inc r13d
    cmp r13d,4
    jb .output
    mov eax,1
    jmp .done
.failed:
    show32 bs_fail,r13d
    show32 hc_step,[hc_step_no]
    call nl
    xor eax,eax
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
"""
    op = op.replace("    bs_ref\n","    ct_ref r15,r13d\n")
    op = op.replace("[bs_pos_value]","[dc_accept]")
    for arg, old, new in (("0x178","BS_KV","0"),("0x168","BS_KV","0"),
                          ("0x178","BS_TAIL","CT_TAIL"),("0x180","BS_POOL","CT_POOL")):
        op = change(op,f"rec_ptr {arg},{old}",f"ct_cache_ptr {arg},{new}")
    names = dict(PROJ="QSA_PROJ",INDEX="QSA_INDEX",INDEX_QUERY="QSA_INDEX_QUERY",Q="QSA_Q_ROW0",
                 PARTIAL="QSA_SOFTMAX_PART",COMBINED="QSA_COMBINED",OUTPUT="QSA_PART")
    lines = []
    for line in op.splitlines():
        if line.strip().startswith("bs_check "):
            addr, key, size = line.strip().split(" ",1)[1].split(",")
            if key in ("KV","TAIL","POOLED"):
                continue
            line=f"    hc_check {addr},[r15+CT_QS_{names[key]}],{size}"
        lines.append(line)
    return "\n".join(lines)+"\n"


def head(d):
    op = section(d,"ga10x_output_head.inc","hd_head:","hd_rank: db")
    op = op.replace("hd_head:","ct_head:").replace("HD_REF_STRIDE","CT_HEAD_STRIDE").replace("[hd_refs","[ct_head_ref")
    op = op.replace("call hc_decode_final","call dc_hc_final").replace("HD_ROWS*16","HD_ROWS*4")
    op = op.replace("QFN_X_BYTES","(QFN_X_BYTES/4)").replace("head from four", "head from one")
    op = change(op,"mov dword [rdi+0x194],4","mov dword [rdi+0x194],1")
    op = change(op,"hd_local_end,13,256,4,1","hd_local_end,13,256,1,1")
    op = op.replace("shl r14d,5","shl r14d,3").replace("HD_ROWS*4],32","HD_ROWS*4],8")
    op = change(op,"mov ebp,32","mov ebp,8")
    op = change(op,"mov dword [rdi+0x16c],4","mov dword [rdi+0x16c],1")
    op = change(op,"HD_ROWS*4+32]","HD_ROWS*4+8]")
    op = change(op,"hc_check HD_IDS,[r15],16","hc_check HD_IDS,[r15],4")
    op = change(op,"mov rsi,HD_IDS+12","mov rsi,HD_IDS")
    op = change(op,"    show32 hd_rank,r13d\n    say hd_shard_pass\n","")
    op = change(op,"show32 hd_rank,r13d","show32 ct_head_label,r13d")
    op = change(op,"    say hd_pass\n","")
    start = op.index("    ; Read the fourth prediction")
    op = op[:start]+"    ; Read the live single-row prediction.\n"+op[op.index("    mov rdi,M2_VA_QMD",start):]
    return op

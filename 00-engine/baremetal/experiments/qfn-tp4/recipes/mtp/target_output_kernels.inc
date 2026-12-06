; vf_buffer still holds the producer's fenced score readback. Copy only the
; live rows into the rank-major buffer consumed by the combine kernel.
to_collect:
    imul eax,r15d,4*MS_PART_ROW
    lea rdi,[ms_partials_cpu]
    add rdi,rax
    lea rsi,[vf_buffer]
    mov ecx,4*MS_PART_ROW/8
    rep movsq
    mov eax,1
    ret

%macro to_combine_heads 2-4 QSA_QY, 4
    hc_launch qs_comb_code,qs_comb_end,QS_COMBINE_REGS,QS_COMBINE_SHARED,6,%4,256,0x51530a
    rec_ptr 0x160,%1
    rec_ptr 0x168,%3
    rec_ptr 0x170,%2
    mov [rdi+0x178],r15d
    qs_submit
%endmacro

%macro to_project_heads 1-2 4
    hc_launch qsa_w8,qsa_w8_end,40,4096,160,1,160,0x51530b
    rec_ptr 0x160,HC_W
    rec_ptr 0x168,HC_W+QS_OUT_BYTES
    mov dword [rdi+0x170],1536
    rec_ptr 0x178,%1
    mov dword [rdi+0x180],1536
    rec_ptr 0x188,OD_PART
    mov dword [rdi+0x190],2560
    mov dword [rdi+0x194],%2
    qs_submit
%endmacro

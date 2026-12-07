; This diagnostic runs after the input projection. MP_COMBINED stays in VRAM
; through the mixer and both rank-local projections.
%define MA_MIX BP_FX
%define MA_QW (MA_MIX+DRAFT_MTP_ATTN_BIN_BYTES)
%define MA_IW (MA_QW+DRAFT_MTP_R0_QKV_BIN_BYTES)
%define MA_PART (MA_IW+DRAFT_MTP_INDEX_BIN_BYTES)
%define MA_HH (MA_PART+4*4*10*336*4)
%define MA_RINV (MA_HH+4*320*2)
%define MA_INJ (MA_RINV+4*4*4)
%define MA_X (MA_INJ+4*4*4)
%define MA_XH (MA_X+4*2560*2)
%define MA_QY (MA_XH+4*2560*2)
%define MA_IY (MA_QY+4*4096*4)
%define MA_END (MA_IY+4*640*4)
%if MA_END > M2_VA_SMOKE_VRAM+0x7000000 || (MA_END-MA_INJ)>VB_GROUP_BYTES
%error "Draft attention scratch exceeds the batch workspace or the verification buffer"
%endif

; Optional arguments select the input rows, injection output, and head-input buffers.
%macro ma_mixer 2-10 MP_COMBINED,[mp_rows],MA_INJ,MA_X,MA_XH,MA_PART,MA_HH,MA_RINV
    hc_launch hc_down,hc_down_end,44,1024,21,10,128,%2+1
    rec_ptr 0x160,%1+20480
    rec_ptr 0x168,%1+3461120
    rec_ptr 0x170,%3
    rec_ptr 0x178,%8
    mov eax,%4
    mov [rdi+0x180],eax
    qs_submit
    hc_launch hc_mid,hc_mid_end,40,1024,1,1,512,%2+2
    mov eax,%4
    mov [rbx+12*4],eax
    mov [rdi+0x0c],eax
    rec_ptr 0x160,%8
    rec_ptr 0x168,%3
    rec_ptr 0x170,%9
    rec_ptr 0x178,%10
    rec_ptr 0x180,%5
    mov dword [rdi+0x1c0],-1
    qs_submit
    hc_launch hc_up,hc_up_end,62,5376,80,1,256,%2+3
    rec_ptr 0x160,%1+3514880
    rec_ptr 0x168,%1+6791680
    rec_ptr 0x180,%3
    rec_ptr 0x188,%1
    rec_ptr 0x198,%6
    rec_ptr 0x1a0,%7
    mov eax,%4
    mov [rdi+0x1a8],eax
    rec_ptr 0x1b8,%9
    rec_ptr 0x1c0,%10
    qs_submit
%endmacro

%macro ma_project_heads 5-10 mp_gemv,mp_gemv_end,MA_QW,MA_QW+4096*2560,MA_IW
    hc_launch %6,%7,40,4096,256,1,160,%5+4
    rec_ptr 0x160,%8
    rec_ptr 0x168,%9
    mov dword [rdi+0x170],2560
    rec_ptr 0x178,%1
    mov dword [rdi+0x180],2560
    rec_ptr 0x188,%2
    mov dword [rdi+0x190],4096
    mov eax,%4
    mov [rdi+0x194],eax
    qs_submit
    hc_launch gate_sass,gate_sass_end,44,4096,40,1,256,%5+5
    rec_ptr 0x160,%10
    mov dword [rdi+0x168],2560
    rec_ptr 0x170,%1
    mov dword [rdi+0x178],2560
    rec_ptr 0x180,%3
    mov dword [rdi+0x188],640
    mov eax,%4
    mov [rdi+0x18c],eax
    qs_submit
%endmacro

ma_load_weights:
    lea r12,[ma_common]
    lea r14,[ma_ranks]
    call mp_load_extents
    test eax,eax
    jz .done
    imul eax,r15d,16
    lea r12,[ma_ranks]
    add r12,rax
    lea r14,[r12+16]
    jmp mp_load_extents
.done:
    ret

ma_run_rows:
    lea rdi,[vf_buffer]
    mov ecx,(MA_END-MA_INJ)/4
    mov eax,0x7fc0dead
    rep stosd
    sfence
    mov rdi,MA_INJ
    mov rsi,0x1100000000
    mov edx,MA_END-MA_INJ
    call m2_dma_copy
    test eax,eax
    jz .failed
.compute:
    ma_mixer MA_MIX,0x4d4100
    ma_project_heads MA_X,MA_QY,MA_IY,[mp_rows],0x4d4100
    mov eax,1
    ret
.failed:
    xor eax,eax
    ret

ma_check_rows:
    lea eax,[r15*4]
    add eax,[mp_rows]
    dec eax
    imul eax,5*4
    lea r14,[ma_refs]
    add r14,rax
    lea r13,[ma_outputs]
    jmp mp_check_fields

align 8,db 0
ma_common:
    dd DRAFT_MTP_ATTN_BIN_LBA,DRAFT_MTP_ATTN_BIN_BYTES
    dq MA_MIX
    dd DRAFT_MTP_INDEX_BIN_LBA,DRAFT_MTP_INDEX_BIN_BYTES
    dq MA_IW
ma_ranks:
%macro ma_qkv_extent 1
%if DRAFT_MTP_R%{1}_QKV_BIN_BYTES != 4096*2560*(64+1)/64
%error "Unexpected packed rank-local QKV dimensions"
%endif
    dd DRAFT_MTP_R%{1}_QKV_BIN_LBA,DRAFT_MTP_R%{1}_QKV_BIN_BYTES
    dq MA_QW
%endmacro
%assign rank 0
%rep 4
    ma_qkv_extent rank
%assign rank rank+1
%endrep
%undef rank
ma_outputs:
    dq MA_X
    dd 2560*2
    dq MA_XH
    dd 2560*2
    dq MA_INJ
    dd 4*4
    dq MA_QY
    dd 4096*4
    dq MA_IY
    dd 640*4
%include "build/ma_refs.inc"

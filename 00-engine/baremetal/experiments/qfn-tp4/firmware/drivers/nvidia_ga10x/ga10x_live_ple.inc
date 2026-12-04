; Apply the layer 1 learned n-gram injection to the four verified layer 0 rows.
%define LP_H 2560
%define LP_RW (4*LP_H)
%define LP_KQ (M2_VA_SMOKE_VRAM+0x16000000)
%define LP_KS (LP_KQ+LP_RW*LP_H/2)
%define LP_VQ (LP_KS+LP_RW*LP_H/64)
%define LP_VS (LP_VQ+LP_H*LP_H/2)
%define LP_NK (LP_VS+LP_H*LP_H/64)
%define LP_NQ (LP_NK+LP_RW*2)
%define LP_NC (LP_NQ+LP_RW*2)
%define LP_CW (LP_NC+LP_RW*2)
%define LP_KEY (M2_VA_SMOKE_VRAM+0x17200000)
%define LP_VAL (LP_KEY+4*LP_RW*4)
%define LP_GV (LP_VAL+4*LP_H*4)
%define LP_GVN (LP_GV+4*LP_RW*4)
%define LP_HIST (LP_GVN+4*LP_RW*4)
%define LP_PEND (LP_HIST+9*LP_RW*4)
%define LP_COMMIT (LP_PEND+4*LP_RW*4)
%if LP_CW+4*LP_RW*2 > LP_KEY || LP_COMMIT+4 > XP_TLS || RT_GROUPS+642*RT_GROUP_BYTES > LP_KQ
%error "PLE workspace overlaps a live allocation"
%endif

%macro lp_projection 6
    hc_launch out_w4_code,out_w4_end,60,4096,%1/16,1,%2,%3
    rec_ptr 0x160,%4
    rec_ptr 0x168,%5
    mov dword [rdi+0x170],LP_H
    rec_ptr 0x178,HC_XH
    mov dword [rdi+0x180],LP_H
    rec_ptr 0x188,%6
    mov dword [rdi+0x190],%1
    mov dword [rdi+0x194],4
    call red_submit_prepared
    test eax,eax
    jz .failed
%endmacro

lp_dispatch:
    push rbx
    push r12
    hc_launch lp_pack,lp_pack_end,16,0,40,1,256,0x504c01
    rec_ptr 0x160,HC_X
    mov dword [rdi+0x168],LP_H
    mov dword [rdi+0x16c],LP_H
    mov dword [rdi+0x170],4
    rec_ptr 0x178,HC_XH
    mov dword [rdi+0x180],LP_H
    call red_submit_prepared
    test eax,eax
    jz .failed
    hc_check HC_XH,[lp_xh_ref],4*LP_H*2
    lp_projection LP_RW,128,0x504c02,LP_KQ,LP_KS,LP_KEY
    hc_check LP_KEY,[lp_key_ref],4*LP_RW*4
    lp_projection LP_H,160,0x504c03,LP_VQ,LP_VS,LP_VAL
    hc_check LP_VAL,[lp_val_ref],4*LP_H*4
    hc_launch lp_gate,lp_gate_end,40,1024,4,4,256,0x504c04
    rec_ptr 0x160,LP_KEY
    rec_ptr 0x168,LP_VAL
    rec_ptr 0x170,HC_R
    rec_ptr 0x178,LP_NK
    rec_ptr 0x180,LP_NQ
    rec_ptr 0x188,LP_NC
    rec_ptr 0x190,LP_GV
    rec_ptr 0x198,LP_GVN
    call red_submit_prepared
    test eax,eax
    jz .failed
    hc_check LP_GV,[lp_gate_ref],4*LP_RW*4
    hc_check LP_GVN,[lp_pend_ref],4*LP_RW*4
    hc_launch lp_conv,lp_conv_end,40,0,LP_RW/256,1,256,0x504c05
    rec_ptr 0x160,LP_GV
    rec_ptr 0x168,LP_GVN
    rec_ptr 0x170,LP_CW
    rec_ptr 0x178,LP_HIST
    rec_ptr 0x180,LP_PEND
    rec_ptr 0x188,LP_COMMIT
    rec_ptr 0x190,HC_R
    mov dword [rdi+0x198],4
    mov byte [rdi+0x19c],0
    call red_submit_prepared
    test eax,eax
    jz .failed
    hc_check HC_R,[lp_res_ref],4*LP_RW*4
    hc_check LP_PEND,[lp_pend_ref],4*LP_RW*4
    hc_check LP_HIST,[rec_zeros],9*LP_RW*4
    mov eax,1
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r12
    pop rbx
    ret

ga10x_live_ple:
    push r12
    xor r12d,r12d
.rank:
    mov edi,r12d
    call red_select
    mov rdi,HC_X
    lea rsi,[ple_output]
    mov edx,4*LP_H*2
    call red_upload
    test eax,eax
    jz .failed
    mov rdi,LP_KQ
    lea rsi,[lp_weights]
    mov edx,lp_weights_end-lp_weights
    call red_upload
    test eax,eax
    jz .failed
    mov rdi,LP_HIST
    lea rsi,[rec_zeros]
    mov edx,9*LP_RW*4+4*LP_RW*4+4
    call red_upload
    test eax,eax
    jz .failed
    call lp_dispatch
    test eax,eax
    jz .failed
    show32 lp_rank,r12d
    say lp_pass
    inc r12d
    cmp r12d,4
    jb .rank
    mov eax,1
    jmp .done
.failed:
    show32 lp_fail,r12d
    show32 hc_step,[hc_step_no]
    call nl
    xor eax,eax
.done:
    pop r12
    ret

lp_rank: db "QFN L1 PLE rank=",0
lp_pass: db " PASS live projections, gate, residual, pending and committed history",13,10,0
lp_fail: db "QFN L1 PLE FAILED rank=",0
align 16, db 0
lp_pack: incbin "build/ple_pack.sass"
lp_pack_end:
lp_gate: incbin "build/ple_gate.sass"
lp_gate_end:
lp_conv: incbin "build/ple_conv.sass"
lp_conv_end:
lp_weights: incbin "build/ple_weights.bin"
lp_weights_end:
times -((lp_weights_end-lp_weights)!=(LP_CW-LP_KQ+4*LP_RW*2)) db 0
lp_xh_ref: incbin "build/ple_xh.bin"
lp_key_ref: incbin "build/ple_key.f32"
lp_val_ref: incbin "build/ple_val.f32"
lp_gate_ref: incbin "build/ple_gate.f32"
lp_pend_ref: incbin "build/ple_pending.f32"
lp_res_ref: incbin "build/ple_res.f32"

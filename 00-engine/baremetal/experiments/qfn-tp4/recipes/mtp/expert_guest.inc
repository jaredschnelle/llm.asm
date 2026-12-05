; Load only the groups the live draft router selected, into its original slots.
%define ME_MAX 82
%define ME_STRIDE (32*128*2)
%define ME_ACT_BYTES (ME_MAX*ME_STRIDE)
%define ME_OUT_BYTES (4*2560*4)
%if MT_RESULT+MT_BYTES > XP_ACT || XP_ACT+ME_ACT_BYTES+16 > XP_Y || XP_Y+ME_OUT_BYTES+16 > MP_EW || VB_GROUP_BYTES != 506880 || MTP_EXPERT_LBA+2565*(VB_GROUP_BYTES/512) > MTP_DISK_SECTORS
%error "Invalid draft expert buffers or disk extent"
%endif

; vf_buffer still contains this rank's checked router DMA. Save the derived
; disk extents before another upload or rank reuses that shared CPU buffer.
me_save_jobs:
    lea rsi,[vf_buffer+MT_JOBS-MT_READ_BASE]
    lea rdi,[me_extents]
    imul eax,r15d,ME_MAX*16
    add rdi,rax
    lea r9,[me_counts]
    mov dword [r9+4*r15],0
    mov ecx,[vf_buffer+MT_JOB_COUNT-MT_READ_BASE]
    imul eax,[mp_rows],20
    add eax,2
    test ecx,ecx
    jz .bad
    cmp ecx,eax
    ja .bad
    cmp ecx,ME_MAX
    ja .bad
    xor r10d,r10d                    ; lowest acceptable next local slot
.job:
    mov r8,[rsi]
    mov r9,BJ_GROUPS
    mov rax,r8
    sub rax,r9
    jc .bad
    cmp rax,642*VB_GROUP_BYTES
    jae .bad
    xor edx,edx
    mov r11d,VB_GROUP_BYTES
    div r11d
    test edx,edx
    jnz .bad
    cmp eax,r10d
    jb .bad
    lea r10d,[rax+1]
    lea eax,[r15+rax*4]              ; logical key in the balanced layout
    cmp eax,2565
    jae .bad
    imul eax,VB_GROUP_BYTES/512
    add eax,MTP_EXPERT_LBA
    mov [rdi],eax
    mov dword [rdi+4],VB_GROUP_BYTES
    mov [rdi+8],r8
%macro me_subfield 2
    lea rax,[r8+%2]
    cmp [rsi+%1],rax
    jne .bad
%endmacro
    me_subfield 8,327680
    me_subfield 16,337920
    me_subfield 24,501760
    add rsi,32
    add rdi,16
    dec ecx
    jnz .job
    lea rax,[me_counts]
    mov ecx,[vf_buffer+MT_JOB_COUNT-MT_READ_BASE]
    mov [rax+4*r15],ecx
    mov eax,1
    ret
.bad:
    xor eax,eax
    ret

; Return rsi pointing to compact stock GU then DN32 bytes, and ebp=job count.
me_reference:
%ifdef MD_FULL_EXPERT
    mov eax,[md_case]
    lea eax,[r15+rax*4]
    lea rsi,[md_expert_refs]
%else
    mov eax,[mp_rows]
    lea eax,[r15+rax*4-4]
    lea rsi,[me_refs]
%endif
    mov ebp,[rsi+rax*8+4]
    movsxd rax,dword [rsi+rax*8]
    test rax,rax
    jle .bad
    add rsi,rax
    lea rax,[me_counts]
    cmp ebp,[rax+4*r15]
    jne .bad
    mov eax,1
    ret
.bad:
    xor eax,eax
    ret

me_run:
%ifdef MD_STREAM_FFN
    lea rax,[me_counts]
    mov ebp,[rax+4*r15]
    test ebp,ebp
    jz .failed
    cmp ebp,ME_MAX
    ja .failed
%else
    call me_reference
    test eax,eax
    jz .failed
%endif
    lea r12,[me_extents]
    imul eax,r15d,ME_MAX*16
    add r12,rax
    imul eax,ebp,16
    lea r14,[r12+rax]
    call mp_load_extents
    test eax,eax
    jz .failed
%ifndef MD_STREAM_FFN
    call me_reference
    test eax,eax
    jz .failed
    ; Seed live FP16 outputs with NaNs; unused rows, jobs, and guards with A5.
    lea rdi,[vf_buffer]
    mov eax,0xa5a5a5a5
    mov ecx,(ME_ACT_BYTES+16)/4
    rep stosd
    lea r8,[vf_buffer]
    mov edx,ebp
.seed_job:
    mov rdi,r8
    imul ecx,[mp_rows],128
    mov eax,0x7e04
    rep stosw
    add r8,ME_STRIDE
    dec edx
    jnz .seed_job
    sfence
    mov rdi,XP_ACT
    mov rsi,0x1100000000
    mov edx,ME_ACT_BYTES+16
    call m2_dma_copy
    test eax,eax
    jz .failed
%endif
    hc_launch xp_gu,xp_gu_end,62,3072,16,1,128,0x4d4501
    imul eax,[mp_rows],50
    add eax,5
    mov [rbx+13*4],eax
    mov [rdi+0x10],eax
    rec_ptr 0x160,MT_JOBS
    rec_ptr 0x168,MT_JOB_COUNT
    rec_ptr 0x170,MT_JW
    rec_ptr 0x178,MA_XH
    rec_ptr 0x180,XP_ACT
    mov eax,[mp_rows]
    mov [rdi+0x188],eax
    qs_submit
%ifndef MD_STREAM_FFN
    mov rdi,0x1100000000
    mov rsi,XP_ACT
    mov edx,ME_ACT_BYTES+16
    call m2_dma_copy
    test eax,eax
    jz .failed
    mfence
    call me_reference
    test eax,eax
    jz .failed
    lea rdi,[vf_buffer]
    mov edx,ebp
    imul r8d,[mp_rows],128*2
.check_job:
    mov ecx,r8d
    repe cmpsb
    jne .bad_gu
    mov ecx,ME_STRIDE
    sub ecx,r8d
    mov al,0xa5
    repe scasb
    jne .bad_gu
    dec edx
    jnz .check_job
    mov ecx,ME_MAX
    sub ecx,ebp
    imul ecx,ME_STRIDE
    add ecx,16
    repe scasb
    jne .bad_gu

    lea rdi,[vf_buffer]
    mov ecx,(ME_OUT_BYTES+16)/4
    mov eax,0xa5a5a5a5
    rep stosd
    lea rdi,[vf_buffer]
    imul ecx,[mp_rows],2560
    mov eax,0x7fc00004
    rep stosd
    sfence
    mov rdi,XP_Y
    mov rsi,0x1100000000
    mov edx,ME_OUT_BYTES+16
    call m2_dma_copy
    test eax,eax
    jz .failed
%endif
    hc_launch bp_dn32,bp_dn32_end,69,1024,160,1,32,0x4d4502
    rec_ptr 0x160,MT_JOBS
    rec_ptr 0x168,MT_JOB_COUNT
    rec_ptr 0x170,XP_ACT
    rec_ptr 0x178,XP_Y
    mov eax,[mp_rows]
    mov [rdi+0x180],eax
    qs_submit
%ifdef MD_STREAM_FFN
    mov rsi,XP_Y
    imul edx,[mp_rows],MS_OUT_ROW
    call md_read_live
    test eax,eax
    jz .failed
%else
    mov rdi,0x1100000000
    mov rsi,XP_Y
    mov edx,ME_OUT_BYTES+16
    call m2_dma_copy
    test eax,eax
    jz .failed
    mfence
    call me_reference
    test eax,eax
    jz .failed
    imul eax,ebp,128*2
    imul eax,[mp_rows]
    add rsi,rax
    lea rdi,[vf_buffer]
    imul ecx,[mp_rows],2560*4
    mov edx,ME_OUT_BYTES+16
    sub edx,ecx
    repe cmpsb
    jne .bad_dn
    mov ecx,edx
    mov al,0xa5
    repe scasb
    jne .bad_dn
%endif
%ifdef MP_POST_EXPERT
    jmp mr_save_output
%else
    mov eax,1
    ret
%endif
.bad_gu:
    show32 me_bad_gu,r15d
    call nl
    jmp .failed
.bad_dn:
    show32 me_bad_dn,r15d
    call nl
.failed:
    xor eax,eax
    ret

%ifdef MP_POST_EXPERT
%define MX_CARRY ((MP_IDS+16+255)&~255)
%if MX_CARRY+MP_RW*4+16 > BP_FX
%error "Draft chain row overlaps attention weights"
%endif
; All four rank slots now contain expert partials. The local MP_COMBINED
; and MA_INJ still hold the residual and MLP gates from mr_apply.
mx_apply:
    call mr_reduce
    test eax,eax
    jz .failed
%ifndef MD_STREAM_FFN
    mov ebp,6
    call mr_check
    test eax,eax
    jz .failed
%endif
    call mr_write
    test eax,eax
    jz .failed
%ifndef MD_STREAM_FFN
    mov ebp,7
    call mr_check
    test eax,eax
    jz .failed
    mov ebp,5
    call mr_check
    test eax,eax
    jz .failed
    ; Keep the next chain input outside the projection and attention scratch.
    mov rdi,MX_CARRY
    mov edx,MP_RW*4+16
    mov al,0xa5
    call mr_fill
    test eax,eax
    jz .failed
%endif
    hc_launch mx_copy,mx_copy_end,10,0,20,1,512,0x4d5801
    rec_ptr 0x160,MX_CARRY
    rec_ptr 0x168,MP_COMBINED
%ifdef MD_FULL_FEEDBACK
    xor eax,eax
    cmp dword [mp_rows],4
    jne .copy
    rec_ptr 0x170,mb_selector
    mov eax,3
.copy:
%elifdef MD_FULL_OUTPUT
    call md_output_record
    mov eax,[rsi]                  ; accepted opening row or row zero for a chained call
%else
    ; The null selector takes defrow, the last active row.
    mov eax,[mp_rows]
    dec eax
%endif
    mov [rdi+0x178],eax
    qs_submit
%ifndef MD_STREAM_FFN
    mov rdi,0x1100000000
    mov rsi,MX_CARRY
    mov edx,MP_RW*4+16
    call m2_dma_copy
    test eax,eax
    jz .failed
    mfence
%ifdef MD_FULL_OUTPUT
    mov eax,3
    call md_output_ref
%else
    lea rsi,[mx_refs]
    mov ecx,[mp_rows]
    dec ecx
    movsxd rax,dword [rsi+rcx*8+4]
    test rax,rax
    jle .failed
    add rsi,rax
    imul eax,ecx,MP_RW*4
    add rsi,rax
%endif
    lea rdi,[vf_buffer]
    mov ecx,MP_RW*4
    repe cmpsb
    jne .bad_carry
    mov ecx,16
    mov al,0xa5
    repe scasb
    jne .bad_carry
%endif
    mov eax,1
    ret
.bad_carry:
    show32 mx_bad_carry,r15d
    call nl
.failed:
    xor eax,eax
    ret
align 16, db 0
mx_copy: incbin "build/mx_copy.sass"
mx_copy_end:
mx_bad_carry: db "QFN MTP carried row mismatch rank=",0
mx_pass_rows: db "QFN MTP FOUR-RANK EXPERT RESIDUAL PASS rows=",0
%include "build/mx_refs.inc"
%endif

me_pass_rows: db "QFN MTP FOUR-RANK EXPERTS PASS rows=",0
me_bad_gu: db "QFN MTP gate/up mismatch rank=",0
me_bad_dn: db "QFN MTP DN32 mismatch rank=",0
%include "build/me_refs.inc"
%ifdef MS_CPU_SIMULATION
section .data
%endif
align 8,db 0
me_counts: times 4 dd 0
me_extents: times 4*ME_MAX*16 db 0

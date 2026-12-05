; Dedicated rank-local control state. Each directed case starts with known target
; IDs and proposals. The next draft ID and residual always come from the live head.
%ifdef MD_TARGET_HANDOFF
%define MV_STATE HT_STATE
%else
%define MV_STATE ((MH_END+255)&~255)
%endif
%define MV_TARGET (MV_STATE+16)
%define MV_POS (MV_STATE+32)
%define MV_MPOS (MV_STATE+44)
%define MV_ACC (MV_STATE+52)
%define MV_HIST (MV_STATE+60)
%define MV_EM (MV_STATE+76)
%define MV_DR (MV_STATE+100)
%define MV_BYTES 128
%ifndef MD_TARGET_HANDOFF
%if MV_STATE+MV_BYTES > BJ_GROUPS
%error "Draft feedback state overlaps expert weights"
%endif
%endif

mv_accept:
    hc_launch mv_accept_code,mv_accept_end,40,0,1,1,32,0x4d5601
    rec_ptr 0x160,MV_STATE
    rec_ptr 0x168,MV_TARGET
    mov eax,[mp_rows]
    dec eax
    mov [rdi+0x170],eax
    rec_ptr 0x178,MV_POS
    rec_ptr 0x180,MV_MPOS
    rec_ptr 0x188,MV_ACC
    rec_ptr 0x190,MV_HIST
    rec_ptr 0x198,MV_EM
    qs_submit
    mov eax,1
    ret
.failed:
    xor eax,eax
    ret

mv_select:
    hc_launch mv_draft0,mv_draft0_end,10,0,1,1,32,0x4d5602
    rec_ptr 0x160,MH_IDS
    rec_ptr 0x168,MV_ACC
    rec_ptr 0x170,MV_DR
    qs_submit
    hc_launch mx_copy,mx_copy_end,10,0,20,1,512,0x4d5603
    rec_ptr 0x160,MX_CARRY
    rec_ptr 0x168,MP_COMBINED
    rec_ptr 0x170,MV_ACC
    mov eax,[mp_rows]
    dec eax
    mov [rdi+0x178],eax
    qs_submit
    mov eax,1
    ret
.failed:
    xor eax,eax
    ret

mv_read_state:
    mov rdi,0x1100000000
    mov rsi,MV_STATE
    mov edx,MV_BYTES
    call m2_dma_copy
    mfence
    ret

mv_case_address:
    mov eax,[mv_offset]
    lea rsi,[mv_cases]
    add rsi,rax
    ret

mv_check_cases:
    mov eax,[mp_rows]
    lea rdi,[mv_offsets]
    mov eax,[rdi+rax*4-4]
    mov [mv_offset],eax
.next:
    call mv_case_address
    mov rdi,MV_STATE
    mov edx,MV_BYTES
    call mp_upload
    test eax,eax
    jz .failed
    call mv_accept
    test eax,eax
    jz .failed
    call mv_read_state
    test eax,eax
    jz .failed
    call mv_case_address
    add rsi,MV_BYTES
    lea rdi,[vf_buffer]
    mov ecx,MV_BYTES/4
    repe cmpsd
    jne .failed
    ; The accepted index was checked before either SM86 kernel uses it as an index.
    mov rdi,MX_CARRY
    mov edx,MP_RW*4+16
    mov al,0xa5
    call mr_fill
    test eax,eax
    jz .failed
    call mv_select
    test eax,eax
    jz .failed
    call mv_read_state
    test eax,eax
    jz .failed
    call mv_case_address
    add rsi,MV_BYTES
    lea rdi,[vf_buffer]
    mov ecx,(MV_DR-MV_STATE)/4
    repe cmpsd
    jne .failed
    mov ebp,[rdi]
    add rdi,4
    add rsi,4
    mov ecx,(MV_BYTES-(MV_DR-MV_STATE)-4)/4
    repe cmpsd
    jne .failed
    mov eax,[mp_rows]
    lea eax,[r15+rax*4-4]
    imul eax,24
    lea rsi,[mh_refs]
    movsxd rax,dword [rsi+rax+8]
    test rax,rax
    jle .failed
    add rsi,rax
    mov eax,[vf_buffer+MV_ACC-MV_STATE]
%ifdef MP_CHAIN
    mov [dv_token],ebp
    mov [dv_row],eax
%endif
    cmp ebp,[rsi+rax*4]
    jne .failed
    mov rdi,0x1100000000
    mov rsi,MX_CARRY
    mov edx,MP_RW*4+16
    call m2_dma_copy
    test eax,eax
    jz .failed
    mfence
    call mv_case_address
    imul ebp,[rsi+MV_BYTES+MV_ACC-MV_STATE],MP_RW*4
    lea rsi,[mx_refs]
    mov ecx,[mp_rows]
    movsxd rax,dword [rsi+rcx*8-4]
    test rax,rax
    jle .failed
    add rsi,rax
    add rsi,rbp
    lea rdi,[vf_buffer]
    mov ecx,MP_RW
    repe cmpsd
    jne .failed
    mov ecx,16
    mov al,0xa5
    repe scasb
    jne .failed
%ifdef MP_CHAIN
    call dv_project
    test eax,eax
    jz .failed
    call dv_check
    test eax,eax
    jz .failed
%ifdef MP_CHAIN_ATTN
    call da_run_case
    test eax,eax
    jz .failed
%ifdef MP_CHAIN_CACHE
    call dc_selected
    test eax,eax
    jz .failed
%endif
%endif
%endif
    add dword [mv_offset],2*MV_BYTES
    lea rsi,[mv_offsets]
    mov ecx,[mp_rows]
    mov eax,[mv_offset]
    cmp eax,[rsi+rcx*4]
    jb .next
    mov eax,1
    ret
.failed:
    show32 mv_bad,[mv_offset]
    call nl
    xor eax,eax
    ret

align 16,db 0
mv_accept_code: incbin "build/mv-accept.sass"
mv_accept_end:
mv_draft0: incbin "build/mv-draft0.sass"
mv_draft0_end:
mv_cases: incbin "build/mv-cases.bin"
mv_offsets: incbin "build/mv-offsets.bin"
mv_pass: db "QFN MTP FOUR-RANK ACCEPT AND CARRY PASS rows=",0
mv_bad: db "QFN MTP acceptance case failed at byte=",0
%ifdef MS_CPU_SIMULATION
section .data
%endif
align 4,db 0
mv_offset: dd 0

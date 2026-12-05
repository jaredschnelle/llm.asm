; An entire request uses one stable plane stride on each rank. Seed only the
; committed prefix. Every subsequent opening and continuation updates MD_KV.
mk_update:
%ifdef MD_TARGET_TRUNK
    call dw_prepare
    test eax,eax
    jz .failed
%ifndef MD_STREAM_ATTENTION
    call dw_check
    test eax,eax
    jz .failed
%endif
    call dw_rank_shape
%else
    call md_record
%endif
    mov eax,[rsi+4]
    mov [mk_capacity],eax
%ifdef MD_TARGET_TRUNK
    cmp dword [rs_opening],0
    jne .launch
    cmp dword [mb_phase],0
    jne .launch
    mov ecx,[rs_request]
    cmp ecx,1
    ja .failed
    lea eax,[r15+rcx*4]
%else
    cmp dword [md_case],0
    je .seed
    cmp dword [md_case],6
    jne .launch
.seed:
    mov eax,r15d
    cmp dword [md_case],0
    je .seed_index
    add eax,4
.seed_index:
%endif
    lea rsi,[mk_offsets]
    mov eax,[rsi+rax*4]
    lea rsi,[mk_seeds]
    add rsi,rax
    mov rdi,MD_KV
    imul edx,[mk_capacity],1040
    add edx,16
    call mp_upload
    test eax,eax
    jz .failed
.launch:
    hc_launch mk_code,mk_code_end,MTP_CACHE_UPDATE_REGS,MTP_CACHE_UPDATE_SHARED,10,1,256,0x4d4b01
    mov eax,[mp_rows]
    mov [rbx+13*4],eax
    mov [rdi+0x10],eax
    rec_ptr 0x160,MA_QY
    rec_ptr 0x168,MC_NORM
    rec_ptr 0x170,MC_Q
    rec_ptr 0x178,MD_KV
    mov [rdi+0x180],r15d
    mov eax,[mq_position]
    mov [rdi+0x184],eax
%ifdef MD_TARGET_TRUNK
    call dw_rank_shape
    add rsi,8
%else
    md_field 12
%endif
    mov rax,[rsi]               ; period and first owned position
    mov [rdi+0x188],rax
    mov eax,[rsi+8]
    mov [rdi+0x190],eax
    mov eax,[mk_capacity]
    mov [rdi+0x194],eax
    qs_submit
    mov eax,1
    ret
.failed:
    xor eax,eax
    ret

mk_check:
    mov rdi,0x1100000000
    mov rsi,MD_KV
    mov edx,[md_kv_bytes]
    add edx,16
    call m2_dma_copy
    test eax,eax
    jz .failed
    mfence
    md_field 8
    lea rdi,[vf_buffer]
    mov ecx,[md_kv_bytes]
    shr ecx,3
    repe cmpsq
    jne .failed
    mov ecx,4
    mov eax,0xa5a5a5a5
    repe scasd
    jne .failed
    mov eax,1
    ret
.failed:
    xor eax,eax
    ret

align 128,db 0
mk_code: incbin "build/mtp_cache_update.sass"
mk_code_end:
mk_offsets: incbin "build/mk_offsets.bin"
times -(($-mk_offsets)!=8*4) db 0
mk_seeds: incbin "build/mk_seeds.bin"
%ifdef MS_CPU_SIMULATION
section .data
%endif
mk_capacity: dd 0

%ifdef MD_TARGET_TRUNK
%ifdef MS_CPU_SIMULATION
section .text
%endif
; The same per-rank stride and split policy serve every opening and both chains.
dw_rank_shape:
    imul eax,r15d,20
    lea rsi,[dw_plan+12]
    add rsi,rax
    ret

dw_rank_table:
    mov eax,r15d
    shl eax,9
    lea rsi,[dw_tables]
    add rsi,rax
    ret

dw_prepare:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    call dw_rank_shape
    mov r10d,[rsi]
    mov r11d,[rsi+4]
    lea r12,[rsi+8]
    mov eax,[mq_position]
    mov [dw_window],eax
    mov eax,[mp_rows]
    mov [dw_window+4],eax
    mov edx,[dw_window]
    cmp edx,[dw_plan+4]
    jb .bad
    add edx,eax
    jc .bad
    cmp edx,[dw_plan+8]
    ja .bad
    lea rbx,[dw_window]
    call md_fill_window
    test eax,eax
    jz .done
    call dw_rank_table
    mov rdi,rsi
    lea rsi,[md_bounds_cpu]
    mov ecx,512/8
    rep movsq
    mov eax,1
    jmp .done
.bad:
    xor eax,eax
.done:
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; Only the diagnostic path reads an expected table. Keep the four calculated
; tables intact between the cache update and the later score submission.
dw_check:
    md_field 12
    lea rdi,[rsi+12]
    call dw_rank_table
    mov ecx,512/8
    repe cmpsq
    sete al
    movzx eax,al
    ret

%ifdef MS_CPU_SIMULATION
section .data
%endif
align 4,db 0
dw_plan: incbin "build/dw_plan.bin"
times -(($-dw_plan)!=92) db 0
dw_window: dq 0
dw_tables: times 4*512 db 0
%endif

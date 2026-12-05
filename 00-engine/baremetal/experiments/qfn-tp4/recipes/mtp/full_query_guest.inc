; Blocks 0..5 in the existing prep kernel normalize and rotate this rank's
; six query heads. Blocks 6..9 produce K/V and are outside this launch.
mq_gather:
%ifndef MD_STREAM_ATTENTION
    mov rdi,MC_Q
    mov edx,4*MS_QROW
    mov al,0xff
    call mr_fill
    test eax,eax
    jz .failed
%endif
%ifdef MD_LIVE_CACHE
    call mk_update
    test eax,eax
    jz .failed
%else
    hc_launch bs_prep,bs_prep_end,BS_PREP_REGS,BS_PREP_SHARED,6,1,256,0x4d5101
    mov eax,[mp_rows]
    mov [rbx+13*4],eax
    mov [rdi+0x10],eax
    rec_ptr 0x160,MA_QY
    rec_ptr 0x168,MC_NORM
    rec_ptr 0x170,MC_Q
    rec_ptr 0x178,MC_KV
    mov [rdi+0x180],r15d
    mov eax,[mq_position]
    mov [rdi+0x184],eax
    qs_submit
%endif
%ifdef MD_STREAM_ATTENTION
    ; Each rank produces six adjacent heads per row. One contiguous CE read
    ; spans its first to last owned slice; only those slices enter the all-gather.
    imul eax,r15d,MS_OWN
    mov rsi,MC_Q
    add rsi,rax
    mov edx,[mp_rows]
    dec edx
    imul edx,MS_QROW
    add edx,MS_OWN
    call md_read_live
    test eax,eax
    jz .failed
    lea r12,[vf_buffer]
    lea r13,[ms_queries_cpu]
    imul eax,r15d,MS_OWN
    add r13,rax
    mov r14d,[mp_rows]
.row:
    mov rsi,r12
    mov rdi,r13
    mov ecx,MS_OWN/8
    rep movsq
    add r12,MS_QROW
    add r13,MS_QROW
    dec r14d
    jnz .row
%else
    mov rdi,0x1100000000
    mov rsi,MC_Q
    mov edx,4*MS_QROW
    call m2_dma_copy
    test eax,eax
    jz .failed
    mfence
    md_field 16
    lea r12,[vf_buffer]
    lea r13,[ms_queries_cpu]
    imul ebp,r15d,MS_OWN
    mov r14d,[mp_rows]
.row:
    mov rdi,r12
    mov ecx,ebp
    shr ecx,2
    mov eax,-1
    ; The first rank owns the first six heads, so its prefix is empty.
    test ecx,ecx
    jz .owner
    repe scasd
    jne .failed
.owner:
    mov ecx,MS_OWN/4
    repe cmpsd
    jne .failed
    mov ecx,(MS_QROW-MS_OWN)/4
    mov edx,ebp
    shr edx,2
    sub ecx,edx
    mov eax,-1
    repe scasd
    jne .failed
    push rsi
    lea rsi,[r12+rbp]
    lea rdi,[r13+rbp]
    mov ecx,MS_OWN/8
    rep movsq
    pop rsi
    add r12,MS_QROW
    add r13,MS_QROW
    dec r14d
    jnz .row
    mov ecx,4
    sub ecx,[mp_rows]
    jz .pass
    imul ecx,MS_QROW/4
    mov rdi,r12
    mov eax,-1
    repe scasd
    jne .failed
.pass:
%endif
    mov eax,1
    ret
.failed:
    xor eax,eax
    ret

%ifdef MS_CPU_SIMULATION
section .data
%endif
mq_position: dd 0

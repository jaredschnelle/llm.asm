ts_publish:
    ; Save the six local query heads and this producer's private KV tail.
    mov rsi,QS_QB
    mov edx,4*MS_QROW
    call md_read_live
    test eax,eax
    jz .done
    imul eax,r15d,MS_OWN
    lea r8,[vf_buffer]
    lea r9,[ms_queries_cpu]
    add r9,rax
    imul ecx,r15d,4*(MS_QROW-4*MS_OWN)
    lea r10,[ts_rank_kv]
    add r10,rcx
    mov r11d,4
.row:
    lea rsi,[r8+rax]
    mov rdi,r9
    mov ecx,MS_OWN/8
    rep movsq
    lea rsi,[r8+4*MS_OWN]
    mov rdi,r10
    mov ecx,(MS_QROW-4*MS_OWN)/8
    rep movsq
    mov r10,rdi
    add r8,MS_QROW
    add r9,MS_QROW
    dec r11d
    jnz .row
    mov eax,1
.done:
    ret

ts_upload_queries:
    imul eax,r15d,4*(MS_QROW-4*MS_OWN)
    lea rsi,[ts_rank_kv]
    add rsi,rax
    lea r8,[ms_queries_cpu+4*MS_OWN]
    mov r9d,4
.row:
    mov rdi,r8
    mov ecx,(MS_QROW-4*MS_OWN)/8
    rep movsq
    add r8,MS_QROW
    dec r9d
    jnz .row
    mov rdi,QS_QB
    lea rsi,[ms_queries_cpu]
    mov edx,4*MS_QROW
    jmp red_upload

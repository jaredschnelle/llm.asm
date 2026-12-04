; Timed payloads fit in the final MiB of the two-MiB smoke allocation.
; Each sample includes CPU submission, both GPU copy engines, and their fences.
%define EDGE_VRAM (M2_VA_SMOKE_VRAM + 0x100000)
%define EDGE_BULK 0x100000
%define EDGE_SMALL_SAMPLES 101
%define EDGE_LARGE_SAMPLES 5

edge_tsc:
    lfence
    rdtsc
    shl rdx,32
    or rax,rdx
    lfence
    ret

; Print a calibration pair. The runner converts cycles using the ACPI PM timer.
edge_calibrate:
    mov dx,[timer_port]
    test dx,dx
    jz .bad
    in eax,dx
    mov r9d,eax
    call edge_tsc
    mov r10,rax
    mov dx,[timer_port]
.wait:
    in eax,dx
    sub eax,r9d
    and eax,0xffffff
    cmp eax,178978                      ; 50 ms at 3.579545 MHz
    jb .wait
    mov r9d,eax
    call edge_tsc
    sub rax,r10
    show64 edge_cal_cycles,rax
    show32 edge_cal_ticks,r9d
    call nl
    mov eax,1
    ret
.bad:
    xor eax,eax
    ret

; ebx = directed edge; edi = 0 initialize source, 1 poison destination,
; 2 verify destination. Within one edge every source word is different.
edge_data:
    push rbp
    push r12
    mov ebp,edi
    mov edi,ebx
    shr edi,2
    test ebp,ebp
    jz .select
    mov edi,ebx
    and edi,3
.select:
    call red_select
    xor r12d,r12d                       ; byte offset
.page:
    cmp ebp,2
    jne .fill
    gpu_addr rdi,m2_qmd_buf+PAIR_OUTPUT
    mov eax,0xdeadcafe
    mov ecx,PAIR_WORDS
    rep stosd
    sfence
    mov rdi,M2_VA_QMD+PAIR_OUTPUT
    mov rsi,EDGE_VRAM
    add rsi,r12
    mov edx,PAIR_BYTES
    call m2_dma_copy
    test eax,eax
    jz .done
.fill:
    mov r8d,ebx
    shl r8d,20
    lea r8d,[r8d+0x41000000]
    mov eax,r12d
    shr eax,2
    add r8d,eax
    gpu_addr rdi,m2_qmd_buf+PAIR_INPUT
    cmp ebp,2
    jne .words
    gpu_addr rdi,m2_qmd_buf+PAIR_OUTPUT
.words:
    mov ecx,PAIR_WORDS
.word:
    cmp ebp,2
    je .check
    mov eax,r8d
    cmp ebp,1
    jne .store
    not eax
.store:
    mov [rdi],eax
    jmp .advance
.check:
    cmp [rdi],r8d
    jne .bad
.advance:
    add rdi,4
    inc r8d
    dec ecx
    jnz .word
    cmp ebp,2
    je .next
    sfence
    mov rdi,EDGE_VRAM
    add rdi,r12
    mov rsi,M2_VA_QMD+PAIR_INPUT
    mov edx,PAIR_BYTES
    call m2_dma_copy
    test eax,eax
    jz .done
.next:
    add r12d,PAIR_BYTES
    cmp r12d,EDGE_BULK
    jb .page
    mov eax,1
.done:
    pop r12
    pop rbp
    ret
.bad:
    xor eax,eax
    jmp .done

; ebx = edge; ebp = bytes; r14d = number of measured samples.
edge_samples:
    xor r12d,r12d
.one:
    call edge_tsc
    mov r15,rax
    mov edi,ebx
    shr edi,2
    mov ecx,ebx
    and ecx,3
    mov rsi,EDGE_VRAM
    mov edx,ebp
    call red_exchange
    test eax,eax
    jz .done
    call edge_tsc
    sub rax,r15
    test r12d,r12d                      ; exclude first transfer as warm-up
    jz .advance
    lea rdi,[edge_results]
    mov [rdi+r12*8-8],rax
.advance:
    inc r12d
    cmp r12d,r14d
    jbe .one
    show32 edge_bench,ebx
    show32 edge_bytes,ebp
    say edge_samples_text
    xor r12d,r12d
.print:
    mov al,32
    call emit
    lea rdi,[edge_results]
    mov rax,[rdi+r12*8]
    call hex
    inc r12d
    cmp r12d,r14d
    jb .print
    call nl
    mov eax,1
.done:
    ret

ga10x_measure_edges:
    call edge_calibrate
    test eax,eax
    jz .done
    xor ebx,ebx
.edge:
    mov esi,ebx
    shr esi,2
    mov edi,ebx
    and edi,3
    cmp edi,esi
    je .next
    xor edi,edi
    call edge_data
    test eax,eax
    jz .done
    mov edi,1
    call edge_data
    test eax,eax
    jz .done
    mov ebp,64
    mov r14d,EDGE_SMALL_SAMPLES
    call edge_samples
    test eax,eax
    jz .done
    mov ebp,EDGE_BULK
    mov r14d,EDGE_LARGE_SAMPLES
    call edge_samples
    test eax,eax
    jz .done
    mov edi,2
    call edge_data
    test eax,eax
    jz .done
    show32 edge_verified,ebx
    say edge_verified_pass
.next:
    inc ebx
    cmp ebx,16
    jb .edge
    mov eax,1
.done:
    ret

edge_cal_cycles: db "FOUR calibration cycles=",0
edge_cal_ticks: db " pm_ticks=",0
edge_bench: db "FOUR timing edge=",0
edge_bytes: db " bytes=",0
edge_samples_text: db " cycles=",0
edge_verified: db "FOUR bulk edge=",0
edge_verified_pass: db " PASS 262144/262144 dwords",13,10,0

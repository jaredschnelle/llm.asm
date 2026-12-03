; Two-card diagnostic. The VM assigns PCI functions in rank order. Both
; devices stay initialized. Host-staged traffic uses only guest-owned RAM.
%define PAIR_BYTES 4096
%define PAIR_WORDS (PAIR_BYTES / 4)
%define PAIR_INPUT 0x4000
%define PAIR_OUTPUT 0x5000
%define PAIR_VRAM (M2_VA_SMOKE_VRAM + 0x4000)
%define MSR_GS_BASE 0xc0000101

; rdi = context base. Preserves rdi and the nonvolatile registers.
ga10x_select:
    mov [active_ga10x_context],rdi
    mov rax,rdi
    mov rdx,rdi
    shr rdx,32
    mov ecx,MSR_GS_BASE
    wrmsr
    ret

ga10x_pair_test:
    cmp dword [ga102_count],2
    jne .wrong_count
    mov ecx,MSR_GS_BASE
    rdmsr
    push rdx
    push rax
    lea r12,[pci_list]
    mov r13d,[pci_count]
    xor r14d,r14d
.scan:
    cmp qword [r12+56],0
    je .next
    cmp dword [r12+4],0x220410de
    jne .fail
    cmp qword [r12+8],0
    je .fail
    lea rdi,[ga10x_state_begin]
    test r14d,r14d
    jz .activate
    lea rdi,[ga10x_second]
.activate:
    call ga10x_select
    mov [GPU_FIELD(gpu_pci_record)],r12
    mov rax,[r12+56]
    mov [GPU_FIELD(gpu_ecam)],rax
    show32 pair_rank,r14d
    show32 pair_bdf,[r12]
    call nl
    call gpu_probe
    test eax,eax
    jz .fail
    inc r14d
.next:
    add r12,64
    dec r13d
    jnz .scan
    cmp r14d,2
    jne .fail
    lea r12,[ga10x_state_begin]
    lea r13,[ga10x_second]
    mov r14d,0x13802000
    call ga10x_staged_copy
    test eax,eax
    jz .fail
    say pair_forward
    xchg r12,r13
    mov r14d,0x8a190000
    call ga10x_staged_copy
    test eax,eax
    jz .fail
    say pair_reverse
    say pair_pass
    jmp .restore
.fail:
    say pair_fail
.restore:
    pop rax
    pop rdx
    mov ecx,MSR_GS_BASE
    wrmsr
    ret
.wrong_count:
    field pair_count,[ga102_count]
    jmp nl

; r12/r13 = source/destination contexts, r14d = seed. Checks each CE fence,
; writes the destination VRAM with a poison value, and compares every word.
ga10x_staged_copy:
    mov rdi,r13
    call ga10x_select
    gpu_addr rdi,m2_qmd_buf+PAIR_INPUT
    mov eax,0xdeadbeef
    mov ecx,PAIR_WORDS
    rep stosd
    sfence
    mov rdi,PAIR_VRAM
    mov rsi,M2_VA_QMD+PAIR_INPUT
    mov edx,PAIR_BYTES
    call m2_dma_copy
    test eax,eax
    jz .done

    mov rdi,r12
    call ga10x_select
    gpu_addr rdi,m2_qmd_buf+PAIR_INPUT
    xor ecx,ecx
.fill:
    lea eax,[rcx+rcx*2]
    add eax,r14d
    stosd
    inc ecx
    cmp ecx,PAIR_WORDS
    jb .fill
    gpu_addr rdi,m2_qmd_buf+PAIR_OUTPUT
    mov eax,0xbad00bad
    mov ecx,PAIR_WORDS
    rep stosd
    sfence
    mov rdi,PAIR_VRAM
    mov rsi,M2_VA_QMD+PAIR_INPUT
    mov edx,PAIR_BYTES
    call m2_dma_copy
    test eax,eax
    jz .done
    mov rdi,M2_VA_QMD+PAIR_OUTPUT
    mov rsi,PAIR_VRAM
    mov edx,PAIR_BYTES
    call m2_dma_copy
    test eax,eax
    jz .done

    gpu_addr r15,m2_qmd_buf+PAIR_OUTPUT
    mov rdi,r13
    call ga10x_select
    mov rsi,r15
    gpu_addr rdi,m2_qmd_buf+PAIR_INPUT
    mov ecx,PAIR_BYTES/8
    rep movsq
    gpu_addr rdi,m2_qmd_buf+PAIR_OUTPUT
    mov eax,0xcafebabe
    mov ecx,PAIR_WORDS
    rep stosd
    sfence
    mov rdi,PAIR_VRAM
    mov rsi,M2_VA_QMD+PAIR_INPUT
    mov edx,PAIR_BYTES
    call m2_dma_copy
    test eax,eax
    jz .done
    mov rdi,M2_VA_QMD+PAIR_OUTPUT
    mov rsi,PAIR_VRAM
    mov edx,PAIR_BYTES
    call m2_dma_copy
    test eax,eax
    jz .done

    gpu_addr rdi,m2_qmd_buf+PAIR_OUTPUT
    xor ecx,ecx
.check:
    lea eax,[rcx+rcx*2]
    add eax,r14d
    cmp eax,[rdi+rcx*4]
    jne .bad
    inc ecx
    cmp ecx,PAIR_WORDS
    jb .check
    mov eax,1
.done:
    ret
.bad:
    xor eax,eax
    ret

pair_rank: db "PAIR rank=",0
pair_bdf: db " guest BDF=",0
pair_count: db "PAIR requires exactly two GA102 devices, found ",0
pair_forward: db "PAIR staged 0->1 PASS 1024/1024 dwords",13,10,0
pair_reverse: db "PAIR staged 1->0 PASS 1024/1024 dwords",13,10,0
pair_pass: db "PAIR staged control PASS",13,10,0
pair_fail: db "PAIR FAILED",13,10,0

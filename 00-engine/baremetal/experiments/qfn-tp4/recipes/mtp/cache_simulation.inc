; Linux CPU test only. The actual guest's queue descriptors and compare loop
; run unchanged. Each simulated kernel writes one identifiable output word.
%macro qs_submit 0
    call record
    test eax,eax
    jz .failed
%endmacro
%macro show32 2
%ifidn %1,mc_bad_byte
    mov [failure_offset],%2
%endif
%endmacro

%include "cache_guest.inc"
nl:
    ret
mp_load_extents:
    lea rax,[r12+16]
    cmp rax,r14
    jne invalid
    cmp dword [r12],DRAFT_MTP_QSA_NORMS_BF16_LBA
    jne invalid
    cmp dword [r12+4],1536
    jne invalid
    mov rax,MC_NORM
    cmp [r12+8],rax
    jne invalid
    mov eax,1
    ret

_start:
    xor eax,eax
    xor edi,edi
    lea rsi,[flip]
    mov edx,4
    syscall
    cmp eax,4
    jne invalid
    call mc_load_norm
    xor r15d,r15d
.rank:
    mov dword [mp_rows],1
.rows:
    call mc_run_cases
    test eax,eax
    jz .failed
    inc dword [mp_rows]
    cmp dword [mp_rows],4
    jbe .rows
    inc r15d
    cmp r15d,4
    jb .rank
    xor edi,edi
    jmp exit
.failed:
    mov eax,1
    mov edi,2
    lea rsi,[failure_offset]
    mov edx,4
    syscall
    mov edi,1
    jmp exit
invalid:
    mov edi,2
exit:
    mov eax,60
    syscall

m2_dma_copy:
    mov r8,MC_KV
    mov r9,0x1100000000
    cmp edx,MC_BYTES
    jne invalid
    cmp rdi,r8
    jne .read
    cmp rsi,r9
    jne invalid
    lea rsi,[vf_buffer]
    lea rdi,[arena]
    jmp .copy
.read:
    cmp rdi,r9
    jne invalid
    cmp rsi,r8
    jne invalid
    lea rsi,[arena]
    movsxd rax,dword [flip]
    test eax,eax
    js .clean
    cmp eax,MC_BYTES
    jae invalid
    xor byte [rsi+rax],1
.clean:
    lea rdi,[vf_buffer]
.copy:
    mov ecx,MC_BYTES/8
    rep movsq
    mov eax,1
    ret

record:
    lea r10,[m2_qmd_buf+0x900]
    mov rax,[r10+0x170]
    mov rdx,MC_KV
    sub rax,rdx
    cmp rax,MC_BYTES-4
    ja invalid
    lea rdx,[arena]
    cmp dword [hc_step_no],0x4d4301
    jne .index
    imul ecx,[r10+0x180],4096
    add ecx,[r10+0x184]
    jmp .write
.index:
    imul ecx,[r10+0x188],4096
    add ecx,[r10+0x18c]
.write:
    mov [rdx+rax],ecx
    lea rsi,[mp_rows]
    mov edx,8
    call emit
    lea rsi,[m2_qmd_buf+0x800]
    mov edx,1024
    call emit
    lea rsi,[m2_code_buf+0x4000]
    mov edx,0x6000
    call emit
    mov eax,1
    ret
emit:
    mov edi,1
.again:
    mov eax,1
    syscall
    test eax,eax
    jle invalid
    add rsi,rax
    sub edx,eax
    jnz .again
    ret

section .rodata
bs_prep: incbin "build/bs_prep.sass"
bs_prep_end:
bs_index: incbin "build/bs_index.sass"
bs_index_end:
section .bss
mp_rows: resd 1
hc_step_no: resd 1
flip: resd 1
failure_offset: resd 1
m2_qmd_buf: resb 65536
m2_code_buf: resb 65536
vf_buffer: resb MC_BYTES
arena: resb MC_BYTES

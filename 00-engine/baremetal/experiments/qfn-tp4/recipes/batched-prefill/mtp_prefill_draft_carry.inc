; Keep the draft chain's input separate from the residual row used by the head.
%ifndef EC_CARRY
%define EC_CARRY ((FD_PART+PW_LENGTH*10240+255)&~255)
%endif
%if EC_CARRY < FD_PART+PW_LENGTH*10240 || EC_CARRY+40960 > M2_VA_SMOKE_VRAM+PF_ARENA_MIB*1024*1024
%error "Final draft carry overlaps the partials or exceeds rank-local VRAM"
%endif
%define EC_LAST (PF_R+(PW_LENGTH-1)*40960)

ec_replicate:
    push r14
    push r15
    mov eax,[bp_prompt_no]
    lea rsi,[ec_sources]
    mov r14d,[rsi+rax*4]
    cmp r14d,4
    je .replicated
    ; Publish the owner's row once into the same coherent staging RAM as the reduction.
    mov edi,r14d
    call red_select
    mov rdi,0x1100000000
    mov rsi,EC_LAST
    mov edx,40960
    call m2_dma_copy
    test eax,eax
    jz .failed
.replicated:
    xor r15d,r15d
.rank:
    mov edi,r15d
    call red_select
    cmp r14d,4
    je .copy_carry
    cmp r14d,r15d
    je .copy_carry
    mov rdi,EC_LAST
    mov rsi,0x1100000000
    mov edx,40960
    call m2_dma_copy
    test eax,eax
    jz .failed
.copy_carry:
    mov rdi,EC_CARRY
    mov rsi,EC_LAST
    mov edx,40960
    call m2_dma_copy
    test eax,eax
    jz .failed
    inc r15d
    cmp r15d,4
    jb .rank
    call ec_read_final
%ifdef ZM_VERIFY_FINAL
    test eax,eax
    jz .failed
    call zm_run
%endif
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r15
    pop r14
    ret

align 4,db 0
ec_sources: incbin "build/ec_sources.bin"
final_reads ec_read_final,"build/ec_reads.inc"
%ifdef ZM_VERIFY_FINAL
%include "drivers/nvidia_ga10x/mtp_prefill_final_mixer.inc"
%endif

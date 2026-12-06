; Preserve the complete post-expert row in the rank's existing draft carry allocation.
%if (EC_CARRY+40960 > ZC_SUM) && (ZC_SUM+40960 > EC_CARRY)
%error "Draft carry overlaps its residual source"
%endif
ck_copy:
    push r15
    xor r15d,r15d
.rank:
    mov edi,r15d
    call red_select
    mov rdi,EC_CARRY
    mov rsi,ZC_SUM
    mov edx,40960
    call m2_dma_copy
    test eax,eax
    jz .failed
    zh_sample EC_CARRY,40960,127,PW_LENGTH
    inc r15d
    cmp r15d,4
    jb .rank
    mov eax,1
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r15
    ret

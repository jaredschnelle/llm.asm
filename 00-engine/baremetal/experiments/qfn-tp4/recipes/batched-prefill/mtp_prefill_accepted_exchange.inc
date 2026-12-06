; Each receiver gets all 24 query heads for each row and keeps its own four
; KV heads. Publish all four producers before replacing any receiver buffer.
s2_exchange_accepted_queries:
    xor r15d,r15d
.publish:
    mov edi,r15d
    call red_select
    mov rsi,AD_HEADS
    call ts_publish_buffer
    test eax,eax
    jz .done
    inc r15d
    cmp r15d,4
    jb .publish
    xor r15d,r15d
.receiver:
    mov edi,r15d
    call red_select
    mov r11,AD_HEADS
    call ts_upload_queries_to
    test eax,eax
    jz .done
    zh_sample AD_HEADS,4*28*1024,193,PW_LENGTH
    inc r15d
    cmp r15d,4
    jb .receiver
%ifdef S2_ACCEPTED_SCORE
    jmp s2_score_accepted_rows
%else
    mov eax,1
%endif
.done:
    ret
.failed:
    xor eax,eax
    ret

%ifdef S2_FOLLOWUP_EXCHANGE
; All ranks map the same CE staging RAM. Place each six-head fragment
; directly into its final offset, then transfer one complete query per rank.
s2_exchange_followup_queries:
    push r15
    xor r15d,r15d
.publish:
    mov edi,r15d
    call red_select
    imul eax,r15d,6144
    mov rsi,AD_HEADS
    add rsi,rax
    mov rdi,0x1100000000
    add rdi,rax
    mov edx,6144
    call m2_dma_copy
    test eax,eax
    jz .done
    inc r15d
    cmp r15d,4
    jb .publish
    xor r15d,r15d
.replicate:
    mov edi,r15d
    call red_select
    mov rdi,AD_HEADS
    mov rsi,0x1100000000
    mov edx,24576
    call m2_dma_copy
    test eax,eax
    jz .done
    inc r15d
    cmp r15d,4
    jb .replicate
    ; Verification also uses the staging RAM. All receivers must finish first.
    cmp dword [vf_depth],49
    jne .success
    xor r15d,r15d
.verify:
    mov edi,r15d
    call red_select
    zh_sample AD_HEADS,28672,228,PW_LENGTH
    inc r15d
    cmp r15d,4
    jb .verify
.success:
%ifdef S2_FOLLOWUP_SCORE
    call s2_score_followup
%else
    mov eax,1
%endif
.done:
    pop r15
    ret
.failed:
    xor eax,eax
    jmp .done
%endif

%ifdef S2_ACCEPTED_SCORE
%include "drivers/nvidia_ga10x/mtp_prefill_accepted_score.inc"
%endif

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
    mov eax,1
.done:
    ret
.failed:
    xor eax,eax
    ret

; Run from the saved post-prefill state. Expected output is only read by the
; comparator, after all four devices have agreed on the next published words.
%ifdef MS_CPU_SIMULATION
section .text
%endif
rr_request:
    mov dword [rr_checked],0
    cmp dword [as_limit],AS_CAPACITY
    jne .bad
    cmp dword [as_length],1
    jne .bad
    mov eax,[dw_plan+4]
    cmp eax,[as_position]
    jne .bad
    call rr_compare
    test eax,eax
    jz .bad
    show32 rr_begin,[rs_request]
    show32 rr_cursor,[as_position]
    call nl
    lea rdi,[rr_phase]
    xor esi,esi
    call rs_run
    cmp eax,1
    jne .bad
    cmp dword [rr_checked],AS_CAPACITY
    jne .bad
    cmp dword [as_length],AS_CAPACITY
    jne .bad
    ; Recheck the entire published reply before emitting the completion marker.
    mov dword [rr_checked],0
    call rr_compare
    test eax,eax
    jz .bad
    show32 rr_pass,[rs_request]
    call nl
    mov eax,1
    ret
.bad:
    xor eax,eax
    ret

rr_phase:
    call md_run_phase
    test eax,eax
    jz .done
    cmp dword [mb_phase],2
    jne .done
    call rr_compare
    test eax,eax
    jz .done
    show32 rr_verified,[rr_checked]
    show32 rr_cursor,[as_position]
    call nl
    mov eax,1
.done:
    ret

rr_compare:
    mov edx,[rs_request]
    cmp edx,1
    ja .bad
    mov eax,[rr_checked]
    mov ecx,[as_length]
    cmp ecx,AS_CAPACITY
    ja .bad
    sub ecx,eax
    jbe .bad
    imul edx,AS_CAPACITY
    add edx,eax
    lea rsi,[rr_expected]
    lea rsi,[rsi+rdx*4]
    lea rdi,[as_output]
    lea rdi,[rdi+rax*4]
    repe cmpsd
    jne .mismatch
    mov eax,[as_length]
    mov [rr_checked],eax
    mov eax,1
    ret
.mismatch:
    mov eax,[as_length]
    sub eax,ecx
    dec eax
    mov [rr_index],eax
    mov eax,[rsi-4]
    mov [rr_want],eax
    mov eax,[rdi-4]
    mov [rr_got],eax
    show32 rr_mismatch,[rr_index]
    show32 rr_expected_label,[rr_want]
    show32 rr_actual_label,[rr_got]
    call nl
.bad:
    xor eax,eax
    ret

%ifdef MS_CPU_SIMULATION
section .data
%endif
align 4, db 0
rr_checked: dd 0
rr_index: dd 0
rr_want: dd 0
rr_got: dd 0
rr_begin: db "QFN MTP FULL REPLY BEGIN request=",0
rr_cursor: db " cursor=",0
rr_verified: db "QFN MTP VERIFIED words=",0
rr_pass: db "QFN MTP FULL REPLY PASS request=",0
rr_fail: db "QFN MTP FULL REPLY FAILED request=",0
rr_opening: db " opening=",0
rr_phase_label: db " phase=",0
rr_mismatch: db "QFN MTP REPLY MISMATCH word=",0
rr_expected_label: db " expected=",0
rr_actual_label: db " actual=",0
align 4, db 0
rr_expected: incbin "build/rr_expected.bin"
times -(($-rr_expected)!=2*AS_CAPACITY*4) db 0

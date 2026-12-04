; Keep these live across the three DeltaNet state-check windows.
%define FFN_SAVED_R   (M2_VA_SMOKE_VRAM+0xf00000)
%define FFN_SAVED_INJ (M2_VA_SMOKE_VRAM+0xf30000)
%define FFN_SAVED_Y   (M2_VA_SMOKE_VRAM+0xf31000)
; Keep each rank's seven live partial rows in VRAM until all producers finish.
%define SUM_ARCHIVE (M2_VA_SMOKE_VRAM+0x1eb000)
%define SUM_WORK (M2_VA_SMOKE_VRAM+0x78000)
%define SUM_STRIDE (4*RED_ROW_BYTES)
%define SUM_OUT (SUM_WORK+GA10X_RANKS*SUM_STRIDE)
%if OUT_Y+4*OUT_TILE*4 > SUM_ARCHIVE || SUM_ARCHIVE+7*RED_ROW_BYTES > M2_VA_SMOKE_VRAM+0x200000
%error "Rank-local output archive exceeds its device allocation"
%endif
; These temporaries can reuse projections after their last consumer. Keep
; the recurrent matrix, both deferred banks and the convolution history live.
%if REC_PENDING+REC_PENDING_BYTES > SUM_WORK || SUM_OUT+SUM_STRIDE > DN_CW
%error "Collective workspace overlaps live state or convolution weights"
%endif

; r12d = verifier window, r13d = projection tile, ebx = token in that window.
sum_archive_tile:
    lea rax,[sum_rows]
    mov edi,[rax+r12*4]
    add edi,ebx
    imul edi,RED_ROW_BYTES
    imul eax,r13d,OUT_TILE*4
    add edi,eax
    mov rax,SUM_ARCHIVE
    add rdi,rax
    imul esi,ebx,OUT_TILE*4
    mov rax,OUT_Y
    add rsi,rax
    mov edx,OUT_TILE*4
    jmp m2_dma_copy

ga10x_dn_collective:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    xor ebp,ebp
.window:
    lea rax,[sum_widths]
    imul r15d,[rax+rbp*4],RED_ROW_BYTES
    xor r12d,r12d
.supply:
    mov edi,r12d
    call red_select
    imul ebx,r12d,SUM_STRIDE
    mov rax,SUM_WORK
    add rbx,rax
    lea rax,[sum_rows]
    imul esi,[rax+rbp*4],RED_ROW_BYTES
    mov rax,SUM_ARCHIVE
    add rsi,rax
    mov rdi,rbx
    mov edx,r15d
    call m2_dma_copy
    test eax,eax
    jz .failed
    xor r13d,r13d
.peer:
    cmp r12d,r13d
    je .next
    mov edi,r12d
    mov ecx,r13d
    mov rsi,rbx
    mov edx,r15d
    call red_exchange
    test eax,eax
    jz .failed
.next:
    inc r13d
    cmp r13d,GA10X_RANKS
    jb .peer
    inc r12d
    cmp r12d,GA10X_RANKS
    jb .supply
    xor r12d,r12d
.combine:
    mov edi,r12d
    call red_select
    mov rdi,SUM_OUT
    lea rsi,[rec_zeros]
    mov edx,r15d
    call red_upload
    test eax,eax
    jz .failed
    lea rax,[sum_widths]
    mov edi,[rax+rbp*4]
    mov rsi,SUM_WORK
    mov edx,SUM_STRIDE
    mov rcx,SUM_OUT
    call red_dispatch_at
    test eax,eax
    jz .failed
    lea rax,[sum_rows]
    imul esi,[rax+rbp*4],RED_ROW_BYTES
    lea rax,[sum_fixture]
    add rsi,rax
    mov rdi,SUM_OUT
    mov edx,r15d
    call dn_check_words
    test eax,eax
    jz .failed
    test ebp,ebp
    jnz .reported
    mov rdi,FFN_SAVED_Y
    mov rsi,SUM_OUT
    mov edx,4*RED_ROW_BYTES
    call m2_dma_copy
    test eax,eax
    jz .failed
.reported:
    show32 sum_window,ebp
    show32 red_rank,r12d
    say sum_pass
    inc r12d
    cmp r12d,GA10X_RANKS
    jb .combine
    inc ebp
    cmp ebp,3
    jb .window
    mov eax,1
    jmp .done
.failed:
    show32 sum_failed,ebp
    show32 red_rank,r12d
    call nl
    xor eax,eax
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

sum_rows: dd 0,4,6
sum_widths: dd 4,2,1
sum_window: db "QFN DNSUM window=",0
sum_pass: db " PASS reduced FP32 rows",13,10,0
sum_failed: db "QFN DNSUM FAILED window=",0
align 16, db 0
sum_fixture: incbin "build/reduced.f32"
sum_fixture_end:
times -((sum_fixture_end-sum_fixture)!=7*RED_ROW_BYTES) db 0

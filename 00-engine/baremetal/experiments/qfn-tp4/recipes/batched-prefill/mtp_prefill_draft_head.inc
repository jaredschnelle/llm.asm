; Compute the first draft proposal from the final mixer BF16 vector.
%define ZH_W ((ZM_XH+5120+255)&~255)
%define ZH_WEIGHT_BYTES 42598400
%define ZH_TOKEN_MAP_BYTES 65536
%define ZH_SHARD_BYTES (ZH_WEIGHT_BYTES+ZH_TOKEN_MAP_BYTES)
%define ZH_MAP (ZH_W+ZH_WEIGHT_BYTES)
%define ZH_LOG (ZH_MAP+65536)
%define ZH_PAIR (ZH_LOG+65536)
%define ZH_ALL (ZH_PAIR+256)
%define ZH_ID (ZH_ALL+256)
%if ZH_ID+256 > M2_VA_SMOKE_VRAM+PF_ARENA_MIB*1024*1024
%error "Draft head exceeds rank-local VRAM"
%endif

%macro zh_sample 3-4 PW_LENGTH-1
    cmp dword [vf_depth],49
    jne %%skip
    mov rsi,%1
    mov edx,%2
    mov ecx,r15d
    mov r8d,%3
    mov r9d,%4
    mov r10d,1
    call vf_emit
    test eax,eax
    jz .failed
%%skip:
%endmacro

; The completed three-head chain writes its proposals consecutively in rank-local VRAM.
%ifdef S2_VERIFY_DRAFT_HEAD
%define ZH_RESULT(position) (ZH_ID+4*((position)-(PW_LENGTH-1)))
%else
%define ZH_RESULT(position) ZH_ID
%endif

; Load this rank’s balanced vocabulary shard and token map from the guest disk.
%macro zh_copy_weights 1
    mov eax,r15d
    shl eax,4
    lea rbp,[zh_extents]
    add rbp,rax
    mov r12d,[rbp]
    mov r13d,[rbp+4]
    add r13d,[rbp+12]
%ifdef QFN_RESIDENT_DRAFT_HEAD
    cmp dword [rbp+4],ZH_WEIGHT_BYTES
    jne .failed
    cmp dword [rbp+12],ZH_TOKEN_MAP_BYTES
    jne .failed
    lea eax,[r12+ZH_WEIGHT_BYTES/512]
    cmp eax,[rbp+8]
    jne .failed
%endif
    mov r14,%1
%%chunk:
    mov ebx,262144
    cmp r13d,ebx
    cmovb ebx,r13d
    mov eax,r12d
    mov edx,ebx
    call vb_read
    test rax,rax
    jz .failed
    mov rsi,rax
    mov rdi,r14
    mov edx,ebx
    call pm_upload
    test eax,eax
    jz .failed
    add r14,rbx
    mov eax,ebx
    shr eax,9
    add r12d,eax
    sub r13d,ebx
    jnz %%chunk
%endmacro

%ifdef QFN_RESIDENT_DRAFT_HEAD
; edi = rank, rsi = owned GPU VA of the head shard. The caller selected the rank.
zh_preload_weights:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r15d,edi
    zh_copy_weights rsi
    mov eax,1
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
%endif

%macro zh_load_weights 0
%ifdef QFN_RESIDENT_DRAFT_HEAD
    lea rax,[zh_bound]
    mov r14,[rax+r15*8]
    test r14,r14
    jz .failed
%else
    zh_copy_weights ZH_W
%endif
%endmacro

%macro zh_weight_arg 2
%ifdef QFN_RESIDENT_DRAFT_HEAD
    lea rax,[r14+%2]
    mov [rdi+%1],rax
%else
    rec_ptr %1,ZH_W+%2
%endif
%endmacro

; Optional operands select a successor and a two-proposal destination in live state.
%macro balanced_head 4-6
%if %0 == 6
    %define %%result (%6+4)
%else
    %define %%result ZH_RESULT(%3)
%endif
%1:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    xor r15d,r15d
.rank:
    mov edi,r15d
    call red_select
    zh_load_weights

    hc_launch zh_gemv,zh_gemv_end,40,4096,1024,1,64,%4+1
    zh_weight_arg 0x160,0
    zh_weight_arg 0x168,16384*2560
    mov dword [rdi+0x170],2560
    rec_ptr 0x178,ZM_X
    mov dword [rdi+0x180],2560
    rec_ptr 0x188,ZH_LOG
    mov dword [rdi+0x190],16384
    mov dword [rdi+0x194],1
    qs_submit
    hc_launch hd_local,hd_local_end,13,256,1,1,1024,%4+2
    rec_ptr 0x160,ZH_LOG
    mov dword [rdi+0x168],16384
    rec_ptr 0x170,ZH_PAIR
    zh_weight_arg 0x178,ZH_WEIGHT_BYTES
    qs_submit
%if %0 == 6
    zh_sample ZH_PAIR,8,%2,%3
%else
    zh_sample ZH_LOG,65536,%2+0,%3
    zh_sample ZH_PAIR,8,%2+1,%3
%endif
    mov rdi,0x1100000000
    mov rsi,ZH_PAIR
    mov edx,8
    call m2_dma_copy
    test eax,eax
    jz .failed
    lfence
    mov rax,[vf_buffer]
    lea rdi,[zh_pairs]
    mov [rdi+r15*8],rax
    inc r15d
    cmp r15d,4
    jb .rank
    xor r15d,r15d
.merge:
    mov edi,r15d
    call red_select
    mov rdi,ZH_ALL
    lea rsi,[zh_pairs]
    mov edx,32
    call pm_upload
    test eax,eax
    jz .failed
    hc_launch hd_final,hd_final_end,30,0,1,1,32,%4+3
    rec_ptr 0x160,ZH_ALL
    mov dword [rdi+0x168],4
    mov dword [rdi+0x16c],1
    rec_ptr 0x170,%%result
    qs_submit
%if %0 == 6
    zh_sample ZH_ALL,32,%2+1,%3
    zh_sample %%result,4,%2+2,%3
    zh_sample %6,8,%2+3,%3
%else
    zh_sample ZH_ALL,32,%2+2,%3
    zh_sample %%result,4,%2+3,%3
%ifdef S2_VERIFY_DRAFT_HEAD
%if (%3) == PW_LENGTH+1
    zh_sample ZH_ID,12,134,%3
%endif
%endif
%endif
    inc r15d
    cmp r15d,4
    jb .merge
%if %0 >= 5
%ifnidni %5,0
    call %5
%else
    mov eax,1
%endif
%else
    mov eax,1
%endif
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
%endmacro

%ifdef S2_VERIFY_HEADS
balanced_head zh_run,92,PW_LENGTH-1,0x5a4800,zc_sequence
%elifdef ZC_VERIFY_CHAIN
balanced_head zh_run,92,PW_LENGTH-1,0x5a4800,zc_project
%else
balanced_head zh_run,92,PW_LENGTH-1,0x5a4800
%endif
%ifdef CH_VERIFY_CHAIN_DRAFT_HEAD
balanced_head ch_run,130,PW_LENGTH,0x434800
%endif
%ifdef S2_TARGET_WINDOW
balanced_head c2_draft_head,130,PW_LENGTH+1,0x434810,s2_bind_window
%include "drivers/nvidia_ga10x/mtp_prefill_target_window.inc"
%elifdef S2_VERIFY_DRAFT_HEAD
balanced_head c2_draft_head,130,PW_LENGTH+1,0x434810
%endif
align 8,db 0
zh_pairs: times 4 dq 0
zh_extents: incbin "build/zh_extents.bin"
zh_gemv: incbin "build/zh_gemv.sass"
zh_gemv_end:
%ifdef ZC_VERIFY_CHAIN
%include "drivers/nvidia_ga10x/mtp_prefill_chain_projection.inc"
%endif
%ifdef S2_TARGET_ROWS
%include "drivers/nvidia_ga10x/mtp_prefill_target_rows.inc"
%endif

; Table entries contain the capture's prompt/window/rank, operation and row count,
; followed by the three source VA fields and the destination VA. All are rank-local.
pc_replay:
    push rbp
    lea rbp,[pc_replay_plan]
.next:
    lea rax,[pc_replay_end]
    cmp rbp,rax
    jae .done
    mov eax,[bp_prompt_no]
    cmp eax,[rbp]
    jne .skip
    mov eax,[bp_position]
    cmp eax,[rbp+4]
    jne .skip
    cmp r15d,[rbp+8]
    jne .skip
    mov r13d,[rbp+16]
    cmp dword [rbp+12],3
    je .combine
    cmp dword [rbp+12],2
    je .w8a8
    cmp dword [rbp+12],1
    jne .failed
    ; k_rows_gemm<true,32>. The stock SM86 cubin uses 93 registers,
    ; 17 KiB static shared memory, and a 0x198-byte constant buffer.
    hc_launch pc_w8_gemm,pc_w8_gemm_end,93,17408+1024,40,1,128,0x504311
    lea eax,[r13+31]
    shr eax,5
    mov word [rbx+13*4],ax
    mov [rdi+0x10],eax
    rec_ptr 0x160,[rbp+32]
    rec_ptr 0x168,[rbp+40]
    mov dword [rdi+0x170],PC_WIDTH
    mov dword [rdi+0x174],PC_WIDTH
    rec_ptr 0x178,[rbp+24]
    mov dword [rdi+0x180],PC_WIDTH
    rec_ptr 0x188,[rbp+48]
    mov dword [rdi+0x190],PC_WIDTH
    mov [rdi+0x194],r13d
    qs_submit
    jmp .skip
.w8a8:
    pc_w8a8 [rbp+24],[rbp+32],[rbp+40],[rbp+48],0x504312
    jmp .skip
.combine:
    mp_merge [rbp+24],[rbp+32],[rbp+48],r13d,0x504314
.skip:
    add rbp,56
    jmp .next
.failed:
    xor eax,eax
    pop rbp
    ret
.done:
    mov eax,1
    pop rbp
    ret

align 128,db 0
pc_w8_gemm: incbin "build/pc_w8_gemm.sass"
pc_w8_gemm_end:
align 8,db 0
pc_replay_plan:
%include "build/pc_replay_plan.inc"
pc_replay_end:

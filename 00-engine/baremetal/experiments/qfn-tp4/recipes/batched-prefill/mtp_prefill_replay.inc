; Table entries contain the capture's prompt/window/rank, operation and row count,
; followed by the three source VA fields and the destination VA. All are rank-local.
%include "build/pc_small_kernels.inc"
%ifdef PC_USE_XPACK
; xpack writes one uint4 per lane/group/tile (at most four 8-row tiles).
%if PC_PACK+4*(PC_WIDTH/32)*32*16 > PC_SCALES
%error "Packed FP16 prefill inputs exceed the quantization workspace"
%endif
%endif
; BF16 input rows, W8 weights and scales, FP32 output, input width, step.
%macro pc_gemm_rows 6
    hc_launch pc_w8_gemm,pc_w8_gemm_end,93,17408+1024,40,1,128,%6
    lea eax,[r13+31]
    shr eax,5
    mov word [rbx+13*4],ax
    mov [rdi+0x10],eax
    rec_ptr 0x160,%2
    rec_ptr 0x168,%3
    mov dword [rdi+0x170],%5
    mov dword [rdi+0x174],PC_WIDTH
    rec_ptr 0x178,%1
    mov dword [rdi+0x180],%5
    rec_ptr 0x188,%4
    mov dword [rdi+0x190],PC_WIDTH
    mov [rdi+0x194],r13d
    qs_submit
%endmacro
pc_replay:
    push r14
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
%ifdef QFN_RESIDENT_DRAFT_FC
    fc_bind r14,.failed
    mov rax,PC_EMBED_WEIGHT
    cmp rax,[rbp+32]
    je .check_scale
    mov rax,PC_HIDDEN_WEIGHT
    cmp rax,[rbp+32]
    jne .failed
    add r14,16
.check_scale:
    add rax,PC_QBYTES
    cmp rax,[rbp+40]
    jne .failed
    %define pc_replay_weight [r14]
    %define pc_replay_scale [r14+8]
%else
    %define pc_replay_weight [rbp+32]
    %define pc_replay_scale [rbp+40]
%endif
%ifdef PC_USE_GEMV
    cmp dword [rbp+12],4
    je .gemv
%endif
%ifdef PC_USE_XPACK
    cmp dword [rbp+12],5
    jae .packed
%endif
    cmp dword [rbp+12],2
    je .w8a8
    cmp dword [rbp+12],1
    jne .failed
    ; k_rows_gemm<true,32>. The stock SM86 cubin uses 93 registers,
    ; 17 KiB static shared memory, and a 0x198-byte constant buffer.
    pc_gemm_rows [rbp+24],pc_replay_weight,pc_replay_scale,[rbp+48],PC_WIDTH,0x504311
    jmp .skip
.w8a8:
    pc_w8a8 [rbp+24],pc_replay_weight,pc_replay_scale,[rbp+48],0x504312
    jmp .skip
%ifdef PC_USE_GEMV
.gemv:
    hc_launch pc_gemv,pc_gemv_end,40,4096,160,1,160,0x504315
    rec_ptr 0x160,pc_replay_weight
    rec_ptr 0x168,pc_replay_scale
    mov dword [rdi+0x170],PC_WIDTH
    rec_ptr 0x178,[rbp+24]
    mov dword [rdi+0x180],PC_WIDTH
    rec_ptr 0x188,[rbp+48]
    mov dword [rdi+0x190],PC_WIDTH
    mov [rdi+0x194],r13d
    qs_submit
    jmp .skip
%endif
%ifdef PC_USE_XPACK
.packed:
    hc_launch pc_xpack,pc_xpack_end,16,0,1,1,256,0x504316
    mov eax,[rbp+12]
    sub eax,3                        ; stock template's count of eight-row tiles
    mov [rdi+0x174],eax
    imul eax,10
    mov [rbx+12*4],eax
    mov [rdi+0x0c],eax
    rec_ptr 0x160,[rbp+24]
    mov dword [rdi+0x168],PC_WIDTH
    mov dword [rdi+0x16c],PC_WIDTH
    mov [rdi+0x170],r13d
    rec_ptr 0x178,PC_PACK
    mov byte [rdi+0x180],1           ; pack FP16 activations
    qs_submit
%macro pc_packed_launch 3
    cmp dword [rbp+12],3+%1
    jne %%next
    hc_launch pc_packed%1,pc_packed%1_end,%2,%3,160,1,160,(0x504317+%1)
    jmp .packed_params
%%next:
%endmacro
%ifdef PC_USE_PACKED2
    pc_packed_launch 2,52,8192
%endif
%ifdef PC_USE_PACKED3
    pc_packed_launch 3,68,12288
%endif
%ifdef PC_USE_PACKED4
    pc_packed_launch 4,84,16384
%endif
    jmp .failed
.packed_params:
    rec_ptr 0x160,pc_replay_weight
    rec_ptr 0x168,pc_replay_scale
    mov dword [rdi+0x170],PC_WIDTH
    rec_ptr 0x178,PC_PACK
    rec_ptr 0x180,[rbp+48]
    mov dword [rdi+0x188],PC_WIDTH
    mov [rdi+0x18c],r13d
    qs_submit
    jmp .skip
%endif
.combine:
    mp_merge [rbp+24],[rbp+32],[rbp+48],r13d,0x504314
.skip:
    add rbp,56
    jmp .next
.failed:
    xor eax,eax
    pop rbp
    pop r14
    ret
.done:
    mov eax,1
    pop rbp
    pop r14
    ret

%undef pc_replay_weight
%undef pc_replay_scale

align 128,db 0
pc_w8_gemm: incbin "build/pc_w8_gemm.sass"
pc_w8_gemm_end:
align 8,db 0
pc_replay_plan:
%include "build/pc_replay_plan.inc"
pc_replay_end:

; The gather is complete on every rank. Input and output offsets are relative
; to the current guest window. FC activations and the draft residual stay live.
%define PV_QBYTES (4096*PC_WIDTH)
%define PV_WEIGHT (PV_QBYTES+PV_QBYTES/64)
%if BG_OUTPUT+BP_ROWS*4096*4 > PC_EMBED_WEIGHT || PC_EMBED_WEIGHT+PV_WEIGHT > PC_PACK
%error "Draft QKV weights or output exceed their workspace"
%endif
%ifdef PI_REPLAY_INDEX
%define PI_WEIGHT (PC_EMBED_WEIGHT+PV_WEIGHT)
%define PI_BYTES (640*PC_WIDTH*2)
%if PI_OUTPUT+BP_ROWS*640*4 > PC_EMBED_WEIGHT || PI_WEIGHT+PI_BYTES > PC_PACK
%error "Draft index weights or output overlap live scratch"
%endif
%endif
pv_window:
    push rbx
    push rbp
    push r12
    push r13
%ifdef QFN_RESIDENT_DRAFT_PROJECTIONS
    push r14
%endif
    push r15
    xor r15d,r15d
.rank:
    mov edi,r15d
    call red_select
%ifdef QFN_RESIDENT_DRAFT_PROJECTIONS
    dp_bind .failed
%else
    imul eax,r15d,PV_WEIGHT
    lea rsi,[pv_weights]
    add rsi,rax
    mov rdi,PC_EMBED_WEIGHT
    mov edx,PV_WEIGHT
    call pm_upload
    test eax,eax
    jz .failed
%ifdef PI_REPLAY_INDEX
    lea rsi,[pi_weights]
    mov rdi,PI_WEIGHT
    mov edx,PI_BYTES
    call pm_upload
    test eax,eax
    jz .failed
%endif
%endif
    lea rbp,[pv_plan]
.chunk:
    lea rax,[pv_plan_end]
    cmp rbp,rax
    jae .next_rank
    mov eax,[bp_prompt_no]
    cmp eax,[rbp]
    jne .skip
    mov eax,[bp_position]
    cmp eax,[rbp+4]
    jne .skip
    cmp r15d,[rbp+8]
    jne .skip
    mov r13d,[rbp+12]
%ifdef QFN_RESIDENT_DRAFT_PROJECTIONS
    pc_w8a8 [rbp+16],[r14],[r14+8],[rbp+24],0x505601,4096
%else
    pc_w8a8 [rbp+16],PC_EMBED_WEIGHT,PC_EMBED_WEIGHT+PV_QBYTES,[rbp+24],0x505601,4096
%endif
%ifdef PI_REPLAY_INDEX
    ; GEMM reads the gathered BF16 rows directly. The FP32 QKV block remains live.
    hc_launch bp_sindex,bp_sindex_end,BP_SINDEX_REGS,BP_SINDEX_SHARED+1024,10,1,128,0x504901
    mov ecx,[rbp+12]
    lea eax,[rcx+31]
    shr eax,5
    mov [rbx+13*4],eax
    mov [rdi+0x10],eax
%ifdef QFN_RESIDENT_DRAFT_PROJECTIONS
    rec_ptr 0x160,[r14+16]
%else
    rec_ptr 0x160,PI_WEIGHT
%endif
    mov qword [rdi+0x168],0
    mov dword [rdi+0x170],PC_WIDTH
    mov dword [rdi+0x174],640
    rec_ptr 0x178,[rbp+16]
    mov dword [rdi+0x180],PC_WIDTH
    rec_ptr 0x188,[rbp+32]
    mov dword [rdi+0x190],640
    mov [rdi+0x194],ecx
    qs_submit
%endif
.skip:
%ifdef PI_REPLAY_INDEX
    add rbp,40
%else
    add rbp,32
%endif
    jmp .chunk
.next_rank:
    inc r15d
    cmp r15d,4
    jb .rank
    mov eax,1
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r15
%ifdef QFN_RESIDENT_DRAFT_PROJECTIONS
    pop r14
%endif
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

align 8,db 0
pv_plan:
%include "build/pv_plan.inc"
pv_plan_end:
pv_weights: incbin "build/pv_weights.bin"
    times -(($-pv_weights)!=4*PV_WEIGHT) db 0
%ifdef PI_REPLAY_INDEX
pi_weights: incbin "build/pi_weight.bin"
    times -(($-pi_weights)!=PI_BYTES) db 0
%endif

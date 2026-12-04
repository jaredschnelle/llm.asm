; First 512-row stock prefill, after the mixer and stream-K input projection.
%include "build/bd_fields.inc"
%include "build/bd_flash.inc"
%include "build/bd_chunk.inc"
%include "build/bd_out.inc"

%define BD_BASE (M2_VA_SMOKE_VRAM+0x8000000)
%assign bd_used 0
%macro bd_alloc 2
    %xdefine %1 (BD_BASE+bd_used)
    %assign bd_used (bd_used+(%2)+16+255) & ~255
%endmacro
bd_alloc BD_PAD,512*32*4
bd_alloc BD_GATE,BD_LEN_GATE
bd_alloc BD_HIST,BD_LEN_HIST
bd_alloc BD_PEND,32*2560*4
bd_alloc BD_CV,BD_LEN_CONV
bd_alloc BD_STATE,BD_LEN_STATE
bd_alloc BD_RECPEND,2*17*12*258*4
bd_alloc BD_QK,BD_LEN_QK
bd_alloc BD_GB,BD_LEN_GB
bd_alloc BD_REC,BD_LEN_REC
bd_alloc BD_AB,BD_LEN_AB
bd_alloc BD_PART,BD_LEN_PART
bd_alloc BD_SK,12*8*(4*64*128+64*64)*2
bd_alloc BD_GCS,12*8*4
bd_alloc BD_OUTPACK,512*1536
bd_alloc BD_OUTREC,512*(1536/128)*8*4
bd_alloc BD_ZERO,4
%assign BD_MIB (bd_used+1048575)/1048576
%if BD_BASE+BD_MIB*1048576 > M2_VA_SMOKE_VRAM+0xc000000
%error "Batched DeltaNet scratch exceeds its allocation"
%endif

; Compare GPU bytes with successive records of the read-only reference disk.
; rdi is the GPU address, esi the first sector and edx the number of bytes.
bd_disk_compare:
    push rbp
    push r12
    push r13
    push r14
    mov r12,rdi
    mov r13d,esi
    mov r14d,edx
.chunk:
    mov ebp,262144
    cmp r14d,ebp
    cmovb ebp,r14d
    mov eax,r13d
    lea edx,[rbp+511]
    and edx,~511
    call vb_read
    test rax,rax
    jz .failed
    mov rsi,rax
    mov rdi,r12
    mov edx,ebp
    call dn_check_words
    test eax,eax
    jz .failed
    add r12,rbp
    sub r14d,ebp
    shr ebp,9
    add r13d,ebp
    test r14d,r14d
    jnz .chunk
    mov eax,1
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r14
    pop r13
    pop r12
    pop rbp
    ret

%macro bd_check 3-4
    bp_stream_jump %%guard
    mov rdi,%1
    lea esi,[r14+%2]
%if %0 == 4
    bp_select edx,%3,%4
%else
    mov edx,%3
%endif
    call bd_disk_compare
    test eax,eax
    jz .failed
%%guard:
%if %0 == 4
    bp_check_guard %1,%3,%4
%else
    hc_check %1+%3,[bq_poison],16
%endif
%endmacro
%macro bd_guard 2-3
%if %0 == 3
    bp_guard_addr %1,%2,%3
    qs_upload rdi,[bq_poison],16
%else
    qs_upload %1+%2,[bq_poison],16
%endif
%endmacro
%macro bd_rank_heads 0
    imul eax,ebp,4
    mov [rdi+0x174],eax
    imul eax,ebp,12
    mov [rdi+0x178],eax
%endmacro
%macro bd_shape_arg 1
    push rdi
    add rdi,%1
    lea rsi,[bd_shape]
    mov ecx,280/8
    rep movsq
    pop rdi
    bp_select dword [rdi+%1+272],512,70
%endmacro
%macro bd_max_shared 0
    ; GA102's 100 KiB shared-memory carveout.
    and dword [rbx+17*4],~(0x3f<<18)
    or dword [rbx+17*4],26<<18
    and dword [rbx+20*4],~(0x3f<<17)
    or dword [rbx+20*4],26<<17
%endmacro
%macro bd_literal 2
%if %2 != 8 && %2 != 16 && %2 != 48
%error "Unexpected cubin constant bank size"
%endif
    gpu_addr rsi,m2_qmd_buf+0x1400
%assign %%off 0
%rep %2 / 8
    mov rax,[%1+%%off]
    mov [rsi+%%off],rax
%assign %%off %%off+8
%endrep
    sfence
    mov rax,M2_VA_QMD+0x1400
    mov [rbx+36*4],eax
    shr rax,32
    or eax,0x10<<19
    mov [rbx+37*4],eax
    or dword [rbx+20*4],1<<2
%endmacro
%macro bd_chunk_resources 2
    bd_max_shared
    bd_literal %1,%2
%endmacro

%ifdef QFN_BATCH_TWO_CHUNKS
; Per-rank storage for two live tensors while the per-chunk scratch is cleared.
%define BD_CARRY (M2_VA_SMOKE_VRAM+0x14800000)
%if BD_CARRY+BD_LEN_HIST+BD_LEN_STATE > M2_VA_SMOKE_VRAM+0x15000000
%error "Carried DeltaNet state exceeds the range below the expert kernel"
%endif
%macro bd_copy 3
    mov rdi,%1
    mov rsi,%2
    mov edx,%3
    call m2_dma_copy
    test eax,eax
    jz .failed
%endmacro
%macro bd_carry_address 0
%ifdef QFN_BATCH_LAYER1_DN
    mov eax,[bl_layer]
%ifdef QFN_BATCH_TRUNK
    mov ecx,eax
    shr ecx,2
    sub eax,ecx                      ; skip the sparse layers in the 36 state slots
%endif
    shl eax,21                       ; one independent state slot per DeltaNet
    mov r15,TR_DN_STATE
    add r15,rax
%else
    mov r15,BD_CARRY
%endif
%endmacro
%endif

bd_forward:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov ebp,r12d
    lea eax,[r13*4+rbp]
    imul r14d,eax,BD_RANK_SECTORS
    add r14d,BD_FIRST_SECTOR
%ifdef QFN_BATCH_LAYER1_DN
    cmp dword [bl_layer],0
    je .have_sectors
    add r14d,BL_DN_FIRST-BD_FIRST_SECTOR
.have_sectors:
%endif
    ; Each new prompt starts with zero state and no pending rows.
    mov r15,BD_BASE
    mov ebx,BD_MIB
.zero:
    qs_upload r15,[bp_zeros],1048576
    add r15,1048576
    dec ebx
    jnz .zero
%ifdef QFN_BATCH_TWO_CHUNKS
%ifdef QFN_BATCH_FULL_PROMPTS
    cmp dword [bp_position],0
%else
    test r13d,1
%endif
    jz .have_state
    bd_carry_address
    bd_copy BD_HIST,r15,BD_LEN_HIST
    add r15,BD_LEN_HIST
    bd_copy BD_STATE,r15,BD_LEN_STATE
.have_state:
%endif
    bd_guard BD_GATE,BD_LEN_GATE,(BD_LEN_GATE/512)*70
    bd_guard BD_CV,BD_LEN_CONV,(BD_LEN_CONV/512)*70
    bd_guard BD_HIST,BD_LEN_HIST
    bd_guard BD_QK,BD_LEN_QK,(BD_LEN_QK/512)*70
    bd_guard BD_GB,BD_LEN_GB,(BD_LEN_GB/512)*70
    bd_guard BD_STATE,BD_LEN_STATE
    bd_guard BD_REC,BD_LEN_REC,(BD_LEN_REC/512)*70
    bd_guard BD_AB,BD_LEN_AB,(BD_LEN_AB/512)*70
    bd_guard BD_PART,BD_LEN_PART,(BD_LEN_PART/512)*70
    imul esi,ebp,184680
    lea rax,[tr_slab+TR_DN_PARAMS]
    add rsi,rax
    mov rdi,OD_ABW
    mov edx,184680
    call red_upload
    test eax,eax
    jz .failed
    hc_launch bp_gate,bp_gate_end,BP_GATE_REGS,BP_GATE_SHARED+1024,2,64,256,0x424401
    bp_tail_grid 2,9,1
    rec_ptr 0x160,OD_ABW
    ; No per-row scale pointer for the stock W16 gate matrix.
    mov dword [rdi+0x170],2560
    rec_ptr 0x178,BP_X
    mov dword [rdi+0x180],2560
    rec_ptr 0x188,BD_PAD
    mov dword [rdi+0x190],32
    bp_select dword [rdi+0x194],512,70
    qs_submit
    hc_launch bp_compact,bp_compact_end,BP_COMPACT_REGS,1024,48,1,256,0x424402
    bp_tail_grid 7,1,1
    rec_ptr 0x160,BD_PAD
    rec_ptr 0x168,BD_GATE
    bp_select dword [rdi+0x170],512,70
    mov dword [rdi+0x174],24
    mov dword [rdi+0x178],32
    qs_submit
    bd_check BD_GATE,BD_SEC_GATE,BD_LEN_GATE,(BD_LEN_GATE/512)*70
    hc_launch bp_conv,bp_conv_end,BP_CONV_REGS,1024,10,32,256,0x424403
    bp_tail_grid 10,5,1
    rec_ptr 0x160,BG_OUTPUT
    mov dword [rdi+0x168],4096
    mov dword [rdi+0x16c],2560
    rec_ptr 0x170,OD_CW
    rec_ptr 0x178,BD_HIST
    rec_ptr 0x180,BD_PEND
    rec_ptr 0x188,OD_ACCEPT
    rec_ptr 0x190,BD_CV
    bp_select dword [rdi+0x198],512,70
    qs_submit
    bd_check BD_CV,BD_SEC_CONV,BD_LEN_CONV,(BD_LEN_CONV/512)*70
    hc_launch bp_hist,bp_hist_end,BP_HIST_REGS,1024,10,1,256,0x424404
    rec_ptr 0x160,BG_OUTPUT
    mov dword [rdi+0x168],4096
    mov dword [rdi+0x16c],2560
    rec_ptr 0x170,BD_HIST
    rec_ptr 0x178,BD_PEND
    rec_ptr 0x180,OD_ACCEPT
    bp_select dword [rdi+0x188],512,70
    qs_submit
    bd_check BD_HIST,BD_SEC_HIST,BD_LEN_HIST
    hc_launch bp_commit,bp_commit_end,BP_COMMIT_REGS,BP_COMMIT_SHARED+1024,12,16,128,0x424405
    rec_ptr 0x160,BD_CV
    mov dword [rdi+0x168],2560
    mov dword [rdi+0x16c],4
    mov dword [rdi+0x170],12
    bd_rank_heads
    rec_ptr 0x180,BD_GATE
    rec_ptr 0x188,OD_A
    rec_ptr 0x190,OD_DT
    rec_ptr 0x198,BD_STATE
    rec_ptr 0x1a0,BD_RECPEND
    rec_ptr 0x1a8,OD_ACCEPT
    rec_ptr 0x1b0,OD_STEP
    rec_ptr 0x1b8,BD_REC
    mov byte [rdi+0x1c4],1
    qs_submit
    hc_launch bp_qk,bp_qk_end,BP_QK_REGS,BP_QK_SHARED+1024,512,5,128,0x424406
    bp_tail_grid 70,5,1
    rec_ptr 0x160,BD_CV
    mov dword [rdi+0x168],2560
    mov dword [rdi+0x16c],4
    mov dword [rdi+0x170],12
    bd_rank_heads
    rec_ptr 0x180,BD_GATE
    rec_ptr 0x188,OD_A
    rec_ptr 0x190,OD_DT
    rec_ptr 0x198,BD_QK
    rec_ptr 0x1a0,BD_GB
    qs_submit
    bd_check BD_QK,BD_SEC_QK,BD_LEN_QK,(BD_LEN_QK/512)*70
    bd_check BD_GB,BD_SEC_GB,BD_LEN_GB,(BD_LEN_GB/512)*70
    hc_launch bp_prep,bp_prep_end,BP_PREP_REGS,1024+91136,12,8,256,0x424407
    bp_tail_grid 12,2,1
    bd_chunk_resources bd_prep_c2,8
    rec_ptr 0x160,BD_CV
    mov dword [rdi+0x168],2560
    bd_shape_arg 0x16c
    rec_ptr 0x288,BD_QK
    rec_ptr 0x290,BD_GB
    bp_select dword [rdi+0x298],512,70
    rec_ptr 0x2a0,BD_SK
    rec_ptr 0x2a8,BD_GCS
    ; The by-value DnConvIn at 0x2b0 is zero for the separate convolution.
    qs_submit
    hc_launch bp_scan,bp_scan_end,BP_SCAN_REGS,1024+73728,12,4,128,0x424408
    bd_chunk_resources bd_scan_c2,16
    bd_shape_arg 0x160
    rec_ptr 0x278,BD_SK
    rec_ptr 0x280,BD_GCS
    bp_select dword [rdi+0x288],8,2
    bp_select dword [rdi+0x28c],512,70
    rec_ptr 0x290,BD_STATE
    rec_ptr 0x2a0,BD_ZERO
    rec_ptr 0x2b0,BD_REC
    qs_submit
    bd_check BD_STATE,BD_SEC_STATE,BD_LEN_STATE
    bd_check BD_REC,BD_SEC_REC,BD_LEN_REC,(BD_LEN_REC/512)*70
    hc_launch bp_norm,bp_norm_end,BP_NORM_REGS,BP_NORM_SHARED+1024,12,512,128,0x424409
    bp_tail_grid 12,70,1
    rec_ptr 0x160,BD_REC
    rec_ptr 0x168,BG_OUTPUT+2560*4
    mov dword [rdi+0x170],4096
    rec_ptr 0x178,OD_NORM
    mov dword [rdi+0x180],12
    mov dword [rdi+0x190],1536
    rec_ptr 0x198,BD_AB
    qs_submit
    bd_check BD_AB,BD_SEC_AB,BD_LEN_AB,(BD_LEN_AB/512)*70
    hc_launch bp_quant,bp_quant_end,BP_QUANT_REGS,1024,512,1,256,0x42440a
    bp_tail_grid 70,1,1
    rec_ptr 0x160,BD_AB
    mov dword [rdi+0x168],1536
    mov dword [rdi+0x16c],1536
    rec_ptr 0x170,BD_OUTPACK
    rec_ptr 0x178,BD_OUTREC
    rec_ptr 0x180,BQ_COUNTER
    mov dword [rdi+0x188],1
    qs_submit
    imul esi,ebp,5406720+2027520
    lea rax,[tr_slab+TR_DN_WEIGHTS+5406720]
    add rsi,rax
    mov rdi,HC_W4
    mov edx,2027520
    call red_upload
    test eax,eax
    jz .failed
%ifdef QFN_BATCH_FULL_PROMPTS
    cmp byte [bp_short],0
    je .long_out
    bg_tail_launch 30,0x42440b
    jmp .out_args
.long_out:
%endif
    hc_launch bp_outgemm,bp_outgemm_end,BP_OUTGEMM_REGS,((1024+BP_OUTGEMM_SHARED+36048+127) & ~127),160,1,256,0x42440b
.out_args:
    bp_large_shared
    mov dword [rbx+23*4],3<<27
    ; The 128-register output kernel spills into a 32-byte per-thread frame.
    ; Use the channel's existing local-memory backing and stack top.
    mov dword [rbx+50*4],64
    mov qword [rdi+0x28],0x1000000
    rec_ptr 0x160,HC_W4
    rec_ptr 0x168,HC_W4+1966080
    mov dword [rdi+0x170],2560
    mov dword [rdi+0x174],1536
    rec_ptr 0x178,BD_OUTPACK
    rec_ptr 0x180,BD_OUTREC
    bp_select dword [rdi+0x188],512,70
    rec_ptr 0x190,BD_PART
    mov dword [rdi+0x198],2560
    rec_ptr 0x1a0,BQ_COUNTER
    rec_ptr 0x1a8,BG_SCRATCH
    bp_select dword [rdi+0x1b0],160,30
    mov dword [rdi+0x1b4],1
    mov dword [rdi+0x1b8],8
    qs_submit
    mov dword [hc_step_no],0x42440c
    bd_check BD_PART,BD_SEC_PART,BD_LEN_PART,(BD_LEN_PART/512)*70
%ifdef QFN_BATCH_TWO_CHUNKS
    bd_carry_address
    bd_copy r15,BD_HIST,BD_LEN_HIST
    add r15,BD_LEN_HIST
    bd_copy r15,BD_STATE,BD_LEN_STATE
%endif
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

align 16, db 0
bd_shape:
    dd 4,12
    dd 0,0,0,1,1,1,2,2,2,3,3,3
    times 52 dd 0
    dd 12,1,512,0
bd_prep_c2: incbin "build/bp_prep_cb2.bin"
bd_scan_c2: incbin "build/bp_scan_cb2.bin"
bp_text gate
bp_text compact
bp_text conv
bp_text hist
bp_text commit
bp_text qk
bp_text prep
bp_text scan
bp_text norm
bp_text outgemm

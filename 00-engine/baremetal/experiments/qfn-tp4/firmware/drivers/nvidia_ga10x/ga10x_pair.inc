%define QFN_OPEN_SPARSE 1
; Two-card diagnostic. The VM assigns PCI functions in rank order. Both
; devices stay initialized. Host-staged traffic uses only guest-owned RAM.
%define PAIR_BYTES 4096
%define PAIR_WORDS (PAIR_BYTES / 4)
%define PAIR_INPUT 0x4000
%define PAIR_OUTPUT 0x5000
%define PAIR_VRAM (M2_VA_SMOKE_VRAM + 0x4000)
%define MSR_GS_BASE 0xc0000101

; edi = discovery rank, already bounded by the PCI count. Return context in rdi.
ga10x_rank_pointer:
    imul eax,edi,ga10x_state_end-ga10x_state_begin
    lea rdi,[ga10x_state_begin]
    add rdi,rax
    ret

; rdi = context base. Preserves rdi and the nonvolatile registers.
ga10x_select:
    mov [active_ga10x_context],rdi
    mov rax,rdi
    mov rdx,rdi
    shr rdx,32
    mov ecx,MSR_GS_BASE
    wrmsr
    ret

%include "drivers/nvidia_ga10x/ga10x_identity.inc"

; Both ranks must be readable before either starts its firmware. The probe
; repeats the same check immediately before it copies a device's ROM.
ga10x_pair_check_record:
    call ga10x_pair_device_status
    test eax,eax
    jz .done
    push rax
    show32 pair_invalid_bdf,[rdi]
    pop rax
    push rax
    show32 pair_invalid_reason,eax
    call nl
    pop rax
.done:
    ret

ga10x_pair_test:
    call vb_init
    test eax,eax
    jz .fail
    call qfn_ple_test
%ifdef QFN_PLE
    call qfn_ple_test
    test eax,eax
    jz .skip_ple
%endif
    cmp dword [ga102_count],GA10X_RANKS
    jne .wrong_count
    mov ecx,MSR_GS_BASE
    rdmsr
    push rdx
    push rax
    lea r12,[pci_list]
    mov r13d,[pci_count]
    xor r14d,r14d
.preflight:
    cmp qword [r12+56],0
    je .next_preflight
    mov rdi,r12
    call ga10x_pair_check_record
    test eax,eax
    jnz .fail
.next_preflight:
    add r12,64
    dec r13d
    jnz .preflight
    lea r12,[pci_list]
    mov r13d,[pci_count]
.scan:
    cmp qword [r12+56],0
    je .next
    cmp dword [r12+4],0x220410de
    jne .fail
    cmp qword [r12+8],0
    je .fail
    mov edi,r14d
    call ga10x_rank_pointer
    call ga10x_select
    mov [GPU_FIELD(gpu_pci_record)],r12
    mov rax,[r12+56]
    mov [GPU_FIELD(gpu_ecam)],rax
    show32 pair_rank,r14d
    show32 pair_bdf,[r12]
    call nl
    call gpu_probe
    test eax,eax
    jz .fail
    inc r14d
.next:
    add r12,64
    dec r13d
    jnz .scan
    cmp r14d,GA10X_RANKS
    jne .fail
%ifdef GA10X_FOUR
    ; The small bring-up payload encodes the ordered pair in every word.
    xor ebx,ebx
.edge:
    mov edi,ebx
    shr edi,2
    mov eax,ebx
    and eax,3
    cmp edi,eax
    je .advance_edge
    call ga10x_rank_pointer
    mov r12,rdi
    mov edi,ebx
    and edi,3
    call ga10x_rank_pointer
    mov r13,rdi
    mov ebp,1
    mov r14d,ebx
    shl r14d,20
    or r14d,0x59000000
    call ga10x_staged_copy
    test eax,eax
    jz .fail
    show32 four_edge,ebx
    say four_edge_pass
.advance_edge:
    inc ebx
    cmp ebx,16
    jb .edge
    xor r14d,r14d
.caps:
    mov edi,r14d
    call ga10x_rank_pointer
    call ga10x_select
    call ga10x_pcie_peer_caps
    test eax,eax
    jz .fail
    inc r14d
    cmp r14d,GA10X_RANKS
    jb .caps
%else
    lea r12,[ga10x_state_begin]
    lea r13,[ga10x_second]
    xor ebp,ebp                       ; CPU copies between two private staging pages
    mov r14d,0x13802000
    call ga10x_staged_copy
    test eax,eax
    jz .fail
    say pair_forward
    xchg r12,r13
    mov r14d,0x8a190000
    call ga10x_staged_copy
    test eax,eax
    jz .fail
    say pair_reverse
    say pair_pass

    ; Repeat with one common system-memory page. Only the copy engines move
    ; the payload between the producer VRAM, shared page and consumer VRAM.
    mov ebp,1
    xchg r12,r13
    mov r14d,0x17bf0000
    call ga10x_staged_copy
    test eax,eax
    jz .fail
    say pair_dma_forward
    xchg r12,r13
    mov r14d,0x93a00000
    call ga10x_staged_copy
    test eax,eax
    jz .fail
    say pair_dma_reverse

    ; Ask both GSPs for their PCIe peer read/write status using the physical
    ; topology. DHD's two endpoints attach to separate root ports.
    mov rdi,r13                       ; rank 0
    call ga10x_select
    call ga10x_pcie_peer_caps
    test eax,eax
    jz .fail
    mov rdi,r12                       ; rank 1
    call ga10x_select
    call ga10x_pcie_peer_caps
    test eax,eax
    jz .fail
%endif
%ifdef GA10X_REDUCTION
    call ga10x_pair_reduce
    test eax,eax
    jz .fail
%endif
%ifdef GA10X_FOUR
    call ga10x_measure_edges
    test eax,eax
    jz .fail
%endif
%ifdef GA10X_QFN_W4
    call ga10x_hc_input
    test eax,eax
    jz .fail
%ifdef QFN_DN_CONV
    call ga10x_dn_conv
    test eax,eax
    jz .fail
    call ga10x_dn_collective
    test eax,eax
    jz .fail
    call ffn_mixer
    test eax,eax
    jz .fail
    call ga10x_expert_router
    test eax,eax
    jz .fail
    call ga10x_expert_compute
    test eax,eax
    jz .fail
    call ga10x_layer_exit
    test eax,eax
    jz .fail
    call ga10x_live_ple
    test eax,eax
    jz .fail
    call opening_dn_layers
    test eax,eax
    jz .fail
%endif
%endif
%ifdef QFN_PLE
    call qfn_ple_upload
    test eax,eax
    jz .fail
%endif
    jmp .restore
%ifdef QFN_PLE
.skip_ple:
    ret
%endif
.fail:
    say pair_fail
.restore:
    pop rax
    pop rdx
    mov ecx,MSR_GS_BASE
    wrmsr
    ret
.wrong_count:
    field pair_count,[ga102_count]
    jmp nl

; r12/r13 = source/destination contexts, r14d = seed, ebp = shared-page mode.
; Checks each CE fence,
; writes the destination VRAM with a poison value, and compares every word.
ga10x_staged_copy:
    mov rdi,r13
    call ga10x_select
    gpu_addr rdi,m2_qmd_buf+PAIR_INPUT
    mov eax,0xdeadbeef
    mov ecx,PAIR_WORDS
    rep stosd
    sfence
    mov rdi,PAIR_VRAM
    mov rsi,M2_VA_QMD+PAIR_INPUT
    mov edx,PAIR_BYTES
    call m2_dma_copy
    test eax,eax
    jz .done

    mov rdi,r12
    call ga10x_select
    gpu_addr rdi,m2_qmd_buf+PAIR_INPUT
    xor ecx,ecx
.fill:
    lea eax,[rcx+rcx*2]
    add eax,r14d
    stosd
    inc ecx
    cmp ecx,PAIR_WORDS
    jb .fill
    gpu_addr rdi,m2_qmd_buf+PAIR_OUTPUT
    mov eax,0xbad00bad
    mov ecx,PAIR_WORDS
    rep stosd
    sfence
    mov rdi,PAIR_VRAM
    mov rsi,M2_VA_QMD+PAIR_INPUT
    mov edx,PAIR_BYTES
    call m2_dma_copy
    test eax,eax
    jz .done
    mov rdi,M2_VA_QMD+PAIR_OUTPUT
    test ebp,ebp
    jz .read_source
    ; Poison first so a stale page cannot satisfy a skipped producer DMA.
    lea rdi,[pair_stage_page]
    mov eax,0xfedcfedc
    mov ecx,PAIR_WORDS
    rep stosd
    sfence
    mov rdi,M2_VA_PAIR_STAGE
.read_source:
    mov rsi,PAIR_VRAM
    mov edx,PAIR_BYTES
    call m2_dma_copy
    test eax,eax
    jz .done

    gpu_addr r15,m2_qmd_buf+PAIR_OUTPUT
    mov rdi,r13
    call ga10x_select
    test ebp,ebp
    jnz .receive
    mov rsi,r15
    gpu_addr rdi,m2_qmd_buf+PAIR_INPUT
    mov ecx,PAIR_BYTES/8
    rep movsq
.receive:
    gpu_addr rdi,m2_qmd_buf+PAIR_OUTPUT
    mov eax,0xcafebabe
    mov ecx,PAIR_WORDS
    rep stosd
    sfence
    mov rdi,PAIR_VRAM
    mov rsi,M2_VA_QMD+PAIR_INPUT
    test ebp,ebp
    jz .upload
    mov rsi,M2_VA_PAIR_STAGE
.upload:
    mov edx,PAIR_BYTES
    call m2_dma_copy
    test eax,eax
    jz .done
    mov rdi,M2_VA_QMD+PAIR_OUTPUT
    mov rsi,PAIR_VRAM
    mov edx,PAIR_BYTES
    call m2_dma_copy
    test eax,eax
    jz .done

    gpu_addr rdi,m2_qmd_buf+PAIR_OUTPUT
    xor ecx,ecx
.check:
    lea eax,[rcx+rcx*2]
    add eax,r14d
    cmp eax,[rdi+rcx*4]
    jne .bad
    inc ecx
    cmp ecx,PAIR_WORDS
    jb .check
    mov eax,1
.done:
    ret
.bad:
    xor eax,eax
    ret

; R610 NV2080_CTRL_INTERNAL_GET_PCIE_P2P_CAPS_PARAMS has three bytes.
; Return success for a valid capability report, including an explicit denial.
; The runner records the two statuses independently for each physical rank.
ga10x_pcie_peer_caps:
    gpu_addr rcx,m2_params
    mov byte [rcx],0                  ; no common physical PCIe switch
    mov word [rcx+1],0xffff           ; detect an incomplete response
    mov edi,[GPU_FIELD(m2_static_sum+24)]
    mov esi,[GPU_FIELD(m2_static_sum+40)]
    mov edx,0x20800ab8                ; INTERNAL_GET_PCIE_P2P_CAPS
    mov r8d,3
    call m2_rm_control
    test eax,eax
    jz .error
    ; RPC_CONTROL returns a 32-byte RPC header plus the 40-byte control
    ; envelope and its payload. Also require the echoed command/paramsSize.
    cmp dword [GPU_FIELD(gsp_rx_wire+16+8)],32+40+3
    jb .error
    cmp dword [GPU_FIELD(gsp_rx_wire+48+8)],0x20800ab8
    jne .error
    cmp dword [GPU_FIELD(gsp_rx_wire+48+16)],3
    jne .error
    mov rbx,[GPU_FIELD(gpu_pci_record)]
    show32 pair_caps_bdf,[rbx]
    movzx esi,byte [GPU_FIELD(m2_params+1)]
    lea rdi,[pair_caps_read]
    call field_reg
    movzx esi,byte [GPU_FIELD(m2_params+2)]
    lea rdi,[pair_caps_write]
    call field_reg
    call nl
    cmp byte [GPU_FIELD(m2_params+1)],5
    ja .error
    cmp byte [GPU_FIELD(m2_params+2)],5
    ja .error
    mov eax,1
    ret
.error:
    say pair_caps_error
    xor eax,eax
    ret

pair_dma_forward: db "PAIR shared RAM DMA 0->1 PASS 1024/1024 dwords",13,10,0
pair_dma_reverse: db "PAIR shared RAM DMA 1->0 PASS 1024/1024 dwords",13,10,0
pair_invalid_bdf: db "PAIR inaccessible GPU BDF=",0
pair_invalid_reason: db " reason=",0
pair_caps_bdf: db "PAIR R610 PCIe caps BDF=",0
pair_caps_read: db " read=",0
pair_caps_write: db " write=",0
pair_caps_error: db "PAIR PCIe capability query failed",13,10,0
pair_rank: db "PAIR rank=",0
pair_bdf: db " guest BDF=",0
%ifdef GA10X_FOUR
four_edge: db "FOUR shared RAM edge=",0
four_edge_pass: db " PASS 1024/1024 dwords",13,10,0
%ifdef GA10X_QFN_W4
%ifdef QFN_DN_CONV
pair_count: db "QFN LAYER 0 requires exactly four GA102 devices, found ",0
%else
pair_count: db "QFN W4 requires exactly four GA102 devices, found ",0
%endif
%else
pair_count: db "FOUR requires exactly four GA102 devices, found ",0
%endif
%else
pair_count: db "PAIR requires exactly two GA102 devices, found ",0
%endif
pair_forward: db "PAIR staged 0->1 PASS 1024/1024 dwords",13,10,0
pair_reverse: db "PAIR staged 1->0 PASS 1024/1024 dwords",13,10,0
pair_pass: db "PAIR staged control PASS",13,10,0
pair_fail: db "PAIR FAILED",13,10,0

%ifdef GA10X_REDUCTION
%include "drivers/nvidia_ga10x/ga10x_pair_reduce.inc"
%endif
%ifdef GA10X_FOUR
%include "drivers/nvidia_ga10x/ga10x_four_timing.inc"
%endif
%ifdef GA10X_QFN_W4
%include "drivers/nvidia_ga10x/ga10x_qfn_w4.inc"
%ifdef QFN_DN_CONV
%include "drivers/nvidia_ga10x/ga10x_dn_conv.inc"
%endif
%endif
%ifdef QFN_PLE
%include "qfn_ple.inc"
%include "drivers/nvidia_ga10x/ple_upload.inc"
%endif

%include "drivers/nvidia_ga10x/ga10x_qsa_projection.inc"

%include "drivers/nvidia_ga10x/ga10x_hc_input.inc"

%include "drivers/nvidia_ga10x/ga10x_idx_select.inc"

%include "drivers/nvidia_ga10x/ga10x_expert_router.inc"

%include "drivers/nvidia_ga10x/ga10x_expert_compute.inc"

%include "drivers/nvidia_ga10x/ga10x_layer_exit.inc"

%include "qfn_opening_ple.inc"

%include "drivers/nvidia_ga10x/ga10x_live_ple.inc"

%include "drivers/nvidia_ga10x/ga10x_open_dn.inc"

%include "qfn_virtio_experts.inc"
%include "drivers/nvidia_ga10x/ga10x_open_moe.inc"

%include "drivers/nvidia_ga10x/ga10x_open_sparse.inc"

%include "drivers/nvidia_ga10x/ga10x_stream_trunk.inc"

; The target verifies an owner-only scratch allocation through its own copy
; engine and through its assigned PCI BAR before the other SM can address it.
%define PEER_OFF 0x1300000
%define PEER_LOCAL (M2_VA_SMOKE_VRAM+PEER_OFF)
%define PEER_REMOTE 0x3000000000
%define PEER_BYTES (1056*4)
%include "drivers/nvidia_ga10x/ga10x_peer_window.inc"

peer_make_map:
    ; edi = issuing rank, esi = target rank. Both own valid compute contexts.
    push rbx
    push r12
    push r13
    mov r12d,edi
    mov edi,esi
    call red_select
    mov dword [peer_progress],1
    mov rdi,PEER_LOCAL
    lea rsi,[peer_src]
    mov edx,PEER_BYTES
    call red_upload
    test eax,eax
    jz .unavailable
    mov rdi,PEER_LOCAL
    lea rsi,[peer_src]
    mov edx,PEER_BYTES
    call dn_check_words
    test eax,eax
    jz .unavailable
    mov dword [peer_progress],2
    mov rdx,[GPU_FIELD(gpu_bar0)]
    mov ebx,[rdx+0x1704]             ; NV_PBUS_BAR1_BLOCK
    show32 peer_block,ebx
    cmp ebx,-1
    je .unavailable
    call peer_bar1_length
    test rcx,rcx
    jz .unavailable
    mov r13,[GPU_FIELD(peer_test_arena)]
    add r13,PEER_OFF
    jc .unavailable
%ifdef PEER_REPORTED_WINDOW
    ; rcx is the size from this GPU's PCI BAR record. The query uses this
    ; target's own client/subdevice and never writes the BAR1 binding.
    call peer_check_reported_window
%ifdef PEER_REPORTED_TRANSFER
    cmp eax,1
    jne .unavailable
    mov r13,rdx                      ; validated, page-aligned guest BAR address
    jmp .map_issuer
%else
    jmp .done
%endif
%endif
    lea rax,[r13+8192]
    test ebx,ebx
    jz .range
    mov eax,PEER_BAR_OFF+8192
.range:
    cmp rax,rcx
    ja .unavailable
%ifdef PEER_OWNER_LAYOUT
    cmp rcx,PEER_BAR_OFF+8192
    jb .unavailable
    call peer_export
    jmp .done
%endif
    test ebx,ebx
    jz .physical
    bt ebx,31
    jnc .unavailable
    call peer_export
    test eax,eax
    jz .unavailable
    mov r13d,PEER_BAR_OFF
.physical:
    mov rax,[GPU_FIELD(gpu_bar1)]
    test rax,rax
    jz .unavailable
    add r13,rax                      ; guest bus address of assigned scratch pages
    jc .unavailable
    mov dword [peer_progress],3
    mfence
    mov rdi,r13
    lea rsi,[peer_src]
    mov ecx,PEER_BYTES/4
    repe cmpsd
    jne .wrong_alias
    say peer_alias_ok
.map_issuer:
    mov dword [peer_progress],4
    mov edi,r12d
    call red_select
    mov rdi,PEER_REMOTE
    mov rsi,r13
    mov edx,2
    mov ecx,3                        ; noncoherent SYSMEM aperture in source GPU VA
    mov r8d,1                        ; volatile (uncached) peer IO
    call m2_map_pages_4k
    test eax,eax
    jz .unavailable
    call m2_tlb_invalidate
%ifdef PEER_REPORTED_TRANSFER
    ; The common helper also returns after a poll timeout. Only submit a
    ; peer kernel after the issuing GPU has cleared its invalidate trigger.
    mov rdx,[GPU_FIELD(gpu_bar0)]
    test dword [rdx+0xb830b0],0x80000000
    jnz .invalidate_pending
%endif
    mov eax,1
    jmp .done
%ifdef PEER_REPORTED_TRANSFER
.invalidate_pending:
    say peer_invalidate_wait
    jmp .unavailable
%endif
.wrong_alias:
    mov eax,[rdi-4]
    mov [peer_alias_value],eax
    show32 peer_alias_result,[peer_alias_value]
.unavailable:
    show32 peer_stage,[peer_progress]
    xor eax,eax
.done:
    pop r13
    pop r12
    pop rbx
    ret

; rcx = selected GPU's enumerated BAR1 length, or zero for an invalid record.
peer_bar1_length:
    xor ecx,ecx
    mov rdx,[GPU_FIELD(gpu_pci_record)]
    lea rax,[pci_list]
    sub rdx,rax
    jc .done
    mov eax,[pci_count]
    shl rax,6
    cmp rdx,rax
    jae .done
    test edx,63
    jnz .done
    lea rax,[bar_lengths]
    mov rcx,[rax+rdx+16]
.done:
    ret

%ifdef PEER_REPORTED_WINDOW
; rcx = PCI BAR size, r13 = owner-verified framebuffer byte offset.
; A completed query may explicitly say that no static mapping is available.
peer_check_reported_window:
    push r12
    mov r12,rcx
    show64 peer_report_root,[GPU_FIELD(m2_static_sum+8)]
    call nl
    gpu_addr rdi,m2_params
    xor eax,eax
    mov ecx,3
    rep stosq
    mov edi,M2_H_CLIENT
    mov esi,M2_H_SUBDEV
    mov edx,0x20801354               ; NV2080_CTRL_CMD_FB_GET_STATIC_BAR1_INFO
    gpu_addr rcx,m2_params
    mov r8d,24
    call m2_rm_control
    test eax,eax
    jz .unavailable
    cmp byte [GPU_FIELD(m2_params)],0
    je .disabled
    cmp byte [GPU_FIELD(m2_params)],1
    jne .invalid
    show64 peer_report_base,[GPU_FIELD(m2_params+8)]
    show64 peer_report_size,[GPU_FIELD(m2_params+16)]
    call nl
    mov rax,[GPU_FIELD(m2_params+8)] ; BAR-relative start of the static map
    mov rcx,[GPU_FIELD(m2_params+16)]
    mov rdx,r12
    sub rdx,rax
    jc .invalid
    cmp rcx,rdx                      ; complete reported span inside this PCI BAR
    ja .invalid
    sub rcx,r13
    jc .invalid
%ifdef PEER_REPORTED_TRANSFER
    cmp rcx,8192                    ; both complete issuer-mapped GPU pages
%else
    cmp rcx,PEER_BYTES               ; whole guarded buffer inside that span
%endif
    jb .invalid
    add rax,r13
    jc .invalid
    mov rdi,[GPU_FIELD(gpu_bar1)]
    test rdi,rdi
    jz .invalid
    add rdi,rax
    jc .invalid
    mov rdx,rdi
%ifdef PEER_REPORTED_TRANSFER
    test edi,4095
    jnz .invalid
    add rdx,8191
%else
    add rdx,PEER_BYTES-1
%endif
    jc .invalid
%ifdef PEER_REPORTED_TRANSFER
    mov r12,rdi
%endif
    mfence
    lea rsi,[peer_src]
    mov ecx,PEER_BYTES/4
    repe cmpsd
    jne .mismatch
    say peer_report_match
%ifdef PEER_REPORTED_TRANSFER
    mov rdx,r12
    mov eax,1
    pop r12
    ret
%else
    jmp .complete
%endif
.unavailable:
    say peer_report_unavailable
    jmp .complete
.disabled:
    say peer_report_disabled
.complete:
%ifdef PEER_REPORTED_TRANSFER
    mov eax,2                       ; discovery only, never eligible for peer DMA
%else
    mov eax,1
%endif
    pop r12
    ret
.mismatch:
    mov eax,[rdi-4]
    mov [peer_alias_value],eax
    show32 peer_alias_result,[peer_alias_value]
.invalid:
    xor eax,eax
    pop r12
    ret
%endif

peer_kernel:
    push rbx
    push r12
    push rsi                         ; destination
    push rdi                         ; source
    hc_launch peer_sass,peer_sass_end,8,0,4,1,256,0x504545
    pop rax
    mov [rdi+0x160],rax
    pop rax
    mov [rdi+0x168],rax
    call red_submit_prepared
    pop r12
    pop rbx
    ret

; edi = issuing rank, esi = peer. Test a pull first, then a push.
%macro peer_pattern 2
%ifdef PEER_REPORTED_TRANSFER
    mov eax,r12d
    and eax,2                       ; issuing rank 1 or 3
    add eax,r14d                    ; pull or push
    imul eax,PEER_BYTES
    lea rsi,[%1]
    add rsi,rax
%else
    lea rsi,[%2]
%endif
%endmacro

peer_direction:
    push r12
    push r13
    push r14
    mov r12d,edi
    mov r13d,esi
    show32 peer_issuer,r12d
    show32 peer_target,r13d
    mov edi,r12d
    mov esi,r13d
    call peer_make_map
    test eax,eax
    jz .unmapped
    xor r14d,r14d                    ; 0 read, 1 write
.operation:
%ifdef PEER_REPORTED_TRANSFER
    mov edi,r13d
    test r14d,r14d
    cmovnz edi,r12d
    call red_select
    mov rdi,PEER_LOCAL
    peer_pattern peer_sources,peer_src
    mov edx,PEER_BYTES
    call red_upload
    test eax,eax
    jz .failed
%endif
    mov edi,r12d
    test r14d,r14d
    jz .set_dest
    mov edi,r13d
.set_dest:
    call red_select
    mov rdi,PEER_LOCAL
    lea rsi,[peer_dest]
    mov edx,PEER_BYTES
    call red_upload
    test eax,eax
    jz .failed
    mov edi,r12d
    call red_select
    mov rdi,PEER_REMOTE+64
    mov rsi,PEER_LOCAL+64
    test r14d,r14d
    jz .launch
%ifndef PEER_REPORTED_TRANSFER
    ; The local source for the push must carry the source guards.
    mov rdi,PEER_LOCAL
    lea rsi,[peer_src]
    mov edx,PEER_BYTES
    call red_upload
    test eax,eax
    jz .failed
%endif
    mov rdi,PEER_LOCAL+64
    mov rsi,PEER_REMOTE+64
.launch:
    call peer_kernel
    test eax,eax
    jz .failed
    mov edi,r13d
    mov esi,r12d
    test r14d,r14d
    jz .check
    xchg edi,esi
.check:
    push rsi
    call red_select
    mov rdi,PEER_LOCAL
    peer_pattern peer_sources,peer_src
    mov edx,PEER_BYTES
    call dn_check_words
    pop rdi
    test eax,eax
    jz .failed
    call red_select
    mov rdi,PEER_LOCAL
    peer_pattern peer_results,peer_final
    mov edx,PEER_BYTES
    call dn_check_words
    test eax,eax
    jz .failed
    show32 peer_op,r14d
    say peer_pass
    inc r14d
    cmp r14d,2
    jb .operation
    mov eax,1
    jmp .done
.unmapped:
    say peer_skip
%ifdef PEER_REPORTED_TRANSFER
    xor eax,eax
%else
    mov eax,1
%endif
    jmp .done
.failed:
    show32 peer_op,r14d
    say peer_fail
    xor eax,eax
.done:
    push rax
    mov edi,r13d
    call red_select
    cmp byte [GPU_FIELD(peer_restore_needed)],0
    je .unbound
    mov eax,[GPU_FIELD(peer_original_bind)]
    call peer_bind
    test eax,eax
    jz .restore_error
    mov byte [GPU_FIELD(peer_restore_needed)],0
    say peer_restored
.unbound:
    pop rax
    jmp .return
.restore_error:
    pop rax
    say peer_restore_fail
    xor eax,eax
.return:
    pop r14
    pop r13
    pop r12
    ret

ga10x_peer_test:
%ifdef PEER_BACKING_PLACEMENT
    cmp dword [peer_placement_finished],0x0a
    jne .end
    say peer_placement_both
%elifdef PEER_BAR_HEAP
    say peer_heap_three
    mov edi,3
%ifdef PEER_BAR_ALIAS
    call peer_prepare_target
    test eax,eax
    jz .end
%else
    call red_select
%endif
    call peer_bar_heap
    test eax,eax
    jz .end
    say peer_heap_one
    mov edi,1
%ifdef PEER_BAR_ALIAS
    call peer_prepare_target
    test eax,eax
    jz .end
%else
    call red_select
%endif
    call peer_bar_heap
    jmp .end
%elifdef PEER_REPORT_ONLY
    say peer_report_three
    mov edi,1
    mov esi,3
    call peer_make_map
    test eax,eax
    jz .reported_failed
    say peer_report_one
    mov edi,3
    mov esi,1
    call peer_make_map
    test eax,eax
    jnz .end
.reported_failed:
    say peer_report_fail
%elifdef PEER_OWNER_LAYOUT
    mov edi,1
    mov esi,3
    call peer_make_map
    test eax,eax
    jz .layout_failed
    say peer_layout_three
    mov edi,3
    mov esi,1
    call peer_make_map
    test eax,eax
    jz .layout_failed
    say peer_layout_one
    jmp .end
.layout_failed:
    say peer_layout_fail
%else
    mov edi,1
    mov esi,3
    call peer_direction
    test eax,eax
    jz .end
    mov edi,3
    mov esi,1
    call peer_direction
%endif
.end:
    say peer_end
    ret
peer_issuer: db "QFN PEER issuing rank=",0
peer_target: db " target=",0
peer_block: db " BAR1_BLOCK=",0
peer_alias_ok: db " owner BAR1 alias verified",13,10,0
peer_skip: db " owner mapping unavailable",13,10,0
peer_op: db "QFN PEER operation=",0
peer_pass: db " PASS 1024 words and both guards",13,10,0
peer_fail: db " FAILED transfer or owner readback",13,10,0
peer_end: db "QFN PEER diagnostic complete",13,10,0
%ifdef PEER_BAR_HEAP
; Acquire a reference through the existing RM client. GPU_HOST selects
; the device's BAR1 VAS. No allocator flags or new address space are used.
peer_bar_heap:
    gpu_addr rdi,m2_params
    mov ecx,56
    call m2_zero
    mov dword [GPU_FIELD(m2_params)],1
    mov edi,M2_H_CLIENT
    mov esi,M2_H_DEVICE
    mov edx,0xc1000011
    mov ecx,M2_FERMI_VASPACE_A
    gpu_addr r8,m2_params
    mov r9d,56
    call m2_rm_alloc
    test eax,eax
    jz .unavailable
%ifdef PEER_BAR_RESERVE
    call peer_reserve_va
    test eax,eax
    jz .cleanup_failed
%else
    gpu_addr rdi,m2_params
    mov ecx,56
    call m2_zero
    mov dword [GPU_FIELD(m2_params)],M2_H_SUBDEV
    mov edi,M2_H_CLIENT
    mov esi,0xc1000011
    mov edx,0x90f10108               ; GET_VAS_HEAP_INFO, unicast
    gpu_addr rcx,m2_params
    mov r8d,56
    call m2_rm_control
    test eax,eax
    jz .no_info
    show64 peer_heap_total,[GPU_FIELD(m2_params+16)]
    show64 peer_heap_free,[GPU_FIELD(m2_params+8)]
    show64 peer_heap_offset,[GPU_FIELD(m2_params+24)]
    show64 peer_heap_size,[GPU_FIELD(m2_params+32)]
    call nl
    jmp .release
.no_info:
    say peer_heap_no_info
%endif
.release:
    mov edx,0xc1000011
    call peer_free_object
    test eax,eax
    jz .cleanup_failed
    say peer_heap_released
    jmp .ok
.unavailable:
    say peer_heap_no_ref
.ok:
    mov eax,1
    ret
.cleanup_failed:
    say peer_heap_cleanup_fail
    xor eax,eax
    ret

%endif
%ifdef PEER_BAR_HEAP
%define PEER_FREE_REQUIRED
%elifdef PEER_BACKING_PLACEMENT
%define PEER_FREE_REQUIRED
%endif
%ifdef PEER_FREE_REQUIRED
; Free a previously acquired device child, accepting only its own NVOS00 reply.
peer_free_object:
    push r12
    mov r12d,edx
    gpu_addr rdi,m2_rpc_body
    mov dword [rdi],M2_H_CLIENT
    mov dword [rdi+4],M2_H_DEVICE
    mov [rdi+8],edx
    mov dword [rdi+12],0
    mov esi,16
    mov edx,10
    call m2_rpc_call
    test eax,eax
    jz .done
    xor eax,eax
    cmp dword [GPU_FIELD(gsp_rx_wire+24)],48
    jb .done
    gpu_addr rcx,gsp_rx_wire+48
    cmp dword [rcx],M2_H_CLIENT
    jne .done
    cmp dword [rcx+4],M2_H_DEVICE
    jne .done
    cmp [rcx+8],r12d
    jne .done
    cmp dword [rcx+12],0
    sete al
.done:
    pop r12
    ret
%endif

%ifdef PEER_BAR_HEAP

%ifdef PEER_BAR_RESERVE
; Reserve VA only. The allocator selects the offset. No page is mapped or accessed.
%ifdef PEER_RM_VIEWS
%define PEER_RESERVE_BYTES 24576       ; two 8 KiB CPU views, 8 KiB of unmapped VA between them
%else
%define PEER_RESERVE_BYTES 8192
%endif
peer_reserve_va:
    gpu_addr rdi,m2_params
    mov ecx,128
    call m2_zero
    mov dword [GPU_FIELD(m2_params)],0x51464e31 ; diagnostic's own memory-owner tag
    mov dword [GPU_FIELD(m2_params+8)],0x80000 ; NVOS32_ALLOC_FLAGS_VIRTUAL
    mov dword [GPU_FIELD(m2_params+24)],1 << 23 ; PAGE_SIZE_4KB
    mov qword [GPU_FIELD(m2_params+64)],PEER_RESERVE_BYTES
    mov dword [GPU_FIELD(m2_params+108)],0xc1000011
    mov dword [GPU_FIELD(m2_params+120)],-1
    mov edi,M2_H_CLIENT
    mov esi,M2_H_DEVICE
    mov edx,0xc1000012
    mov ecx,0x50a0                    ; NV50_MEMORY_VIRTUAL
    gpu_addr r8,m2_params
    mov r9d,128
    call m2_rm_alloc
    test eax,eax
    jz .unavailable
    cmp dword [GPU_FIELD(gsp_rx_wire+24)],192 ; RPC header + alloc header + params
    jb .invalid
    gpu_addr rdx,gsp_rx_wire+48
    cmp dword [rdx],M2_H_CLIENT
    jne .invalid
    cmp dword [rdx+4],M2_H_DEVICE
    jne .invalid
    cmp dword [rdx+8],0xc1000012
    jne .invalid
    cmp dword [rdx+12],0x50a0
    jne .invalid
    cmp dword [rdx+20],128
    jne .invalid
    cmp dword [rdx+32+108],0xc1000011
    jne .invalid
    call peer_bar1_length
    gpu_addr rdx,gsp_rx_wire+48+32
    mov rax,[rdx+80]
    test eax,4095
    jnz .invalid
    sub rcx,rax
    jc .invalid
    mov rax,[rdx+64]
    cmp rax,PEER_RESERVE_BYTES
    jb .invalid
    test eax,4095
    jnz .invalid
    cmp rax,rcx
    ja .invalid
    dec rax
    cmp rax,[rdx+88]
    jne .invalid
    show64 peer_reserve_offset,[GPU_FIELD(gsp_rx_wire+48+32+80)]
    show64 peer_reserve_size,[GPU_FIELD(gsp_rx_wire+48+32+64)]
    call nl
%ifdef PEER_BAR_ALIAS
    cmp qword [GPU_FIELD(gsp_rx_wire+48+32+64)],PEER_RESERVE_BYTES
    jne .invalid
    mov rdi,[GPU_FIELD(gsp_rx_wire+48+32+80)]
    call peer_check_cpu_alias
    test eax,eax
    jz .done                         ; outstanding or uncertain object, abort this boot
%endif
    jmp .release_va
.invalid:
    say peer_reserve_bad
.release_va:
    mov edx,0xc1000012
    call peer_free_object
    test eax,eax
    jz .done
    say peer_reserve_released
    jmp .ok
.unavailable:
    say peer_reserve_unavailable
.ok:
    mov eax,1
.done:
    ret
peer_reserve_offset: db "QFN PEER BAR1 reserved offset=",0
peer_reserve_size: db " size=",0
peer_reserve_bad: db "QFN PEER BAR1 reservation reply FAILED",13,10,0
peer_reserve_released: db "QFN PEER BAR1 reservation released",13,10,0
peer_reserve_unavailable: db "QFN PEER BAR1 reservation unavailable",13,10,0
%endif
%ifdef PEER_BAR_RESERVE
%ifdef PEER_BAR_ALIAS
peer_heap_three: db "QFN PEER BAR1 alias target 3",13,10,0
peer_heap_one: db "QFN PEER BAR1 alias target 1",13,10,0
%else
peer_heap_three: db "QFN PEER BAR1 reservation target 3",13,10,0
peer_heap_one: db "QFN PEER BAR1 reservation target 1",13,10,0
%endif
%else
peer_heap_three: db "QFN PEER BAR1 heap target 3",13,10,0
peer_heap_one: db "QFN PEER BAR1 heap target 1",13,10,0
%endif
peer_heap_no_ref: db "QFN PEER BAR1 VAS reference unavailable",13,10,0
peer_heap_no_info: db "QFN PEER BAR1 heap query unavailable",13,10,0
peer_heap_released: db "QFN PEER BAR1 VAS reference released",13,10,0
peer_heap_cleanup_fail: db "QFN PEER BAR1 reference cleanup FAILED",13,10,0
peer_heap_total: db "QFN PEER BAR1 heap total=",0
peer_heap_free: db " free=",0
peer_heap_offset: db " largest offset=",0
peer_heap_size: db " largest size=",0
%endif
%ifdef PEER_BAR_ALIAS
%include "drivers/nvidia_ga10x/ga10x_peer_alias.inc"
%endif
%ifdef PEER_BACKING_PLACEMENT
%include "drivers/nvidia_ga10x/ga10x_peer_placement.inc"
%endif
%ifdef PEER_REPORTED_WINDOW
peer_report_three: db "QFN PEER static window target 3",13,10,0
peer_report_one: db "QFN PEER static window target 1",13,10,0
peer_report_root: db "QFN PEER firmware BAR1 page-directory base=",0
peer_report_base: db "QFN PEER reported BAR1 offset=",0
peer_report_size: db " size=",0
peer_report_match: db "QFN PEER reported BAR1 matched owner canary",13,10,0
peer_report_unavailable: db "QFN PEER static window query unavailable",13,10,0
peer_report_disabled: db "QFN PEER static window disabled",13,10,0
peer_report_fail: db "QFN PEER static window check FAILED",13,10,0
%endif
%ifdef PEER_OWNER_LAYOUT
%ifdef PEER_FB_TABLES
peer_layout_three: db "QFN PEER owner rank 3 PASS owner canary and framebuffer-backed tables",13,10,0
peer_layout_one: db "QFN PEER owner rank 1 PASS owner canary and framebuffer-backed tables",13,10,0
%else
peer_layout_three: db "QFN PEER owner rank 3 PASS canary, both translations and unmapped guards",13,10,0
peer_layout_one: db "QFN PEER owner rank 1 PASS canary, both translations and unmapped guards",13,10,0
%endif
peer_layout_fail: db "QFN PEER owner layout FAILED",13,10,0
%endif
peer_alias_result: db "QFN PEER owner BAR1 read=",0
peer_stage: db " stage=",0
align 4, db 0
peer_progress: dd 0
peer_alias_value: dd 0
align 16, db 0
peer_sass: incbin "build/peer_copy.sass"
peer_sass_end:
peer_src: incbin "build/peer_src.bin"
peer_dest: incbin "build/peer_dest.bin"
peer_final: incbin "build/peer_final.bin"
%ifdef PEER_REPORTED_TRANSFER
peer_invalidate_wait: db "QFN PEER issuer TLB invalidate still pending",13,10,0
peer_sources: incbin "build/peer_sources.bin"
peer_results: incbin "build/peer_results.bin"
%endif

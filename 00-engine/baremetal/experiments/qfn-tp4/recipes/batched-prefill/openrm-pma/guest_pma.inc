%include "build/pma-symbols.inc"
%include "build/pma-pe.inc"
%include "drivers/nvidia_ga10x/ga10x_pm_clock.inc"
%define PMA_ARENA_BYTES (32 << 20)

; The existing loader has exited boot services, selected its own stack and
; mapped the inference image. This arena is image-owned RAM on every rank.
pma_post_exit:
    push rbp
    mov rbp,rsp
    and rsp,-16
    lea rdi,[pma_arena]
    mov esi,PMA_ARENA_BYTES
    lea rdx,[pma_console_line]
    call guest_metadata_init
    test eax,eax
    jz .failed
    say pma_ready
    ; No simulated region is registered on a machine with an assigned card.
    mov ecx,[ga102_count]
    test ecx,ecx
    jz .no_device
    lea rdi,[pci_list]
    lea rsi,[bar_lengths]
    mov edx,[pci_count]
    call guest_rm_bind_pci
    test eax,eax
    jnz .pci_failed
    push r12
    push r13
    xor r12d,r12d
.identity:
    mov edi,r12d
    call guest_rm_pci_identity
    test rax,rax
    jz .identity_failed
    mov r13,rax
    say rm_pci_ready
    mov rax,r13
    call hex
    call nl
    inc r12d
    cmp r12d,[ga102_count]
    jb .identity
    pop r13
    pop r12
    jmp .done
.no_device:
    call edge_clock_sample
    mov rdi,rax
    mov esi,edx
    lea rdx,[edge_tsc]
    call guest_clock_init
    test eax,eax
    jz .clock_failed
    sub rsp,16
    call os_get_monotonic_time_ns_hr
    mov [rsp],rax
    call edge_clock_sample
    mov esi,edx
    mov rdi,[rsp]
    add rsp,16
    call guest_clock_check
    test rax,rax
    jz .clock_failed
    push rax
    say port_clock_ready
    pop rax
    call hex
    call nl
    call guest_port_object_control
    test eax,eax
    jz .object_failed
    say object_ready
    say port_ready
    call guest_metadata_control
    test rax,rax
    jz .failed
    push rax
    say pma_checked
    pop rax
    call hex
    call nl
.done:
    leave
    ret
.pci_failed:
    push rax
    say rm_pci_failed
    pop rax
    call hex
    call nl
    jmp halt
.identity_failed:
    say rm_identity_failed
    jmp halt
.clock_failed:
    say port_clock_failed
    jmp halt
.object_failed:
    say object_failed
    jmp halt
.failed:
    say pma_failed
    jmp halt

pma_console_line:
    call puts
    jmp nl

port_clock_failed: db "QFN OpenRM clock FAILED",13,10,0
port_clock_ready: db "QFN OpenRM clock PASS elapsed ns=",0
port_ready: db "QFN stock NVPort CPU memory PASS after ExitBootServices",13,10,0
object_ready: db "QFN OpenRM object tree PASS after ExitBootServices",13,10,0
object_failed: db "QFN OpenRM object tree FAILED",13,10,0
pma_ready: db "QFN OpenRM metadata ready after ExitBootServices",13,10,0
pma_checked: db "QFN no-device PMA control PASS peak host bytes=",0
pma_failed: db "QFN PMA FAILED metadata control",13,10,0

rm_pci_ready: db "QFN OpenRM PCI probe BDF and ID=",0
rm_pci_failed: db "QFN OpenRM PCI probe status=",0
rm_identity_failed: db "QFN OpenRM PCI lookup failed",13,10,0

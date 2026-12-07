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
    ; No simulated region is registered on a machine with an assigned card.
    mov ecx,[ga102_count]
    test ecx,ecx
    jz .no_device
    ; The assigned-device probe takes its own reference to the stock CPU
    ; runtime and releases it before returning to the inference loader.
    call portInitialize
    test eax,eax
    jnz .port_failed
    mov ecx,[ga102_count]
    lea rdi,[pci_list]
    lea rsi,[bar_lengths]
    mov edx,[pci_count]
    call guest_rm_bind_pci
    test eax,eax
    jnz .pci_failed
    ; Stock PCI probe creates its RM event lock before device attachment.
    call guest_rm_init_event_locks
    test eax,eax
    jnz .event_locks_failed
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
    call guest_rm_release_event_locks
    say rm_event_locks_checked
    call portShutdown
    say rm_port_checked
    jmp .done
.no_device:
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
.port_failed:
    push rax
    say rm_port_failed
    pop rax
    call hex
    call nl
    jmp halt
.pci_failed:
    sub rsp,16
    mov [rsp],rax
    call portShutdown
    say rm_pci_failed
    mov rax,[rsp]
    add rsp,16
    call hex
    call nl
    jmp halt
.event_locks_failed:
    sub rsp,16
    mov [rsp],rax
    call portShutdown
    say rm_event_locks_failed
    mov rax,[rsp]
    add rsp,16
    call hex
    call nl
    jmp halt
.identity_failed:
    call guest_rm_release_event_locks
    call portShutdown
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

rm_event_locks_checked: db "QFN OpenRM assigned device event locks initialized and released",13,10,0
rm_event_locks_failed: db "QFN OpenRM assigned device event lock setup status=",0
rm_port_checked: db "QFN OpenRM assigned PCI probe stock NVPort initialized and released",13,10,0
rm_port_failed: db "QFN OpenRM assigned PCI portInitialize status=",0
rm_pci_ready: db "QFN OpenRM PCI probe BDF and ID=",0
rm_pci_failed: db "QFN OpenRM PCI probe status=",0
rm_identity_failed: db "QFN OpenRM PCI lookup failed",13,10,0

; Capture the system enclosure type while EFI_SMBIOS_PROTOCOL is live.
; No protocol or table pointer crosses ExitBootServices.
rm_capture_chassis:
    push rbp
    mov rbp,rsp
    and rsp,-16
    sub rsp,32
    mov word [rsp],0xfffe             ; SMBIOS_HANDLE_PI_RESERVED
    mov byte [rsp+2],3                ; system enclosure
    mov qword [rsp+8],0               ; protocol interface
    mov qword [rsp+16],0              ; record
    lea rdi,[rm_smbios_protocol_guid]
    xor esi,esi
    lea rdx,[rsp+8]
    boot_call 320                     ; LocateProtocol
    test rax,rax
    jnz .absent
    mov rdi,[rsp+8]
    test rdi,rdi
    jz .absent
    mov rax,[rdi+24]                  ; GetNext
    lea rsi,[rsp]
    lea rdx,[rsp+2]
    lea rcx,[rsp+16]
    xor r8d,r8d                       ; optional producer handle
    call efi_call
    test rax,rax
    jnz .absent
    mov rax,[rsp+16]
    test rax,rax
    jz .absent
    cmp byte [rax],3
    jne .absent
    cmp byte [rax+1],6
    jb .absent
    movzx edi,byte [rax+5]
    and edi,0x7f                      ; bit 7 is the chassis lock
    jmp .capture
.absent:
    xor edi,edi
.capture:
    mov [rsp+24],rdi
    call guest_rm_set_chassis
    say rm_chassis_label
    mov rax,[rsp+24]
    call hex
    call nl
    leave
    ret

align 4, db 0
rm_smbios_protocol_guid:
    dd 0x03583ff6
    dw 0xcb36,0x4940
    db 0x94,0x7e,0xb9,0xb3,0x9f,0x4a,0xfa,0xf7
rm_chassis_label: db "QFN OpenRM SMBIOS chassis type=",0

; discover_acpi validated the table size and checksum and still needs RSI.
rm_inspect_sdt:
    push rbp
    mov rbp,rsp
    and rsp,-16
    sub rsp,16
    mov [rsp],rsi
    mov rdi,rsi
    call guest_rm_inspect_sdt
    mov rsi,[rsp]
    leave
    ret

rm_report_battery:
    push rbp
    mov rbp,rsp
    and rsp,-16
    sub rsp,16
    call guest_rm_battery_checked_blocks
    test eax,eax
    jz .unknown
    mov [rsp],rax
    call nv_acpi_is_battery_present
    test al,al
    jnz .unknown
    say rm_no_battery
    mov rax,[rsp]
    call hex
    call nl
    leave
    ret
.unknown:
    say rm_unknown_battery
    leave
    ret

rm_no_battery: db "QFN OpenRM ACPI battery absent, definition blocks=",0
rm_unknown_battery: db "QFN OpenRM ACPI battery query requires AML evaluation",13,10,0

; Sample the firmware configuration before ExitBootServices. Retain only its
; value and EFI status. All EFI interfaces and table pointers stay on stack.
rm_capture_ovmf_attribute:
    push rbp
    mov rbp,rsp
    and rsp,-16
    sub rsp,48
    xor esi,esi
    mov rax,[system_table]
    mov rcx,[rax+104]                 ; NumberOfTableEntries
    mov rdx,[rax+112]                 ; ConfigurationTable
    mov r8,[rm_hob_list_guid]
    mov r9,[rm_hob_list_guid+8]
.find_hobs:
    test rcx,rcx
    jz .capture
    cmp [rdx],r8
    jne .next_table
    cmp [rdx+8],r9
    jne .next_table
    mov rsi,[rdx+16]
    jmp .capture
.next_table:
    add rdx,24
    dec rcx
    jmp .find_hobs
.capture:
    mov rax,[bs]
    mov rcx,[rax+312]                 ; LocateHandleBuffer
    mov [rsp],rcx
    mov rcx,[rax+152]                 ; HandleProtocol
    mov [rsp+8],rcx
    mov rcx,[rax+72]                  ; FreePool
    mov [rsp+16],rcx
    mov rcx,[rax+320]                 ; LocateProtocol
    mov [rsp+24],rcx
    mov rdi,rsp
    lea rdx,[rm_cc_attribute]
    lea rcx,[rsp+32]
    call guest_rm_ovmf_attribute
    mov [rm_cc_status],rax
    say rm_cc_status_label
    mov rax,[rm_cc_status]
    call hex
    say rm_cc_database_label
    mov eax,[rsp+32]
    call hex
    say rm_cc_value_label
    mov rax,[rm_cc_attribute]
    call hex
    call nl
    leave
    ret

align 8
rm_cc_attribute: dq -1
rm_cc_status: dq -1
rm_hob_list_guid: dd 0x7739f24c
                  dw 0x93d7,0x11d4
                  db 0x9a,0x3a,0x00,0x90,0x27,0x3f,0xc1,0x4d
rm_cc_status_label: db "QFN OVMF guest attribute status=",0
rm_cc_database_label: db " matched=",0
rm_cc_value_label: db " value=",0

%include "build/pma-symbols.inc"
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
    cmp dword [ga102_count],0
    jne .done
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
.failed:
    say pma_failed
    jmp halt

pma_console_line:
    call puts
    jmp nl

pma_ready: db "QFN OpenRM metadata ready after ExitBootServices",13,10,0
pma_checked: db "QFN no-device PMA control PASS peak host bytes=",0
pma_failed: db "QFN PMA FAILED metadata control",13,10,0

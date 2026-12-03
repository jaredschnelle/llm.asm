; rdi points to a discovery record. Return zero only if the live PCI identity,
; memory decode and first BAR0 register are readable. No hardware writes.
ga10x_pair_device_status:
    mov rdx,[rdi+56]                 ; live ECAM
    mov eax,1                        ; missing record or unexpected device
    test rdx,rdx
    jz .done
    cmp dword [rdx],0x220410de
    jne .done
    mov eax,2                        ; memory space disabled or BAR unassigned
    test byte [rdx+4],2
    jz .done
    mov rdx,[rdi+8]
    test rdx,rdx
    jz .done
    mov ecx,[rdx]                    ; NV_PMC_BOOT_0
    mov eax,3                        ; invalid chip ID
    test ecx,ecx
    jz .done
    cmp ecx,-1
    je .done
    xor eax,eax
.done:
    ret

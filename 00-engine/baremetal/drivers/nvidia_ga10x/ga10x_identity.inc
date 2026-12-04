; rdi points to a discovery record. Return zero only if the live PCI identity,
; memory decode and framebuffer geometry are readable. No hardware writes.
%ifndef NV_USABLE_FB_SIZE_IN_MB
%define NV_USABLE_FB_SIZE_IN_MB 0x1183a4
%endif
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
    mov ecx,[rdx+0x100c80]             ; LOCAL_MEMORY_RANGE
    mov eax,[rdx+NV_USABLE_FB_SIZE_IN_MB]
    call ga10x_pair_valid_fb_mb
    test eax,eax
    mov eax,4                         ; unreadable geometry or invalid capacity
    jz .done
    xor eax,eax
.done:
    ret

; The four physical devices selected by this diagnostic are 24 GiB 3090s.
; eax = usable MiB, ecx = range register. Return the same MiB or zero.
ga10x_pair_valid_fb_mb:
    cmp eax,24*1024
    jne .bad
    test ecx,ecx
    jz .bad
    cmp ecx,-1
    je .bad
    shr ecx,16
    cmp ecx,0xbadf                    ; GA102 failed register read
    je .bad
    ret
.bad:
    xor eax,eax
    ret

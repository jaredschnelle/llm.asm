; Native entry links the same four ELF objects as the independent byte oracle.
bits 64
default rel
extern rpc_wire, rpc_validate, radix3_build, gmmu_init, gmmu_map, gmmu_walk
extern fw_sections, vbios_fwsec
global _start
section .text
_start:
    cmp qword [rsp],2
    jne .failed
    mov rdi,[rsp+16]
    xor esi,esi
    xor edx,edx
    mov eax,2                  ; open firmware read-only
    syscall
    test rax,rax
    js .failed
    mov r8,rax
    mov rdi,rax
    xor esi,esi
    mov edx,2
    mov eax,8                  ; lseek to EOF
    syscall
    cmp rax,84277400
    jne .failed
    mov rsi,rax
    xor edi,edi
    mov edx,1                  ; PROT_READ
    mov r10d,2                 ; MAP_PRIVATE
    xor r9d,r9d
    mov eax,9
    syscall
    cmp rax,-4095
    jae .failed
    mov rdi,rax
    mov esi,84277400
    lea rdx,[sections]
    call fw_sections
    test eax,eax
    jz .failed
    cmp qword [sections+8],0x5053000
    jne .failed
    ; Rehearse the device disappearing between ECAM discovery and BAR access.
    lea rdi,[identity_record]
    lea rax,[identity_pci]
    mov [rdi+56],rax
    lea rax,[identity_bar]
    mov [rdi+8],rax
    mov dword [identity_bar],0xb72000a1
    mov dword [identity_bar+0x100c80],0x08018001
    mov dword [identity_bar+0x1183a4],24576
    call ga10x_pair_device_status
    test eax,eax
    jne .failed
    ; The December 3 failure kept a valid chip ID while framebuffer reads failed.
    mov dword [identity_bar+0x100c80],0xbadf1201
    call ga10x_pair_device_status
    cmp eax,4
    jne .failed
    mov dword [identity_bar+0x100c80],0x08018001
    mov dword [identity_bar+0x1183a4],0xbadf5108
    call ga10x_pair_device_status
    cmp eax,4
    jne .failed
    mov dword [identity_bar+0x1183a4],24576
    mov dword [identity_bar],-1
    call ga10x_pair_device_status
    cmp eax,3
    jne .failed
    mov dword [identity_pci+4],0
    call ga10x_pair_device_status
    cmp eax,2
    jne .failed
    mov dword [identity_pci],-1
    call ga10x_pair_device_status
    cmp eax,1
    jne .failed
    call shared_selftest
    test eax,eax
    jnz .failed
    mov eax,1
    mov edi,1
    lea rsi,[message]
    mov edx,msg_len
    syscall
    xor edi,edi
    jmp .exit
.failed:
    mov edi,1
.exit:
    mov eax,60
    syscall
%include "tests/shared.inc"
%include "drivers/nvidia_ga10x/ga10x_identity.inc"
message: db 'PASS native NASM executable: real R610 ELF, wire XOR, Radix3, GMMU, PCI identity and framebuffer guards',10
msg_len equ $-message
section .data
identity_pci: dd 0x220410de,7
section .bss
align 4096
guest_workspace: resb 32*4096
sections: resq 6
identity_record: resb 64
identity_bar: resb 0x1183a8

; Modern virtio 1.x PCI block device, read-only, single polling split queue.
; Queue descriptors, request and destination are all in guest-owned RAM.
%define VB_GROUP_BYTES 506880
%define VB_GROUPS 2565
%define VB_LAYERS 49
%define VB_SECTORS (VB_GROUP_BYTES/512)
%define VB_CAPACITY (1+VB_LAYERS*VB_GROUPS*VB_SECTORS)

; rax = first sector, edx = length in bytes. Requests always target vb_buffer.
vb_read:
    push rbx
    push r12
    mov r12d,edx
    test edx,511
    jnz .failed
    test edx,edx
    jz .failed
    cmp edx,VB_GROUP_BYTES
    ja .failed
    mov ecx,DC_CAPACITY
    mov ebx,edx
    shr ebx,9
    sub ecx,ebx
    cmp rax,rcx
    ja .failed
    mov [vb_request+8],rax
    mov byte [vb_status],0xff
    mov [vb_qdesc+16+8],edx
    movzx ebx,word [vb_avail+2]
    mov eax,ebx
    and eax,7
    lea rdi,[vb_avail]
    mov word [rdi+4+rax*2],0
    mfence
    inc bx
    mov [vb_avail+2],bx
    mfence
    mov rdi,[vb_notify_addr]
    mov word [rdi],0
    mov ecx,30000000
.wait:
    cmp [vb_used+2],bx
    je .complete
    pause
    dec ecx
    jnz .wait
    jmp .failed
.complete:
    lfence
    dec bx
    and ebx,7
    lea rdi,[vb_used]
    cmp dword [rdi+4+rbx*8],0
    jne .failed
    inc r12d
    cmp [rdi+8+rbx*8],r12d
    jne .failed
    cmp byte [vb_status],0
    jne .failed
    lea rax,[vb_buffer]
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r12
    pop rbx
    ret

; esi = layer, edi = global expert-group key.
vb_group:
    cmp esi,VB_LAYERS
    jae .bad
    cmp edi,VB_GROUPS
    jae .bad
    imul eax,esi,VB_GROUPS
    add eax,edi
    imul eax,VB_SECTORS
    inc eax
    mov edx,VB_GROUP_BYTES
    jmp vb_read
.bad:
    xor eax,eax
    ret

vb_init:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12,[vb_ecam]
    mov r13,[vb_record]
    mov r15d,1
    test r12,r12
    jz .fail
    test word [r12+6],0x10
    jz .fail
    ; Enable MMIO and bus mastering, disable legacy INTx. No interrupts requested.
    or word [r12+4],0x406
    movzx ebx,byte [r12+0x34]
    mov ebp,48
.cap:
    and ebx,0xfc
    cmp ebx,0x40
    jb .configured
    cmp byte [r12+rbx],9
    jne .next
    cmp byte [r12+rbx+2],16
    jb .next
    movzx edx,byte [r12+rbx+4]
    cmp edx,6
    jae .next
    mov rdi,[r13+rdx*8+8]
    test rdi,rdi
    jz .next
    mov ecx,[r12+rbx+8]
    add rdi,rcx
    movzx eax,byte [r12+rbx+3]
    cmp eax,1
    jne .notify
    cmp dword [r12+rbx+12],56
    jb .fail
    mov [vb_common],rdi
.notify:
    cmp eax,2
    jne .device
    cmp byte [r12+rbx+2],20
    jb .fail
    mov ecx,[r12+rbx+16]
    mov [vb_multiplier],ecx
    mov ecx,[r12+rbx+12]
    mov [vb_notify_len],ecx
    mov [vb_notify_addr],rdi
.device:
    cmp eax,4
    jne .next
    cmp dword [r12+rbx+12],8
    jb .fail
    mov [vb_device],rdi
.next:
    movzx ebx,byte [r12+rbx+1]
    dec ebp
    jnz .cap
    jmp .fail
.configured:
    mov r15d,2
    mov r14,[vb_common]
    test r14,r14
    jz .fail
    cmp qword [vb_notify_addr],0
    je .fail
    mov rdx,[vb_device]
    test rdx,rdx
    jz .fail
    mov byte [r14+20],0
    mov ecx,1000000
.reset:
    cmp byte [r14+20],0
    je .features
    pause
    loop .reset
    jmp .fail
.features:
    mov byte [r14+20],1
    mov byte [r14+20],3
    mov dword [r14],0
    test dword [r14+4],1<<5          ; VIRTIO_BLK_F_RO
    jz .fail
    mov dword [r14+8],0
    mov dword [r14+12],1<<5
    mov dword [r14],1
    test dword [r14+4],1             ; VIRTIO_F_VERSION_1
    jz .fail
    mov dword [r14+8],1
    mov dword [r14+12],1
    mov byte [r14+20],11
    test byte [r14+20],8
    jz .fail
    cmp dword [rdx],DC_CAPACITY
    jne .fail
    cmp dword [rdx+4],0
    jne .fail
    mov r15d,3
    mov word [r14+22],0
    cmp word [r14+24],8
    jb .fail
    mov word [r14+24],8
    mov word [r14+26],0xffff
    movzx eax,word [r14+30]
    mov ecx,[vb_multiplier]
    imul rax,rcx
    lea rcx,[rax+2]
    mov edx,[vb_notify_len]
    cmp rcx,rdx
    ja .fail
    add [vb_notify_addr],rax
    lea rdi,[vb_qdesc]
    lea rax,[vb_request]
    mov [rdi],rax
    mov dword [rdi+8],16
    mov dword [rdi+12],0x00010001   ; NEXT, descriptor 1
    lea rax,[vb_buffer]
    mov [rdi+16],rax
    mov dword [rdi+28],0x00020003   ; WRITE | NEXT, descriptor 2
    lea rax,[vb_status]
    mov [rdi+32],rax
    mov dword [rdi+40],1
    mov dword [rdi+44],2
    mov word [vb_avail],1          ; no interrupts
    mov [r14+32],rdi
    lea rax,[vb_avail]
    mov [r14+40],rax
    lea rax,[vb_used]
    mov [r14+48],rax
    mfence
    mov word [r14+28],1
    mov byte [r14+20],15
    mov r15d,4
    xor eax,eax
    mov edx,512
    call vb_read
    test rax,rax
    jz .fail
    mov r15d,0x41
    mov rdx,'QFNEXPT1'
    cmp [rax],rdx
    jne .fail
    mov r15d,0x42
    cmp dword [rax+8],1
    jne .fail
    mov r15d,0x43
    cmp dword [rax+12],VB_LAYERS
    jne .fail
    mov r15d,0x44
    cmp dword [rax+16],VB_GROUPS
    jne .fail
    mov r15d,0x45
    cmp dword [rax+20],VB_GROUP_BYTES
    jne .fail
    mov r15d,5
    lea rbp,[vb_checks]
    mov ebx,4
.check:
    mov esi,[rbp]
    mov edi,[rbp+4]
    call vb_group
    test rax,rax
    jz .fail
    mov rsi,rax
    mov ecx,VB_GROUP_BYTES
    call crc32
    cmp eax,[rbp+8]
    jne .fail
    add rbp,12
    dec ebx
    jnz .check
    say vb_pass
    mov r15d,6
    mov edi,1
    call tr_load
    test eax,eax
    jz .fail
    mov edi,47
    call tr_load
    test eax,eax
    jz .fail
    say tr_disk_pass
    xor edi,edi
    call hd_load
    test eax,eax
    jz .fail
    mov edi,159
    call hd_load
    test eax,eax
    jz .fail
    say hd_disk_pass
    xor edi,edi
    call tr_load
    test eax,eax
    jz .fail
    mov edi,248046                   ; fixed CPU-only storage control
    lea rsi,[hc_test_ids+8]
    call dc_inputs
    test eax,eax
    jz .fail
    call dc_input_check
    test eax,eax
    jz .fail
    say dc_disk_pass
    mov eax,1
    jmp .done
.fail:
    show32 vb_failed,r15d
    movzx eax,word [vb_avail+2]
    show32 vb_avail_msg,eax
    movzx eax,word [vb_used+2]
    show32 vb_used_msg,eax
    movzx eax,byte [vb_status]
    show32 vb_status_msg,eax
    show32 vb_len_msg,[vb_used+8]
    show64 vb_header_msg,[vb_buffer]
    show64 vb_header_msg,[vb_buffer+8]
    show64 vb_header_msg,[vb_buffer+16]
    call nl
    say vb_failure_marker
    xor eax,eax
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

vb_pass: db "QFN EXPERT DISK PASS after ExitBootServices: 49 layers, 4 group CRCs",13,10,0
vb_failed: db "QFN expert disk diagnostic stage=",0
vb_failure_marker: db "QFN EXPERT DISK FAILED",13,10,0
vb_avail_msg: db " avail=",0
vb_used_msg: db " used=",0
vb_status_msg: db " status=",0
vb_len_msg: db " bytes=",0
vb_header_msg: db " header=",0
vb_checks:
%include "build/expert_checks.inc"

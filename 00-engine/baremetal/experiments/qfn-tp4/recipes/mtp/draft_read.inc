; Read an aligned slice of a draft disk field into the guest's virtio buffer.
; eax = field LBA, ecx = field bytes, esi = byte offset, edx = logical bytes.
; rax = vb_buffer on success, zero on failure. Consume edx logical bytes from
; the returned buffer using the caller's saved length, before another read.
mtp_read_chunk:
    test esi,511
    jnz .invalid
    test edx,edx
    jz .invalid
    cmp edx,VB_GROUP_BYTES
    ja .invalid
    sub ecx,esi
    jb .invalid
    cmp edx,ecx
    ja .invalid
    shr esi,9
    add eax,esi
    jc .invalid
    add edx,511
    and edx,-512
    jmp vb_read
.invalid:
    xor eax,eax
    ret

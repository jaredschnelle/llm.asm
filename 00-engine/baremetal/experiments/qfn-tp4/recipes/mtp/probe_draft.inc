; Read every field through the native virtio queue after ExitBootServices.
mtp_media_probe:
    push r12
    push r13
    ; The reader must reject unaligned, empty, past-end and oversized requests.
%macro mtp_invalid_read 2
    mov eax,DRAFT_FC_EMBEDDING_W8_LBA
    mov ecx,DRAFT_FC_EMBEDDING_W8_BYTES
    mov esi,%1
    mov edx,%2
    call mtp_read_chunk
    test rax,rax
    jnz .failed
%endmacro
    xor r13d,r13d
    mtp_invalid_read 1,512
    mtp_invalid_read 0,0
    mtp_invalid_read DRAFT_FC_EMBEDDING_W8_BYTES,1
    mtp_invalid_read DRAFT_FC_EMBEDDING_W8_BYTES+512,1
    mtp_invalid_read 0,VB_GROUP_BYTES+1
    lea r12,[mtp_probe_rows]
.check:
    mov eax,[r12]
    mov ecx,[r12+4]
    mov esi,[r12+8]
    mov edx,[r12+12]
    call mtp_read_chunk
    test rax,rax
    jz .failed
    mov rsi,rax
    mov ecx,[r12+12]
    call crc32
    cmp eax,[r12+16]
    jne .failed
    inc r13d
    add r12,20
    cmp r13d,(mtp_probe_end-mtp_probe_rows)/20
    jb .check
    say mtp_read_ok
    mov eax,1
    jmp .done
.failed:
    show32 mtp_read_bad,r13d
    call nl
    xor eax,eax
.done:
    pop r13
    pop r12
    ret
mtp_read_ok: db "QFN MTP MEDIA PASS all logical field bytes after ExitBootServices",13,10,0
mtp_read_bad: db "QFN MTP MEDIA FAILED chunk=",0
mtp_probe_no_gpu: db "QFN MTP media control requires zero physical GPUs",13,10,0
align 4,db 0
mtp_probe_rows:
%include "build/mtp_probe_rows.inc"
mtp_probe_end:

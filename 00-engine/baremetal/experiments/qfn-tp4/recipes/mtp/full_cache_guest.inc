; An entire request uses one stable plane stride on each rank. Seed only the
; committed prefix. Every subsequent opening and continuation updates MD_KV.
mk_update:
    call md_record
    mov eax,[rsi+4]
    mov [mk_capacity],eax
    cmp dword [md_case],0
    je .seed
    cmp dword [md_case],6
    jne .launch
.seed:
    mov eax,r15d
    cmp dword [md_case],0
    je .seed_index
    add eax,4
.seed_index:
    lea rsi,[mk_offsets]
    mov eax,[rsi+rax*4]
    lea rsi,[mk_seeds]
    add rsi,rax
    mov rdi,MD_KV
    imul edx,[mk_capacity],1040
    add edx,16
    call mp_upload
    test eax,eax
    jz .failed
.launch:
    hc_launch mk_code,mk_code_end,MTP_CACHE_UPDATE_REGS,MTP_CACHE_UPDATE_SHARED,10,1,256,0x4d4b01
    mov eax,[mp_rows]
    mov [rbx+13*4],eax
    mov [rdi+0x10],eax
    rec_ptr 0x160,MA_QY
    rec_ptr 0x168,MC_NORM
    rec_ptr 0x170,MC_Q
    rec_ptr 0x178,MD_KV
    mov [rdi+0x180],r15d
    mov eax,[mq_position]
    mov [rdi+0x184],eax
    md_field 12
    mov rax,[rsi]               ; period and first owned position
    mov [rdi+0x188],rax
    mov eax,[rsi+8]
    mov [rdi+0x190],eax
    mov eax,[mk_capacity]
    mov [rdi+0x194],eax
    qs_submit
    mov eax,1
    ret
.failed:
    xor eax,eax
    ret

mk_check:
    mov rdi,0x1100000000
    mov rsi,MD_KV
    mov edx,[md_kv_bytes]
    add edx,16
    call m2_dma_copy
    test eax,eax
    jz .failed
    mfence
    md_field 8
    lea rdi,[vf_buffer]
    mov ecx,[md_kv_bytes]
    shr ecx,3
    repe cmpsq
    jne .failed
    mov ecx,4
    mov eax,0xa5a5a5a5
    repe scasd
    jne .failed
    mov eax,1
    ret
.failed:
    xor eax,eax
    ret

align 128,db 0
mk_code: incbin "build/mtp_cache_update.sass"
mk_code_end:
mk_offsets: incbin "build/mk_offsets.bin"
times -(($-mk_offsets)!=8*4) db 0
mk_seeds: incbin "build/mk_seeds.bin"
%ifdef MS_CPU_SIMULATION
section .data
%endif
mk_capacity: dd 0

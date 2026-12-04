align 8, db 0
%include "build/ple_meta.inc"
ple_reference: incbin "build/ple_expected.bin"
%define PLE_POSITIONS 4
; Input token in eax, return the ordinary or mapped image token.
ple_token:
    cmp eax,1<<30
    jb .done
    mov eax,248056
.done:
    ret

; ebx = position, r15d = 1 to preload or 0 to consume, rdi = BF16 output.
; Use the previous two positions within the EOS-delimited history.
ple_gather:
    push r12
    push r13
    push r14
    cmp ebx,PLE_POSITIONS
    jae .bad
    ; rsi points to the token history supplied by the caller
    mov eax,[rsi+rbx*4]
    call ple_token
    imul rax,[ple_mult]
    mov r12,rax
    mov edx,248044
    mov ecx,248044
    test ebx,ebx
    jz .history
    mov eax,[rsi+rbx*4-4]
    call ple_token
    mov edx,eax
    cmp eax,248044
    je .history
    cmp ebx,2
    jb .history
    mov eax,[rsi+rbx*4-8]
    call ple_token
    mov ecx,eax
.history:
    imul rdx,[ple_mult+8]
    xor r12,rdx                        ; bigram hash, wrapped 64-bit products
    imul rcx,[ple_mult+16]
    mov r13,r12
    xor r13,rcx                        ; trigram hash
    xor r14d,r14d
.head:
    mov rax,r12
    cmp r14d,8
    cmovae rax,r13
    lea rcx,[ple_sizes]
    cqo
    idiv qword [rcx+r14*8]
    test rdx,rdx
    jns .offset
    add rdx,[rcx+r14*8]
.offset:
    lea rcx,[ple_offsets]
    mov rax,[rcx+r14*8]
    add rax,rdx
    xor edx,edx
    mov ecx,2500012
    div rcx
    cmp eax,128
    jae .bad
    lea rcx,[ple_visited]
    bts [rcx],rax
    cmp r15d,2
    jne .opening_table
    push rdi
    call dc_row
    pop rdi
    test rax,rax
    jz .bad
    mov rsi,rax
    jmp .unpack
.opening_table:
    ; Keep rows in private guest memory across ExitBootServices.
    ; Bind each slot to the global row ID so a different history cannot reuse it.
    imul ecx,eax,2500012
    add ecx,edx
    mov r8d,ebx
    shl r8d,4
    add r8d,r14d
    lea r9,[ple_cache_ids]
    imul r10d,r8d,162
    lea rsi,[ple_cache_rows]
    add r10,rsi
    test r15d,r15d
    jz .cached
    mov [r9+r8*4],ecx
    push r10
    push rdx
    lea rcx,[ple_shard_keys]
    mov rax,[rcx+rax*8]
    call ck_lookup
    pop rsi
    pop rcx
    test rax,rax
    jz .bad
    cmp dword [rax+24],1                 ; U8
    jne .bad
    cmp dword [rax+28],2
    jne .bad
    cmp dword [rax+36],162
    jne .bad
    cmp esi,[rax+32]
    jae .bad
    mov rdi,rax
    imul rsi,162
    mov edx,162
    call ck_range
    test rax,rax
    jnz .bad
    jmp .next_head
.cached:
    cmp [r9+r8*4],ecx
    jne .bad
    mov rsi,r10
.unpack:
    movzx eax,word [rsi+160]
    vmovd xmm0,eax
    vcvtph2ps xmm0,xmm0
    mov ecx,160
.dequant:
    movsx eax,byte [rsi]
    inc rsi
    vcvtsi2ss xmm1,xmm0,eax
    vmulss xmm1,xmm1,xmm0
    vmovd eax,xmm1
    ; Round float32 to BF16 nearest-even (all table scales and values finite).
    mov edx,eax
    shr edx,16
    and edx,1
    lea eax,[rax+rdx+0x7fff]
    shr eax,16
    stosw
    dec ecx
    jnz .dequant
.next_head:
    inc r14d
    cmp r14d,16
    jb .head
    mov eax,1
    jmp .done
.bad:
    xor eax,eax
.done:
    pop r14
    pop r13
    pop r12
    ret

qfn_ple_test:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    xor r15d,r15d
    mov eax,1
    cpuid
    bt ecx,29                          ; F16C
    jnc .missing
    xor ebx,ebx
    mov qword [ple_visited],0
    mov qword [ple_visited+8],0
    lea r12,[ple_reference]
    lea r13,[ple_output]
.pos:
    mov rdi,r13
    lea rsi,[hc_test_ids]
    call ple_gather
    test eax,eax
    jz .fail
    mov rsi,r12
    mov rdi,r13
    mov ecx,2560
    repe cmpsw
    jne .mismatch
    add r12,5120
    add r13,5120
    inc ebx
    cmp ebx,PLE_POSITIONS
    jb .pos
    say ple_pass
    mov eax,1
    jmp .done
.mismatch:
    movzx r14d,word [rdi-2]
    movzx ebp,word [rsi-2]
    mov edx,2559
    sub edx,ecx
    show32 ple_col,edx
    show32 ple_got,r14d
    show32 ple_want,ebp
    call nl
.fail:
    show32 ple_failed,ebx
    call nl
    xor eax,eax
    jmp .done
.missing:
    say ple_missing
    xor eax,eax
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

ple_pass: db "QFN LIVE PLE PASS 4 tokens, 64 lookups, 10240 BF16 words",13,10,0
ple_missing: db "QFN PLE requires F16C",13,10,0
ple_col: db "QFN PLE column=",0
ple_got: db " got=",0
ple_want: db " expected=",0
ple_failed: db "QFN PLE FAILED position=",0

ple_prepare_rows:
    push rbx
    push r15
    mov r15d,1
    xor ebx,ebx
.pos:
    lea rsi,[hc_test_ids]
    call ple_gather
    test eax,eax
    jz ck_invalid
    inc ebx
    cmp ebx,PLE_POSITIONS
    jb .pos
    pop r15
    pop rbx
    ret
align 8, db 0
ple_shard_keys:
    dq 0x225df3ded5b9a30d
    dq 0x487a78415d80c450
    dq 0x2a924401dad24a9b
    dq 0x0233258a7ad9c480
    dq 0x5319f4353859516b
    dq 0x6c0149e97102f726
    dq 0xa2e2dd405c971342
    dq 0x19e6dc4a729bd5c8
    dq 0x1620d3443525d613
    dq 0x9e549f193c3e879b
    dq 0x54900d6fa0c2ee28
    dq 0x9ede23baa691d44c
    dq 0x3b3cc77006d0b437
    dq 0x80c491063adb20f2
    dq 0x37daa94812424c49
    dq 0xd9a5b51fdaf96111
    dq 0x56c06a4480409b33
    dq 0x5c8f417b5321abe2
    dq 0x0780f123eccad782
    dq 0xfd1ff73ed0971ff2
    dq 0x849b30b4ec975fe7
    dq 0x48ca56b31a0f5208
    dq 0x3df78f83022a918a
    dq 0xffdd74630a9cccac
    dq 0x7ee7f555a96c6dd2
    dq 0xd39464ed4ce9bbb5
    dq 0xb6c148e8c7d2a095
    dq 0x423629701beb8c17
    dq 0x0f99fec8207cd149
    dq 0x56bbc2f38384b057
    dq 0xae0a572080af299d
    dq 0xb5300c41a7d4adb3
    dq 0x91c92a985f4f4f42
    dq 0x4a840009c75bcbcf
    dq 0x2af42bef96c3df41
    dq 0x5e24dbb972921e7e
    dq 0xccbc254676871128
    dq 0xa100730caae1fc91
    dq 0xd85a429ff4f25bed
    dq 0xc2c67d9798655259
    dq 0xd1dcee96db59bef4
    dq 0xef47f8dfa4da7754
    dq 0x3ec2ca20faceb670
    dq 0x40d43227e3973399
    dq 0xa24cdf62d68265f1
    dq 0x0373d3b5513fcd72
    dq 0x03be190925de346b
    dq 0x9d853846e9e92a96
    dq 0x48e161412bfdc040
    dq 0x98fb8fb453b0c4e6
    dq 0x699bdce1c0f56e49
    dq 0x136f52b52287f2df
    dq 0x67394646540dbd19
    dq 0xcc830aacb91c83d9
    dq 0xce2eb7672d8ae2aa
    dq 0xb6e323cab8e0c7c5
    dq 0xf74c95715eda642b
    dq 0xfa8b9996b5fe1415
    dq 0xe36fa8fc4067c9dc
    dq 0x4ded3637847d185e
    dq 0xee3e638d6e74ed5d
    dq 0x6b81adf0ea0560df
    dq 0xc065ae536adca997
    dq 0x4c1b771fa636f106
    dq 0x885728e0e058bad4
    dq 0x598a1707216ebb41
    dq 0xd42a6a994914aa35
    dq 0x6ce81781a6003dec
    dq 0x073eb4165cba91b4
    dq 0xef1aa1c6b2d0e2f7
    dq 0x4c8bb34bbdba023f
    dq 0x036d0cfb90e533b9
    dq 0x110894019d94b4c2
    dq 0xbbc2e4a4dffb6a57
    dq 0x84d954acd187988b
    dq 0x19bde1b2fe0ecbef
    dq 0x4423ffbbf4b0f482
    dq 0x60faf99ab620a381
    dq 0x0bc9b8faedf4c720
    dq 0x47a74368da00c672
    dq 0x397f8c24a149f6bd
    dq 0x37d928db91f3c171
    dq 0xa6eeb42227552ea8
    dq 0x94bb77de7797bae7
    dq 0x04a0bd0d8fde4054
    dq 0x6eb9a17046932603
    dq 0x29d72412621efe7b
    dq 0x8145598abbfa3a5a
    dq 0x468eac2401a8f59d
    dq 0x8eb3e847e33b7c70
    dq 0xa10857e2d5e4bd5f
    dq 0x8ce1835aa797a02b
    dq 0x72a3f9428c3d16a5
    dq 0x5219c17ef3fa70ef
    dq 0xea94ea2bfaa32d75
    dq 0x9c394cba8830e6c0
    dq 0x791aae3db91d0659
    dq 0xed2f7faefe2a0278
    dq 0x2f0d4ea45aeeb891
    dq 0x90c49685a8f65282
    dq 0xf18175b8b9ced62d
    dq 0x2bd4bb45673413d0
    dq 0x43fb300e803d9ee9
    dq 0x3685d49db6c27f84
    dq 0xcaa560721f30f4ab
    dq 0x7bf4384106725ded
    dq 0x3b583100f0239cf9
    dq 0xb75aae0c18c10a13
    dq 0x050fe55c4efea4da
    dq 0x327b261723af3991
    dq 0x736a8dc93e8fc60e
    dq 0x654c20d422b23125
    dq 0x50065abc29454813
    dq 0x3dfd5dbd62a305b8
    dq 0x9d40d9eef9986345
    dq 0xfb47196e103c95d7
    dq 0xd036739b68cd9f2c
    dq 0x6cce673c278d5f85
    dq 0x7ec113232998b7d6
    dq 0x2e6aa84a9b77f49b
    dq 0x0c3a46b206f37ad6
    dq 0x3b92673849c7c04b
    dq 0x4c46608e1ed81709
    dq 0x32e0596ebb03c19c
    dq 0xed69e0b40b8e8564
    dq 0x70e49fdf9c855304
    dq 0xd3577d39b7e3837a
    dq 0x8c526fa3fe265917

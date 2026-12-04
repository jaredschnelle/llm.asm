"""Retain the opening tokens' quantized rows using the firmware checkpoint reader."""
import hashlib


def install(src, fw, edit):
    loader = (src/"loader.asm").read_text()
    (fw/"loader.asm").write_text(edit(loader, "    call qfn_load_expert_groups",
                                     "    call qfn_load_expert_groups\n    call ple_prepare_rows"))
    state = (src/"state.inc").read_text()
    (fw/"state.inc").write_text(state + """
reserve_align 16
ple_cache_ids: resd 4*16
ple_cache_rows: resb 4*16*162
""")
    asm = (src/"qfn_opening_ple.inc").read_text()
    asm = asm[asm.index("align 8, db 0"):]
    asm = edit(asm, "; ebx = position, r15 = table base, rdi = 5120-byte BF16 output.",
               "; ebx = position, r15d = 1 to preload or 0 to consume, rdi = BF16 output.")
    a, b = asm.index("    lea rcx,[ple_shards]"), asm.index("    movzx eax,word [rsi+160]")
    asm = asm[:a]+"""    ; Keep rows in private guest memory across ExitBootServices.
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
"""+asm[b:]
    asm = edit(asm, "    inc r14d", ".next_head:\n    inc r14d")
    a, b = asm.index("    xor ebx,ebx\n    lea rsi,[pci_list]"), asm.index("    mov eax,1\n    cpuid")
    asm = asm[:a]+"    xor r15d,r15d\n"+asm[b:]
    asm = edit(asm, "QFN PLE requires 64 GiB RAM BAR and F16C", "QFN PLE requires F16C")
    asm = edit(asm, "    ; rsi points", "    cmp ebx,PLE_POSITIONS\n    jae .bad\n    ; rsi points")
    asm += """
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
"""
    for shard in range(128):
        name = f"model.language_model.layers.1.ple.ple_embedding.ngram_q8.shard_{shard}"
        key = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8],"little")
        asm += f"    dq 0x{key:016x}\n"
    (fw/"qfn_opening_ple.inc").write_text(asm)

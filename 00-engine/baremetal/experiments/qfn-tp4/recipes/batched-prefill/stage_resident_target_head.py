"""Bind the inherited one- and four-row target head paths to each rank's pool."""
import re



def install(fw, driver, write, once):
    for path, entry, rows in ((driver/"ga10x_output_head.inc", "hd_head", 4),
                              (driver/"ga10x_continuation_ops.inc", "ct_head", 1),
                              (fw/"target_head_guest.inc", "th_head", 4)):
        prefix, body = path.read_text().split(entry+":\n", 1)
        body = once(body, "    qs_upload HC_W,[hd_mixer],6894080\n", "")
        start = body.index("    xor r14d,r14d\n.tile:")
        end = body.index("    jb .tile\n", start) + len("    jb .tile\n")
        loop = body[start:end]
        if loop.count("    call hd_load\n") != 1 or f"mov dword [rdi+0x194],{rows}\n" not in loop:
            raise ValueError(f"Unexpected target vocabulary loop in {entry}")
        body = body[:start]+f"    mov edx,{rows}\n    call ht_project\n    test eax,eax\n    jz .failed\n"+body[end:]
        transfer = ("    imul eax,r13d,HD_ROWS*4\n    lea rsi,[hd_maps]\n    add rsi,rax\n"
                    "    mov rdi,HD_MAP\n    mov edx,HD_ROWS*4\n    call red_upload\n"
                    "    test eax,eax\n    jz .failed\n")
        body = once(body, transfer, "")
        body = once(body, "    rec_ptr 0x178,HD_MAP",
                    "    lea rax,[ht_bound]\n    mov rax,[rax+r13*8]\n"
                    "    add rax,HT_MAP\n    mov [rdi+0x178],rax")
        write(path, prefix+entry+":\n"+body)

    # The same mixer kernels serve ordinary layers and the target head. Only
    # the final entry uses the head pool, while ordinary entries select HC_W.
    for name, filename in (("hc", "ga10x_hc_input.inc"), ("dc", "ga10x_feedback_dn.inc")):
        path = driver/filename
        source = path.read_text()
        start = source.index(name+"_hc_mixer:" if name=="dc" else "hc_decode_mixer:")
        end = source.index("    ret\n", start)+len("    ret\n")
        mixer = source[start:end]
        mixer = once(mixer, "    push r13\n    mov r13,HC_INJ",
                     "    push r14\n    mov r14,HC_W\n    push r13\n    mov r13,HC_INJ")
        mixer = once(mixer, "    push r13\n    xor r13d,r13d",
                     "    push r14\n    lea rax,[ht_bound]\n    mov r14,[rax+r13*8]\n"
                     "    test r14,r14\n    jnz .bound\n    xor eax,eax\n    pop r14\n    ret\n"
                     ".bound:\n    add r14,HT_MIXER\n    push r13\n    xor r13d,r13d")
        mixer, changes = re.subn(r"    rec_ptr (0x[0-9a-f]+),HC_W(\+\d+)?\n",
            lambda m: f"    lea rax,[r14{m[2] or ''}]\n    mov [rdi+{m[1]}],rax\n", mixer)
        if changes != 5:
            raise ValueError(f"Unexpected mixer weight ABI in {filename}")
        mixer = once(mixer, "    pop r13\n    ret", "    pop r13\n    pop r14\n    ret")
        write(path, source[:start]+mixer+source[end:])

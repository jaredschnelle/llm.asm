; Bind an isolated, two-page BAR1 address space on the target at the end of
; the guest test. The saved firmware binding is restored after each direction.
%define PEER_BAR_OFF 0x400000
%define PEER_BIND_VREG 0xb80f40
%define PEER_STATUS_VREG 0xb80f50
%ifdef PEER_FB_TABLES
%define PEER_TABLES_VA 0x3001000000

; Allocate eight private framebuffer pages from this guest driver's rank
; allocator. The local copy engine gets a VA for uploading table bytes.
peer_alloc_fb_tables:
    push rbx
    mov rbx,[GPU_FIELD(m2_vram_cur)]
    add rbx,4095
    jc .bad
    and rbx,-4096
    mov rax,rbx
    add rax,8*4096
    jc .bad
    cmp rax,[GPU_FIELD(m2_vram_limit)]
    ja .bad
    ; Reserve before mapping. If a map fails partway, this boot aborts the
    ; diagnostic and the allocator cannot hand the same backing pages out.
    mov [GPU_FIELD(m2_vram_cur)],rax
    mov rdi,PEER_TABLES_VA
    mov rsi,rbx
    mov edx,8
    xor ecx,ecx
    xor r8d,r8d
    call m2_map_pages_4k
    test eax,eax
    jz .bad
    call m2_tlb_invalidate
    mov rdx,[GPU_FIELD(gpu_bar0)]
    test dword [rdx+0xb830b0],0x80000000
    jnz .bad
    mov rax,rbx
    pop rbx
    ret
.bad:
    xor eax,eax
    pop rbx
    ret
%endif

; eax = requested BAR1 instance block. Verify the VREG alias and wait for the
; pending and outstanding flags to clear, as in kbusBar1InstBlkBind_TU102.
peer_bind:
    mov rdx,[GPU_FIELD(gpu_bar0)]
    mov [peer_bind_want],eax
    mov [rdx+PEER_BIND_VREG],eax
    mfence
    mov ecx,1000000
.wait:
    mov r8d,[rdx+PEER_STATUS_VREG]
    test r8d,3
    jz .readback
    pause
    loop .wait
.failed:
    mov ecx,[rdx+PEER_BIND_VREG]
    mov [peer_bind_got],ecx
    mov ecx,[rdx+PEER_STATUS_VREG]
    mov [peer_bind_status],ecx
    show32 peer_want,[peer_bind_want]
    show32 peer_got,[peer_bind_got]
    show32 peer_status,[peer_bind_status]
    call nl
    xor eax,eax
    ret
.readback:
    cmp eax,[rdx+PEER_BIND_VREG]
    jne .failed
    mov eax,1
    ret

; Publish only PEER_BYTES of test storage, rounded up to two device pages.
; r13 = framebuffer physical address of the current target's scratch pages.
peer_export:
    push r12
    gpu_addr rdi,peer_bar_ctx
    gpu_addr rax,peer_bar_tables
    mov [rdi],rax
%ifdef PEER_FB_TABLES
    call peer_alloc_fb_tables
    test rax,rax
    jz .done
    gpu_addr rdi,peer_bar_ctx
%endif
    mov [rdi+8],rax
    mov qword [rdi+16],8
%ifdef PEER_FB_TABLES
    mov qword [rdi+32],1            ; child tables reside in the owner's VRAM
%else
    mov qword [rdi+32],2
%endif
    mov qword [rdi+40],1
    call gmmu_init
    test eax,eax
    jz .done
    xor r12d,r12d
.page:
    gpu_addr rdi,peer_bar_ctx
    lea rsi,[r12+PEER_BAR_OFF]
    lea rdx,[r13+r12]
    mov ecx,12
    xor r8d,r8d                     ; target-owned framebuffer
    mov r9d,1                       ; volatile device mapping
    call gmmu_map
    test eax,eax
    jz .done
    add r12d,4096
    cmp r12d,8192
    jb .page
%ifdef PEER_FB_TABLES
    ; The dynamic mapping will use child tables from the allocated arena.
    ; Leave the live BAR1 root and binding untouched here.
    cmp qword [GPU_FIELD(peer_bar_ctx+24)],5
    jne .failed
    mov rdi,PEER_TABLES_VA
    gpu_addr rsi,peer_bar_tables
    mov edx,5*4096
    call red_upload
    test eax,eax
    jz .failed
    mov rdi,PEER_TABLES_VA
    gpu_addr rsi,peer_bar_tables
    mov edx,5*4096
    call dn_check_words
    test eax,eax
    jz .failed
%else
    gpu_addr rdi,peer_bar_inst
    xor eax,eax
    mov ecx,4096/8
    rep stosq
    gpu_addr rdi,peer_bar_inst
    gpu_addr rax,peer_bar_tables
    or rax,0xc06                    ; sys-coherent, volatile, v2 tables, 64K big pages
    mov [rdi+0x200],rax
    mov qword [rdi+0x208],PEER_BAR_OFF+8191
    sfence
%endif
%ifdef PEER_OWNER_LAYOUT
    ; Compare two independent VA spaces before installing any BAR binding.
    ; The compute engine already verified the contents through PEER_LOCAL.
    xor r12d,r12d
.check_page:
    gpu_addr rdi,m2_gmmu_ctx
    mov rsi,PEER_LOCAL
    add rsi,r12
    lea rdx,[rel peer_walk_result]
    call gmmu_walk
    test eax,eax
    jz .failed
    lea rax,[r13+r12]
    cmp [rel peer_walk_result],rax
    jne .failed
    cmp qword [rel peer_walk_result+8],0
    jne .failed
    cmp qword [rel peer_walk_result+16],0x200000
    jne .failed
    gpu_addr rdi,peer_bar_ctx
    lea rsi,[r12+PEER_BAR_OFF]
    lea rdx,[rel peer_walk_result]
    call gmmu_walk
    test eax,eax
    jz .failed
    lea rax,[r13+r12]
    cmp [rel peer_walk_result],rax
    jne .failed
    cmp qword [rel peer_walk_result+8],0
    jne .failed
    cmp qword [rel peer_walk_result+16],4096
    jne .failed
    add r12d,4096
    cmp r12d,8192
    jb .check_page
    mov r12d,PEER_BAR_OFF-4096
.guard:
    gpu_addr rdi,peer_bar_ctx
    mov esi,r12d
    lea rdx,[rel peer_walk_result]
    call gmmu_walk
    test eax,eax
    jnz .failed
    cmp r12d,PEER_BAR_OFF+8192
    je .layout_ok
    mov r12d,PEER_BAR_OFF+8192
    jmp .guard
.layout_ok:
    mov eax,1
    jmp .done
%else
    mov rdx,[GPU_FIELD(gpu_bar0)]
    mov eax,[rdx+0x1704]
    cmp eax,-1
    je .failed
    cmp eax,[rdx+PEER_BIND_VREG]
    jne .failed
    mov [GPU_FIELD(peer_original_bind)],eax
    mov byte [GPU_FIELD(peer_restore_needed)],1
    mov rax,rdi
    shr rax,12
    cmp rax,0xfffffff
    ja .failed
    or eax,0xa0000000               ; virtual BAR1, coherent sysmem instance
    call peer_bind
    test eax,eax
    jz .done
    say peer_bound
    mov eax,1
%endif
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r12
    ret
peer_bound: db " private test window bound",13,10,0
peer_restored: db "QFN PEER original BAR1 binding restored",13,10,0
peer_restore_fail: db "QFN PEER BAR1 restore FAILED",13,10,0
peer_want: db "QFN PEER bind wanted=",0
peer_got: db " readback=",0
peer_status: db " status=",0
align 4, db 0
peer_bind_want: dd 0
peer_bind_got: dd 0
peer_bind_status: dd 0
%ifdef PEER_OWNER_LAYOUT
align 8, db 0
peer_walk_result: times 3 dq 0
%endif

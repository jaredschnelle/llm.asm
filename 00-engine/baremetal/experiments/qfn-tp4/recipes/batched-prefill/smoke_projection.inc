; Stock 64-row GEMM launch geometry. The large input-projection kernel
; has its own executable VRAM range between the expert code and PLE weights.
%define VF_WIDE_VA (M2_VA_SMOKE_VRAM+0x15f00000)
%macro vf_wide_launch 0
    gpu_addr rbx,m2_qmd_buf+0x800
    lea rdi,[rbx+0x100]
    xor eax,eax
    mov ecx,0x300/8
    rep stosq
    mov rdi,rbx
    mov rsi,VF_WIDE_VA
    mov edx,vf_wide_end-vf_wide
    mov rcx,RED_CBUF
    lea r10,[rbx+0x100]
    mov r8d,255
    mov r9d,(1024+4224+36048+127) & ~127
    call m2_fill_qmd_base
    rec_launch_shape 48,1,256
    mov r12d,0x425006
    mov [hc_step_no],r12d
%endmacro

; One CTA reduces 256 elements. Stock uses three K partitions for both
; the 4096-row attention input projection and the PLE value projection.
; Arguments: destination, output channels, tokens per tile, remaining tiles, launch tag.
%macro vf_split_reduce 5
    hc_launch bp_reduce,bp_reduce_end,BP_REDUCE_REGS,BP_REDUCE_SHARED,%3*%4,1,256,%5
    rec_ptr 0x160,BG_SCRATCH
    mov dword [rdi+0x168],3
    mov dword [rdi+0x16c],%4
    mov dword [rdi+0x170],0
    mov dword [rdi+0x174],%2/256
    mov dword [rdi+0x178],256
    mov dword [rdi+0x17c],%3
    mov dword [rdi+0x180],%2
    mov dword [rdi+0x184],64
    rec_ptr 0x188,%1
    mov dword [rdi+0x190],%2
    mov byte [rdi+0x195],1
    mov dword [rdi+0x198],8
    qs_submit
%endmacro

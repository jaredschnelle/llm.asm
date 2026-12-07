%ifndef GA10X_PM_CLOCK_INCLUDED
%define GA10X_PM_CLOCK_INCLUDED
; Return the elapsed TSC cycles in RAX and the matching ACPI PM ticks in
; EDX. A missing ACPI timer gives zero for both values.
edge_clock_sample:
    mov dx,[timer_port]
    test dx,dx
    jz .bad
    in eax,dx
    mov r9d,eax
    call edge_tsc
    mov r10,rax
    mov dx,[timer_port]
.wait:
    in eax,dx
    sub eax,r9d
    and eax,0xffffff
    cmp eax,178978                      ; 50 ms at 3.579545 MHz
    jb .wait
    mov r9d,eax
    call edge_tsc
    sub rax,r10
    mov edx,r9d
    ret
.bad:
    xor eax,eax
    xor edx,edx
    ret
%endif

.section .multiboot,"a"
.align 4
.long 0x1badb002, 0, -(0x1badb002)
.section .text
.global _start
_start:
    cli
    cld
    mov $stack_end,%esp
    push %ebx
    push %eax
    call receiver
1:  hlt
    jmp 1b
.section .bss
.balign 16
    .skip 16384
stack_end:
.section .note.GNU-stack,"",@progbits

/* The inference PE places the read-only module at the end of .text. A
 * relocation page and the PE's first data word precede writable data. */
SECTIONS {
    . = 0;
    .guest_text : { *(.text .text.*) *(.rodata .rodata.*) }
    . = ALIGN(4096) + 4096 + 64;
    .guest_data : { pma_data_start = .; *(.data .data.*) *(.bss .bss.*) *(COMMON) BYTE(0) }
    /DISCARD/ : { *(.eh_frame*) *(.comment) *(.note*) }
}

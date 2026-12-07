/* The inference PE places the read-only module at the end of .text. A
 * relocation page and the PE's first data word precede writable data. */
SECTIONS {
    . = 0;
    .guest_text : { *(.text .text.*) *(.rodata .rodata.*) }
    . = ALIGN(4096) + 4096 + 64;
    .guest_data : { pma_data_start = .; *(.data .data.*) *(.bss .bss.*) *(COMMON) BYTE(0) }
    /* Only the two guest sections are embedded in the PE. Keep ELF linker
     * metadata out of the padding used for its native relocation page. */
    .dynsym : { *(.dynsym) }
    .dynstr : { *(.dynstr) }
    .hash : { *(.hash) }
    .gnu.hash : { *(.gnu.hash) }
    .rela.dyn : { *(.rela.*) }
    .dynamic : { *(.dynamic) }
    ASSERT(pma_data_start == ALIGN(SIZEOF(.guest_text), 4096) + 4096 + 64,
           "Guest data must follow the native PE relocation page")
    /DISCARD/ : { *(.eh_frame*) *(.comment) *(.note*) }
}

ENTRY(_start)
PHDRS { text PT_LOAD FLAGS(5); data PT_LOAD FLAGS(6); }
SECTIONS {
  . = 0x100000;
  .text : { KEEP(*(.multiboot)) *(.text*) *(.rodata*) } :text
  . = ALIGN(4096);
  .data : { *(.data*) } :data
  .bss : { *(.bss*) *(COMMON) } :data
  ASSERT(. < 0x200000, "receiver exceeds its identity mapping")
  /DISCARD/ : { *(.eh_frame*) *(.comment*) *(.note*) }
}

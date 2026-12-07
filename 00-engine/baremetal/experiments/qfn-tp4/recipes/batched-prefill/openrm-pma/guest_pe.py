"""Translate the linked module's internal data pointers into native EFI PE relocations."""
from collections import defaultdict
import re


def relative_pointers(report, text_bytes, data_start, data_bytes):
    if "There are no relocations in this file." == report.strip():
        return []
    lines = [line.strip() for line in report.splitlines() if line.strip()]
    if not lines:
        raise ValueError("Missing guest ELF relocation report")
    header = re.fullmatch(r"Relocation section '\.rela\.dyn' at offset 0x[0-9a-f]+ contains ([0-9]+) entr(?:y|ies):", lines[0])
    if not header or len(lines) != 2 + int(header[1]) or not lines[1].startswith("Offset"):
        raise ValueError("Unexpected relocation sections in guest module")
    pairs = {}
    for line in lines[2:]:
        fields = line.split()
        if len(fields) != 4 or fields[2] != "R_X86_64_RELATIVE" or int(fields[1],16) != 8:
            raise ValueError(f"Unsupported guest relocation {line}")
        slot, target = int(fields[0],16), int(fields[3],16)
        if slot % 8 or not data_start <= slot <= data_start+data_bytes-8 or slot in pairs:
            raise ValueError(f"Invalid guest data pointer slot {slot:#x}")
        if not (0 <= target < text_bytes or data_start <= target < data_start+data_bytes):
            raise ValueError(f"Pointer target outside the embedded guest module {target:#x}")
        pairs[slot] = target
    return sorted(pairs.items())


def pe_include(pairs, data_start, data_bytes):
    # The inference PE places its existing entry-point relocation at data_page+0
    # and the embedded writable section at data_page+64. Use one PE block per page.
    pages = defaultdict(list)
    pages[0].append(0)
    data = ["%macro pma_pe_data 0"]
    cursor = 0
    for slot,target in pairs:
        offset = slot-data_start
        page, low = divmod(offset+64,4096)
        pages[page].append(low)
        if cursor < offset:
            data.append(f'    incbin "build/pma-data.bin",{cursor},{offset-cursor}')
        data.append(f"    dq PREFERRED_BASE+pma_text+{target}")
        cursor = offset+8
    if cursor < data_bytes:
        data.append(f'    incbin "build/pma-data.bin",{cursor},{data_bytes-cursor}')
    data.append("%endmacro")

    blocks = ["%macro pma_pe_relocations 0"]
    for page, entries in sorted(pages.items()):
        words = [0xa000+entry for entry in entries]
        if len(words)%2:
            words.append(0)             # IMAGE_REL_BASED_ABSOLUTE block padding
        blocks.append(f"    dd data_page+{page*4096},{8+2*len(words)}")
        blocks.append("    dw "+",".join(map(hex,words)))
    blocks += ["%endmacro", ""]
    return "\n".join(data+blocks)

/* Inspect the guest's checksummed firmware tables before ExitBootServices.
 * Without _BIF or _BIX in any definition block, OpenRM's ACPI namespace
 * walk cannot find a rechargeable battery. Anything requiring AML execution
 * is left unresolved. The loader does not install AML tables after discovery. */
#include "nv.h"

enum { header_bytes = 36 };
static NvU32 definition_blocks, dsdt_count;
static NvBool needs_interpreter;

void guest_rm_begin_acpi(void)
{
    definition_blocks = dsdt_count = 0;
    needs_interpreter = NV_FALSE;
}

static NvBool signature(const NvU8 *p, const char *name)
{
    return p[0] == name[0] && p[1] == name[1] &&
           p[2] == name[2] && p[3] == name[3];
}

void guest_rm_inspect_sdt(const NvU8 *table)
{
    NvU32 size;
    const NvBool dsdt = signature(table, "DSDT");
    if (!dsdt && !signature(table, "SSDT") && !signature(table, "PSDT") &&
        !signature(table, "OSDT"))
        return;

    __builtin_memcpy(&size, table + 4, sizeof(size));
    ++definition_blocks;
    dsdt_count += dsdt;
    for (NvU32 i = header_bytes; i < size; ++i)
    {
        /* A possible Load or LoadTable can introduce another definition
         * block. A match inside literal data also requires evaluation. */
        if ((size - i >= 2 && table[i] == 0x5b &&
             (table[i + 1] == 0x1f || table[i + 1] == 0x20)) ||
            (size - i >= 4 && (signature(table + i, "_BIF") ||
                               signature(table + i, "_BIX"))))
        {
            needs_interpreter = NV_TRUE;
            return;
        }
    }
}

NvU32 guest_rm_battery_checked_blocks(void)
{
    return dsdt_count == 1 && !needs_interpreter ? definition_blocks : 0;
}

NvBool NV_API_CALL nv_acpi_is_battery_present(void)
{
    /* This Boolean OS ABI cannot report an unavailable namespace query. */
    if (!guest_rm_battery_checked_blocks())
        __builtin_trap();
    return NV_FALSE;
}

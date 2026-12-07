/* The firmware supplies the SMBIOS system enclosure type before it exits.
 * Match the stock OS callback for a missing enclosure or a locked chassis. */
#include "nv.h"

static NvU8 enclosure_type;

void guest_rm_set_chassis(NvU32 type)
{
    enclosure_type = (NvU8)(type & 0x7f);
}

NvBool NV_API_CALL nv_is_chassis_notebook(void)
{
    return enclosure_type == 9 || enclosure_type == 10;
}

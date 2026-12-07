/* These are the first three dynamic children in the stock OBJSYS constructor.
 * Their constructors do not need a physical device or a live global system.
 * Use an ordinary NVOC parent for the no-device control. */
#include "nvoc/object.h"
#include "core/hal_mgr.h"
#include "platform/platform.h"
#include "virtualization/hypervisor/hypervisor.h"
#include "nvacpitypes.h"
#include "platform/nbsi/nbsi_read.h"

static int initialized_children(OBJHALMGR *hal, OBJPFM *platform)
{
    for (NvU32 i = 0; i < HAL_IMPL_MAXIMUM; ++i)
        if (hal->pHalList[i] != NULL)
            return 0;

    const NBSI_OBJ *nbsi = &platform->nbsi;
    if (nbsi->curMaxNbsiOSes != 1)
        return 0;
    for (NvU32 i = 0; i < MAX_NBSI_OS; ++i)
        if (nbsi->nbsiOSstrLen[i] || nbsi->nbsiOSstr[i][0] ||
            nbsi->nbsiOSstrHash[i] != FNV1_32_INIT)
            return 0;
    for (NvU32 i = 0; i < NV_MAX_DEVICES; ++i)
        if (nbsi->availDirLoc[i] != NBSI_TBL_SOURCE_ALL ||
            nbsi->pTblCache[i] || nbsi->nbsiDrvrTable[i] || nbsi->regOverrideList[i])
            return 0;
    return 1;
}

int guest_system_children_control(void)
{
    Object *parent = NULL;
    Dynamic *manager = NULL;
    Dynamic *platform = NULL;
    Dynamic *hypervisor = NULL;
    int ok = 0;

    if (objCreate(&parent, (Object *)NULL, Object) != NV_OK ||
        objCreateDynamic(&manager, parent, classInfo(OBJHALMGR)) != NV_OK ||
        objCreateDynamic(&platform, parent, classInfo(OBJPFM)) != NV_OK ||
        objCreateDynamic(&hypervisor, parent, classInfo(OBJHYPERVISOR)) != NV_OK)
        goto release;
    OBJHALMGR *hal = dynamicCast(manager, OBJHALMGR);
    OBJPFM *pfm = dynamicCast(platform, OBJPFM);
    OBJHYPERVISOR *hyp = dynamicCast(hypervisor, OBJHYPERVISOR);
    Object *first = dynamicCast(manager, Object);
    Object *second = dynamicCast(platform, Object);
    Object *third = dynamicCast(hypervisor, Object);
    if (!hal || !pfm || !hyp || !first || !second || !third ||
        !initialized_children(hal, pfm) || hyp->bDetected || hyp->type != OS_HYPERVISOR_UNKNOWN ||
        objGetDirectParent(first) != parent || objGetDirectParent(second) != parent ||
        objGetDirectParent(third) != parent || objGetChild(parent) != third ||
        objGetSibling(third) != second || objGetSibling(second) != first)
        goto release;
    objDelete(hypervisor);
    hypervisor = NULL;
    if (objGetChild(parent) != second)
        goto release;
    objDelete(platform);
    platform = NULL;
    ok = objGetChild(parent) == first && objGetSibling(first) == NULL;

release:
    if (hypervisor) objDelete(hypervisor);
    if (platform) objDelete(platform);
    if (manager) objDelete(manager);
    if (parent) {
        ok = ok && objGetChild(parent) == NULL;
        objDelete(parent);
    }
    return ok;
}

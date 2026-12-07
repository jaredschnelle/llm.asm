/* Exercise OpenRM's actual metadata objects using the guest allocator. */
#include "nvoc/object.h"
#include "nvoc/runtime.h"
#include "utils/nvassert.h"

extern __attribute__((noreturn)) void probe_stop(const char *text);

extern int guest_test_full_arena(int (*check)(void));
static NvBool expecting_allocation_failure;
static unsigned allocation_checks;

/* These callbacks serve the no-device object lifecycle control. Any diagnostic
 * outside its deliberate allocation failure is a failed control. */
void nvCheckFailedNoLog(NvU32 level NV_ASSERT_FAILED_FUNC_COMMA_TYPE)
{
    if (!expecting_allocation_failure)
        probe_stop("Unexpected NVOC object check");
    ++allocation_checks;
}

int NV_API_CALL nv_printf(NvU32 level, const char *format, ...)
{
    probe_stop(format);
}

static int check_exhaustion(void)
{
    Object *unallocated = NULL;
    allocation_checks = 0;
    expecting_allocation_failure = NV_TRUE;
    NV_STATUS status = objCreate(&unallocated, (Object *)NULL, Object);
    expecting_allocation_failure = NV_FALSE;
    return status == NV_ERR_NO_MEMORY && !unallocated && allocation_checks == 1;
}

int guest_object_control(void)
{
    Object *root = NULL;
    Object *left = NULL;
    Dynamic *created = NULL;
    Object *right = NULL;
    int passed = 0;

    if (!guest_test_full_arena(check_exhaustion))
        return 0;

    if (objCreate(&root, (Object *)NULL, Object) != NV_OK ||
        objCreate(&left, root, Object) != NV_OK ||
        objCreateDynamic(&created, root, classInfo(Object)) != NV_OK)
        goto out;

    right = dynamicCast(created, Object);
    if (!right || objGetClassId(left) != classId(Object) ||
        dynamicCast(left, Object) != left ||
        objGetDirectParent(left) != root || objGetDirectParent(right) != root ||
        objGetChild(root) != right || objGetSibling(right) != left)
        goto out;

    /* Deleting one child must remove it from its parent's sibling list. */
    objDelete(right);
    created = NULL;
    passed = objGetChild(root) == left && objGetSibling(left) == NULL;

out:
    if (created) objDelete(created);
    if (left) objDelete(left);
    if (root)
    {
        passed = passed && objGetChild(root) == NULL;
        objDelete(root);
    }
    return passed;
}

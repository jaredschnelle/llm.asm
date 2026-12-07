/* x86-64 NVPort lock storage lives in guest-owned CPU memory. */
#include <stddef.h>
#include "os-interface.h"

extern void *probe_alloc(NvLength bytes);
extern void probe_free(void *pointer);

#define X86_IF (1ULL << 9)

NV_STATUS NV_API_CALL os_alloc_spinlock(void **handle)
{
    if (handle == NULL)
        return NV_ERR_INVALID_ARGUMENT;
    NvU32 *locked = probe_alloc(sizeof(*locked));
    *handle = locked;
    if (locked == NULL)
        return NV_ERR_NO_MEMORY;
    *locked = 0;
    return NV_OK;
}

void NV_API_CALL os_free_spinlock(void *handle)
{
    probe_free(handle);
}

NvU64 NV_API_CALL os_acquire_spinlock(void *handle)
{
    NvU32 *locked = handle;
    NvU64 flags;
    __asm__ volatile("pushfq; popq %0; cli" : "=r"(flags) :: "cc", "memory");
    while (__atomic_exchange_n(locked, 1, __ATOMIC_ACQUIRE))
        while (__atomic_load_n(locked, __ATOMIC_RELAXED))
            __asm__ volatile("pause");
    return flags & X86_IF;
}

void NV_API_CALL os_release_spinlock(void *handle, NvU64 saved)
{
    __atomic_store_n((NvU32 *)handle, 0, __ATOMIC_RELEASE);
    if (saved & X86_IF)
        __asm__ volatile("sti" ::: "memory");
}

static NvU64 irq_state(void)
{
    NvU64 flags;
    __asm__ volatile("pushfq; popq %0" : "=r"(flags) :: "memory");
    return flags & X86_IF;
}

/* Allocate both locks before changing IF so the EFI control can safely use
 * boot services. The post-exit control always enters and leaves with IF=0. */
int check_nested_spinlocks(int interrupts_enabled)
{
    void *outer = NULL, *inner = NULL;
    NvU64 entry = irq_state();
    if (!!entry != interrupts_enabled || os_alloc_spinlock(&outer) != NV_OK)
        return 0;
    if (os_alloc_spinlock(&inner) != NV_OK) {
        os_free_spinlock(outer);
        return 0;
    }
    NvU64 outer_state = os_acquire_spinlock(outer);
    int ok = outer_state == entry && irq_state() == 0;
    NvU64 inner_state = os_acquire_spinlock(inner);
    ok &= inner_state == 0 && irq_state() == 0;
    os_release_spinlock(inner, inner_state);
    ok &= irq_state() == 0;
    os_release_spinlock(outer, outer_state);
    ok &= irq_state() == entry;
    os_free_spinlock(inner);
    os_free_spinlock(outer);
    return ok;
}

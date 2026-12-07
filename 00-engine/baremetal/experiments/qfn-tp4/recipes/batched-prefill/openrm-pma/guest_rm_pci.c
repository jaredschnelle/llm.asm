/* PCI configuration services for the GPUs assigned to this UEFI guest.
 * The loader records each GPU's ECAM page before ExitBootServices and keeps
 * that page mapped uncached. Device records live for the lifetime of RM. */
#include "nv.h"
#include "os-interface.h"
#include <stddef.h>

enum { max_ranks = 4, config_bytes = 4096 };

/* Layout shared with scan_pci and read_bar_resources in the inference loader. */
typedef struct {
    NvU8 devfn, bus;
    NvU16 domain;
    NvU32 id;
    NvU64 bars[6], config;
} GuestPciRecord;

typedef struct {
    NvU64 header, bytes[6], unused;
} GuestBarSizes;

_Static_assert(sizeof(GuestPciRecord) == 64 && offsetof(GuestPciRecord, config) == 56,
               "Firmware PCI record layout changed");
_Static_assert(sizeof(GuestBarSizes) == 64, "Firmware BAR size record layout changed");

static struct {
    const GuestPciRecord *record;
    nv_state_t device;
    nvidia_stack_t stack;
} ranks[max_ranks];
static NvU32 rank_count;
static NvU32 event_lock_count;

/* The boot CPU owns probe and teardown. Later per-device RM calls can use
 * the same aligned NVIDIA stack while each registered device remains live. */
void guest_rm_release_event_locks(void)
{
    while (event_lock_count) {
        NvU32 i = --event_lock_count;
        rm_destroy_event_locks(&ranks[i].stack, &ranks[i].device);
        ranks[i].device.event_spinlock = NULL;
    }
}

NV_STATUS guest_rm_init_event_locks(void)
{
    if (!rank_count || event_lock_count)
        return NV_ERR_INVALID_STATE;

    for (NvU32 i = 0; i < rank_count; ++i) {
        nv_state_t *device = &ranks[i].device;
        nvidia_stack_t *stack = &ranks[i].stack;
        stack->size = sizeof(stack->stack);
        stack->top = stack->stack + stack->size;
        if (!rm_init_event_locks(stack, device)) {
            guest_rm_release_event_locks();
            return NV_ERR_NO_MEMORY;
        }
        ++event_lock_count;
    }
    return NV_OK;
}

nv_state_t *guest_rm_pci_device(NvU32 index)
{
    return index < rank_count ? &ranks[index].device : NULL;
}

void *NV_API_CALL os_pci_init_handle(NvU32 domain, NvU8 bus, NvU8 slot, NvU8 function,
                                     NvU16 *vendor, NvU16 *device)
{
    for (NvU32 i = 0; i < rank_count; ++i) {
        const nv_pci_info_t *pci = &ranks[i].device.pci_info;
        if (domain == pci->domain && bus == pci->bus &&
            slot == pci->slot && function == pci->function) {
            if (vendor) *vendor = pci->vendor_id;
            if (device) *device = pci->device_id;
            return ranks[i].device.handle;
        }
    }
    return NULL;
}

static const volatile NvU8 *config_page(void *handle)
{
    for (NvU32 i = 0; i < rank_count; ++i)
        if (handle == ranks[i].device.handle)
            return (const volatile NvU8 *)(NvUPtr)ranks[i].record->config;
    return NULL;
}

#define DEFINE_CONFIG_READ(suffix, type)                                                \
    NV_STATUS NV_API_CALL os_pci_read_##suffix(void *handle, NvU32 offset, type *value)  \
    {                                                                                    \
        if (value == NULL) return NV_ERR_INVALID_ARGUMENT;                               \
        *value = (type)~(type)0;                                                         \
        if (offset > config_bytes - sizeof(type) || offset % sizeof(type))               \
            return NV_ERR_NOT_SUPPORTED;                                                 \
        const volatile NvU8 *base = config_page(handle);                                 \
        if (!base) return NV_ERR_INVALID_ARGUMENT;                                       \
        *value = *(const volatile type *)(base + offset);                                \
        return NV_OK;                                                                    \
    }

DEFINE_CONFIG_READ(byte, NvU8)
DEFINE_CONFIG_READ(word, NvU16)
DEFINE_CONFIG_READ(dword, NvU32)

/* Supply the PCI identity and register aperture used at the start of the
 * stock device probe. Publish the array only when every assigned GPU passes
 * the same R610 PCI support check used by the Linux probe. */
NV_STATUS guest_rm_bind_pci(const GuestPciRecord *records, const GuestBarSizes *sizes,
                            NvU32 count, NvU32 expected)
{
    if (rank_count)
        return NV_ERR_INVALID_STATE;
    if (!records || !sizes || count > 512 || expected > max_ranks)
        return NV_ERR_INVALID_ARGUMENT;

    NvU32 found = 0;
    for (NvU32 i = 0; i < count; ++i) {
        const GuestPciRecord *r = &records[i];
        if (!r->config || (NvU16)r->id != 0x10de)
            continue;
        if (found == expected || (r->config & (config_bytes - 1)) ||
            !r->bars[0] || !sizes[i].bytes[0])
            return NV_ERR_INVALID_STATE;
        const volatile NvU32 *cfg = (const volatile NvU32 *)(NvUPtr)r->config;
        NvU32 id = cfg[0], class_revision = cfg[2], subsystem = cfg[11];
        if (id != r->id)
            return NV_ERR_GPU_IS_LOST;
        if (!rm_is_supported_pci_device(class_revision >> 24, (NvU8)(class_revision >> 16),
                                        (NvU16)id, id >> 16, (NvU16)subsystem,
                                        subsystem >> 16, NV_FALSE))
            return NV_ERR_NOT_SUPPORTED;
        for (NvU32 j = 0; j < found; ++j) {
            const GuestPciRecord *previous = ranks[j].record;
            if (previous->domain == r->domain && previous->bus == r->bus &&
                previous->devfn == r->devfn)
                return NV_ERR_INVALID_STATE;
        }
        ranks[found].record = r;
        nv_state_t *device = &ranks[found].device;
        device->pci_info = (nv_pci_info_t){
            .domain = r->domain, .bus = r->bus, .slot = r->devfn >> 3,
            .function = r->devfn & 7, .vendor_id = (NvU16)id, .device_id = id >> 16
        };
        device->subsystem_vendor = (NvU16)subsystem;
        device->subsystem_id = subsystem >> 16;
        device->handle = device;
        device->regs = &device->bars[NV_GPU_BAR_INDEX_REGS];
        device->regs->offset = NVRM_PCICFG_BAR_OFFSET(0);
        device->regs->cpu_address = r->bars[0];
        device->regs->size = sizes[i].bytes[0];
        ++found;
    }
    if (found != expected)
        return NV_ERR_INVALID_STATE;
    rank_count = found;
    return NV_OK;
}

/* Read back the registered identity through the driver's OS service.
 * The serial receipt identifies the passed-through function on each boot. */
NvU64 guest_rm_pci_identity(NvU32 rank)
{
    nv_state_t *device = guest_rm_pci_device(rank);
    if (!device)
        return 0;
    const nv_pci_info_t *p = &device->pci_info;
    NvU16 vendor = 0, product = 0;
    void *h = os_pci_init_handle(p->domain, p->bus, p->slot, p->function, &vendor, &product);
    NvU32 id;
    if (h != device->handle || os_pci_read_dword(h, 0, &id) != NV_OK ||
        id != (((NvU32)product << 16) | vendor))
        return 0;
    NvU32 bdf = (p->domain << 16) | ((NvU32)p->bus << 8) |
                ((NvU32)p->slot << 3) | p->function;
    return ((NvU64)bdf << 32) | id;
}

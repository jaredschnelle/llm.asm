/* CPU metadata services for the single-vCPU inference guest after boot
 * services exit. The arena belongs to the guest for its entire lifetime. */
#include "os-interface.h"
#include "nvport/nvport.h"
#include "tls/tls.h"
#include "core/printf.h"

extern void *probe_alloc(NvLength size);
extern void probe_free(void *pointer);
extern int guest_metadata_empty(void);
extern int check_pma(void);
extern int guest_object_control(void);
extern int guest_logger_control(void);
extern int check_nested_spinlocks(int interrupts_enabled);
extern void probe_message(const char *text);

NV_STATUS NV_API_CALL os_alloc_mem(void **address, NvU64 size)
{
    if (address == NULL)
        return NV_ERR_INVALID_ARGUMENT;
    *address = probe_alloc(size);
    return *address != NULL ? NV_OK : NV_ERR_NO_MEMORY;
}

void NV_API_CALL os_free_mem(void *pointer)
{
    probe_free(pointer);
}

void *NV_API_CALL os_mem_set(void *dst, NvU8 value, NvU32 size)
{
    NvU8 *out = dst;
    for (NvU32 i = 0; i < size; ++i)
        out[i] = value;
    return dst;
}

void *NV_API_CALL os_mem_copy(void *dst, const void *src, NvU32 size)
{
    NvU8 *out = dst;
    const NvU8 *in = src;
    for (NvU32 i = 0; i < size; ++i)
        out[i] = in[i];
    return dst;
}

NvS32 NV_API_CALL os_mem_cmp(const NvU8 *a, const NvU8 *b, NvU32 size)
{
    for (NvU32 i = 0; i < size; ++i)
        if (a[i] != b[i])
            return (NvS32)a[i] - b[i];
    return 0;
}

static int check_buffers(void)
{
    const NvLength size = 512;
    NvU8 *paged = portMemAllocPaged(size);
    NvU8 *nonpaged = portMemAllocNonPaged(size);
    int ok = 0;
    if (paged != NULL && nonpaged != NULL && paged != nonpaged)
    {
        portMemSet(paged, 0xbc, size);
        portMemSet(nonpaged, 0, size);
        ok = portMemCmp(paged, nonpaged, size) > 0 &&
             portMemCopy(nonpaged, size, paged, size) == nonpaged &&
             portMemCmp(paged, nonpaged, size) == 0 &&
             nonpaged[0] == 0xbc && nonpaged[size - 1] == 0xbc;
    }
    portMemFree(nonpaged);
    portMemFree(paged);
    return ok;
}

/* Run the real TLS and debug lock lifetimes used by RM startup. The TLS
 * client keeps working after a second client releases its reference. */
static int check_tls_and_debug(void)
{
    if (tlsInitialize() != NV_OK)
        return 0;
    if (tlsInitialize() != NV_OK) {
        tlsShutdown();
        return 0;
    }
    NvU64 first = tlsEntryAlloc();
    tlsShutdown();
    NvU64 second = tlsEntryAlloc();
    int ok = first == TLS_ENTRY_ID_DYNAMIC + 1 && second == first + 1;
    if (nvDbgInit()) {
        ok = ok && nvDbgInit();
        nvDbgDestroy();
    }
    else
        ok = 0;
    tlsShutdown();
    return ok && portIsInitialized();
}

/* Release internal tracking allocations before checking the whole arena. */
int guest_port_object_control(void)
{
    if (!check_nested_spinlocks(0))
        return 0;
    probe_message("Nested spinlocks preserved disabled IRQs");
    if (portIsInitialized() || portInitialize() != NV_OK)
        return 0;
    /* A second client must share the stock port and leave the first live. */
    if (portInitialize() != NV_OK) {
        portShutdown();
        return 0;
    }
    portShutdown();
    int ok = portIsInitialized() && guest_logger_control() && check_tls_and_debug() && check_buffers() && guest_object_control();
    portShutdown();
    if (!ok || portIsInitialized() || !guest_metadata_empty())
        return 0;
    probe_message("QFN OpenRM first three system children PASS");
    probe_message("QFN stock NVLOG lock and cleanup PASS");
    probe_message("QFN OpenRM TLS and debug lock lifecycle PASS");
    return 1;
}

int guest_port_pma_control(void)
{
    if (portIsInitialized() || portInitialize() != NV_OK)
        return 0;
    int ok = check_pma();
    portShutdown();
    return ok && !portIsInitialized() && guest_metadata_empty();
}

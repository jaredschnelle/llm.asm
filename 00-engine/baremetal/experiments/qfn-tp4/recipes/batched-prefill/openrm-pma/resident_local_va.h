/* The caller keeps the RM client, device and compute address space live until close. */
#ifndef QFN_RESIDENT_LOCAL_VA_H
#define QFN_RESIDENT_LOCAL_VA_H
#include "nvos.h"
#include "nvstatus.h"

struct _RM_API;
typedef struct {
    struct _RM_API *api;
    NvHandle client, device, memory, reservation;
    NvU64 bytes, address;
    NvBool mapped, owns_memory;
} ResidentLocalVa;

/* Start with zero-initialized state. On error, close any retained reservation
 * before freeing its backing. Failed teardown can be retried. */
NV_STATUS resident_local_va_open(ResidentLocalVa *state, struct _RM_API *api,
                                 NvHandle client, NvHandle device, NvHandle vaspace,
                                 NvHandle memory, NvU64 bytes);
/* Allocate rank-local backing and map it in the caller's existing compute address space.
 * Close releases the mapping, virtual reservation, then owned local allocation. */
NV_STATUS resident_local_va_allocate(ResidentLocalVa *state, struct _RM_API *api,
                                     NvHandle client, NvHandle device, NvHandle vaspace, NvU64 bytes);
NV_STATUS resident_local_va_close(ResidentLocalVa *state);
#endif

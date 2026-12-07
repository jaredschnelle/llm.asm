/* The caller owns the RM client, device, address space and local memory object.
 * Keep them live until the virtual reservation has been released. */
#ifndef QFN_RESIDENT_LOCAL_VA_H
#define QFN_RESIDENT_LOCAL_VA_H
#include "nvos.h"
#include "nvstatus.h"

struct _RM_API;
typedef struct {
    struct _RM_API *api;
    NvHandle client, device, memory, reservation;
    NvU64 bytes, address;
    NvBool mapped;
} ResidentLocalVa;

/* Start with zero-initialized state. On error, close any retained reservation
 * before freeing its backing. Failed teardown can be retried. */
NV_STATUS resident_local_va_open(ResidentLocalVa *state, struct _RM_API *api,
                                 NvHandle client, NvHandle device, NvHandle vaspace,
                                 NvHandle memory, NvU64 bytes);
NV_STATUS resident_local_va_close(ResidentLocalVa *state);
#endif

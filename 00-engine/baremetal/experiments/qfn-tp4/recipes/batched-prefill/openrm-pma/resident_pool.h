#ifndef DHD_RESIDENT_POOL_H
#define DHD_RESIDENT_POOL_H

#include "gpu/mem_mgr/phys_mem_allocator/phys_mem_allocator.h"

#define DHD_FRAME_BYTES 65536ULL

/* The caller supplies a fully initialized, owned local PMA heap. A successful
 * reservation owns every returned frame until dhdPoolRelease. Device VA binding
 * is a separate operation. Initialize this structure to zero before first use. */
typedef struct {
    PMA *owner;
    NvU64 bytes;
    NvLength frameCount;
    NvU64 *frames;
} DHD_RESIDENT_POOL;

NV_STATUS dhdPoolReserve(PMA *owner, NvU64 bytes, DHD_RESIDENT_POOL *pool);
void dhdPoolRelease(DHD_RESIDENT_POOL *pool);
#endif

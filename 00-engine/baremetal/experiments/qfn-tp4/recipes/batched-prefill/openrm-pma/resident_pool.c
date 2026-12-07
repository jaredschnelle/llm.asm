#include "resident_pool.h"

NV_STATUS dhdPoolReserve(PMA *owner, NvU64 bytes, DHD_RESIDENT_POOL *pool)
{
    if (!owner || !pool || !bytes)
        return NV_ERR_INVALID_ARGUMENT;
    if (pool->frames)
        return pool->owner == owner && pool->bytes == bytes ? NV_OK : NV_ERR_INVALID_STATE;

    /* Ceil division without overflowing at the top of the 64-bit range. */
    NvU64 count = 1 + (bytes - 1) / DHD_FRAME_BYTES;
    if (count > (NvLength)-1 / sizeof(NvU64))
        return NV_ERR_INVALID_ARGUMENT;
    NvU64 *frames = portMemAllocNonPaged((NvLength)count * sizeof(*frames));
    if (!frames)
        return NV_ERR_NO_MEMORY;

    PMA_ALLOCATION_OPTIONS options = {.flags = PMA_ALLOCATE_PINNED | PMA_ALLOCATE_DONT_EVICT};
    NV_STATUS status = pmaAllocatePages(owner, (NvLength)count, DHD_FRAME_BYTES, &options, frames);
    if (status != NV_OK) {
        portMemFree(frames);
        return status;
    }
    pool->owner = owner;
    pool->bytes = bytes;
    pool->frameCount = (NvLength)count;
    pool->frames = frames;
    return NV_OK;
}

void dhdPoolRelease(DHD_RESIDENT_POOL *pool)
{
    if (!pool || !pool->frames)
        return;
    pmaFreePages(pool->owner, pool->frames, pool->frameCount, DHD_FRAME_BYTES, 0);
    portMemFree(pool->frames);
    *pool = (DHD_RESIDENT_POOL){0};
}

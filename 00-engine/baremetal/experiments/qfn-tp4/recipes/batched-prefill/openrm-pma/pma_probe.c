#include "resident_pool.h"
#include "rank_pool_sizes.h"

extern void *probe_alloc(NvLength bytes);
extern void probe_free(void *data);
extern void probe_message(const char *text);
extern __attribute__((noreturn)) void probe_stop(const char *text);

#ifndef QFN_GUEST_VENDOR_MEMORY
void *portMemAllocNonPaged(NvLength n) { return probe_alloc(n); }
void portMemFree(void *data) { probe_free(data); }

void *portMemSet(void *p, NvU8 value, NvLength n)
{
    NvU8 *dst = p;
    for (NvLength i = 0; i < n; ++i)
        dst[i] = value;
    return p;
}

void *portMemCopy(void *dst, NvLength capacity, const void *src, NvLength n)
{
    if (capacity < n)
        probe_stop("PMA metadata copy exceeds buffer");
    for (NvLength i = 0; i < n; ++i)
        ((NvU8 *)dst)[i] = ((const NvU8 *)src)[i];
    return dst;
}

#endif

/* Only this application's single thread calls PMA. Check lock transitions. */
static void lock_change(void *p, int old, int next)
{
    int *state = p;
    if (*state != old)
        probe_stop("PMA lock state mismatch");
    *state = next;
}

#define PROBE_LOCK(Type, prefix)                                             \
    NV_STATUS prefix##Initialize(Type *p) { *(int *)p = 0; return NV_OK; }   \
    void prefix##Destroy(Type *p) { lock_change(p, 0, 0); }

#ifndef QFN_GUEST_VENDOR_MEMORY
NvLength portSyncSpinlockSize = sizeof(int);
NvLength portSyncMutexSize = sizeof(int);
NvLength portSyncRwLockSize = sizeof(int);
PROBE_LOCK(PORT_SPINLOCK, portSyncSpinlock)
void portSyncSpinlockAcquire(PORT_SPINLOCK *p) { lock_change(p, 0, 1); }
void portSyncSpinlockRelease(PORT_SPINLOCK *p) { lock_change(p, 1, 0); }
#endif

PROBE_LOCK(PORT_MUTEX, portSyncMutex)
PROBE_LOCK(PORT_RWLOCK, portSyncRwLock)

void portSyncMutexAcquire(PORT_MUTEX *p) { lock_change(p, 0, 1); }
void portSyncMutexRelease(PORT_MUTEX *p) { lock_change(p, 1, 0); }
void portSyncRwLockAcquireWrite(PORT_RWLOCK *p) { lock_change(p, 0, -1); }
void portSyncRwLockReleaseWrite(PORT_RWLOCK *p) { lock_change(p, -1, 0); }
void portSyncRwLockAcquireRead(PORT_RWLOCK *p)
{
    int *state = (int *)p;
    if (*state < 0)
        probe_stop("PMA read lock held for write");
    ++*state;
}
void portSyncRwLockReleaseRead(PORT_RWLOCK *p)
{
    int *state = (int *)p;
    if (*state <= 0)
        probe_stop("PMA read lock underflow");
    --*state;
}

/* This diagnostic owns a synthetic region and never touches a GPU. */
int check_pma(void)
{
    const NvU64 frame = DHD_FRAME_BYTES;
    const NvU64 extent = 24ULL << 30;
    const NvU64 base = 4ULL << 30;
    DHD_RESIDENT_POOL pools[4] = {0};
    PMA *owners[4] = {0};
    NvU64 initialFrames[4] = {0};
    for (unsigned int rank = 0; rank < 4; ++rank) {
        PMA *pma = NULL;
        PMA_REGION_DESCRIPTOR region = {.base = base, .limit = base + extent - 1};
        PMA_BLACKLIST_ADDRESS retired = {.physOffset = base + (12ULL << 30)};
        DHD_RESIDENT_POOL *pool = &pools[rank];
        DHD_RESIDENT_POOL second = {0};
        if (pmaInitialize(&pma, PMA_INIT_NONE) != NV_OK ||
            pmaRegisterRegion(pma, 0, NV_FALSE, &region, 1, &retired) != NV_OK)
            probe_stop("PMA region registration failed");
        owners[rank] = pma;
        NvU64 before = initialFrames[rank] = pmaGetStats(pma)->numFreeFrames;
        NvLength count = (rankPoolBytes[rank] + frame - 1) / frame;
        NvU8 *seen = probe_alloc(extent / frame);
        if (!seen)
            probe_stop("PMA accounting before allocation failed");
        portMemSet(seen, 0, extent / frame);
        if (dhdPoolReserve(pma, rankPoolBytes[rank], pool) != NV_OK || pool->frameCount != count)
            probe_stop("PMA rank allocation failed");
        NvU64 *pages = pool->frames;
        if (dhdPoolReserve(pma, pool->bytes, pool) != NV_OK || pool->frames != pages ||
            dhdPoolReserve(pma, pool->bytes+1, pool) != NV_ERR_INVALID_STATE)
            probe_stop("PMA repeated reservation changed a live pool");
        for (NvLength i = 0; i < count; ++i) {
            if (pages[i] < base || pages[i] > region.limit ||
                pages[i] % frame || pages[i] == retired.physOffset)
                probe_stop("PMA allocation returned an ineligible frame");
            NvU64 index = (pages[i] - base) / frame;
            if (seen[index]++)
                probe_stop("PMA returned duplicate frames");
        }
        if (pmaGetStats(pma)->numFreeFrames != before - count)
            probe_stop("PMA allocation count mismatch");
        if (dhdPoolReserve(pma, frame, &second) != NV_OK ||
            second.frames[0] < base || second.frames[0] > region.limit ||
            second.frames[0] == retired.physOffset || seen[(second.frames[0]-base)/frame])
            probe_stop("PMA overlapping live allocation");
        dhdPoolRelease(&second);
        if (dhdPoolReserve(pma, rankPoolBytes[rank], &second) == NV_OK ||
            second.frames || pmaGetStats(pma)->numFreeFrames != before-count)
            probe_stop("PMA out-of-capacity rollback failed");
        probe_free(seen);
    }
    for (unsigned int rank = 0; rank < 4; ++rank) {
        DHD_RESIDENT_POOL *pool = &pools[rank];
        if (pool->owner != owners[rank] || pool->bytes != rankPoolBytes[rank] ||
            pmaGetStats(owners[rank])->numFreeFrames != initialFrames[rank]-pool->frameCount)
            probe_stop("PMA rank pool lost before release");
        dhdPoolRelease(pool);
        dhdPoolRelease(pool);
        if (pmaGetStats(owners[rank])->numFreeFrames != initialFrames[rank])
            probe_stop("PMA release count mismatch");
        pmaDestroy(owners[rank]);
        probe_message("Rank frame list and release verified");
    }
    return 1;
}

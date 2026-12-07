/* Passive-context locks for the freestanding guest. There is no scheduler to
 * park a waiter. Wait on a ticket without changing the interrupt flag. */
#include <stddef.h>
#include "os-interface.h"

typedef struct {
    NvU64 next;
    NvU64 serving;
} TicketLock;

typedef struct {
    TicketLock entry;
    NvU64 readers;
} ReadWriteLock;

static void enter(TicketLock *lock)
{
    NvU64 ticket = __atomic_fetch_add(&lock->next, 1, __ATOMIC_RELAXED);
    while (__atomic_load_n(&lock->serving, __ATOMIC_ACQUIRE) != ticket)
        __asm__ volatile("pause");
}

static int try_enter(TicketLock *lock)
{
    NvU64 ticket = __atomic_load_n(&lock->serving, __ATOMIC_ACQUIRE);
    return __atomic_compare_exchange_n(&lock->next, &ticket, ticket + 1, 0,
                                       __ATOMIC_RELAXED, __ATOMIC_RELAXED);
}

static void leave(TicketLock *lock)
{
    __atomic_fetch_add(&lock->serving, 1, __ATOMIC_RELEASE);
}

NV_STATUS NV_API_CALL os_alloc_mutex(void **handle)
{
    NV_STATUS status = os_alloc_mem(handle, sizeof(TicketLock));
    if (status == NV_OK)
        *(TicketLock *)*handle = (TicketLock){0};
    return status;
}

void NV_API_CALL os_free_mutex(void *handle)
{
    os_free_mem(handle);
}

NV_STATUS NV_API_CALL os_acquire_mutex(void *handle)
{
    enter(handle);
    return NV_OK;
}

NV_STATUS NV_API_CALL os_cond_acquire_mutex(void *handle)
{
    return try_enter(handle) ? NV_OK : NV_ERR_TIMEOUT_RETRY;
}

void NV_API_CALL os_release_mutex(void *handle)
{
    leave(handle);
}

void *NV_API_CALL os_alloc_rwlock(void)
{
    void *handle = NULL;
    if (os_alloc_mem(&handle, sizeof(ReadWriteLock)) != NV_OK)
        return NULL;
    *(ReadWriteLock *)handle = (ReadWriteLock){0};
    return handle;
}

void NV_API_CALL os_free_rwlock(void *handle)
{
    os_free_mem(handle);
}

static void admit_reader(ReadWriteLock *lock)
{
    __atomic_fetch_add(&lock->readers, 1, __ATOMIC_RELAXED);
    leave(&lock->entry);
}

NV_STATUS NV_API_CALL os_acquire_rwlock_read(void *handle)
{
    ReadWriteLock *lock = handle;
    enter(&lock->entry);
    admit_reader(lock);
    return NV_OK;
}

NV_STATUS NV_API_CALL os_cond_acquire_rwlock_read(void *handle)
{
    ReadWriteLock *lock = handle;
    if (!try_enter(&lock->entry))
        return NV_ERR_TIMEOUT_RETRY;
    admit_reader(lock);
    return NV_OK;
}

void NV_API_CALL os_release_rwlock_read(void *handle)
{
    ReadWriteLock *lock = handle;
    __atomic_fetch_sub(&lock->readers, 1, __ATOMIC_RELEASE);
}

NV_STATUS NV_API_CALL os_acquire_rwlock_write(void *handle)
{
    ReadWriteLock *lock = handle;
    enter(&lock->entry);
    while (__atomic_load_n(&lock->readers, __ATOMIC_ACQUIRE))
        __asm__ volatile("pause");
    return NV_OK;
}

NV_STATUS NV_API_CALL os_cond_acquire_rwlock_write(void *handle)
{
    ReadWriteLock *lock = handle;
    if (!try_enter(&lock->entry))
        return NV_ERR_TIMEOUT_RETRY;
    if (__atomic_load_n(&lock->readers, __ATOMIC_ACQUIRE)) {
        leave(&lock->entry);
        return NV_ERR_TIMEOUT_RETRY;
    }
    return NV_OK;
}

void NV_API_CALL os_release_rwlock_write(void *handle)
{
    ReadWriteLock *lock = handle;
    leave(&lock->entry);
}

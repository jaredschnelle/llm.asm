/* Linux concurrency control for the platform lock object linked into UEFI.
 * cc -std=c11 -O2 -pthread test_guest_locks.c <module>/guest_os_locks.o */
#define _XOPEN_SOURCE 700
#include <assert.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>

extern uint32_t os_alloc_mutex(void **);
extern void os_free_mutex(void *);
extern uint32_t os_acquire_mutex(void *);
extern uint32_t os_cond_acquire_mutex(void *);
extern void os_release_mutex(void *);
extern void *os_alloc_rwlock(void);
extern void os_free_rwlock(void *);
extern uint32_t os_acquire_rwlock_read(void *);
extern uint32_t os_acquire_rwlock_write(void *);
extern uint32_t os_cond_acquire_rwlock_write(void *);
extern void os_release_rwlock_read(void *);
extern void os_release_rwlock_write(void *);

static int fail_allocation;
uint32_t os_alloc_mem(void **result, uint64_t bytes)
{
    *result = fail_allocation ? NULL : malloc(bytes);
    return *result ? 0 : 1;
}

void os_free_mem(void *p) { free(p); }

enum { iterations = 10000, worker_count = 4 };
static void *mutex, *rw;
static pthread_barrier_t start;
static _Atomic unsigned writes, mirror, visits;

static void rendezvous(void)
{
    int rc = pthread_barrier_wait(&start);
    assert(rc == 0 || rc == PTHREAD_BARRIER_SERIAL_THREAD);
}

static void *shared_reader(void *unused)
{
    (void)unused;
    assert(os_acquire_rwlock_read(rw) == 0);
    rendezvous();
    rendezvous();
    os_release_rwlock_read(rw);
    return NULL;
}

static void *worker(void *index)
{
    int writer = *(int *)index < 2;
    rendezvous();
    for (unsigned i = 0; i < iterations; ++i) {
        if (writer) {
            assert(os_acquire_rwlock_write(rw) == 0);
            unsigned next = writes + 1;
            writes = next;
            mirror = next;
            os_release_rwlock_write(rw);
        } else {
            assert(os_acquire_rwlock_read(rw) == 0);
            assert(writes == mirror);
            os_release_rwlock_read(rw);
        }
        assert(os_acquire_mutex(mutex) == 0);
        unsigned previous = visits;
        visits = previous + 1;
        os_release_mutex(mutex);
    }
    return NULL;
}

int main(void)
{
    pthread_t threads[worker_count];
    int index[worker_count];
    fail_allocation = 1;
    assert(os_alloc_mutex(&mutex) != 0 && mutex == NULL);
    assert(os_alloc_rwlock() == NULL);
    fail_allocation = 0;
    assert(os_alloc_mutex(&mutex) == 0);
    assert(os_acquire_mutex(mutex) == 0);
    assert(os_cond_acquire_mutex(mutex) != 0);
    os_release_mutex(mutex);
    rw = os_alloc_rwlock();
    assert(rw != NULL);

    assert(pthread_barrier_init(&start, NULL, 3) == 0);
    for (int i = 0; i < 2; ++i)
        assert(pthread_create(&threads[i], NULL, shared_reader, NULL) == 0);
    rendezvous();
    assert(os_cond_acquire_rwlock_write(rw) != 0);
    rendezvous();
    for (int i = 0; i < 2; ++i)
        assert(pthread_join(threads[i], NULL) == 0);
    assert(pthread_barrier_destroy(&start) == 0);

    assert(pthread_barrier_init(&start, NULL, worker_count) == 0);
    for (int i = 0; i < worker_count; ++i) {
        index[i] = i;
        assert(pthread_create(&threads[i], NULL, worker, &index[i]) == 0);
    }
    for (int i = 0; i < worker_count; ++i)
        assert(pthread_join(threads[i], NULL) == 0);
    assert(pthread_barrier_destroy(&start) == 0);
    assert(writes == 2 * iterations && mirror == writes);
    assert(visits == worker_count * iterations);
    os_free_rwlock(rw);
    os_free_mutex(mutex);
}

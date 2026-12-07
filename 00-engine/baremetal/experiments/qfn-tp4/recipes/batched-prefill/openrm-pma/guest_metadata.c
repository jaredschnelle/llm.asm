/* Single-owner host RAM for OpenRM metadata after ExitBootServices. The
 * inference image owns the backing bytes for its entire lifetime. */
#include <stddef.h>
#include <stdint.h>

typedef struct Block {
    size_t size;
    struct Block *next;
    unsigned used;
} __attribute__((aligned(16))) Block;

static Block *first;
static size_t capacity;
static size_t live;
static size_t peak;
static void (*message)(const char *);

void probe_message(const char *text) { message(text); }

__attribute__((noreturn)) void probe_stop(const char *text)
{
    message("QFN PMA FAILED");
    message(text);
    for (;;)
        __asm__ volatile("hlt");
}

int guest_metadata_init(void *ram, size_t size, void (*log)(const char *))
{
    if (first || !ram || !log || ((uintptr_t)ram & 15) || (size & 15) ||
        size < sizeof(Block) + 16 || size > UINTPTR_MAX - (uintptr_t)ram)
        return 0;
    first = ram;
    capacity = size - sizeof(Block);
    *first = (Block){.size = capacity};
    message = log;
    return 1;
}

void *probe_alloc(size_t size)
{
    if (!size || size > SIZE_MAX - 15)
        return NULL;
    size = (size + 15) & ~(size_t)15;
    for (Block *block = first; block; block = block->next) {
        if (block->used || block->size < size)
            continue;
        if (block->size - size >= sizeof(Block) + 16) {
            Block *tail = (Block *)((unsigned char *)(block + 1) + size);
            *tail = (Block){.size = block->size - size - sizeof(Block), .next = block->next};
            block->next = tail;
            block->size = size;
        }
        block->used = 1;
        live += sizeof(Block) + block->size;
        if (live > peak)
            peak = live;
        return block + 1;
    }
    return NULL;
}

void probe_free(void *ptr)
{
    if (!ptr)
        return;
    Block *previous = NULL;
    for (Block *block = first; block; previous = block, block = block->next) {
        if (ptr != block + 1)
            continue;
        if (!block->used)
            break;
        live -= sizeof(Block) + block->size;
        block->used = 0;
        Block *next = block->next;
        if (next && !next->used) {
            block->size += sizeof(Block) + next->size;
            block->next = next->next;
        }
        if (previous && !previous->used) {
            previous->size += sizeof(Block) + block->size;
            previous->next = block->next;
        }
        return;
    }
    probe_stop("invalid PMA metadata release");
}

/* A no-device control can exercise OpenRM's normal out-of-memory unwind on
 * the live allocator. Release all reserved metadata before returning. */
int guest_test_full_arena(int (*check)(void))
{
    if (!first || !check)
        return 0;
    /* NVPort itself owns tracking locks at this point. Reserve the remaining
     * free tail and leave every existing allocation intact. */
    Block *tail = first;
    while (tail && tail->used)
        tail = tail->next;
    if (!tail || tail->next)
        return 0;
    size_t previous_peak = peak;
    size_t previous_live = live;
    size_t free_bytes = tail->size;
    void *space = probe_alloc(free_bytes);
    if (!space)
        return 0;
    int passed = check();
    probe_free(space);
    peak = previous_peak;
    return passed && live == previous_live && !tail->used && tail->size == free_bytes;
}

int guest_metadata_empty(void)
{
    return first && !live && !first->used && !first->next && first->size == capacity;
}

extern int guest_port_pma_control(void);

size_t guest_metadata_control(void)
{
    if (!guest_metadata_empty() || !guest_port_pma_control() ||
        probe_alloc(SIZE_MAX) || probe_alloc(capacity + 1))
        return 0;
    /* Reuse the coalesced space, including its last usable byte. */
    size_t measured = peak;
    void *all = probe_alloc(capacity);
    if (!all)
        return 0;
    probe_free(all);
    peak = measured;
    return measured;
}

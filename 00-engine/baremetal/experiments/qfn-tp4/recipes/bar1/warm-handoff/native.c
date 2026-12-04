/* Multiboot receiver. PCI configuration is read-only. Only the two CPU pages of
 * each sender-owned framebuffer object are mapped, uncached and read-only. */
#include <stdint.h>
#include <stddef.h>

static inline void out32(uint16_t port, uint32_t x)
{
    __asm__ volatile("outl %0,%w1" ::"a"(x), "Nd"(port));
}
static inline uint32_t in32(uint16_t port)
{
    uint32_t x;
    __asm__ volatile("inl %w1,%0" : "=a"(x) : "Nd"(port));
    return x;
}
static inline uint8_t in8(uint16_t port)
{
    uint8_t x;
    __asm__ volatile("inb %w1,%0" : "=a"(x) : "Nd"(port));
    return x;
}
static void put(char c)
{
    while (!(in8(0x3fd) & 32)) {
    }
    __asm__ volatile("outb %0,%w1" ::"a"(c), "Nd"((uint16_t)0x3f8));
}
static void say(const char *s)
{
    while (*s)
        put(*s++);
}
static void stop(unsigned code)
{
    out32(0xf4, code);
    for (;;)
        __asm__ volatile("cli; hlt");
}
static void fail(const char *s)
{
    say("WARM native FAIL ");
    say(s);
    put('\n');
    stop(17);
}

/* SHA-256 over exactly 8192 bytes. The 129th block contains padding and length. */
static const uint32_t K[] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
static uint32_t rot(uint32_t x, unsigned n)
{
    return (x >> n) | (x << (32 - n));
}
static const char hex[] = "0123456789abcdef";
static void digest(const volatile uint32_t *page, char result[65])
{
    uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                     0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    for (unsigned block = 0; block <= 128; ++block) {
        uint32_t w[64] = {0};
        if (block < 128)
            for (unsigned i = 0; i < 16; ++i)
                w[i] = __builtin_bswap32(page[block * 16 + i]);
        else {
            w[0] = 0x80000000;
            w[15] = 8192 * 8;
        }
        for (unsigned i = 16; i < 64; ++i) {
            uint32_t x = w[i - 15], y = w[i - 2];
            w[i] = w[i - 16] + (rot(x, 7) ^ rot(x, 18) ^ (x >> 3)) + w[i - 7] +
                   (rot(y, 17) ^ rot(y, 19) ^ (y >> 10));
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], t = h[7];
        for (unsigned i = 0; i < 64; ++i) {
            uint32_t one =
                t + (rot(e, 6) ^ rot(e, 11) ^ rot(e, 25)) + ((e & f) ^ (~e & g)) + K[i] + w[i];
            uint32_t two = (rot(a, 2) ^ rot(a, 13) ^ rot(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
            t = g;
            g = f;
            f = e;
            e = d + one;
            d = c;
            c = b;
            b = a;
            a = one + two;
        }
        h[0] += a;
        h[1] += b;
        h[2] += c;
        h[3] += d;
        h[4] += e;
        h[5] += f;
        h[6] += g;
        h[7] += t;
    }
    for (unsigned i = 0; i < 64; ++i)
        result[i] = hex[(h[i / 8] >> (28 - 4 * (i % 8))) & 15];
    result[64] = 0;
}

static unsigned nibble(char c)
{
    if (c >= '0' && c <= '9')
        return c - '0';
    if (c >= 'a' && c <= 'f')
        return c - 'a' + 10;
    return 16;
}
static uint64_t number(const char **src, char delimiter)
{
    uint64_t value = 0;
    unsigned length = 0, digit;
    while ((digit = nibble(**src)) < 16 && length < 16) {
        value = (value << 4) | digit;
        ++*src;
        ++length;
    }
    if (!length || *(*src)++ != delimiter)
        fail("manifest number");
    return value;
}
static void literal(const char **src, const char *text)
{
    while (*text)
        if (*(*src)++ != *text++)
            fail("manifest format");
}
struct sample {
    unsigned slot;
    uint64_t base, offset;
    char expected[65];
};
static struct sample rows[2];
static uint64_t pdpt[4] __attribute__((aligned(32)));
static uint64_t low[512] __attribute__((aligned(4096)));
static uint64_t window[512] __attribute__((aligned(4096)));
static uint64_t pages[512] __attribute__((aligned(4096)));
static char manifest[768];

static uint32_t pci(unsigned slot, unsigned reg)
{
    out32(0xcf8, 0x80000000u | (slot << 11) | reg);
    return in32(0xcfc);
}
static void read_row(const char **s, unsigned index)
{
    struct sample *r = &rows[index];
    uint64_t slot = number(s, ' ');
    if (slot != (index == 0 ? 6u : 8u))
        fail("unexpected assigned slot");
    r->slot = (unsigned)slot;
    uint64_t physical = number(s, '-'), offset = number(s, '-'), start = number(s, '-'),
             span = number(s, '-');
    literal(s, "8192 ");
    uint64_t base = number(s, '-'), end = number(s, '-'), flags = number(s, ' ');
    if (!base || end < base || end - base < 8191 || offset > end - base - 8191 || offset < start ||
        physical != offset - start || span < 8192 || span > ((uint64_t)24 << 30) ||
        physical > span - 8192 || ((base | offset | physical) & 4095) ||
        (flags & 0x2200) != 0x2200 || end >= ((uint64_t)1 << 48))
        fail("owner range");
    for (unsigned i = 0; i < 64; i++) {
        if (nibble(**s) > 15)
            fail("digest format");
        r->expected[i] = *(*s)++;
    }
    literal(s, "\n");
    r->base = base;
    r->offset = offset;
}
static void enable_cpu_paging(void)
{
    /* The receiver and stack are linked inside the first two MiB. */
    low[0] = 0x83;
    pdpt[0] = (uintptr_t)low | 1;
    pdpt[1] = (uintptr_t)window | 1;
    window[0] = (uintptr_t)pages | 3;
    uintptr_t cr;
    __asm__ volatile("mov %%cr4,%0" : "=r"(cr));
    cr |= 0x30;
    __asm__ volatile("mov %0,%%cr4" ::"r"(cr) : "memory");
    __asm__ volatile("mov %0,%%cr3" ::"r"((uintptr_t)pdpt) : "memory");
    __asm__ volatile("mov %%cr0,%0" : "=r"(cr));
    cr |= 0x80010000;
    __asm__ volatile("mov %0,%%cr0" ::"r"(cr) : "memory");
}
void receiver(uint32_t magic, const uint32_t *mb)
{
    say("\nWARM native entry\n");
    if (magic != 0x2badb002 || !(mb[0] & 8) || mb[5] != 1)
        fail("multiboot module");
    const uint32_t *module = (const uint32_t *)(uintptr_t)mb[6];
    uint32_t size = module[1] - module[0];
    if (!size || size >= sizeof manifest || module[1] < module[0])
        fail("manifest length");
    const char *input = (const char *)(uintptr_t)module[0];
    for (unsigned i = 0; i < size; i++)
        manifest[i] = input[i];
    const char *cursor = manifest;
    literal(&cursor, "WARM1 ");
    uint64_t count = number(&cursor, '\n');
    if (count > 2)
        fail("inventory");
    for (unsigned i = 0; i < count; i++)
        read_row(&cursor, i);
    if (cursor != manifest + size)
        fail("trailing manifest data");
    enable_cpu_paging();
    for (unsigned i = 0; i < count; i++) {
        const struct sample *r = &rows[i];
        uint32_t bar = pci(r->slot, 0x14), command = pci(r->slot, 4);
        uint64_t base = ((uint64_t)pci(r->slot, 0x18) << 32) | (bar & ~15u);
        if (pci(r->slot, 0) != 0x220410de || !(command & 2) || (bar & 15) != 12 || base != r->base)
            fail("local PCI identity or decode");
        /* No GPU page tables or device configuration writes. */
        uint64_t address = base + r->offset;
        pages[0] = address | 0x19;
        pages[1] = (address + 4096) | 0x19;
        __asm__ volatile("mov %0,%%cr3" ::"r"((uintptr_t)pdpt) : "memory");
        char actual[65];
        digest((const volatile uint32_t *)0x40000000u, actual);
        say("WARM native slot=");
        say(r->slot == 6 ? "06" : "08");
        say(" sha256=");
        say(actual);
        say(" bus_master=");
        put((command & 4) ? '1' : '0');
        put('\n');
        for (unsigned j = 0; j < 64; j++)
            if (actual[j] != r->expected[j])
                fail("local bytes changed");
    }
    say("WARM native complete\n");
    stop(16);
}

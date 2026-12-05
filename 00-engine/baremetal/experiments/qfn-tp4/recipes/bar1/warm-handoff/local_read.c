/* Diagnostic receiver for the sender's one owned, live 8 KiB object on each assigned GPU.
 * Only inbound CPU reads of this device's BAR1. Never enables MMIO or DMA. */
#define _FILE_OFFSET_BITS 64
#include <fcntl.h>
#include <inttypes.h>
#include <linux/pci_regs.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

int main(int argc, char **argv)
{
    enum { bytes = 8192 };
    if (argc != 4 || (strcmp(argv[1], "0000:00:06.0") && strcmp(argv[1], "0000:00:08.0") &&
                      strcmp(argv[1], "0000:01:00.0") && strcmp(argv[1], "0000:02:00.0")))
        return 2;
    char directory[80], extra;
    snprintf(directory, sizeof directory, "/sys/bus/pci/devices/%s", argv[1]);
    int device = open(directory, O_DIRECTORY | O_RDONLY);
    struct stat st;
    if (device < 0 || !fstatat(device, "driver", &st, 0))
        return 1;
    int config = openat(device, "config", O_RDONLY);
    uint16_t id[3];
    if (config < 0 || pread(config, id, sizeof id, 0) != sizeof id || id[0] != 0x10de ||
        id[1] != 0x2204)
        return 1;
    fprintf(stderr, "WARM receiver PCI %s command=%04x memory=%d bus_master=%d\n", argv[1], id[2],
            !!(id[2] & PCI_COMMAND_MEMORY), !!(id[2] & PCI_COMMAND_MASTER));
    if (!(id[2] & PCI_COMMAND_MEMORY))
        return 3;
    uint64_t physical, offset, start, span, begin, end, flags;
    unsigned length;
    if (sscanf(argv[2], "%" SCNx64 "-%" SCNx64 "-%" SCNx64 "-%" SCNx64 "-%u%c", &physical, &offset,
               &start, &span, &length, &extra) != 5 ||
        length != bytes || physical % 4096 || offset % 4096 || offset < start ||
        physical != offset - start || span < bytes || physical > span - bytes ||
        span > (UINT64_C(24) << 30))
        return 1;
    int resources = openat(device, "resource", O_RDONLY);
    FILE *f = resources < 0 ? NULL : fdopen(resources, "r");
    char line[180], tuple[130];
    if (!f || !fgets(line, sizeof line, f) || !fgets(line, sizeof line, f) ||
        sscanf(line, "%" SCNx64 " %" SCNx64 " %" SCNx64, &begin, &end, &flags) != 3)
        return 1;
    snprintf(tuple, sizeof tuple, "%016" PRIx64 "-%016" PRIx64 "-%016" PRIx64, begin, end, flags);
    if (strcmp(tuple, argv[3]) || !begin || end < begin || end - begin < bytes - 1 ||
        offset > end - begin - (bytes - 1) || !(flags & 0x200) || !(flags & 0x2000))
        return 1;
    int bar = openat(device, "resource1", O_RDONLY);
    if (bar < 0) {
        perror("open local BAR1");
        return 1;
    }
    volatile const uint32_t *view = mmap(NULL, bytes, PROT_READ, MAP_SHARED, bar, (off_t)offset);
    if (view == MAP_FAILED) {
        perror("one local BAR1 view");
        return 1;
    }
    uint32_t snapshot[bytes / sizeof(uint32_t)];
    for (size_t i = 0; i < bytes / sizeof(uint32_t); ++i)
        snapshot[i] = view[i];
    if (munmap((void *)view, bytes) || close(bar))
        return 1;
    FILE *out = fopen("observed", "wbx");
    return !out || fwrite(snapshot, 1, bytes, out) != bytes || fclose(out);
}

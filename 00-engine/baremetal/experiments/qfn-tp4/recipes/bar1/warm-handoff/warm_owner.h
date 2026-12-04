/* One isolated guest, one local RM allocation. Both reads use a live RM handle. */
static void warm_owner(int ctl, NvHandle client, NvHandle device, const struct view_control *info,
                       int sender)
{
    enum { bytes = 8192 };
    uint32_t pattern[bytes / sizeof(uint32_t)], observed[bytes / sizeof(uint32_t)];
    NV_MEMORY_ALLOCATION_PARAMS p = {.owner = client,
                                     .type = NVOS32_TYPE_IMAGE,
                                     .size = bytes,
                                     .numaNode = -1,
                                     .attr = (NVOS32_ATTR_PHYSICALITY_CONTIGUOUS << 27) |
                                             (NVOS32_ATTR_PAGE_SIZE_4KB << 23)};
    NvHandle memory = allocate(ctl, client, device, NV01_MEMORY_LOCAL_USER, &p, sizeof p);
    if (!memory || p.size != bytes || p.limit != bytes - 1) {
        fprintf(stderr, "unexpected local allocation geometry\n");
        exit(1);
    }
    struct cpu_view writer = map_view(ctl, info->node, client, device, memory, bytes, 1);
    struct cpu_view reader = map_view(ctl, info->node, client, device, memory, bytes, 0);
    report_view(ctl, client, info, &writer, "owner");
    NV2080_CTRL_FB_GET_BAR1_OFFSET_PARAMS offset = {.cpuVirtAddress = writer.params.pLinearAddress};
    control(ctl, client, info->subdevice, NV2080_CTRL_CMD_FB_GET_BAR1_OFFSET, &offset,
            sizeof offset, "owner mapping offset");
    uint64_t start = info->window->staticBar1StartOffset, span = info->window->staticBar1Size;
    uint64_t address = offset.gpuVirtAddress;
    if (!info->window->bStaticBar1Enabled || address < start || span < bytes ||
        address - start > span - bytes) {
        fprintf(stderr, "allocation has no validated static owner view\n");
        exit(1);
    }
    char location[128];
    snprintf(location, sizeof location, "%llx-%llx-%llx-%llx-%u", (unsigned long long)p.offset,
             (unsigned long long)address, (unsigned long long)start, (unsigned long long)span,
             bytes);
    FILE *meta = fopen("location", "wx");
    if (!meta || fprintf(meta, "%s\n", location) < 0 || fclose(meta))
        exit(1);
    if (!sender) {
        char expected[128];
        FILE *file = fopen("expected-location", "r");
        if (!file || fscanf(file, "%127s", expected) != 1 || fclose(file))
            exit(1);
        if (strcmp(expected, location)) {
            puts("WARM different allocation range");
            goto release;
        }
    } else {
        FILE *random = fopen("/dev/urandom", "rb");
        if (!random || fread(pattern, 1, bytes, random) != bytes || fclose(random))
            exit(1);
        for (size_t i = 0; i < bytes / sizeof(uint32_t); i++)
            writer.words[i] = pattern[i];
        __sync_synchronize();
    }
    for (size_t i = 0; i < bytes / sizeof(uint32_t); i++)
        observed[i] = reader.words[i];
    if (sender && memcmp(pattern, observed, bytes)) {
        fprintf(stderr, "pre-handoff local readback mismatch\n");
        exit(1);
    }
    FILE *snapshot = fopen("observed", "wbx");
    if (!snapshot || fwrite(observed, 1, bytes, snapshot) != bytes || fclose(snapshot))
        exit(1);
    if (sender) {
        /* The parent transfers only identity, location and SHA-256 in the command line. */
        FILE *ready = fopen("ready", "wx");
        if (!ready || fclose(ready))
            exit(1);
        for (;;)
            pause();
    }
release:
    unmap_view(ctl, &reader);
    unmap_view(ctl, &writer);
    NVOS00_PARAMETERS release = {.hRoot = client, .hObjectParent = device, .hObjectOld = memory};
    int rc = ioctl(ctl, _IOWR(NV_IOCTL_MAGIC, NV_ESC_RM_FREE, NVOS00_PARAMETERS), &release);
    check(rc, release.status, "release diagnostic allocation");
}

/* Report the Linux RM static framebuffer window for one named PCI device. */
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <nv-ioctl.h>
#include <nv_escape.h>
#include <nvos.h>
#include <nv-unix-nvos-params-wrappers.h>
#include <class/cl0000.h>
#include <class/cl0040.h>
#include <class/cl0080.h>
#include <class/cl2080.h>
#include <ctrl/ctrl0000/ctrl0000gpu.h>
#include <ctrl/ctrl0000/ctrl0000system.h>
#include <ctrl/ctrl2080/ctrl2080fb.h>

static void check(int rc, NvU32 status, const char *name)
{
    if (rc < 0) {
        perror(name);
        exit(1);
    }
    if (status) {
        fprintf(stderr, "%s returned RM status %#x\n", name, status);
        exit(1);
    }
}

static NvHandle allocate(int fd, NvHandle client, NvHandle parent,
                         NvU32 cls, void *params, NvU32 bytes)
{
    NVOS21_PARAMETERS request = {.hRoot=client, .hObjectParent=parent,
        .hClass=cls, .pAllocParms=params, .paramsSize=bytes};
    int rc = ioctl(fd, _IOWR(NV_IOCTL_MAGIC, NV_ESC_RM_ALLOC, NVOS21_PARAMETERS), &request);
    check(rc, request.status, "RM allocate handle");
    return request.hObjectNew;
}

static void control(int fd, NvHandle client, NvHandle obj, NvU32 cmd,
                    void *params, NvU32 bytes, const char *name)
{
    NVOS54_PARAMETERS request = {.hClient=client, .hObject=obj, .cmd=cmd,
        .params=params, .paramsSize=bytes};
    int rc = ioctl(fd, _IOWR(NV_IOCTL_MAGIC, NV_ESC_RM_CONTROL, NVOS54_PARAMETERS), &request);
    check(rc, request.status, name);
}

struct cpu_view {
    int map_fd;
    NVOS33_PARAMETERS params;
    volatile uint32_t *words;
};

struct view_control {
    const char *node;
    NvHandle subdevice;
    const nv_ioctl_card_info_t *card;
    const NV2080_CTRL_FB_GET_STATIC_BAR1_INFO_PARAMS *window;
    int report_placement;
};

/* Query the existing CPU mapping while the memory handle and both FDs are live. */
static void report_view(int ctl, NvHandle client, const struct view_control *control_info,
                        const struct cpu_view *view, const char *name)
{
    NV2080_CTRL_FB_GET_BAR1_OFFSET_PARAMS offset = {.cpuVirtAddress = view->params.pLinearAddress};
    control(ctl, client, control_info->subdevice, NV2080_CTRL_CMD_FB_GET_BAR1_OFFSET,
            &offset, sizeof offset, "BAR1 offset of owned CPU mapping");
    uint64_t size = control_info->card->fb_size;
    uint64_t relative = offset.gpuVirtAddress;
    uint64_t bytes = view->params.length;
    if (relative >= size || bytes > size - relative) {
        fprintf(stderr, "%s offset %#" PRIx64 " outside enumerated BAR1 length %#" PRIx64 "\n",
                name, relative, size);
        exit(1);
    }
    const NV2080_CTRL_FB_GET_STATIC_BAR1_INFO_PARAMS *window = control_info->window;
    uint64_t start = window->staticBar1StartOffset, span = window->staticBar1Size;
    int inside = window->bStaticBar1Enabled && relative >= start &&
                 relative - start < span && bytes <= span - (relative - start);
    printf("%s aperture_offset=%#" PRIx64 " bytes=%" PRIu64 " inside_static_window=%s\n",
           name, relative, bytes, inside ? "yes" : "no");
}

static struct cpu_view map_view(int ctl, const char *node, NvHandle client,
                                NvHandle device, NvHandle memory, NvU64 bytes, int writable)
{
    struct cpu_view view = {.map_fd = open(node, O_RDWR | O_CLOEXEC)};
    check(view.map_fd, 0, "open mapping fd");
    nv_ioctl_nvos33_parameters_with_fd map = {
        .fd = view.map_fd,
        .params = {.hClient = client, .hDevice = device, .hMemory = memory,
                   .length = bytes, .flags = writable ? NVOS33_FLAGS_ACCESS_READ_WRITE
                                                     : NVOS33_FLAGS_ACCESS_READ_ONLY}
    };
    int rc = ioctl(ctl, _IOWR(NV_IOCTL_MAGIC, NV_ESC_RM_MAP_MEMORY,
                               nv_ioctl_nvos33_parameters_with_fd), &map);
    check(rc, map.params.status, "RM map owned framebuffer object");
    view.params = map.params;
    view.words = mmap(NULL, bytes, writable ? PROT_READ | PROT_WRITE : PROT_READ,
                      MAP_SHARED, view.map_fd, 0);
    if (view.words == MAP_FAILED) {
        perror("mmap framebuffer object");
        exit(1);
    }
    return view;
}

static void unmap_view(int ctl, struct cpu_view *view)
{
    NVOS33_PARAMETERS *p = &view->params;
    check(munmap((void *)view->words, p->length), 0, "munmap framebuffer object");
    NVOS34_PARAMETERS unmap = {.hClient = p->hClient, .hDevice = p->hDevice,
        .hMemory = p->hMemory, .pLinearAddress = p->pLinearAddress};
    int rc = ioctl(ctl, _IOWR(NV_IOCTL_MAGIC, NV_ESC_RM_UNMAP_MEMORY, NVOS34_PARAMETERS), &unmap);
    check(rc, unmap.status, "RM unmap framebuffer object");
    check(close(view->map_fd), 0, "close mapping fd");
}

static void check_cpu_views(int ctl, const struct view_control *info, NvHandle client, NvHandle device,
                            NvHandle memory, NvU64 bytes)
{
    struct cpu_view writer = map_view(ctl, info->node, client, device, memory, bytes, 1);
    struct cpu_view reader = map_view(ctl, info->node, client, device, memory, bytes, 0);
    if (info->report_placement) {
        report_view(ctl, client, info, &writer, "writer");
        report_view(ctl, client, info, &reader, "reader");
    }
    for (uint32_t generation = 1; generation <= 2; generation++) {
        uint32_t seed = generation * UINT32_C(0x6d2b79f5);
        for (uint32_t i = 0; i < bytes / sizeof(uint32_t); i++)
            writer.words[i] = seed ^ (i * UINT32_C(0x45d9f3b));
        __sync_synchronize();
        for (uint32_t i = 0; i < bytes / sizeof(uint32_t); i++) {
            if (reader.words[i] != (seed ^ (i * UINT32_C(0x45d9f3b)))) {
                fprintf(stderr, "CPU view mismatch in generation %u word %u\n", generation, i);
                exit(1);
            }
        }
    }
    unmap_view(ctl, &reader);
    unmap_view(ctl, &writer);
    printf("CPU views matched two %" PRIu64 "-byte generations and unmapped\n", (uint64_t)bytes);
}

static void check_backing(int fd, NvHandle client, NvHandle device, NvU64 requested,
                          const struct view_control *view_info)
{
    NV_MEMORY_ALLOCATION_PARAMS params = {
        .owner=client, .type=NVOS32_TYPE_IMAGE, .size=requested, .numaNode=-1,
        .attr=(NVOS32_ATTR_PHYSICALITY_CONTIGUOUS << 27) | (NVOS32_ATTR_PAGE_SIZE_4KB << 23)
    };
    NvHandle memory = allocate(fd, client, device, NV01_MEMORY_LOCAL_USER, &params, sizeof params);
    if (!memory || params.size < requested || params.limit != params.size - 1) {
        fprintf(stderr, "inconsistent allocation result\n");
        exit(1);
    }
    if (view_info)
        check_cpu_views(fd, view_info, client, device, memory, requested);
    NVOS00_PARAMETERS release = {.hRoot=client, .hObjectParent=device, .hObjectOld=memory};
    int rc = ioctl(fd, _IOWR(NV_IOCTL_MAGIC, NV_ESC_RM_FREE, NVOS00_PARAMETERS), &release);
    check(rc, release.status, "release framebuffer allocation");
    printf("requested=%" PRIu64 " granted=%" PRIu64 " released=yes\n",
           (uint64_t)requested, (uint64_t)params.size);
}

static void card_bdf(const nv_ioctl_card_info_t *card, char bdf[32])
{
    nv_pci_info_t pci = card->pci_info;
    snprintf(bdf, 32, "%04x:%02x:%02x.%u", pci.domain, pci.bus, pci.slot, pci.function);
}

static int open_card(int ctl, const nv_ioctl_card_info_t *card, char node[32])
{
    snprintf(node, 32, "/dev/nvidia%u", card->minor_number);
    int gpu = open(node, O_RDWR | O_CLOEXEC);
    check(gpu, 0, "open GPU");
    nv_ioctl_register_fd_t reg = {.ctl_fd = ctl};
    check(ioctl(gpu, _IOWR(NV_IOCTL_MAGIC, NV_ESC_REGISTER_FD, reg), &reg), 0, "register fd");
    return gpu;
}

/* Public pair query. RM determines the actual topology from the two GPU IDs. */
static int report_pair(int ctl, const nv_ioctl_card_info_t *cards, size_t count,
                       const char *first, const char *second)
{
    const char *names[] = {first, second};
    int fds[2];
    NvHandle client = allocate(ctl, 0, 0, NV01_ROOT, NULL, 0);
    NV0000_CTRL_SYSTEM_GET_P2P_CAPS_V2_PARAMS caps = {.gpuCount = 2};
    if (strcmp(first, second) == 0) {
        fprintf(stderr, "peer report requires two distinct devices\n");
        return 2;
    }
    for (unsigned target = 0; target < 2; target++) {
        size_t i;
        for (i = 0; i < count; i++) {
            char bdf[32], node[32];
            if (!cards[i].valid)
                continue;
            card_bdf(&cards[i], bdf);
            if (strcmp(names[target], bdf))
                continue;
            fds[target] = open_card(ctl, &cards[i], node);
            caps.gpuIds[target] = cards[i].gpu_id;
            NV0000_CTRL_GPU_GET_ID_INFO_V2_PARAMS id = {.gpuId = cards[i].gpu_id};
            control(ctl, client, client, NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2, &id, sizeof id, "GPU ID info");
            NV0080_ALLOC_PARAMETERS dev = {.deviceId = id.deviceInstance};
            allocate(ctl, client, client, NV01_DEVICE_0, &dev, sizeof dev);
            break;
        }
        if (i == count) {
            fprintf(stderr, "%s absent from NVIDIA card inventory\n", names[target]);
            return 1;
        }
    }
    memset(caps.p2pCapsStatus, 0xff, sizeof caps.p2pCapsStatus);
    control(ctl, client, client, NV0000_CTRL_CMD_SYSTEM_GET_P2P_CAPS_V2,
            &caps, sizeof caps, "pair capability report");
    printf("RM pair %s %s flags=%#x read=%u write=%u pci=%u pci_bar1=%u nvlink=%u\n",
           first, second, caps.p2pCaps, caps.p2pCapsStatus[NV0000_CTRL_P2P_CAPS_INDEX_READ],
           caps.p2pCapsStatus[NV0000_CTRL_P2P_CAPS_INDEX_WRITE],
           caps.p2pCapsStatus[NV0000_CTRL_P2P_CAPS_INDEX_PCI],
           caps.p2pCapsStatus[NV0000_CTRL_P2P_CAPS_INDEX_PCI_BAR1],
           caps.p2pCapsStatus[NV0000_CTRL_P2P_CAPS_INDEX_NVLINK]);
    close(fds[1]);
    close(fds[0]);
    return 0;
}

#ifdef QFN_WARM_HANDOFF
#include "warm-handoff/warm_owner.h"
#endif

int main(int argc, char **argv)
{
    int backing = argc == 3 && strcmp(argv[2], "--backing-control") == 0;
    int views = argc == 3 && strcmp(argv[2], "--cpu-views") == 0;
    int placement = argc == 3 && strcmp(argv[2], "--view-placement") == 0;
    int pair = argc == 4 && strcmp(argv[1], "--peer-report") == 0;
    int warm = 0;
#ifdef QFN_WARM_HANDOFF
    warm = argc == 3 && (!strcmp(argv[2], "--warm-write") || !strcmp(argv[2], "--warm-read"));
#endif
    if (argc != 2 && !backing && !views && !placement && !pair && !warm) {
        fprintf(stderr, "usage: %s 0000:bb:dd.f [--backing-control|--cpu-views|--view-placement]\n", argv[0]);
        fprintf(stderr, "       %s --peer-report first-bdf second-bdf\n", argv[0]);
        return 2;
    }
    int ctl = open("/dev/nvidiactl", O_RDWR | O_CLOEXEC);
    check(ctl, 0, "open nvidiactl");
    nv_ioctl_card_info_t cards[NV0000_CTRL_GPU_MAX_ATTACHED_GPUS] = {0};
    check(ioctl(ctl, _IOWR(NV_IOCTL_MAGIC, NV_ESC_CARD_INFO, cards), cards), 0, "card inventory");
    if (pair) {
        int result = report_pair(ctl, cards, sizeof cards / sizeof cards[0], argv[2], argv[3]);
        close(ctl);
        return result;
    }
    for (unsigned i = 0; i < sizeof(cards)/sizeof(cards[0]); i++) {
        if (!cards[i].valid)
            continue;
        char bdf[32], node[32];
        card_bdf(&cards[i], bdf);
        if (strcmp(bdf, argv[1]))
            continue;
        int gpu = open_card(ctl, &cards[i], node);
        NvHandle client = allocate(ctl, 0, 0, NV01_ROOT, NULL, 0);
        NV0000_CTRL_GPU_GET_ID_INFO_V2_PARAMS id = {.gpuId=cards[i].gpu_id};
        control(ctl, client, client, NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2, &id, sizeof id, "GPU ID info");
        NV0080_ALLOC_PARAMETERS dev = {.deviceId=id.deviceInstance};
        NvHandle device = allocate(ctl, client, client, NV01_DEVICE_0, &dev, sizeof dev);
        NV2080_ALLOC_PARAMETERS sub = {.subDeviceId=id.subDeviceInstance};
        NvHandle subdevice = allocate(ctl, client, device, NV20_SUBDEVICE_0, &sub, sizeof sub);
        NV2080_CTRL_FB_GET_STATIC_BAR1_INFO_PARAMS info = {0};
        control(ctl, client, subdevice, NV2080_CTRL_CMD_FB_GET_STATIC_BAR1_INFO,
                &info, sizeof info, "static BAR1 info");
        printf("%s enabled=%u write_combined=%u start=%#" PRIx64 " size=%#" PRIx64 "\n",
               bdf, info.bStaticBar1Enabled, info.bStaticBar1WriteCombined,
               (uint64_t)info.staticBar1StartOffset, (uint64_t)info.staticBar1Size);
#ifdef QFN_WARM_HANDOFF
        if (warm) {
            const struct view_control local = {.node=node, .subdevice=subdevice, .card=&cards[i], .window=&info};
            warm_owner(ctl, client, device, &local, !strcmp(argv[2], "--warm-write"));
        }
#endif
        if (backing) {
            check_backing(ctl, client, device, 8192, NULL);
            check_backing(ctl, client, device, 65536, NULL);
        }
        if (views || placement) {
            struct view_control view_info = {.node = node, .subdevice = subdevice,
                .card = &cards[i], .window = &info, .report_placement = placement};
            check_backing(ctl, client, device, 8192, &view_info);
        }
        close(gpu);
        close(ctl);
        return 0;
    }
    fprintf(stderr, "%s absent from NVIDIA card inventory\n", argv[1]);
    return 1;
}

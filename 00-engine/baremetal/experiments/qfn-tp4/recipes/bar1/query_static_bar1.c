/* Report the Linux RM static framebuffer window for one named PCI device. */
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include <nv-ioctl.h>
#include <nv_escape.h>
#include <nvos.h>
#include <class/cl0000.h>
#include <class/cl0040.h>
#include <class/cl0080.h>
#include <class/cl2080.h>
#include <ctrl/ctrl0000/ctrl0000gpu.h>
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

static void check_backing(int fd, NvHandle client, NvHandle device, NvU64 requested)
{
    NV_MEMORY_ALLOCATION_PARAMS params = {
        .owner=client, .type=NVOS32_TYPE_IMAGE, .size=requested, .numaNode=-1,
        .attr=(NVOS32_ATTR_PHYSICALITY_CONTIGUOUS << 27) | (NVOS32_ATTR_PAGE_SIZE_4KB << 23)
    };
    NvHandle memory = allocate(fd, client, device, NV01_MEMORY_LOCAL_USER, &params, sizeof params);
    NVOS00_PARAMETERS release = {.hRoot=client, .hObjectParent=device, .hObjectOld=memory};
    int rc = ioctl(fd, _IOWR(NV_IOCTL_MAGIC, NV_ESC_RM_FREE, NVOS00_PARAMETERS), &release);
    check(rc, release.status, "release framebuffer allocation");
    if (!memory || params.size < requested || params.limit != params.size - 1) {
        fprintf(stderr, "inconsistent allocation result\n");
        exit(1);
    }
    printf("requested=%" PRIu64 " granted=%" PRIu64 " released=yes\n",
           (uint64_t)requested, (uint64_t)params.size);
}

int main(int argc, char **argv)
{
    int backing = argc == 3 && strcmp(argv[2], "--backing-control") == 0;
    if (argc != 2 && !backing) {
        fprintf(stderr, "usage: %s 0000:bb:dd.f [--backing-control]\n", argv[0]);
        return 2;
    }
    int ctl = open("/dev/nvidiactl", O_RDWR | O_CLOEXEC);
    check(ctl, 0, "open nvidiactl");
    nv_ioctl_card_info_t cards[NV0000_CTRL_GPU_MAX_ATTACHED_GPUS] = {0};
    check(ioctl(ctl, _IOWR(NV_IOCTL_MAGIC, NV_ESC_CARD_INFO, cards), cards), 0, "card inventory");
    for (unsigned i = 0; i < sizeof(cards)/sizeof(cards[0]); i++) {
        if (!cards[i].valid)
            continue;
        nv_pci_info_t pci = cards[i].pci_info;
        char bdf[32], node[32];
        snprintf(bdf, sizeof bdf, "%04x:%02x:%02x.%u", pci.domain, pci.bus, pci.slot, pci.function);
        if (strcmp(bdf, argv[1]))
            continue;
        snprintf(node, sizeof node, "/dev/nvidia%u", cards[i].minor_number);
        int gpu = open(node, O_RDWR | O_CLOEXEC);
        check(gpu, 0, "open GPU");
        nv_ioctl_register_fd_t reg = {.ctl_fd=ctl};
        check(ioctl(gpu, _IOWR(NV_IOCTL_MAGIC, NV_ESC_REGISTER_FD, reg), &reg), 0, "register fd");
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
        if (backing) {
            check_backing(ctl, client, device, 8192);
            check_backing(ctl, client, device, 65536);
        }
        close(gpu);
        close(ctl);
        return 0;
    }
    fprintf(stderr, "%s absent from NVIDIA card inventory\n", argv[1]);
    return 1;
}

/* Local work and public peer capability queries in the receiving stock CUDA driver. */
#include <cuda.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void check(CUresult rc, const char *operation)
{
    if (rc != CUDA_SUCCESS) {
        const char *name = "unknown";
        cuGetErrorName(rc, &name);
        fprintf(stderr, "WARM CUDA %s failed %d %s\n", operation, (int)rc, name);
        exit(1);
    }
}

static void compute(CUdevice device, const char *bus, uint32_t salt)
{
    enum { words = 256 };
    uint32_t input[words], output[words];
    CUcontext context;
    CUmodule module;
    CUfunction kernel;
    CUdeviceptr buffer;
    check(cuDevicePrimaryCtxRetain(&context, device), "retain context");
    check(cuCtxSetCurrent(context), "select context");
    check(cuModuleLoad(&module, "/probe.cubin"), "load SM86 cubin");
    check(cuModuleGetFunction(&kernel, module, "transform"), "get kernel");
    check(cuMemAlloc(&buffer, sizeof input), "allocate local VRAM");
    for (unsigned i = 0; i < words; ++i) input[i] = (i + salt) * UINT32_C(0x45d9f3b);
    check(cuMemcpyHtoD(buffer, input, sizeof input), "write fresh input");
    void *args[] = {&buffer, &salt};
    check(cuLaunchKernel(kernel, 1, 1, 1, words, 1, 1, 0, NULL, args, NULL), "launch");
    check(cuCtxSynchronize(), "synchronize");
    check(cuMemcpyDtoH(output, buffer, sizeof output), "read result");
    for (unsigned i = 0; i < words; ++i) {
        if (output[i] != ((input[i] * 17 + salt) ^ i)) {
            fprintf(stderr, "WARM CUDA mismatch %s word=%u\n", bus, i);
            exit(1);
        }
    }
    check(cuMemFree(buffer), "free local VRAM");
    check(cuModuleUnload(module), "unload module");
    check(cuCtxSetCurrent(NULL), "release current context");
    check(cuDevicePrimaryCtxRelease(device), "release context");
    printf("WARM CUDA local %s verified=256 fresh_words\n", bus);
}

int main(int argc, char **argv)
{
    if (argc == 2 && !strcmp(argv[1], "--loader-check")) {
        puts("WARM CUDA receiver libraries loaded");
        return 0;
    }
    if (argc != 1) return 2;
    const char *bus[] = {"0000:01:00.0", "0000:02:00.0"};
    CUdevice devices[2];
    int count;
    check(cuInit(0), "initialize");
    check(cuDeviceGetCount(&count), "inventory");
    if (count != 2) return 1;
    for (unsigned i = 0; i < 2; ++i) {
        check(cuDeviceGetByPCIBusId(&devices[i], bus[i]), "select known GPU");
        compute(devices[i], bus[i], 101 + 1009 * i);
    }
    for (unsigned i = 0; i < 2; ++i) {
        int can_access;
        check(cuDeviceCanAccessPeer(&can_access, devices[i], devices[1-i]), "query peer");
        printf("WARM CUDA peer from=%s to=%s available=%d\n", bus[i], bus[1-i], can_access);
    }
    return 0;
}

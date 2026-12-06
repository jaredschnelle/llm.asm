/* Local compute and optional fresh-allocation peer tests in the receiving CUDA driver. */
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

enum { words = 256, guard = 16, extent = words + 2 * guard };
struct sample {
    CUcontext owner;
    CUdeviceptr ptr;
    uint32_t expected[extent];
};

static void verify_sample(const struct sample *s, const char *role)
{
    uint32_t actual[extent];
    check(cuCtxSetCurrent(s->owner), "select allocation owner");
    check(cuMemcpyDtoH(actual, s->ptr, sizeof actual), "read complete allocation");
    for (unsigned i = 0; i < extent; ++i) {
        if (actual[i] != s->expected[i]) {
            fprintf(stderr, "WARM CUDA %s mismatch word=%u expected=%08x observed=%08x\n",
                    role, i, s->expected[i], actual[i]);
            exit(1);
        }
    }
}

static void launch_copy(CUfunction kernel, const struct sample *src, const struct sample *dst)
{
    CUdeviceptr a = src->ptr + guard * sizeof(uint32_t), b = dst->ptr + guard * sizeof(uint32_t);
    void *args[] = {&a, &b};
    check(cuLaunchKernel(kernel, 1, 1, 1, words, 1, 1, 0, NULL, args, NULL), "launch peer copy kernel");
}

static void peer_payload(CUdevice initiator, CUdevice peer, const char *from, const char *to)
{
    CUcontext local, remote;
    CUmodule module;
    CUfunction kernel;
    uint32_t challenge[extent];
    FILE *random = fopen("/dev/urandom", "rb");
    if (!random || fread(challenge, sizeof challenge, 1, random) != 1 || fclose(random)) {
        fprintf(stderr, "WARM CUDA could not obtain fresh challenge\n");
        exit(1);
    }
    check(cuDevicePrimaryCtxRetain(&local, initiator), "retain initiator");
    check(cuDevicePrimaryCtxRetain(&remote, peer), "retain peer");
    /* Two immutable sources and three independent sinks. The SM and API copies cannot
       pass by reusing an earlier destination. All comparisons include both guards. */
    enum { local_src, remote_src, local_dst, remote_dst, api_dst, buffers };
    struct sample s[buffers] = {0};
    const char *roles[] = {"local source", "remote source", "local SM destination",
                           "remote SM destination", "remote API destination"};
    for (unsigned i = 0; i < buffers; ++i) {
        s[i].owner = (i == local_src || i == local_dst) ? local : remote;
        check(cuCtxSetCurrent(s[i].owner), "select allocation owner");
        check(cuMemAlloc(&s[i].ptr, sizeof challenge), "allocate fresh peer fixture");
        for (unsigned j = 0; j < extent; ++j)
            s[i].expected[j] = challenge[j] ^ ((i + 1) * UINT32_C(0x9e3779b9));
        check(cuMemcpyHtoD(s[i].ptr, s[i].expected, sizeof challenge), "initialize source and guards");
    }
    check(cuCtxSetCurrent(local), "select peer initiator");
    check(cuCtxEnablePeerAccess(remote, 0), "enable advertised peer access");
    check(cuModuleLoad(&module, "/probe.cubin"), "load peer cubin");
    check(cuModuleGetFunction(&kernel, module, "copy_words"), "get peer kernel");
    launch_copy(kernel, &s[remote_src], &s[local_dst]);
    launch_copy(kernel, &s[local_src], &s[remote_dst]);
    check(cuCtxSynchronize(), "finish peer load and store");
    const size_t bytes = words * sizeof(uint32_t);
    memcpy(s[local_dst].expected + guard, s[remote_src].expected + guard, bytes);
    memcpy(s[remote_dst].expected + guard, s[local_src].expected + guard, bytes);
    for (unsigned i = 0; i < buffers; ++i) verify_sample(&s[i], roles[i]);
    printf("WARM CUDA peer-sm from=%s to=%s read_words=256 write_words=256 guard_words=16 challenge=%08x%08x\n",
           from, to, challenge[guard], challenge[guard+1]);
    check(cuCtxSetCurrent(local), "select peer-copy initiator");
    const size_t offset = guard * sizeof(uint32_t);
    check(cuMemcpyPeerAsync(s[api_dst].ptr + offset, remote, s[local_src].ptr + offset, local, bytes, NULL),
          "submit CUDA peer copy");
    check(cuCtxSynchronize(), "finish CUDA peer copy");
    memcpy(s[api_dst].expected + guard, s[local_src].expected + guard, bytes);
    for (unsigned i = 0; i < buffers; ++i) verify_sample(&s[i], roles[i]);
    printf("WARM CUDA peer-api-copy from=%s to=%s bytes=1024 guard_words=16\n", from, to);
    check(cuCtxSetCurrent(local), "select peer initiator for cleanup");
    check(cuModuleUnload(module), "unload peer cubin");
    check(cuCtxDisablePeerAccess(remote), "release peer mapping");
    for (unsigned i = 0; i < buffers; ++i) {
        check(cuCtxSetCurrent(s[i].owner), "select owner for cleanup");
        check(cuMemFree(s[i].ptr), "free peer fixture");
    }
    check(cuCtxSetCurrent(NULL), "release current peer context");
    check(cuDevicePrimaryCtxRelease(peer), "release peer context");
    check(cuDevicePrimaryCtxRelease(initiator), "release initiator context");
}

int main(int argc, char **argv)
{
    if (argc == 2 && !strcmp(argv[1], "--loader-check")) {
        puts("WARM CUDA receiver libraries loaded");
        return 0;
    }
    int payload = argc == 2 && !strcmp(argv[1], "--peer-payload");
    if (argc != 1 && !payload) return 2;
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
        if (payload) {
            if (can_access) peer_payload(devices[i], devices[1-i], bus[i], bus[1-i]);
            else printf("WARM CUDA peer-payload from=%s to=%s skipped=unavailable\n", bus[i], bus[1-i]);
        }
    }
    return 0;
}

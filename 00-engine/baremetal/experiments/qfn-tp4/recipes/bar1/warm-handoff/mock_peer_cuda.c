/* CPU-only driver double for test_gpu_probe.py. Device pointers belong to one of two owners. */
#include <assert.h>
#include <cuda.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static char contexts[2], module, transform, copy;
static int refs[2], current = -1, enabled[2];
struct allocation { CUdeviceptr base; size_t size; int owner; };
static struct allocation memory[6];

static int owner(CUcontext ctx)
{
    if (ctx == (CUcontext)&contexts[0]) return 0;
    assert(ctx == (CUcontext)&contexts[1]);
    return 1;
}
static int advertised(int device)
{
    return (atoi(getenv("PROBE_TEST_MASK")) >> device) & 1;
}
static int fault(const char *name)
{
    const char *f = getenv("PROBE_TEST_FAULT");
    return f && strcmp(f, name) == 0;
}
static struct allocation *allocation(CUdeviceptr p, size_t n)
{
    for (unsigned i = 0; i < 6; ++i) {
        struct allocation *m = &memory[i];
        if (m->base && p >= m->base && n <= m->size && p - m->base <= m->size - n) return m;
    }
    abort();
}

CUresult cuInit(unsigned flags) { assert(!flags); return CUDA_SUCCESS; }
CUresult cuGetErrorName(CUresult rc, const char **s) { (void)rc; *s="injected"; return CUDA_SUCCESS; }
CUresult cuDeviceGetCount(int *count) { *count=2; return CUDA_SUCCESS; }
CUresult cuDeviceGetByPCIBusId(CUdevice *dev, const char *bus)
{
    if (!strcmp(bus,"0000:01:00.0")) *dev=0;
    else { assert(!strcmp(bus,"0000:02:00.0")); *dev=1; }
    return CUDA_SUCCESS;
}
CUresult cuDevicePrimaryCtxRetain(CUcontext *ctx, CUdevice d)
{
    assert(d==0 || d==1); ++refs[d]; *ctx=(CUcontext)&contexts[d]; return CUDA_SUCCESS;
}
CUresult cuDevicePrimaryCtxRelease(CUdevice d)
{
    assert(refs[d]==1 && current==-1 && !enabled[d]);
    for (unsigned i=0;i<6;++i) assert(!memory[i].base || memory[i].owner!=d);
    --refs[d]; return CUDA_SUCCESS;
}
CUresult cuCtxSetCurrent(CUcontext ctx)
{
    current=ctx ? owner(ctx) : -1; assert(current==-1 || refs[current]); return CUDA_SUCCESS;
}
CUresult cuCtxSynchronize(void) { assert(current>=0); return CUDA_SUCCESS; }
CUresult cuModuleLoad(CUmodule *m,const char *path)
{
    assert(current>=0 && !strcmp(path,"/probe.cubin")); *m=(CUmodule)&module; return CUDA_SUCCESS;
}
CUresult cuModuleGetFunction(CUfunction *f, CUmodule m, const char *name)
{
    assert(m==(CUmodule)&module);
    if (!strcmp(name,"transform")) *f=(CUfunction)&transform;
    else {assert(!strcmp(name,"copy_words")); *f=(CUfunction)&copy;}
    return CUDA_SUCCESS;
}
CUresult cuModuleUnload(CUmodule m) { assert(m==(CUmodule)&module); return CUDA_SUCCESS; }
CUresult cuMemAlloc(CUdeviceptr *out, size_t size)
{
    assert(current>=0);
    for (unsigned i=0; i<6; ++i) if (!memory[i].base) {
        *out=(CUdeviceptr)(uintptr_t)malloc(size); assert(*out);
        memory[i]=(struct allocation){*out,size,current};
        return CUDA_SUCCESS;
    }
    abort();
}
CUresult cuMemFree(CUdeviceptr p)
{
    struct allocation *m=allocation(p,1); assert(p==m->base && m->owner==current);
    free((void *)(uintptr_t)p); m->base=0; return CUDA_SUCCESS;
}
CUresult cuMemcpyHtoD(CUdeviceptr dest,const void *src,size_t n)
{
    assert(allocation(dest,n)->owner==current); memcpy((void *)(uintptr_t)dest,src,n); return CUDA_SUCCESS;
}
CUresult cuMemcpyDtoH(void *dest, CUdeviceptr src,size_t n)
{
    assert(allocation(src,n)->owner==current); memcpy(dest,(void *)(uintptr_t)src,n); return CUDA_SUCCESS;
}
CUresult cuDeviceCanAccessPeer(int *can,CUdevice a,CUdevice b)
{
    assert(a!=b && a>=0 && a<2 && b>=0 && b<2); *can=advertised(a); return CUDA_SUCCESS;
}
CUresult cuCtxEnablePeerAccess(CUcontext ctx,unsigned flags)
{
    assert(!flags && owner(ctx)!=current && advertised(current) && !enabled[current]);
    if (fault("enable")) return CUDA_ERROR_PEER_ACCESS_UNSUPPORTED;
    enabled[current]=1; return CUDA_SUCCESS;
}
CUresult cuCtxDisablePeerAccess(CUcontext ctx)
{
    assert(owner(ctx)!=current && enabled[current]); enabled[current]=0; return CUDA_SUCCESS;
}
CUresult cuLaunchKernel(CUfunction f,unsigned gx,unsigned gy,unsigned gz,unsigned x,unsigned y,unsigned z,
                        unsigned shared,CUstream stream,void **params,void **extra)
{
    assert(gx==1 && gy==1 && gz==1 && x==256 && y==1 && z==1 && !shared && !stream && !extra);
    CUdeviceptr a=*(CUdeviceptr *)params[0];
    uint32_t *src=(uint32_t *)(uintptr_t)a;
    int src_owner=allocation(a,x*4)->owner;
    if (f==(CUfunction)&transform) {
        assert(src_owner==current); uint32_t salt=*(uint32_t *)params[1];
        for (unsigned i=0;i<x;++i) src[i]=(src[i]*17+salt)^i;
    } else {
        CUdeviceptr b=*(CUdeviceptr *)params[1]; uint32_t *dst=(uint32_t *)(uintptr_t)b;
        assert(f==(CUfunction)&copy && enabled[current] && allocation(b,x*4)->owner!=src_owner);
        if (fault(src_owner==current ? "sm-write" : "sm-read")) return CUDA_SUCCESS;
        memcpy(dst,src,x*4);
        if (fault("src-change")) src[13]^=1;
        if (fault("left-guard")) dst[-1]^=1;
        if (fault("right-guard")) dst[x]^=1;
    }
    return CUDA_SUCCESS;
}
CUresult cuMemcpyPeerAsync(CUdeviceptr dst,CUcontext to,CUdeviceptr src,CUcontext from,size_t n,CUstream st)
{
    assert(!st && current==owner(from) && owner(to)!=current && enabled[current] && n==1024);
    assert(allocation(src,n)->owner==current && allocation(dst,n)->owner==owner(to));
    if (!fault("api-copy")) memcpy((void *)(uintptr_t)dst,(void *)(uintptr_t)src,n);
    if (fault("api-guard")) ((uint32_t *)(uintptr_t)dst)[n/4]^=1;
    return CUDA_SUCCESS;
}

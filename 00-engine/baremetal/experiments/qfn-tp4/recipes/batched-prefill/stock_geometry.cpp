// Optional fixture preparation for a new prompt length. Record each stock launch shape once.
#include <cupti.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <string>
namespace {
void CUPTIAPI trace(void*,CUpti_CallbackDomain,CUpti_CallbackId,const void* data) {
    const auto* call=static_cast<const CUpti_CallbackData*>(data);
    if (call->callbackSite!=CUPTI_API_ENTER || !call->symbolName) return;
    const char* n=call->symbolName;
    if (!std::strstr(n,"gemm_i8v_kernel") && !std::strstr(n,"prefill") &&
        !std::strstr(n,"dn_") && !std::strstr(n,"hc_") && !std::strstr(n,"tc2") && !std::strstr(n,"qsa_")) return;
    auto p=static_cast<const cudaLaunchKernel_v7000_params*>(call->functionParams);
    char tuple[256];
    if (std::strstr(n,"gemm_i8v_kernel"))
        std::snprintf(tuple,sizeof(tuple)," N=%d K=%d T=%d full=%d parts=%d group=%d",*(const int*)p->args[2],*(const int*)p->args[3],
                      *(const int*)p->args[6],*(const int*)p->args[12],*(const int*)p->args[13],*(const int*)p->args[14]);
    else tuple[0]=0;
    char grid[128];
    std::snprintf(grid,sizeof(grid)," grid=%u,%u,%u block=%u,%u,%u smem=%zu",p->gridDim.x,p->gridDim.y,p->gridDim.z,
                  p->blockDim.x,p->blockDim.y,p->blockDim.z,p->sharedMem);
    std::string row=std::string(n)+grid+tuple;
    static std::set<std::string> logged;
    static std::mutex gate;
    std::lock_guard<std::mutex> lock(gate);
    if (logged.insert(row).second) std::fprintf(stderr,"STOCK GEOMETRY %s\n",row.c_str());
}
__attribute__((constructor)) void observe() {
    CUpti_SubscriberHandle sub;
    if (cuptiSubscribe(&sub,trace,nullptr)!=CUPTI_SUCCESS ||
        cuptiEnableCallback(1,sub,CUPTI_CB_DOMAIN_RUNTIME_API,CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000)!=CUPTI_SUCCESS)
        std::abort();
}
}

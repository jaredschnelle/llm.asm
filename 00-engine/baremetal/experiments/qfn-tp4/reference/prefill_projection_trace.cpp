// Record only prefill MTP projection launches. Device reads occur at the next
// mixer entry, outside CUPTI callbacks and before its scratch can be reused.
#include "flash.h"
#include "prefill_projection_trace.h"
#include <cupti.h>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace prefill_trace {
namespace {
struct Launch {
    std::string name;
    std::array<unsigned,7> geometry;
    const void* output;
    int rows;
};
struct Tile {
    int rows = 0;
    const void *tokens = nullptr, *en = nullptr, *hn = nullptr;
    const void *fe = nullptr, *fh = nullptr, *combined = nullptr;
    std::vector<Launch> launches;
};
thread_local int start = 0, batch = 0, next_qsa = 0;
thread_local Tile tile;
struct Mixer {
    std::string prefix;
    int rows = 0;
    cudaStream_t stream = nullptr;
    std::vector<Launch> launches;
};
thread_local Mixer mixer;

void launch(const char* name, std::array<unsigned,7> geometry, void** args, cudaStream_t stream) {
    if (!batch || !name) return;
    if (mixer.rows) {
        if (stream==mixer.stream) mixer.launches.push_back({name,geometry,nullptr,0});
        return;
    }
    if (std::strstr(name,"k_mtp_prep")) {
        if (tile.rows || !args) return;
        tile.rows = geometry[0];
        tile.tokens = *static_cast<const void* const*>(args[1]);
        tile.en = *static_cast<const void* const*>(args[5]);
        tile.hn = *static_cast<const void* const*>(args[6]);
    }
    if (!tile.rows || tile.combined) return;
    int out = -1;
    if (std::strstr(name,"k_rows_gemm") || std::strstr(name,"k_rows_q")) out=6;
    else if (std::strstr(name,"k_rows_gemv") || std::strstr(name,"gemv_w8_kernel")) out=5;
    else if (std::strstr(name,"gemv_w8p_kernel") || std::strstr(name,"gemv_w8s_kernel")) out=4;
    const void* destination=nullptr;
    int rows=0;
    if (out>=0 && args) {
        destination=*static_cast<const void* const*>(args[out]);
        rows=*static_cast<const int*>(args[out+2]);
    }
    tile.launches.push_back({name,geometry,destination,rows});
    if (std::strstr(name,"k_mtp_comb") && args) {
        tile.fe = *static_cast<const void* const*>(args[0]);
        tile.fh = *static_cast<const void* const*>(args[1]);
        tile.combined = *static_cast<const void* const*>(args[2]);
    }
}

template<class Params> void simple(const CUpti_CallbackData* call) {
    const auto* p = static_cast<const Params*>(call->functionParams);
    launch(call->symbolName,{p->gridDimX,p->gridDimY,p->gridDimZ,p->blockDimX,p->blockDimY,p->blockDimZ,
                             p->sharedMemBytes},p->kernelParams,p->hStream);
}
template<class Params> void extended(const CUpti_CallbackData* call) {
    const auto* p = static_cast<const Params*>(call->functionParams);
    const auto* c = p->config;
    launch(call->symbolName,{c->gridDimX,c->gridDimY,c->gridDimZ,c->blockDimX,c->blockDimY,c->blockDimZ,
                             c->sharedMemBytes},p->kernelParams,c->hStream);
}
void CUPTIAPI callback(void*, CUpti_CallbackDomain, CUpti_CallbackId id, const void* raw) {
    const auto* call = static_cast<const CUpti_CallbackData*>(raw);
    if (!batch || call->callbackSite != CUPTI_API_ENTER) return;
    switch (id) {
        case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel: simple<cuLaunchKernel_params>(call); break;
        case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz: simple<cuLaunchKernel_ptsz_params>(call); break;
        case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx: extended<cuLaunchKernelEx_params>(call); break;
        case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz: extended<cuLaunchKernelEx_ptsz_params>(call); break;
    }
}
void write_file(const std::string& name, const void* data, size_t bytes) {
    auto* f = std::fopen(name.c_str(),"wbx");
    if (!f || std::fwrite(data,1,bytes,f)!=bytes || std::fclose(f)) std::abort();
}
void snapshot(const std::string& path, const void* src, size_t width, int rows, cudaStream_t stream) {
    std::vector<unsigned char> host(width * (rows==1 ? 1 : 2));
    CUDA_CHECK(cudaMemcpyAsync(host.data(),src,width,cudaMemcpyDeviceToHost,stream));
    if (rows > 1) {
        const auto* last = static_cast<const unsigned char*>(src) + size_t(rows-1)*width;
        CUDA_CHECK(cudaMemcpyAsync(host.data()+width,last,width,cudaMemcpyDeviceToHost,stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    write_file(path,host.data(),host.size());
}
}
void begin(int pos, int rows) {
    if (!std::getenv("QFN_PREFILL_PROJECTIONS")) return;
    static const bool subscribed = [] {
        CUpti_SubscriberHandle sub{};
        if (cuptiSubscribe(&sub,callback,nullptr)!=CUPTI_SUCCESS) return false;
        for (auto id : {CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel,CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz,
                        CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx,CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz})
            if (cuptiEnableCallback(1,sub,CUPTI_CB_DOMAIN_DRIVER_API,id)!=CUPTI_SUCCESS) return false;
        return true;
    }();
    if (subscribed) { start=pos; batch=rows; next_qsa=pos; }
}
void end() { tile=Tile{}; mixer=Mixer{}; batch=0; }

bool sample(int rank, const int* batch_tokens, const float* residual, int rows, cudaStream_t stream, bool sharded) {
    if (!batch || !tile.rows) return false;
    if (rows!=tile.rows || tile.combined!=residual || !tile.tokens) { tile=Tile{}; return false; }
    uintptr_t base = reinterpret_cast<uintptr_t>(batch_tokens), addr = reinterpret_cast<uintptr_t>(tile.tokens);
    if (addr<base || (addr-base)%sizeof(int) || (addr-base)/sizeof(int)+rows>size_t(batch)) { tile=Tile{}; return false; }
    int pos = start + (addr-base)/sizeof(int);
    std::string prefix = std::string(std::getenv("QFN_PREFILL_PROJECTIONS"))+"/r"+std::to_string(rank)+"-p"+std::to_string(pos)+"-";
    std::vector<int> ids(rows);
    CUDA_CHECK(cudaMemcpyAsync(ids.data(),tile.tokens,rows*sizeof(int),cudaMemcpyDeviceToHost,stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    write_file(prefix+"ids",ids.data(),rows*sizeof(int));
    snapshot(prefix+"en",tile.en,flash::H*2,rows,stream);
    snapshot(prefix+"hn",tile.hn,flash::RW*2,rows,stream);
    snapshot(prefix+"fe",tile.fe,flash::H*4,rows,stream);
    snapshot(prefix+"fh",tile.fh,flash::RW*4,rows,stream);
    snapshot(prefix+"combined",tile.combined,flash::RW*4,rows,stream);
    std::string launches=sharded ? "owned\n" : "replicated\n";
    for (const auto& entry : tile.launches) {
        launches+=entry.name;
        for (auto n : entry.geometry) launches+=" "+std::to_string(n);
        std::string product="none";
        int first=-1;
        if (entry.output) {
            product="unknown";
            const auto dst=reinterpret_cast<uintptr_t>(entry.output);
            for (auto [base,depth,label] : {std::tuple{tile.fe,1,"embedding"},std::tuple{tile.fh,flash::HC,"hidden"}}) {
                const auto from=reinterpret_cast<uintptr_t>(base);
                constexpr unsigned stride=flash::H*sizeof(float);
                if (dst<from || (dst-from)%stride || entry.rows<=0) continue;
                size_t offset=(dst-from)/stride;
                if (offset+entry.rows<=size_t(depth*rows)) { product=label; first=int(offset); break; }
            }
        }
        launches+=" "+product+" "+std::to_string(first)+" "+std::to_string(entry.rows)+"\n";
    }
    write_file(prefix+"launches",launches.data(),launches.size());
    tile=Tile{};
    const char* folder=std::getenv("QFN_PREFILL_MIXER");
    if (!folder) return false;
    mixer={std::string(folder)+"/r"+std::to_string(rank)+"-p"+std::to_string(pos)+"-",rows,stream,{}};
    return true;
}

// curpos_ is the position actually read by QSA. It can point into either
// the fused prefill position array or the separate MTP batch position array.
void sample_qsa(int rank, const int* position, int rows, const void* x, const void* xh, cudaStream_t stream) {
    const char* folder=std::getenv("QFN_PREFILL_QSA_INPUTS");
    if (!batch || !folder) return;
    int pos=-1;
    if (position) {
        CUDA_CHECK(cudaMemcpyAsync(&pos,position,sizeof(pos),cudaMemcpyDeviceToHost,stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    std::string prefix=std::string(folder)+"/r"+std::to_string(rank)+"-";
    // Record all calls so a missing, reordered or duplicate consumer fails
    // validation without discarding the other stages of the stock capture.
    const int32_t entry[]={pos,rows,xh!=nullptr};
    auto* log=std::fopen((prefix+"chunks").c_str(),"ab");
    if (!log || std::fwrite(entry,sizeof(entry),1,log)!=1 || std::fclose(log)) std::abort();
    if (pos!=next_qsa || rows<1 || rows>flash::PFM || pos<start ||
        pos-start>batch-rows || !x) return;
    next_qsa+=rows;
    prefix+="p"+std::to_string(pos)+"-";
    snapshot(prefix+"x",x,flash::H*2,rows,stream);
    if (xh) snapshot(prefix+"xh",xh,flash::H*2,rows,stream);
}

void finish_mixer(const float* injection, const void* x, const void* xh) {
    // Disarm before copying so the collector cannot record its own inspection.
    Mixer observed=std::move(mixer);
    mixer=Mixer{};
    if (!observed.rows || !x) std::abort();
    std::string log="outputs";
    auto output=[&](const char* field,const void* ptr,size_t width) {
        if (!ptr) return;
        snapshot(observed.prefix+field,ptr,width,observed.rows,observed.stream);
        log+=" "; log+=field;
    };
    output("inj",injection,flash::HC*sizeof(float));
    output("x",x,flash::H*2);
    output("xh",xh,flash::H*2);
    log+="\n";
    for (const auto& op : observed.launches) {
        log+=op.name;
        for (auto dim : op.geometry) log+=" "+std::to_string(dim);
        log+="\n";
    }
    write_file(observed.prefix+"launches",log.data(),log.size());
}
}

namespace flash {
void Worker::hc_rows(const HcW& weights,float* residual,float* injection,bf16* x,__half* xh,int m,cudaStream_t stream) {
    using Fn=void(*)(Worker*,const HcW&,float*,float*,bf16*,__half*,int,cudaStream_t);
    static auto run=reinterpret_cast<Fn>(dlsym(RTLD_NEXT,"_ZN5flash6Worker7hc_rowsERKNS_3HcWEPfS4_P13__nv_bfloat16P6__halfiP11CUstream_st"));
    if (!run) std::abort();
    const bool observe=&weights==&mtp_.hca && prefill_trace::sample(p_.rank,mtok_,residual,m,stream,true);
    run(this,weights,residual,injection,x,xh,m,stream);
    if (observe) prefill_trace::finish_mixer(injection,x,xh);
}
}

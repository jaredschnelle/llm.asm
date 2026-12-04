// Observe the actual input to both attention paths, including gathered rows.
#include "flash.h"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>
#ifdef QFN_PLE_LAUNCHES
#include <cupti.h>

namespace {
thread_local int ple_rank = -1;
thread_local int ple_offset;
struct SparseCall { int layer,position,rank; const char* phase; };
thread_local SparseCall sparse_call{-1,0,0,nullptr};
thread_local SparseCall sparse_pending[2]{};
CUpti_SubscriberHandle ple_subscriber;

void CUPTIAPI ple_launch(void*, CUpti_CallbackDomain, CUpti_CallbackId, const void* event) {
    const auto* call = static_cast<const CUpti_CallbackData*>(event);
    if ((ple_rank < 0 && sparse_call.layer < 0) || call->callbackSite != CUPTI_API_ENTER) return;
    const auto* p = static_cast<const cudaLaunchKernel_v7000_params*>(call->functionParams);
    if (!call->symbolName) std::abort();
    if (sparse_call.layer >= 0) {
        std::fprintf(stderr,"QSA LAUNCH %d %d %d %s %s %u %u %u %u %u %u %zu\n",
                     sparse_call.layer,sparse_call.rank,sparse_call.position,sparse_call.phase,
                     call->symbolName,p->gridDim.x,p->gridDim.y,p->gridDim.z,
                     p->blockDim.x,p->blockDim.y,p->blockDim.z,p->sharedMem);
        return;
    }
    int full=0, parts=0, group=0;
    if (std::strstr(call->symbolName,"gemm_i8v_kernel")) {
        full = *static_cast<const int*>(p->args[12]);
        parts = *static_cast<const int*>(p->args[13]);
        group = *static_cast<const int*>(p->args[14]);
    }
    std::fprintf(stderr,"PLE LAUNCH %d %d %s %u %u %u %u %u %u %zu %d %d %d\n",
                 ple_rank,ple_offset,call->symbolName,p->gridDim.x,p->gridDim.y,p->gridDim.z,
                 p->blockDim.x,p->blockDim.y,p->blockDim.z,p->sharedMem,full,parts,group);
}

__attribute__((constructor)) void subscribe_ple() {
    if (cuptiSubscribe(&ple_subscriber,ple_launch,nullptr) != CUPTI_SUCCESS ||
        cuptiEnableCallback(1,ple_subscriber,CUPTI_CB_DOMAIN_RUNTIME_API,
                            CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000) != CUPTI_SUCCESS) std::abort();
}
}
#endif

extern "C" unsigned char* SHA256(const unsigned char*, size_t, unsigned char*);

namespace flash {
static int position_on_stream(const int* posd, cudaStream_t stream) {
    int position = -1;
    CUDA_CHECK(cudaMemcpyAsync(&position,posd,sizeof(position),cudaMemcpyDeviceToHost,stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return position;
}

static std::string capture(const void* input, size_t bytes, cudaStream_t stream, const std::string& path = {}) {
    std::vector<unsigned char> data(bytes);
    CUDA_CHECK(cudaMemcpyAsync(data.data(),input,data.size(),cudaMemcpyDeviceToHost,stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::array<unsigned char,32> hash{};
    if (!SHA256(data.data(),data.size(),hash.data())) std::abort();
    constexpr char digits[] = "0123456789abcdef";
    std::string hex;
    for (unsigned char byte : hash) {
        hex += digits[byte >> 4];
        hex += digits[byte & 15];
    }
    if (!path.empty()) {
        auto* file = std::fopen(path.c_str(),"wbx");
        if (!file || std::fwrite(data.data(),1,bytes,file) != bytes || std::fclose(file)) std::abort();
    }
    return hex;
}

static int trace_input(int li, int m, int rank, const int* posd, const void* input, cudaStream_t stream) {
    if (m <= MAXM || li < 0 || li >= LAYERS) return -1;
    const int position = position_on_stream(posd,stream);
    std::string path;
    if (const char* directory = std::getenv("QFN_ATTENTION_INPUTS"); directory && !rank) {
        path = std::string(directory)+"/L"+std::to_string(li)+"-"+std::to_string(position)+".bf16";
    }
    const auto hash = capture(input,size_t(m)*H*2,stream,path);
    std::fprintf(stderr,"PREFILL LAYER %d %d %d %d %s\n",li,rank,position,m,hash.c_str());
    return position;
}

using Attention = void (*)(Worker*, Layer&, int, int, int);
static int owner_layer() {
    static const int layer = std::getenv("QFN_OWNER_LAYER") ? std::atoi(std::getenv("QFN_OWNER_LAYER")) : -1;
    return layer;
}
static thread_local int pending_router_unit = -1;

static void owner_field(const char* stage, int rank, int unit, int rows, const char* field,
                        const void* device, size_t stride, cudaStream_t stream) {
    const auto path = std::string(std::getenv("QFN_OWNER_CAPTURE")) + "/" + stage + "-r" +
                      std::to_string(rank) + "-u" + std::to_string(unit) + "-" + field;
    const auto digest = capture(device, size_t(rows)*stride, stream, path);
    std::fprintf(stderr,"OWNER %s %d %d %d %s %s\n",stage,rank,unit,rows,field,digest.c_str());
}

void Worker::hc_rows(const HcW& weights, float* residual, float* inject, bf16* x, half* xh,
                     int rows, cudaStream_t stream) {
    using Rows = void (*)(Worker*,const HcW&,float*,float*,bf16*,half*,int,cudaStream_t);
    static auto stock = reinterpret_cast<Rows>(dlsym(RTLD_NEXT,
        "_ZN5flash6Worker7hc_rowsERKNS_3HcWEPfS4_P13__nv_bfloat16P6__halfiP11CUstream_st"));
    if (!stock) std::abort();
    stock(this,weights,residual,inject,x,xh,rows,stream);
    const int li = owner_layer();
    if (!pf_ || li < 1) return;
    const bool ffn = &weights == &L_[li].hcm;
    if (!ffn && &weights != &L_[li+1].hca) return;
    static thread_local int counts[2]{};
    const int unit = counts[ffn ? 0 : 1]++;
    const char* stage = ffn ? "ffn" : "next";
    owner_field(stage,p_.rank,unit,rows,"residual.f32",residual,RW*4,stream);
    owner_field(stage,p_.rank,unit,rows,"inject.f32",inject,HC*4,stream);
    owner_field(stage,p_.rank,unit,rows,"x.bf16",x,H*2,stream);
    owner_field(stage,p_.rank,unit,rows,"xh.f16",xh,H*2,stream);
    if (ffn && std::getenv("QFN_OWNER_ROUTER")) {
        if (!agq_on_ || !L_[li].router8.q || pending_router_unit >= 0) std::abort();
        pending_router_unit = unit;
    }
}

void Worker::row_ag(unsigned mask, int first, int end, cudaStream_t stream, int channel,
                    const int* ranges, int row_bytes) {
    using Gather = void (*)(Worker*,unsigned,int,int,cudaStream_t,int,const int*,int);
    static auto stock = reinterpret_cast<Gather>(dlsym(RTLD_NEXT,"_ZN5flash6Worker6row_agEjiiP11CUstream_stiPKii"));
    if (!stock) std::abort();
    if (pending_router_unit >= 0) {
        if (mask != 1 || row_bytes <= 0 || end <= first || !ranges ||
            ranges[2*p_.rank] != first || ranges[2*p_.rank+1] != end) std::abort();
        owner_field("router",p_.rank,pending_router_unit,end-first,"x.bf16",agq_x_,H*2,stream);
        owner_field("router",p_.rank,pending_router_unit,end-first,"logits.f32",agq_rlog_,528*4,stream);
        pending_router_unit = -1;
    }
    stock(this,mask,first,end,stream,channel,ranges,row_bytes);
}

void Worker::moe(Layer& layer, int rows) {
    using Moe = void (*)(Worker*,Layer&,int);
    static auto stock = reinterpret_cast<Moe>(dlsym(RTLD_NEXT,"_ZN5flash6Worker3moeERNS_5LayerEi"));
    if (!stock) std::abort();
    stock(this,layer,rows);
    const int li = owner_layer();
    if (!pf_ || li < 1 || &layer != &L_[li]) return;
    static thread_local int calls = 0;
    const int part = calls++;
    owner_field("moe",p_.rank,part,rows,"ids.i32",gsel_,TOPK*4,st_);
    owner_field("moe",p_.rank,part,rows,"weights.f32",gw_,TOPK*4,st_);
    owner_field("moe",p_.rank,part,rows,"shared.f32",gsh_,4,st_);
    owner_field("moe",p_.rank,part,rows,"partial.f32",part_,H*4,st_);
}

void Worker::gdn(Layer& layer, int li, int pos, int m) {
    static auto stock = reinterpret_cast<Attention>(dlsym(RTLD_NEXT,"_ZN5flash6Worker3gdnERNS_5LayerEiii"));
    if (!stock) std::abort();
    if (pf_) trace_input(li,m,p_.rank,posd_,x_,st_);
    if (pf_ && m > MAXM && li == 1 && owner_layer() == li) {
        const int position = position_on_stream(posd_,st_);
        owner_field("entry",p_.rank,position,m,"inject.f32",inj_,HC*4,st_);
    }
    stock(this,layer,li,pos,m);
}

void Worker::qsa(Layer& layer, int li, int pos, int m) {
    static auto stock = reinterpret_cast<Attention>(dlsym(RTLD_NEXT,"_ZN5flash6Worker3qsaERNS_5LayerEiii"));
    if (!stock) std::abort();
    const int position = pf_ ? trace_input(li,m,p_.rank,posd_,x_,st_) : -1;
#ifdef QFN_PLE_LAUNCHES
    if (position >= 0 && std::getenv("QFN_SPARSE_LAUNCHES"))
        sparse_call = {li,position,p_.rank,"front"};
#endif
    stock(this,layer,li,pos,m);
    const char* sparse_directory = std::getenv("QFN_SPARSE_CAPTURE");
    const char* sparse_layer = std::getenv("QFN_SPARSE_LAYER");
    if (position >= 0 && sparse_directory && sparse_layer && li == std::atoi(sparse_layer)) {
        if (qsa_split_ && qsa_deferred_) {
            std::fprintf(stderr,"raw sparse observer requires a completed forward call\n");
            std::abort();
        }
        const int heads = p_.q1-p_.q0;
        auto save = [&](const char* field, const void* buffer, size_t width) {
            const auto path = std::string(sparse_directory)+"/r"+std::to_string(p_.rank)+"-"+
                              std::to_string(position)+"-"+field;
            const auto hash = capture(buffer,size_t(m)*width,st_,path);
            std::fprintf(stderr,"SPARSE FIELD %d %d %d %d %d %d %d %s %s\n",li,p_.rank,position,m,
                         p_.q0,p_.q1,layer.qkv.n,field,hash.c_str());
        };
        save("x.bf16",x_,H*2);
        save("qkv.f32",qsa_split_ && qsa_buf_ ? projB_ : proj_,layer.qkv.n*4);
        save("index.f32",proj2_,(IDX_NH+1)*IDX_HD*4);
        save("combined.bf16",ab_,heads*HD*2);
        save("partial.f32",part_,H*4);
        if (std::getenv("QFN_SPARSE_INTERNALS")) {
            if (!qx_on_ || !layer.qx.q || p_.ngpu != 4) std::abort();
            save("prepared.f32",qbuf_,(NQ+4)*HD*4);
            save("attention.f32",qsa_split_ && qsa_buf_ ? attnB_ : attn_x_,NQ*(HD+2)*4);
        }
    }
#ifdef QFN_PLE_LAUNCHES
    if (sparse_call.layer >= 0 && qsa_split_ && qsa_deferred_) {
        sparse_pending[qsa_buf_] = sparse_call;
        sparse_pending[qsa_buf_].phase = "back";
    }
    sparse_call.layer = -1;
#endif
}

#ifdef QFN_PLE_LAUNCHES
void Worker::qsa_back(int slot) {
    using Back = void (*)(Worker*,int);
    static auto stock = reinterpret_cast<Back>(dlsym(RTLD_NEXT,"_ZN5flash6Worker8qsa_backEi"));
    if (!stock || slot<0 || slot>=2) std::abort();
    if (pf_ && qpend_[slot].L && sparse_pending[slot].phase) sparse_call = sparse_pending[slot];
    stock(this,slot);
    sparse_call.layer = -1;
    sparse_pending[slot].phase = nullptr;
}
#endif

void Worker::ple(Layer& layer, int pos, int m, const bf16* rows) {
    using Ple = void (*)(Worker*, Layer&, int, int, const bf16*);
    static auto stock = reinterpret_cast<Ple>(dlsym(RTLD_NEXT,"_ZN5flash6Worker3pleERNS_5LayerEiiPK13__nv_bfloat16"));
    if (!stock) std::abort();
    const char* directory = std::getenv("QFN_PLE_CAPTURE");
    if (!pf_ || m <= MAXM || &layer != &L_[PLE_LAYER]) {
        stock(this,layer,pos,m,rows);
        return;
    }
    static_assert(PLE_LAYER == 1);
#ifndef QFN_PLE_LAUNCHES
    if (!directory) {
        stock(this,layer,pos,m,rows);
        return;
    }
#endif
    const int offset = position_on_stream(posd_,st_);
    auto field = [&](const char* name, const void* ptr, size_t bytes) {
        if (!directory) return;
        std::string path;
        if (p_.rank == 0) path = std::string(directory)+"/"+std::to_string(offset)+"-"+name;
        const auto hash = capture(ptr,bytes,st_,path);
        std::fprintf(stderr,"PREFILL PLE %d %d %d %s %s\n",p_.rank,offset,m,name,hash.c_str());
    };
    field("ngram.bf16",pler_,size_t(m)*H*2);
    field("entry.f32",R_,size_t(m)*RW*4);
    field("entry-history.f32",layer.ple_hist,9*RW*4);
#ifdef QFN_PLE_LAUNCHES
    ple_rank = p_.rank;
    ple_offset = offset;
#endif
    stock(this,layer,pos,m,rows);
#ifdef QFN_PLE_LAUNCHES
    ple_rank = -1;
#endif
    field("key.f32",gates_,size_t(m)*RW*4);
    field("value.f32",proj_,size_t(m)*H*4);
    field("gate.f32",proj2_,size_t(m)*RW*4);
    field("normalized.f32",yd_,size_t(m)*RW*4);
    field("exit.f32",R_,size_t(m)*RW*4);
    field("history.f32",layer.ple_hist,9*RW*4);
}
}

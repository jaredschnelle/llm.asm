// Record only prefill MTP projection launches. Device reads occur at the next
// mixer entry, outside CUPTI callbacks and before its scratch can be reused.
#include "flash.h"
#include "prefill_projection_trace.h"
#include <cupti.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#ifdef QFN_CAPTURE_JOBS
#include <map>
#endif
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
    int position=0, rank=0;
    bool owned=false;
    const float* residual=nullptr;
};
thread_local Mixer mixer;

#ifdef QFN_PREFILL_QKV
struct QkvObservation {
    std::string prefix;
    const void* input=nullptr;
    int rows=0;
    cudaStream_t stream=nullptr;
    int calls=0, q0=-1, q1=-1;
    float* output=nullptr;
    std::vector<Launch> launches;
};
thread_local QkvObservation qkv;

// gemv_w16_rows is file-local in the stock library. Match its individual
// kernel launches between the QKV producer and the attention preparation.
struct IndexTrace {
    std::string prefix;
    const void* weights=nullptr;
    const void* input=nullptr;
    const float* output=nullptr;
    int rows=0;
    cudaStream_t stream=nullptr;
    bool collecting=false, reached_prep=false, valid=true;
    int consumers=0;
    std::string log;
    int next_row=0;
};
thread_local IndexTrace idx;

struct PreparedHeads {
    std::string prefix;
    int rank=0;
    const float* buffer=nullptr;
    const float* peer_queries=nullptr;
    const void* q_norm=nullptr;
    const void* k_norm=nullptr;
    const int* position=nullptr;
    const int* row_base=nullptr;
    const float* qkv_output=nullptr;
    int primary=0, peer_mask=0;
    bool valid=true;
    std::vector<int32_t> launches;
};
thread_local PreparedHeads heads;
constexpr char prep_kernel[]="_ZN5flash10k_qsa_prepEPKfiPK13__nv_bfloat16S4_PKiPfPhS8_S7_S7_NS_4PlanEiiS6_S6_S6_NS_5KvMapE";

#include "prefill_query_receive.inc"
#ifdef QFN_CAPTURE_EXPERT_PARTIALS
void write_file(const std::string&,const void*,size_t);
#include "prefill_chain_receive.inc"
#endif
#include "prefill_attention_partials.inc"
#include "prefill_attention_output.inc"

void prepared_launch(const char* name,std::array<unsigned,7> geometry,void** args,cudaStream_t stream) {
    if (heads.prefix.empty() || stream!=qkv.stream || std::strcmp(name,prep_kernel)!=0) return;
    if (!args) { heads.valid=false; return; }
    auto ptr=[&](int i){return *static_cast<const void* const*>(args[i]);};
    auto integer=[&](int i){return *static_cast<const int*>(args[i]);};
    const int first=integer(12);
    heads.launches.insert(heads.launches.end(),{integer(1),first,integer(11)});
    heads.launches.insert(heads.launches.end(),geometry.begin(),geometry.end());
    const bool primary=first==6*heads.rank;
    const auto& plan=*static_cast<const flash::Plan*>(args[10]);
    heads.valid &= plan.ngpu==4 && plan.rank==heads.rank && plan.q0==6*heads.rank && plan.q1==plan.q0+6 &&
                   heads.qkv_output && ptr(2)==heads.q_norm && ptr(3)==heads.k_norm &&
                   ptr(4)==heads.position && ptr(5)==heads.buffer && !ptr(13) &&
                   ptr(14)==heads.row_base && !ptr(15) && integer(11)==6 &&
                   geometry==std::array<unsigned,7>{primary?10u:6u,unsigned(qkv.rows),1,256,1,1,0};
    if (primary) {
        ++heads.primary;
        heads.valid &= heads.primary==1 && !heads.peer_mask && integer(1)==4096 && ptr(0)==heads.qkv_output;
        return;
    }
    if (first<0 || first>=flash::NQ || first%6) { heads.valid=false; return; }
    const int peer=first/6;
    const int packed_head=first-(peer>heads.rank ? 6 : 0);
    heads.valid &= heads.primary==1 && !(heads.peer_mask & (1<<peer)) && heads.peer_queries &&
                   integer(1)==18*flash::HD && ptr(0)==heads.peer_queries+packed_head*flash::HD;
    heads.peer_mask |= 1<<peer;
}


int index_offset(const void* pointer,const void* base,size_t stride) {
    const auto addr=reinterpret_cast<uintptr_t>(pointer), start=reinterpret_cast<uintptr_t>(base);
    if (addr<start || (addr-start)%stride || (addr-start)/stride>=size_t(idx.rows)) return -1;
    return int((addr-start)/stride);
}

void index_launch(const char* name,std::array<unsigned,7> geometry,void** args,cudaStream_t stream) {
    if (idx.prefix.empty() || stream!=idx.stream) return;
    if (std::strstr(name,"k_qsa_prep")) {
        // FLASH_QX_LOCAL can prepare peers' query heads after the index was consumed.
        if (idx.consumers) return;
        idx.valid &= idx.collecting && !idx.reached_prep && idx.next_row==idx.rows;
        idx.collecting=false;
        idx.reached_prep=true;
        return;
    }
    if (std::strstr(name,"k_idx_prep")) {
        ++idx.consumers;
        const bool many=idx.rows>8;
        idx.valid &= idx.reached_prep && args && *static_cast<const void* const*>(args[0])==idx.output &&
                     *static_cast<const int*>(args[1])==640 && (std::strstr(name,"k_idx_prep_rows")!=nullptr)==many &&
                     geometry==std::array<unsigned,7>{many?unsigned(idx.rows):1u,1,1,128,1,1,0};
        return;
    }
    if (!idx.collecting) return;
    const bool gemm=std::strstr(name,"k_rows_gemmILb0ELi32E");
    const bool grouped=std::strstr(name,"k_rows_gemvILb0ELi4ELi4E");
    const bool direct=std::strstr(name,"gemv_w16_kernelILi");
    if ((!gemm && !grouped && !direct) || !args) { idx.valid=false; return; }
    auto ptr=[&](int i){return *static_cast<const void* const*>(args[i]);};
    auto arg=[&](int i){return *static_cast<const int*>(args[i]);};
    // Grouped GEMM adds an output-width argument before the input pointer.
    // Both grouped variants also carry a null scale pointer for W16.
    const int input_arg=2+int(!direct)+int(gemm);
    const int output_arg=input_arg+2;
    const int first=index_offset(ptr(input_arg),idx.input,flash::H*2);
    const int count=arg(output_arg+2);
    idx.valid &= ptr(0)==idx.weights && (direct || !ptr(1)) && arg(direct?1:2)==flash::H &&
                 (!gemm || arg(3)==640) && arg(input_arg+1)==flash::H && arg(output_arg+1)==640 &&
                 first==idx.next_row && count>0 && count<=idx.rows-first &&
                 first==index_offset(ptr(output_arg),idx.output,640*sizeof(float)) &&
                 (!direct || *static_cast<const size_t*>(args[7])==0);
    if (idx.valid) idx.next_row+=count;
    idx.log+=name;
    for (auto n:geometry) idx.log+=" "+std::to_string(n);
    idx.log+=" "+std::to_string(first)+" "+std::to_string(count)+"\n";
}
#endif

Launch decode_launch(const char* name, std::array<unsigned,7> geometry, void** args) {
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
    return {name,geometry,destination,rows};
}

#ifdef QFN_CAPTURE_FFN_MIXER
#ifdef QFN_CAPTURE_ROUTER
#ifdef QFN_CAPTURE_JOBS
void watch_jobs(const char*,std::array<unsigned,7>,void**,cudaStream_t);
#ifdef QFN_CAPTURE_EXPERT_PARTIALS
void watch_experts(const char*,std::array<unsigned,7>,void**,cudaStream_t);
#endif
#endif
void router_launch(const char*,std::array<unsigned,7>,void**,cudaStream_t);
#endif
void record_ffn_launch(const char*,std::array<unsigned,7>,void**,cudaStream_t);
#endif
void launch(const char* name, std::array<unsigned,7> geometry, void** args, cudaStream_t stream) {
#if defined(QFN_PREFILL_QKV) && defined(QFN_CAPTURE_EXPERT_PARTIALS)
    chained_receiver.launch(name,geometry,args,stream);
#endif
    if (!batch || !name) return;
#ifdef QFN_CAPTURE_FFN_MIXER
    record_ffn_launch(name,geometry,args,stream);
#ifdef QFN_CAPTURE_ROUTER
    router_launch(name,geometry,args,stream);
#ifdef QFN_CAPTURE_JOBS
    watch_jobs(name,geometry,args,stream);
#ifdef QFN_CAPTURE_EXPERT_PARTIALS
    watch_experts(name,geometry,args,stream);
#endif
#endif
#endif
#endif

#ifdef QFN_PREFILL_QKV
    index_launch(name,geometry,args,stream);
    prepared_launch(name,geometry,args,stream);
    observe_query_exchange(name,geometry,args,stream);
    observe_partial(name,geometry,args,stream);
    observe_combine(name,geometry,args,stream);
    if (attn_output.projecting) {
        if (stream==attn_output.stream) attn_output.launches.push_back(decode_launch(name,geometry,args));
        else attn_output.valid=false;
        return;
    }
    if (qkv.output) {
        if (stream==qkv.stream) qkv.launches.push_back(decode_launch(name,geometry,args));
        return;
    }
#endif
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
    tile.launches.push_back(decode_launch(name,geometry,args));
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
    if (call->callbackSite != CUPTI_API_ENTER) return;
    if (!batch
#if defined(QFN_PREFILL_QKV) && defined(QFN_CAPTURE_EXPERT_PARTIALS)
        && chained_receiver.prefix.empty()
#endif
    ) return;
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
#ifdef QFN_CAPTURE_ATTENTION_RESIDUAL
#include "prefill_attention_residual.inc"
#ifdef QFN_CAPTURE_FFN_MIXER
#include "prefill_ffn_mixer_trace.inc"
#ifdef QFN_CAPTURE_ROUTER
#include "prefill_router_trace.inc"
#ifdef QFN_CAPTURE_JOBS
#include "prefill_jobs_trace.inc"
#ifdef QFN_CAPTURE_EXPERT_PARTIALS
#include "prefill_expert_partials.inc"
#include "prefill_expert_residual.inc"
#endif
#endif
#endif
#endif

#endif
void snapshot(const std::string& path, const void* src, size_t width, int rows, cudaStream_t stream, size_t source_stride=0) {
    std::vector<unsigned char> host(width * (rows==1 ? 1 : 2));
    CUDA_CHECK(cudaMemcpyAsync(host.data(),src,width,cudaMemcpyDeviceToHost,stream));
    if (rows > 1) {
        const auto* last = static_cast<const unsigned char*>(src) + size_t(rows-1)*(source_stride ? source_stride : width);
        CUDA_CHECK(cudaMemcpyAsync(host.data()+width,last,width,cudaMemcpyDeviceToHost,stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    write_file(path,host.data(),host.size());
}
}
#if defined(QFN_PREFILL_QKV) && defined(QFN_CAPTURE_EXPERT_PARTIALS)
void begin_chain_receive(int rank,int position,const float* queries,const unsigned* seq,const unsigned* part_seq,const int* draft_output,cudaStream_t stream) {
    const char* dir=std::getenv("QFN_PREFILL_CHAIN_RECEIVE");
    if (!dir) return;
    auto& r=chained_receiver;
    if (!r.prefix.empty()) std::abort();
    r.prefix=std::string(dir)+"/r"+std::to_string(rank)+"-p"+std::to_string(position)+"-";
    if (const char* score=std::getenv("QFN_PREFILL_CHAIN_SCORE"))
        r.score.prefix=std::string(score)+"/r"+std::to_string(rank)+"-p"+std::to_string(position)+"-";
    if (const char* dir=std::getenv("QFN_PREFILL_CHAIN_COMBINE")) {
        r.combine.prefix=std::string(dir)+"/r"+std::to_string(rank)+"-p"+std::to_string(position)+"-";
        r.combine.sequence=part_seq;
        r.combine.valid=part_seq!=nullptr && !r.score.prefix.empty();
    }
    if (const char* out=std::getenv("QFN_PREFILL_CHAIN_OUTPUT"))
        r.projection.prefix=std::string(out)+"/r"+std::to_string(rank)+"-p"+std::to_string(position)+"-";
    if (const char* out=std::getenv("QFN_PREFILL_CHAIN_RESIDUAL"))
        r.reduction.prefix=std::string(out)+"/r"+std::to_string(rank)+"-p"+std::to_string(position)+"-";
    if (const char* out=std::getenv("QFN_PREFILL_CHAIN_FFN"))
        r.ffn.prefix=std::string(out)+"/r"+std::to_string(rank)+"-p"+std::to_string(position)+"-";
    if (const char* out=std::getenv("QFN_PREFILL_CHAIN_ROUTER")) {
        r.router.prefix=std::string(out)+"/r"+std::to_string(rank)+"-p"+std::to_string(position)+"-";
        r.router.position=position;
    }
    if (const char* out=std::getenv("QFN_PREFILL_CHAIN_EXPERTS"))
        r.experts.prefix=std::string(out)+"/r"+std::to_string(rank)+"-p"+std::to_string(position)+"-";
    if (const char* out=std::getenv("QFN_PREFILL_CHAIN_EXPERT_RESIDUAL")) {
        r.expert_sum.prefix=std::string(out)+"/r"+std::to_string(rank)+"-p"+std::to_string(position)+"-";
        r.expert_sum.explicit_flush=true;
    }
    if (const char* out=std::getenv("QFN_PREFILL_CHAIN_CARRY"))
        r.carry.prefix=std::string(out)+"/r"+std::to_string(rank)+"-p"+std::to_string(position)+"-";
    if (const char* out=std::getenv("QFN_PREFILL_CHAIN_FINAL_MIXER")) {
        r.final_mixer.prefix=std::string(out)+"/r"+std::to_string(rank)+"-p"+std::to_string(position)+"-";
        r.final_mixer.draft_output=draft_output;
    }
    r.rank=rank; r.queries=queries; r.sequence=seq; r.stream=stream;
    r.valid=rank>=0 && rank<4 && queries && seq && stream;
    if (r.valid) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(&r.before,seq,sizeof(r.before),cudaMemcpyDefault));
        if (!r.combine.prefix.empty() && r.combine.valid)
            CUDA_CHECK(cudaMemcpy(&r.combine.before,part_seq,sizeof(r.combine.before),cudaMemcpyDefault));
    }
}
void collect_chain_score(int rank,int rows,bool deferred,const float* bank,unsigned bank_id,const float* qkv,const void* gated,cudaStream_t stream) {
    auto& r=chained_receiver;
    const bool matched=r.valid && r.consumer && r.rank==rank && rows==1 && !deferred && stream==r.stream;
    r.score.capture(bank,bank_id,stream,matched);
    r.combine.capture(rank,qkv,gated,stream,matched && r.score.valid && r.score.finished);
}
bool begin_chain_residual_read(int rank,int m,bool inject,bool pending,const float* y,const float* residual,
                               const float* gate,cudaStream_t stream) {
    auto& r=chained_receiver;
    if (r.reduction.prefix.empty() || r.reduction.done) return false;
    r.reduction.begin_read(r.rank==rank && m==1 && inject && pending && r.stream==stream,y,residual,gate);
    return true;
}
void end_chain_residual_read(bool pending,const float* residual) {
    chained_receiver.reduction.end_read(!pending,residual);
}
bool begin_expert_flush(int rank,int m,bool pending,const float* y,const float* residual,
                        const float* gate,cudaStream_t stream) {
    auto& r=chained_receiver;
    if (!r.expert_sum.waiting) return false;
    r.expert_sum.begin_read(r.valid && rank==r.rank && m==1 && pending && r.stream==stream &&
                            r.ffn.gate==gate && r.ffn.residual==residual && r.reduction.updated==residual,
                            y,residual,gate);
    return true;
}
void end_expert_flush(bool pending,const float* residual) {
    chained_receiver.expert_sum.end_read(!pending,residual);
}
void chained_ffn_row(bool consumer,int rank,int m,const void* res,const void* inj,const void* x,const void* xh,
                     const void* q,const void* scales,const void* norm,cudaStream_t stream) {
    auto& r=chained_receiver;
    r.ffn.capture(consumer,r.valid && r.reduction.valid && r.reduction.done && r.reduction.updated==res &&
                  r.rank==rank && m==1 && r.stream==stream && r.ffn.q==q && r.ffn.scale==scales && r.ffn.norm==norm,
                  res,inj,x,xh,stream);
}
bool begin_chain_router(const ChainRouterArgs& buffers,const void* xh,const void* act,const void* part,const int* pos,int rank,int m,int capacity,cudaStream_t stream) {
    auto& r=chained_receiver;
    if (r.router.prefix.empty()) return false;
    r.router.begin(buffers,pos,rank,capacity,r.valid && r.ffn.valid && r.ffn.done && r.ffn.bf16==buffers.input &&
                   r.rank==rank && m==1 && r.stream==stream,stream);
    r.experts.begin(xh,act,part,r.router.valid && r.ffn.fp16==xh);
    return true;
}
void end_chain_router(cudaStream_t stream) {
    auto& r=chained_receiver;
    r.router.end(stream);
    r.experts.end(r.router,stream);
}
void capture_chain_carry(int rank,int m,bool inject,bool pending,const void* residual,const void* carry,cudaStream_t stream) {
    auto& r=chained_receiver;
    r.carry.capture(r.valid && r.expert_sum.valid && r.expert_sum.done && !pending && !inject &&
                    rank==r.rank && m==1 && stream==r.stream,residual,carry,stream);
}
void begin_chain_final_mixer(const FinalMixerBuffers& buffers,cudaStream_t stream) {
    auto& r=chained_receiver;
    r.final_mixer.begin(buffers,r.valid && r.carry.done && r.carry.valid && r.carry.src==buffers.residual &&
                       stream==r.stream);
}
void end_chain_final_mixer(int rank,bool pending,const void* residual,cudaStream_t stream) {
    auto& r=chained_receiver;
    r.final_mixer.output(r.valid && !pending && rank==r.rank && stream==r.stream &&
                         residual==r.final_mixer.buffers.residual,stream);
}
void consume_chain_final_mixer(int rank,int rows,const void* x,const int* dst,cudaStream_t stream) {
    auto& r=chained_receiver;
    r.final_mixer.consume(x,dst,r.valid && rank==r.rank && rows==1 && stream==r.stream,stream);
}
void end_chain_receive() { chained_receiver.finish(); }
#endif
void begin(int pos, int rows, int rank) {
    if (!std::getenv("QFN_PREFILL_PROJECTIONS")) return;
    static const bool subscribed = [] {
        CUpti_SubscriberHandle sub{};
        if (cuptiSubscribe(&sub,callback,nullptr)!=CUPTI_SUCCESS) return false;
        for (auto id : {CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel,CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz,
                        CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx,CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz})
            if (cuptiEnableCallback(1,sub,CUPTI_CB_DOMAIN_DRIVER_API,id)!=CUPTI_SUCCESS) return false;
        return true;
    }();
    if (subscribed) {
        start=pos; batch=rows; next_qsa=pos;
#ifdef QFN_CAPTURE_ATTENTION_RESIDUAL
        start_reductions(std::getenv("QFN_PREFILL_ATTENTION_RESIDUAL"),pos,rows,rank);
#ifdef QFN_CAPTURE_FFN_MIXER
        start_ffn(std::getenv("QFN_PREFILL_FFN_MIXER"));
#ifdef QFN_CAPTURE_ROUTER
        start_router(std::getenv("QFN_PREFILL_ROUTER"));
#ifdef QFN_CAPTURE_JOBS
        start_jobs(std::getenv("QFN_PREFILL_JOBS"),rows);
#ifdef QFN_CAPTURE_EXPERT_PARTIALS
        start_experts(std::getenv("QFN_PREFILL_EXPERT_PARTIALS"));
        allocate_reduction_trace(expert_reduction,std::getenv("QFN_PREFILL_EXPERT_RESIDUAL"),pos,rows,rank);
#endif
#endif
#endif
#endif

#endif
    }
}
void end() {
#ifdef QFN_CAPTURE_ATTENTION_RESIDUAL
#ifdef QFN_CAPTURE_FFN_MIXER
#ifdef QFN_CAPTURE_ROUTER
#ifdef QFN_CAPTURE_JOBS
#ifdef QFN_CAPTURE_EXPERT_PARTIALS
    finish_reductions(expert_reduction);
    finish_experts();
#endif
    finish_jobs();
#endif
    finish_router();
#endif
    finish_ffn();
#endif
    finish_reductions();
#endif

    tile=Tile{};
    mixer=Mixer{};
    batch=0;
#ifdef QFN_PREFILL_QKV
    qkv=QkvObservation{};
    idx=IndexTrace{};
    heads=PreparedHeads{};
    receiver=QueryReceiver{};
    partial=PartialTrace{};
    attn_output=OutputTrace{};
    output_pending={};
#endif
}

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
    mixer={std::string(folder)+"/r"+std::to_string(rank)+"-p"+std::to_string(pos)+"-",rows,stream,{},pos,rank,sharded,residual};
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
#ifdef QFN_PREFILL_QKV
    if (const char* output=std::getenv("QFN_PREFILL_QKV")) {
        qkv={std::string(output)+"/r"+std::to_string(rank)+"-p"+std::to_string(pos)+"-",
             x,rows,stream,0,-1,-1,nullptr,{}};
    }
#endif
}

#ifdef QFN_PREFILL_QKV
bool begin_qkv(const void* x,float* y,int rows,cudaStream_t stream,int q0,int q1) {
    if (qkv.prefix.empty() || x!=qkv.input || !y || rows!=qkv.rows || stream!=qkv.stream)
        return false;
    if (++qkv.calls!=1) return false;
    qkv.q0=q0;
    qkv.q1=q1;
    qkv.output=y;
    return true;
}

void save_launches(const std::string& path,const std::vector<Launch>& launches,const float* output,size_t stride,int rows) {
    std::string log;
    for (const auto& op:launches) {
        log+=op.name;
        for (auto n:op.geometry) log+=" "+std::to_string(n);
        int first=-1;
        if (op.output) {
            const auto address=reinterpret_cast<uintptr_t>(op.output);
            const auto base=reinterpret_cast<uintptr_t>(output);
            first=-2;
            if (address>=base && (address-base)%stride==0 && (address-base)/stride<size_t(rows))
                first=int((address-base)/stride);
        }
        log+=" "+std::to_string(first)+" "+std::to_string(op.rows)+"\n";
    }
    write_file(path,log.data(),log.size());
}

void finish_qkv() {
    const float* output=qkv.output;
    qkv.output=nullptr;
    heads.qkv_output=output;
    constexpr size_t stride=4096*sizeof(float);
    snapshot(qkv.prefix+"qkv",output,stride,qkv.rows,qkv.stream);
    save_launches(qkv.prefix+"launches",qkv.launches,output,stride,qkv.rows);
    idx.collecting=!idx.prefix.empty();
}

void bind_index(const void* weights,const float* output,int width,int columns) {
    const char* folder=std::getenv("QFN_PREFILL_INDEX");
    if (!folder || qkv.prefix.empty()) return;
    idx={std::string(folder)+qkv.prefix.substr(qkv.prefix.rfind('/')),weights,qkv.input,output,
         qkv.rows,qkv.stream,false,false,weights && output && width==640 && columns==flash::H,0,{}};
}

void bind_prepared_heads(int rank,const float* buffer,const float* peer_queries,const void* q_norm,
                         const void* k_norm,const int* position,const int* row_base) {
    const char* folder=std::getenv("QFN_PREFILL_PREPARED");
    if (!folder || qkv.prefix.empty()) return;
    heads={std::string(folder)+qkv.prefix.substr(qkv.prefix.rfind('/')),rank,buffer,peer_queries,
           q_norm,k_norm,position,row_base};
    heads.valid=rank>=0 && rank<4 && buffer && q_norm && k_norm && position;
}

void bind_query_receiver(const float* buffer,const unsigned* flags,const unsigned* sequence) {
    const char* folder=std::getenv("QFN_PREFILL_QUERY_RECEIVE");
    if (!folder || heads.prefix.empty()) return;
    receiver={std::string(folder)+heads.prefix.substr(heads.prefix.rfind('/')),buffer,flags,sequence};
    receiver.valid=buffer && flags && sequence && heads.rank>=0 && heads.rank<4;
    if (receiver.valid) {
        CUDA_CHECK(cudaMemcpyAsync(&receiver.before,sequence,sizeof(unsigned),cudaMemcpyDeviceToHost,qkv.stream));
        CUDA_CHECK(cudaStreamSynchronize(qkv.stream));
    }
}

void finish_query_receiver() {
    if (receiver.prefix.empty()) return;
    const unsigned expected=receiver.before+1;
    const int rank=heads.rank;
    unsigned sequence=0;
    std::array<unsigned,4> first{},last{};
    bool complete=receiver.valid && receiver.producer && receiver.consumers==1 && heads.valid;
    if (complete) {
        CUDA_CHECK(cudaMemcpyAsync(&sequence,receiver.sequence,sizeof(sequence),cudaMemcpyDeviceToHost,qkv.stream));
        CUDA_CHECK(cudaMemcpyAsync(first.data(),receiver.flags,sizeof(first),cudaMemcpyDeviceToHost,qkv.stream));
        CUDA_CHECK(cudaStreamSynchronize(qkv.stream));
        complete=sequence==expected;
        for (int owner=0;owner<4;++owner) if (owner!=rank) complete &= first[owner]==expected;
    }
    if (complete) {
        constexpr size_t cols=6*flash::HD;
        const size_t width=cols*(receiver.producer==1?sizeof(float):sizeof(uint16_t));
        for (int owner=0;owner<4;++owner) if (owner!=rank) {
            const auto suffix=std::to_string(owner);
            // Ring slots always have FP32 capacity, including slots holding packed FP16.
            const float* slot=receiver.buffer+((expected%2)*4+owner)*flash::PFM*cols;
            snapshot(receiver.prefix+"received-"+suffix,slot,width,qkv.rows,qkv.stream);
            if (receiver.producer==3)
                snapshot(receiver.prefix+"local-"+suffix,heads.buffer+owner*cols,cols*sizeof(float),
                         qkv.rows,qkv.stream,(flash::NQ+4)*flash::HD*sizeof(float));
        }
        CUDA_CHECK(cudaMemcpyAsync(last.data(),receiver.flags,sizeof(last),cudaMemcpyDeviceToHost,qkv.stream));
        CUDA_CHECK(cudaStreamSynchronize(qkv.stream));
        for (int owner=0;owner<4;++owner) if (owner!=rank) complete &= last[owner]==expected;
    }
    const uint32_t layout[]={unsigned(complete),unsigned(receiver.producer),unsigned(receiver.consumers),
                             receiver.before,sequence,expected%2,first[0],first[1],first[2],first[3],
                             last[0],last[1],last[2],last[3]};
    write_file(receiver.prefix+"layout",layout,sizeof(layout));
    write_file(receiver.prefix+"launches",receiver.launches.data(),receiver.launches.size());
    receiver=QueryReceiver{};
}

void bind_attention_partials(const float* output) {
    const char* folder=std::getenv("QFN_PREFILL_ATTENTION_PARTIALS");
    if (!folder || receiver.prefix.empty()) return;
    partial={std::string(folder)+receiver.prefix.substr(receiver.prefix.rfind('/')),output};
    partial.valid=output!=nullptr;
}

void bind_attention_output(const float* gates,const void* combined,int slot) {
    const char* folder=std::getenv("QFN_PREFILL_ATTENTION_OUTPUT");
    if (!folder || partial.prefix.empty()) return;
    auto& a=attn_output;
    a.prefix=std::string(folder)+partial.prefix.substr(partial.prefix.rfind('/'));
    a.rank=heads.rank; a.rows=qkv.rows; a.slot=slot; a.stream=qkv.stream;
    a.position=next_qsa-a.rows;
    a.scores=partial.output; a.gates=gates; a.combined=combined;
    a.valid=slot>=0 && slot<2 && a.scores && gates && combined;
}

bool begin_output_rows(const void* x,float* y,int rows,cudaStream_t stream) {
    auto& a=attn_output;
    if (a.prefix.empty()) return false;
    ++a.projections;
    a.valid &= a.combines==1 && a.projections==1 && !a.projecting && rows==a.rows &&
               stream==a.stream && x==a.combined && y;
    if (!a.valid) return false;
    a.projecting=true;
    a.output=y;
    snapshot(a.prefix+"combined",x,1536*sizeof(uint16_t),rows,stream);
    return true;
}

void finish_output_rows() {
    auto& a=attn_output;
    a.projecting=false;
    if (!a.valid) return;
    snapshot(a.prefix+"projected",a.output,flash::H*sizeof(float),a.rows,a.stream);
    save_launches(a.prefix+"launches",a.launches,a.output,flash::H*sizeof(float),a.rows);
}

void close_output() {
    const auto& a=attn_output;
    const int32_t receipt[]={a.valid && !a.projecting && a.combines==1 && a.projections==1 &&
                             !a.launches.empty(),a.rank,a.rows,a.width,a.deferred,a.slot};
    write_file(a.prefix+"layout",receipt,sizeof(receipt));
#ifdef QFN_CAPTURE_ATTENTION_RESIDUAL
    if (receipt[0] && !reduction.folder.empty())
        reduction.projections.push_back({a.position,a.rows,a.rank,a.output});
#endif

    attn_output=OutputTrace{};
}

bool resume_output(int slot,const float* scores,const float* gates,const void* combined,int rank,int rows,cudaStream_t stream) {
    if (slot<0 || slot>=2 || output_pending[slot].prefix.empty()) return false;
    auto& a=attn_output;
    if (!a.prefix.empty()) { a.valid=false; return false; }
    a=std::move(output_pending[slot]);
    output_pending[slot]=OutputTrace{};
    a.valid &= a.scores==scores && a.gates==gates && a.rows==rows && a.rank==rank && a.stream==stream && combined;
    a.combined=combined;
    return true;
}

void end_qsa(bool deferred) {
    if (!attn_output.prefix.empty()) {
        auto& a=attn_output;
        a.valid &= partial.complete(deferred);
        if (deferred && a.valid && !a.combines && !a.projections && output_pending[a.slot].prefix.empty()) {
            a.deferred=true;
            a.width=partial.send_width;
            output_pending[a.slot]=std::move(a);
            a=OutputTrace{};
        } else {
            a.valid &= !deferred;
            close_output();
        }
    }
    if (!partial.prefix.empty()) {
        // The combine reads the partials and writes ab_. The output projection
        // then reads ab_ and writes part_. In deferred mode we are still inside
        // the producer chunk, before qsa_back or another QSA can reuse its slot.
        const bool valid=partial.complete(deferred);
        const int32_t layout[]={valid,partial.period,partial.first,partial.owned,partial.send_width,deferred};
        write_file(partial.prefix+"layout",layout,sizeof(layout));
        if (valid) snapshot(partial.prefix+"partials",partial.output,flash::NQ*(flash::HD+2)*sizeof(float),
                            qkv.rows,qkv.stream);
        partial=PartialTrace{};
    }
    finish_query_receiver();
    if (!heads.prefix.empty()) {
        const bool complete=heads.valid && heads.primary==1 && qkv.calls==1 && qkv.q0==6*heads.rank &&
                            qkv.q1==qkv.q0+6 && (!heads.peer_mask || heads.peer_mask==(15^(1<<heads.rank)));
        const int32_t layout[]={complete,heads.primary,qkv.q0,qkv.q1,heads.peer_mask};
        write_file(heads.prefix+"layout",layout,sizeof(layout));
        write_file(heads.prefix+"launches",heads.launches.data(),heads.launches.size()*sizeof(int32_t));
        if (complete) {
            constexpr size_t head_bytes=flash::HD*sizeof(float);
            constexpr size_t stride=(flash::NQ+4)*head_bytes;
            snapshot(heads.prefix+"prepared-q",heads.buffer+qkv.q0*flash::HD,6*head_bytes,qkv.rows,qkv.stream,stride);
            snapshot(heads.prefix+"prepared-kv",heads.buffer+flash::NQ*flash::HD,4*head_bytes,qkv.rows,qkv.stream,stride);
        }
        heads=PreparedHeads{};
    }
    if (!idx.prefix.empty()) {
        const int32_t layout[]={idx.valid && idx.reached_prep,idx.consumers};
        write_file(idx.prefix+"layout",layout,sizeof(layout));
        write_file(idx.prefix+"launches",idx.log.data(),idx.log.size());
        if (layout[0] && idx.consumers==1)
            snapshot(idx.prefix+"index",idx.output,640*sizeof(float),idx.rows,idx.stream);
        idx=IndexTrace{};
    }
    if (!qkv.prefix.empty()) {
        const int32_t layout[]={qkv.calls,qkv.q0,qkv.q1};
        write_file(qkv.prefix+"layout",layout,sizeof(layout));
    }
    qkv=QkvObservation{};
}
#endif

void finish_mixer(const float* injection, const void* x, const void* xh) {
    // Disarm before copying so the collector cannot record its own inspection.
    Mixer observed=std::move(mixer);
    mixer=Mixer{};
    if (!observed.rows || !x) std::abort();
#ifdef QFN_CAPTURE_ATTENTION_RESIDUAL
    if (!reduction.folder.empty() && injection)
        reduction.mixers.push_back({observed.position,observed.rows,observed.rank,observed.owned,observed.residual,injection});
#endif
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

#ifdef QFN_CAPTURE_ATTENTION_RESIDUAL
namespace prefill_trace {
#ifdef QFN_CAPTURE_FFN_MIXER
#ifdef QFN_CAPTURE_ROUTER
bool begin_router(int rank,const float* residual,const void* x,const float* logits,const int* ids,
                  const float* weights,const float* shared,int rows,cudaStream_t stream,bool prerouted) {
    return open_router(rank,residual,x,logits,ids,weights,shared,rows,stream,prerouted);
}
#ifdef QFN_CAPTURE_JOBS
#ifdef QFN_CAPTURE_EXPERT_PARTIALS
void bind_experts(const void* xh,const void* activation,const void* partial,const void* fixed,
                  const void* slots,int slot_rows,const void* extra_slots) {
    if (experts.folder.empty() || !experts.error.empty()) return;
    if (experts.active || !jobtrace.active || !jobtrace.error.empty() || !xh || !activation || !partial) {
        experts.error="unbound draft expert inputs"; return;
    }
    auto& r=router.parts.back();
    if (r.tokens.size()>experts.capacity-experts.used) { experts.error="expert row capacity exceeded"; return; }
    experts.parts.push_back({r.pos,r.rows,r.stream,static_cast<const char*>(xh),activation,partial,fixed,
                             {slots,slot_rows,extra_slots},r.tokens,experts.used});
    experts.used+=r.tokens.size();
    experts.active=true;
    expert_copy(experts.parts.back(),true);
}
#endif
void bind_jobs(int capacity,int grid_bound,int ncold,const void* jobs,const void* count,const void* tokens,
               const void* weights,const void* map,const void* groups,const void* optional_slots) {
    if (jobtrace.folder.empty() || !jobtrace.error.empty()) return;
    if (jobtrace.active || !router.active || capacity<=0 || grid_bound<=0 || grid_bound>capacity || ncold<0 || ncold>job_groups ||
        !jobs || !count || !tokens || !weights || !map || !groups) {
        jobtrace.error="unbound stock job allocation"; return;
    }
    auto& p=router.parts.back();
    jobtrace.parts.push_back({reduction.rank,p.pos,p.rows,capacity,ncold,grid_bound,0,0,p.stream,jobs,count,tokens,weights,
                              map,groups,p.ids,p.weights,p.shared,optional_slots});
    jobtrace.active=true;
}
#endif
void end_router() {
#ifdef QFN_CAPTURE_JOBS
    capture_jobs();
#ifdef QFN_CAPTURE_EXPERT_PARTIALS
    capture_experts();
#endif
#endif
    close_router();
}
#endif
bool begin_ffn(int rank,const float* residual,const float* injection,const void* x,const void* xh,
               int rows,cudaStream_t stream,bool owned) {
    if (ffn.folder.empty() || !ffn.error.empty() || !reduction.error.empty()) return false;
    // No draft projection has reached a collective yet on unsupported paths.
    // A missing capture is diagnosed when the scoped prefill ends.
    if (!ffn.samples || ffn.consumed>=reduction.units.size()) {
        ffn.error="draft FFN mixer has no pending accepted reduction";
        return false;
    }
    if (ffn.observing || rank!=reduction.rank || !residual || !injection || !x || rows<=0) {
        ffn.error="invalid draft FFN mixer arguments";
        return false;
    }
    const auto& first=reduction.units[ffn.consumed];
    int pos=first.pos+first.local_first, covered=0;
    size_t end=ffn.consumed;
    for (;end<reduction.units.size() && covered<rows;++end) {
        const auto& u=reduction.units[end];
        const int count=owned?u.rows*(rank+1)/4-u.local_first:u.rows;
        if (!u.accepted || u.owned!=owned || u.pos+u.local_first!=pos+covered ||
            count<=0 || count>rows-covered || (owned && end!=ffn.consumed) ||
            reinterpret_cast<uintptr_t>(u.residual)+size_t(u.local_first)*flash::RW*sizeof(float)!=
            reinterpret_cast<uintptr_t>(residual)+size_t(covered)*flash::RW*sizeof(float)) break;
        covered+=count;
    }
    if (covered!=rows) { ffn.error="FFN mixer does not cover matching post-attention residuals"; return false; }
    ffn.calls.push_back({ffn.consumed,end,pos,rows,stream,residual,injection,x,xh,{}});
    ffn.consumed=end;
    queue_ffn_rows(ffn.calls.back(),true);
    ffn.observing=true;
    return true;
}
void end_ffn() {
    ffn.observing=false;
    auto& call=ffn.calls.back();
    if (call.launches.empty() && ffn.error.empty()) ffn.error="missing stock FFN mixer launches";
    queue_ffn_rows(call,false);
}
#endif
void before_draft_experts() {
#ifdef QFN_CAPTURE_FFN_MIXER
    if (!ffn.folder.empty() && ffn.error.empty() && ffn.consumed!=reduction.units.size())
        ffn.error="draft experts reached before the FFN mixer consumed its reductions";
#endif

    if (reduction.error.empty() && (!reduction.projections.empty() || !reduction.mixers.empty()))
        reduction.error="draft experts reached before attention capture completed";
}
}

bool allreduce_add_hc(float* residual,const float* injection,const float* partial,int rows,int width,
                      const Comm& comm,int rank,const CommCounters& counters,cudaStream_t stream,
                      int blocks,bool owned) {
    using Fn=decltype(&allreduce_add_hc);
    static auto original=reinterpret_cast<Fn>(dlsym(RTLD_NEXT,"_Z16allreduce_add_hcPfPKfS1_iiRK4CommiRK12CommCountersP11CUstream_stib"));
    if (!original) std::abort();
    const bool selected=prefill_trace::before_collective(residual,injection,partial,rows,width,comm.ngpu,
                                                         rank,stream,blocks,owned);
#ifdef QFN_CAPTURE_EXPERT_PARTIALS
    const bool expert_selected=!selected && prefill_trace::before_expert_collective(residual,injection,partial,rows,width,
                                                                                    comm.ngpu,rank,stream,blocks,owned);
#endif
    const bool accepted=original(residual,injection,partial,rows,width,comm,rank,counters,stream,blocks,owned);
    if (selected) prefill_trace::after_collective(prefill_trace::reduction,accepted);
#ifdef QFN_CAPTURE_EXPERT_PARTIALS
    if (expert_selected) prefill_trace::after_collective(prefill_trace::expert_reduction,accepted);
#endif
    return accepted;
}
#endif

namespace flash {
#ifdef QFN_PREFILL_QKV
#ifdef QFN_CAPTURE_ATTENTION_OUTPUT
void Worker::qsa_back(int slot) {
    using Fn=void(*)(Worker*,int);
    static auto run=reinterpret_cast<Fn>(dlsym(RTLD_NEXT,"_ZN5flash6Worker8qsa_backEi"));
    if (!run) std::abort();
    const bool selected=pf_ && slot>=0 && slot<2 && qpend_[slot].L==&mtp_ &&
                        prefill_trace::resume_output(slot,qpend_[slot].ax,qpend_[slot].prow,ab_,
                                                     p_.rank,qpend_[slot].mr,st_);
    run(this,slot);
    if (selected) prefill_trace::close_output();
}
#endif

#ifdef QFN_CAPTURE_EXPERT_PARTIALS
void Worker::hc_write(int m) {
    using Fn=void(*)(Worker*,int);
    static auto run=reinterpret_cast<Fn>(dlsym(RTLD_NEXT,"_ZN5flash6Worker8hc_writeEi"));
    if (!run) std::abort();
    auto& r=prefill_trace::chained_receiver;
    const bool selected=!pf_ && !r.reduction.prefix.empty() && r.projection.done && !r.reduction.done;
    if (selected)
        r.reduction.begin_write(r.valid && r.combine.finished && r.combine.valid && r.projection.valid &&
                                r.projection.output==part_ && p_.rank==r.rank && m==1 && !ypend_ && st_==r.stream,
                                p_.rank,ll_idx_,part_,y_,st_);
    const bool expert=!pf_ && !r.expert_sum.prefix.empty() && r.experts.done && !r.expert_sum.done;
    if (expert)
        r.expert_sum.begin_write(r.valid && r.experts.valid && r.experts.partial==part_ && r.reduction.valid &&
                                r.reduction.done && ll_idx_==r.reduction.index+1 && p_.rank==r.rank &&
                                m==1 && !ypend_ && st_==r.stream,p_.rank,ll_idx_,part_,y_,st_);
    run(this,m);
    if (selected) r.reduction.end_write(ypend_);
    if (expert) r.expert_sum.end_write(ypend_);
}
#endif

void Worker::rows8(const W8& w,const bf16* x,int ldx,float* y,int ldy,int m,cudaStream_t stream) {
    using Fn=void(*)(Worker*,const W8&,const bf16*,int,float*,int,int,cudaStream_t);
    static auto run=reinterpret_cast<Fn>(dlsym(RTLD_NEXT,"_ZN5flash6Worker5rows8ERK2W8PK13__nv_bfloat16iPfiiP11CUstream_st"));
    if (!run) std::abort();
    const bool observe=pf_ && &w==&mtp_.qkv && w.k==H && w.n==4096 && ldx==H && ldy==4096 &&
                       x==x_ && y==proj_ && stream==st_ && prefill_trace::begin_qkv(x,y,m,stream,p_.q0,p_.q1);
    const bool output=pf_ && &w==&mtp_.o && w.k==1536 && w.n==H && ldx==1536 && ldy==H &&
                      x==ab_ && y==part_ && stream==st_ && prefill_trace::begin_output_rows(x,y,m,stream);
#ifdef QFN_CAPTURE_ROUTER
    const bool route=pf_ && &w==&mtp_.router8 && w.k==H && w.n==528 && ldx==H && ldy==528 &&
                     x==x_ && y==rlog_ && stream==st_ && prefill_trace::router_projection(x,y,w.q,w.s,m,stream);
#endif
#ifdef QFN_CAPTURE_EXPERT_PARTIALS
    auto& receiver=prefill_trace::chained_receiver;
    const bool chained=!pf_ && &w==&mtp_.o && !receiver.projection.prefix.empty();
    if (chained) {
        const bool matched=receiver.valid && p_.rank==receiver.rank && receiver.stream==st_ && stream==st_ &&
                           receiver.combine.valid && receiver.combine.combined && receiver.combine.output==(const void*)x &&
                           w.k==1536 && w.n==H && m==1 && ldx==1536 && ldy==H && x==ab_ && y==part_;
        receiver.projection.begin(matched,w.q,w.s,x,y,stream);
    }
#endif
    run(this,w,x,ldx,y,ldy,m,stream);
#ifdef QFN_CAPTURE_EXPERT_PARTIALS
    if (chained) receiver.projection.capture();
#endif
#ifdef QFN_CAPTURE_ROUTER
    if (route) prefill_trace::end_router_projection();
#endif
    if (output) prefill_trace::finish_output_rows();
    if (observe) prefill_trace::finish_qkv();
}
#endif

void Worker::hc_rows(const HcW& weights,float* residual,float* injection,bf16* x,__half* xh,int m,cudaStream_t stream) {
    using Fn=void(*)(Worker*,const HcW&,float*,float*,bf16*,__half*,int,cudaStream_t);
    static auto run=reinterpret_cast<Fn>(dlsym(RTLD_NEXT,"_ZN5flash6Worker7hc_rowsERKNS_3HcWEPfS4_P13__nv_bfloat16P6__halfiP11CUstream_st"));
    if (!run) std::abort();
    const bool observe=&weights==&mtp_.hca && prefill_trace::sample(p_.rank,mtok_,residual,m,stream,true);
#ifdef QFN_CAPTURE_FFN_MIXER
    const bool ffn_call=&weights==&mtp_.hcm && prefill_trace::begin_ffn(p_.rank,residual,injection,x,xh,m,stream,true);
#endif
    run(this,weights,residual,injection,x,xh,m,stream);
#ifdef QFN_CAPTURE_FFN_MIXER
    if (ffn_call) prefill_trace::end_ffn();
#endif

    if (observe) prefill_trace::finish_mixer(injection,x,xh);
}
}

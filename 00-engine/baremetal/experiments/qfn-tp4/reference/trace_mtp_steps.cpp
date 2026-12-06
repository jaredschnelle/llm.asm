// Observe the first two eager MTP3 steps of a single stock CLI request.
#include "flash.h"
#ifdef QFN_PREFILL_PROJECTIONS
#include "prefill_projection_trace.h"
#endif
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <string>
#include <vector>

namespace flash {
namespace {
constexpr int prompt = 1094, first = prompt - 4, limit = prompt + 12;
struct Trace {
    int step = 0, call = 0, high = prompt;
    std::string prefix;
};
std::array<Trace,4> ranks;
thread_local Trace* active = nullptr;
template<class Fn> Fn original(const char* name) {
    auto p = dlsym(RTLD_NEXT, name);
    if (!p) std::abort();
    return reinterpret_cast<Fn>(p);
}
void write(const std::string& name, const void* data, size_t bytes) {
    FILE* f = std::fopen((active->prefix + name).c_str(), "wbx");
    if (!f || (bytes && std::fwrite(data,1,bytes,f)!=bytes) || std::fclose(f)) std::abort();
}
void save(const std::string& name, const void* device, size_t bytes, cudaStream_t st) {
    std::vector<unsigned char> host(bytes);
    if (bytes) {
        CUDA_CHECK(cudaMemcpyAsync(host.data(),device,bytes,cudaMemcpyDefault,st));
        CUDA_CHECK(cudaStreamSynchronize(st));
    }
    write(name,host.data(),bytes);
}
void save_job_rows(const std::string& name,const void* src,size_t row_bytes,int m,int jobs,cudaStream_t stream) {
    const size_t live=m*row_bytes;
    std::vector<unsigned char> host(size_t(jobs)*live);
    CUDA_CHECK(cudaMemcpy2DAsync(host.data(),live,src,MAXM*row_bytes,live,jobs,cudaMemcpyDeviceToHost,stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    write(name,host.data(),host.size());
}
int scalar(const int* ptr, cudaStream_t st) {
    int value;
    CUDA_CHECK(cudaMemcpyAsync(&value,ptr,sizeof(value),cudaMemcpyDefault,st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    return value;
}
std::string phase() { return "p"+std::to_string(active->call)+"-"; }

void cache(const std::string& tag, const Layer& layer, const Plan& plan, const KvMap& map,
           int base, cudaStream_t st) {
    const int high = active->high;
    if (high<first || high>limit || base<0 || plan.period<=0) std::abort();
    save(phase()+"tail-"+tag,layer.ik_tail,IDX_TAIL*IDX_HD*sizeof(float),st);
    const auto k=map.pt ? map.hk : layer.kc, v=map.pt ? map.hv : layer.vc;
    const auto ks=map.pt ? map.hks : layer.ks, vs=map.pt ? map.hvs : layer.vs;
    constexpr size_t plane = NKV*HD, scales=NKV*sizeof(float), stride=2*(plane+scales);
    if (active->step==0 && active->call==0 && tag=="in") {
        // With unshifted, compact rank-local storage, owned prompt rows occupy a contiguous prefix.
        if (base!=0 || high!=prompt || plan.own%4 || plan.own0%4 || plan.period%4) std::abort();
        size_t rows=0,groups=0;
        for (int p=0;p<prompt;++p) {
            const int local=p%plan.period-plan.own0;
            if (local<0 || local>=plan.own) continue;
            if (size_t((p/plan.period)*plan.own+local)!=rows) std::abort();
            ++rows;
            if ((p&3)==3) ++groups;
        }
        save("prefix-k",k,rows*plane,st);
        save("prefix-v",v,rows*plane,st);
        save("prefix-ks",ks,rows*scales,st);
        save("prefix-vs",vs,rows*scales,st);
        save("prefix-pool",layer.ikb,groups*IDX_HD*sizeof(bf16),st);
    }
    std::vector<unsigned char> data((high-first)*stride);
    size_t used=0;
    for (int pos=first; pos<high; ++pos) {
        const int local=pos%plan.period-plan.own0;
        if (local<0 || local>=plan.own) continue;
        const size_t row=base+(pos/plan.period)*plan.own+local;
        auto copy=[&](const void* src,size_t n) {
            CUDA_CHECK(cudaMemcpyAsync(data.data()+used,src,n,cudaMemcpyDefault,st));
            used+=n;
        };
        copy(k+row*plane,plane); copy(v+row*plane,plane);
        copy(ks+row*NKV,scales); copy(vs+row*NKV,scales);
    }
    CUDA_CHECK(cudaStreamSynchronize(st));
    write(phase()+"kv-"+tag,data.data(),used);
}
}

void Worker::spec_body(int k,bool lookup,int kd) {
    using Fn=void(*)(Worker*,int,bool,int);
    static auto stock=original<Fn>("_ZN5flash6Worker9spec_bodyEibi");
    const char* dir=std::getenv("QFN_MTP_TRACE");
    if (!dir || p_.rank<0 || p_.rank>=4 || ranks[p_.rank].step>=2) {
        stock(this,k,lookup,kd); return;
    }
    auto& t=ranks[p_.rank];
    if (active || p_.ngpu!=4 || k!=3 || lookup || (kd>=0 && kd!=3) ||
        (t.step==0 && spos_!=prompt)) std::abort();
    cudaStreamCaptureStatus capture;
    CUDA_CHECK(cudaStreamIsCapturing(st_,&capture));
    if (capture!=cudaStreamCaptureStatusNone) std::abort();
    active=&t; t.call=0;
    t.prefix=std::string(dir)+"/s"+std::to_string(t.step)+"-r"+std::to_string(p_.rank)+"-";
    int layout[]={p_.period,p_.own0,p_.own,kvmap(mtp_).pt ? 1 : 0};
    write("layout",layout,sizeof(layout));
    save("pre-pos",posd_,8,st_); save("pre-v",vtok_,16,st_); save("pre-history",hist2_,8,st_);
    stock(this,k,lookup,kd);
    if (t.call!=3) std::abort();
    int n=scalar(em_,st_);
    if (n<1 || n>4) std::abort();
    save("emitted",em_,(n+1)*sizeof(int),st_);
    save("accepted",acc_,4,st_); save("post-pos",posd_,8,st_);
    save("post-v",vtok_,16,st_); save("post-history",hist2_,8,st_);
    ++t.step; active=nullptr;
}

#ifdef QFN_TARGET_DN
void Worker::gdn(Layer& layer, int li, int pos, int rows) {
    using Fn = void(*)(Worker*,Layer&,int,int,int);
    static auto stock = original<Fn>("_ZN5flash6Worker3gdnERNS_5LayerEiii");
    if (!active || li != 0 || &layer != &L_[0]) {
        stock(this,layer,li,pos,rows);
        return;
    }
    if (active->call != 0 || rows != 4 || pf_ || p_.v1-p_.v0 != 12 || p_.k1-p_.k0 != 4)
        std::abort();
    if (active->step == 0) {
        save("dn0-history-in",layer.conv_hist,3*2560*sizeof(float),st_);
        save("dn0-state-in",layer.S,12*128*128*sizeof(float),st_);
    }
    stock(this,layer,li,pos,rows);
    save("dn0-partial",part_,rows*H*sizeof(float),st_);
    save("dn0-conv-pending",layer.conv_pend,rows*2560*sizeof(float),st_);
    unsigned step = 0;
    CUDA_CHECK(cudaMemcpyAsync(&step,stepc_,sizeof(step),cudaMemcpyDeviceToHost,st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    constexpr size_t row_words = 12*258;
    save("dn0-rec-pending",layer.rec_pend+(step&1u)*MAXP*row_words,rows*row_words*sizeof(float),st_);
}
#endif

#ifdef QFN_TARGET_LAYER0
namespace { thread_local bool observing_ple_flush = false; }
void Worker::ple(Layer& layer, int pos, int m, const bf16* rows) {
    using Fn=void(*)(Worker*,Layer&,int,int,const bf16*);
    static auto stock=original<Fn>("_ZN5flash6Worker3pleERNS_5LayerEiiPK13__nv_bfloat16");
    if (active && &layer==&L_[1]) {
        if (m!=4 || pf_ || active->call!=0 || observing_ple_flush) std::abort();
#ifdef QFN_TARGET_PLE
        if (active->step==0)
            save("ple1-seed",layer.ple_hist,9*RW*sizeof(float),st_);
#endif
        observing_ple_flush=true;
        stock(this,layer,pos,m,rows);
        if (observing_ple_flush) std::abort();
#ifdef QFN_TARGET_PLE
        save("ple1-exit",R_,size_t(m)*RW*sizeof(float),st_);
        save("ple1-pending",layer.ple_pend,size_t(m)*RW*sizeof(float),st_);
        save("ple1-history",layer.ple_hist,9*RW*sizeof(float),st_);
#endif
        return;
    }
    stock(this,layer,pos,m,rows);
}

#endif
#if defined(QFN_TARGET_LAYER0) || (defined(QFN_CAPTURE_EXPERT_PARTIALS) && defined(QFN_PREFILL_QKV))
void Worker::flush_y(int m) {
    using Fn=void(*)(Worker*,int);
    static auto stock=original<Fn>("_ZN5flash6Worker7flush_yEi");
#if defined(QFN_CAPTURE_EXPERT_PARTIALS) && defined(QFN_PREFILL_QKV)
    const bool expert=!pf_ && prefill_trace::begin_expert_flush(p_.rank,m,ypend_,y_,R_,inj_,st_);
#endif
    stock(this,m);
#if defined(QFN_CAPTURE_EXPERT_PARTIALS) && defined(QFN_PREFILL_QKV)
    if (expert) prefill_trace::end_expert_flush(ypend_,R_);
#endif
#ifdef QFN_TARGET_LAYER0
    if (observing_ple_flush) {
        if (!active || ypend_ || m!=4) std::abort();
        save("layer0-exit",R_,size_t(m)*RW*sizeof(float),st_);
        observing_ple_flush=false;
    }
#endif
}
#endif

void Worker::mtp_core(int m,bool chain,const int* toks,int* out,const int* selector) {
    using Fn=void(*)(Worker*,int,bool,const int*,int*,const int*);
    static auto stock=original<Fn>("_ZN5flash6Worker8mtp_coreEibPKiPiS2_");
    if (!active) { stock(this,m,chain,toks,out,selector); return; }
    if (active->call>=3 || chain!=(active->call!=0) || m!=(chain?1:4) ||
        (chain ? selector!=nullptr : selector!=acc_)) std::abort();
#ifdef QFN_TARGET_TRUNK
    if (active->call==0) {
        // The preceding trunk's full head filled logits_. k_accept only reads
        // its token IDs. Capture before the first draft reuses this allocation.
        if (m!=4 || sampling_ || con_ || lm_.n!=62080) std::abort();
        save("target-logits",logits_,size_t(m)*lm_.n*sizeof(float),st_);
    }
#endif
    int pos=scalar(mposd_,st_);
    if (pos<prompt || pos+m>limit) std::abort();
    const int base=rbcur_ ? scalar(rbcur_,st_) : 0;
    if (base!=0) std::abort();  // Single-request, unshifted KV region.
    write(phase()+"pos",&pos,sizeof(pos));
    save(phase()+"tokens",toks,m*4,st_);
    save(phase()+"input",chain?Rmin_:Rsave_,size_t(m)*RW*4,st_);
    cache("in",mtp_,p_,kvmap(mtp_),base,st_);
    stock(this,m,chain,toks,out,selector);
    save(phase()+"head-pair",pairs_,size_t(m)*8,st_);
    save(phase()+"ids",out,m*4,st_); save(phase()+"carry",Rmin_,RW*4,st_);
    active->high=std::max(active->high,pos+m);
    cache("out",mtp_,p_,kvmap(mtp_),base,st_);
    ++active->call;
}

void Worker::qsa(Layer& layer,int li,int pos,int m) {
    using Fn=void(*)(Worker*,Layer&,int,int,int);
    static auto stock=original<Fn>("_ZN5flash6Worker3qsaERNS_5LayerEiii");
#ifdef QFN_PREFILL_PROJECTIONS
#ifdef QFN_CAPTURE_EXPERT_PARTIALS
    if (!pf_ && li==-1 && &layer==&mtp_) chain_qsa_input(p_.rank,m,curpos_,R_,inj_,x_,xh_,st_);
#endif
    if (pf_ && li==-1 && &layer==&mtp_) {
        prefill_trace::sample_qsa(p_.rank,curpos_,m,x_,xh_,st_);
#ifdef QFN_PREFILL_QKV
        prefill_trace::bind_index(layer.idx.w,proj2_,layer.idx.n,layer.idx.k);
        prefill_trace::bind_prepared_heads(p_.rank,qbuf_,qxb_,layer.q_norm,layer.k_norm,curpos_,rbcur_);
        const bool staged=xqrecvd_ && xstage_ && xout_ && m>8;
        prefill_trace::bind_query_receiver(staged?xqrecvd_:xqpr_[p_.rank],
                staged && xqflagd_?xqflagd_:xqpf_[p_.rank],xqseq_);
        prefill_trace::bind_attention_partials(qsa_split_ && qsa_buf_ ? attnB_ : attn_x_);
        prefill_trace::bind_attention_output(qsa_split_ && qsa_buf_ ? projB_ : proj_,ab_,qsa_split_?qsa_buf_:0);
#endif
    }
#endif
#ifdef QFN_TARGET_TRUNK
    // The standalone guest starts after prefill. Save each remaining layer's
    // owned prefix once. Later openings keep the live cache allocation.
    const bool rest=active && li>=7 && li<48 && (li%4)==3 && &layer==&L_[li];
    if (rest) {
        if (active->call || pf_ || m!=4 || curpos_!=posd_ || (rbcur_ && scalar(rbcur_,st_))) std::abort();
        if (active->step==0) {
            if (scalar(posd_,st_)!=prompt) std::abort();
            Trace first_opening=*active;
            first_opening.prefix+="qsa"+std::to_string(li)+"-";
            Trace* parent=active;
            active=&first_opening;
            const auto map=kvmap(layer);
            const int layout[]={p_.period,p_.own0,p_.own,map.pt ? 1 : 0};
            write("layout",layout,sizeof(layout));
            cache("in",layer,p_,map,0,st_);
            active=parent;
        }
        stock(this,layer,li,pos,m);
        const int geometry[]={p_.q0,p_.q1,dec_split_,sel_on_ ? 1 : 0,qsa_a_ ? 1 : 0,dec_k_ ? 1 : 0,pf_ ? 1 : 0};
        write("qsa"+std::to_string(li)+"-score-layout",geometry,sizeof(geometry));
        return;
    }
#endif
#ifdef QFN_TARGET_SPARSE
    static std::array<int,4> target_high{};
    const bool target=active && li==3 && &layer==&L_[3];
    Trace* parent=active;
    Trace target_trace;
    int position=0;
    if (target) {
        if (m!=4 || pf_ || active->call!=0 || curpos_!=posd_ || (rbcur_ && scalar(rbcur_,st_)!=0))
            std::abort();
        position=scalar(posd_,st_);
        if (position<prompt || position+m>limit) std::abort();
        target_trace=*active;
        target_trace.prefix+="qsa3-";
        target_trace.high=active->step==0 ? prompt : target_high[p_.rank];
        if (position>target_trace.high) std::abort();
        active=&target_trace;
        const auto map=kvmap(layer);
        const int layout[]={p_.period,p_.own0,p_.own,map.pt ? 1 : 0};
        write("layout",layout,sizeof(layout));
        write("position",&position,sizeof(position));
        cache("in",layer,p_,map,0,st_);
#ifdef QFN_TARGET_INDEX
        {
            const int high = target_trace.high;
            const int rows = (high / p_.period) * p_.own +
                std::clamp(high % p_.period - p_.own0, 0, p_.own);
            save("pool-in", layer.ikb, (rows / 4) * IDX_HD * sizeof(bf16), st_);
        }
#endif
    }
    const bool record=target || (active && &layer==&mtp_);
#else
    const bool record=active && &layer==&mtp_;
#endif
    if (record) {
        save(phase()+"attention-input",x_,size_t(m)*H*sizeof(bf16),st_);
        save(phase()+"attention-inject",inj_,size_t(m)*HC*sizeof(float),st_);
    }
    stock(this,layer,li,pos,m);
#ifdef QFN_PREFILL_QKV
    if (pf_ && li==-1 && &layer==&mtp_) prefill_trace::end_qsa(qsa_deferred_);
#ifdef QFN_CAPTURE_EXPERT_PARTIALS
    // The nondeferred stock path joins its optional parallel index stream before returning.
    if (!pf_ && li==-1 && &layer==&mtp_) {
        chain_qsa_output(p_.rank,m,qsa_deferred_,p_.q0,p_.q1,layer.qkv.n,layer.idx.n,curpos_,x_,
                         qsa_split_ && qsa_buf_ ? projB_ : proj_,proj2_,st_);
        const bool alternate=qsa_split_ && qsa_buf_;
        prefill_trace::collect_chain_score(p_.rank,m,qsa_deferred_,alternate?attnB_:attn_x_,alternate,
                                              alternate?projB_:proj_,ab_,st_);
        if (chain_watches_prepared()) {
            const auto map=kvmap(layer);
            chain_prepared_output(p_.rank,p_.q0,qbuf_,rbcur_,p_.period,p_.own0,p_.own,map.pt!=nullptr,
                                  map.pt ? map.hk : layer.kc,map.pt ? map.hv : layer.vc,
                                  map.pt ? map.hks : layer.ks,map.pt ? map.hvs : layer.vs,st_);
        }
    }
#endif
#endif
    if (record) {
        const int ql=p_.q1-p_.q0, ld=layer.qkv.n;
        if (ql!=6 || ld!=4096 || qsa_deferred_) std::abort();
        const float* proj=qsa_split_ && qsa_buf_ ? projB_ : proj_;
        int geometry[]={p_.q0,p_.q1,dec_split_,sel_on_ ? 1 : 0,qsa_a_ ? 1 : 0,dec_k_ ? 1 : 0,pf_ ? 1 : 0};
        write(phase()+"score-layout",geometry,sizeof(geometry));
        const float* partial=qsa_split_ && qsa_buf_ ? attnB_ : attn_x_;
        save(phase()+"softmax-part",partial,size_t(m)*NQ*(HD+2)*sizeof(float),st_);
        save(phase()+"qkv-projection",proj,size_t(m)*ld*sizeof(float),st_);
        save(phase()+"attention-output",ab_,size_t(m)*ql*HD*sizeof(bf16),st_);
        save(phase()+"output-partial",part_,size_t(m)*H*sizeof(float),st_);
        for (int t=0;t<m;++t)
            save(phase()+"prepared-q-"+std::to_string(t),qbuf_+(size_t(t)*(NQ+4)+p_.q0)*HD,
                 size_t(ql)*HD*sizeof(float),st_);
        save(phase()+"index-projection",proj2_,size_t(m)*(IDX_NH+1)*IDX_HD*sizeof(float),st_);
        for (int t=0;t<m;++t)
            save(phase()+"prepared-kv-"+std::to_string(t),qbuf_+(size_t(t)*(NQ+4)+NQ)*HD,
                 4*HD*sizeof(float),st_);
    }
#ifdef QFN_TARGET_SPARSE
    if (target) {
        target_trace.high=std::max(target_trace.high,position+m);
        cache("out",layer,p_,kvmap(layer),0,st_);
#ifdef QFN_TARGET_INDEX
        {
            const int high = target_trace.high;
            const int rows = (high / p_.period) * p_.own +
                std::clamp(high % p_.period - p_.own0, 0, p_.own);
            save("pool-out", layer.ikb, (rows / 4) * IDX_HD * sizeof(bf16), st_);
        }
        save("index-query", gates_, size_t(m)*IDX_NH*IDX_HD*sizeof(float), st_);
#endif
        target_high[p_.rank]=target_trace.high;
        active=parent;
    }
#endif
}

void Worker::moe(Layer& layer,int m) {
#if defined(QFN_CAPTURE_EXPERT_PARTIALS) && defined(QFN_PREFILL_QKV)
    bool chain_router=false;
    if (!pf_ && &layer==&mtp_) {
        prefill_trace::chained_ffn_row(true,p_.rank,m,R_,inj_,x_,xh_,mtp_.hcm.uq,mtp_.hcm.us,mtp_.hcm.norm,st_);
        const auto cold=ctab(layer);
        const prefill_trace::ChainRouterArgs buffers{layer.router8.q,layer.router8.s,x_,rfpart_,rfcnt_,rlog_,gsel_,gw_,gsh_,
            layer.stats,layer.gmap,layer.groups,cold.ptr,cold.touch,layer.ndev,jobs_,jw_,njobs_,coldcnt_};
        chain_router=prefill_trace::begin_chain_router(buffers,xh_,acth_,part_,curpos_,p_.rank,m,maxjob_,st_);
    }
#endif
#ifdef QFN_CAPTURE_ATTENTION_RESIDUAL
    if (&layer==&mtp_) prefill_trace::before_draft_experts();
#endif

    using Fn=void(*)(Worker*,Layer&,int);
    static auto stock=original<Fn>("_ZN5flash6Worker3moeERNS_5LayerEi");
#ifdef QFN_CAPTURE_ROUTER
    const bool route=pf_ && &layer==&mtp_ && prefill_trace::begin_router(p_.rank,R_,x_,rlog_,gsel_,gw_,gsh_,m,st_,moe_pre_);
#ifdef QFN_CAPTURE_JOBS
    if (route) {
        int chunks=(m*(TOPK+1)+PF_SHJ-1)/PF_SHJ;
        int bound=std::min(maxjob_pf_,maxjob_+maxlg_*chunks);
        prefill_trace::bind_jobs(maxjob_pf_,bound,layer.ncold,pfjobs_,njobs_,pftl_,pfwl_,
                                layer.gmap,layer.groups,pfinv_);
#ifdef QFN_CAPTURE_EXPERT_PARTIALS
        prefill_trace::bind_experts(xh_,pfact_,part_,detpart_,moe_slots_,moe_slot_rows_,moe_slots2_);
#endif
    }
#endif
#endif
    stock(this,layer,m);
#if defined(QFN_CAPTURE_EXPERT_PARTIALS) && defined(QFN_PREFILL_QKV)
    if (chain_router) prefill_trace::end_chain_router(st_);
#endif
#ifdef QFN_CAPTURE_ROUTER
    if (route) prefill_trace::end_router();
#endif
#ifdef QFN_TARGET_LAYER0
    if (active && &layer==&L_[0]) {
        if (m!=4 || pf_ || active->call!=0) std::abort();
        save("layer0-route",gsel_,size_t(m)*TOPK*sizeof(int),st_);
        save("layer0-partial",part_,size_t(m)*H*sizeof(float),st_);
    }
#endif
#ifdef QFN_TARGET_LAYER3
    if (active && &layer==&L_[3]) {
        if (m!=4 || pf_ || active->call!=0) std::abort();
        save("layer3-route",gsel_,size_t(m)*TOPK*sizeof(int),st_);
        save("layer3-partial",part_,size_t(m)*H*sizeof(float),st_);
    }
#endif
    if (active && &layer==&mtp_) {
        save(phase()+"expert-part",part_,size_t(m)*H*sizeof(float),st_);
        save(phase()+"route-logits",rlog_,size_t(m)*528*sizeof(float),st_);
        save(phase()+"route-ids",gsel_,size_t(m)*TOPK*sizeof(int),st_);
        save(phase()+"route-weights",gw_,size_t(m)*TOPK*sizeof(float),st_);
        save(phase()+"route-shared",gsh_,size_t(m)*sizeof(float),st_);
        const int jobs=scalar(njobs_,st_);
        if (jobs<1 || jobs>std::min(maxjob_,NGRP*(m*TOPK+1))) std::abort();
        write(phase()+"job-count",&jobs,sizeof(jobs));
        save_job_rows(phase()+"job-weights",jw_,sizeof(float),m,jobs,st_);
        save_job_rows(phase()+"expert-act",acth_,GRP*sizeof(__half),m,jobs,st_);
    }
}

void Worker::hc_read(const HcW& weights,int m,bool inject) {
    using Fn=void(*)(Worker*,const HcW&,int,bool);
    static auto stock=original<Fn>("_ZN5flash6Worker7hc_readERKNS_3HcWEib");
#ifdef QFN_PREFILL_PROJECTIONS
    const bool observe=&weights==&mtp_.hca && prefill_trace::sample(p_.rank,mtok_,R_,m,st_,false);
#endif
    if (active && &weights==&mtp_.hca)
        save(phase()+"combined",R_,size_t(m)*RW*4,st_);
    if (active && &weights==&mtp_mixer_)
        save(phase()+"final",R_,size_t(m)*RW*4,st_);
    const bool ffn=active && &weights==&mtp_.hcm;
    if (ffn) {
        // hc_write scheduled the all-reduce into y_. hc_read consumes and clears it.
        if (!ypend_ || !inject) std::abort();
        save(phase()+"attention-sum",y_,size_t(m)*H*sizeof(float),st_);
    }
#ifdef QFN_TARGET_LAYER3
    const bool layer3_exit=active && &weights==&L_[4].hca;
    if (layer3_exit && (!inject || m!=4 || pf_ || active->call!=0 || steer_w_))
        std::abort();
#endif
#ifdef QFN_CAPTURE_FFN_MIXER
    const bool ffn_call=&weights==&mtp_.hcm && prefill_trace::begin_ffn(p_.rank,R_,inject?inj_:nullptr,x_,xh_,m,st_,false);
#endif
#ifdef QFN_CAPTURE_EXPERT_PARTIALS
    if (&weights==&mtp_.hca)
        chain_projection_input(p_.rank,m,inject,toks_,mposd_,embed_,Rmin_,mtp_en_,mtp_hn_,mtp_fe_,mtp_fh_,R_,st_);
    if (pf_ && &weights==&mtp_mixer_) final_mixer_input(R_,Rmin_,x_,m,inject,st_);
#endif
#if defined(QFN_CAPTURE_EXPERT_PARTIALS) && defined(QFN_PREFILL_QKV)
    const bool chain_final=!pf_ && &weights==&mtp_mixer_;
    if (chain_final) {
        prefill_trace::capture_chain_carry(p_.rank,m,inject,ypend_,R_,Rmin_,st_);
        prefill_trace::begin_chain_final_mixer({weights.fd.q,weights.fd.s,weights.uq,weights.us,weights.norm,
                                               R_,hcp_,hh_pf_,rinv_pf_,hu_,hss_,inj_,x_,xh_},st_);
    }
    const bool chain_ffn=!pf_ && &weights==&mtp_.hcm &&
        prefill_trace::begin_chain_residual_read(p_.rank,m,inject,ypend_,y_,R_,inj_,st_);
#endif
    stock(this,weights,m,inject);
#if defined(QFN_CAPTURE_EXPERT_PARTIALS) && defined(QFN_PREFILL_QKV)
    if (chain_final) prefill_trace::end_chain_final_mixer(p_.rank,ypend_,R_,st_);
    if (chain_ffn) {
        prefill_trace::end_chain_residual_read(ypend_,R_);
        prefill_trace::chained_ffn_row(false,p_.rank,m,R_,inj_,x_,xh_,weights.uq,weights.us,weights.norm,st_);
    }
#endif
#ifdef QFN_CAPTURE_EXPERT_PARTIALS
    if (pf_ && &weights==&mtp_mixer_) final_mixer_output();
#endif
#ifdef QFN_CAPTURE_FFN_MIXER
    if (ffn_call) prefill_trace::end_ffn();
#endif

#ifdef QFN_PREFILL_PROJECTIONS
    if (observe) prefill_trace::finish_mixer(inject ? inj_ : nullptr,x_,xh_);
#endif
#ifdef QFN_TARGET_LAYER3
    if (layer3_exit) {
        if (ypend_) std::abort();
        save("layer3-exit",R_,size_t(m)*RW*sizeof(float),st_);
    }
#endif
#ifdef QFN_TARGET_PREFIX
    if (active && (&weights==&L_[1].hca || &weights==&L_[2].hca || &weights==&L_[3].hca)) {
        if (!inject || m!=4 || pf_ || active->call || ypend_ || steer_w_) std::abort();
        if (&weights==&L_[3].hca) {
            // The attention mixer has materialized the preceding FFN residual.
            save("prefix2-exit",R_,size_t(m)*RW*sizeof(float),st_);
        } else if (active->step==0) {
            const int li=&weights==&L_[1].hca ? 1 : 2;
            const std::string key="dn"+std::to_string(li);
            save(key+"-history-in",L_[li].conv_hist,3*2560*sizeof(float),st_);
            save(key+"-state-in",L_[li].S,12*128*128*sizeof(float),st_);
        }
    }
#endif
    if (ffn) {
        save(phase()+"ffn-residual",R_,size_t(m)*RW*sizeof(float),st_);
        save(phase()+"ffn-inject",inj_,size_t(m)*HC*sizeof(float),st_);
        save(phase()+"ffn-x",x_,size_t(m)*H*sizeof(bf16),st_);
        save(phase()+"ffn-xh",xh_,size_t(m)*H*sizeof(__half),st_);
    }
    if (active && &weights==&mtp_mixer_) {
        save(phase()+"head-x",x_,size_t(m)*H*sizeof(bf16),st_);
        save(phase()+"head-xh",xh_,size_t(m)*H*sizeof(__half),st_);
    }
}
}

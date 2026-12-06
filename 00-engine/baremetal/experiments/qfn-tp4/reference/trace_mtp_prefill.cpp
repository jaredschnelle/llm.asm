// Optional observation of the stock batched prefill and its two one-row MTP calls.
#include "flash.h"
#ifdef QFN_PREFILL_PROJECTIONS
#include "prefill_projection_trace.h"
#endif
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <string>
#include <vector>

namespace flash {
namespace {
constexpr int prompt_length = 1094;
std::string filename(int rank, int pos, const char* field) {
    const char* dir = std::getenv("QFN_PREFILL_HANDOFF");
    if (!dir || rank < 0 || rank >= 4) std::abort();
    return std::string(dir) + "/r" + std::to_string(rank) + "-p" + std::to_string(pos) + "-" + field;
}
void save(const std::string& path, const void* data, size_t bytes) {
    FILE* f = std::fopen(path.c_str(), "wbx");
    if (!f || std::fwrite(data, 1, bytes, f) != bytes || std::fclose(f)) std::abort();
}
void save_carry(const std::string& path, const float* source, cudaStream_t stream) {
    std::vector<float> row(RW);
    CUDA_CHECK(cudaMemcpyAsync(row.data(), source, RW * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    save(path, row.data(), RW * sizeof(float));
}
#ifdef QFN_CAPTURE_EXPERT_PARTIALS
#include "prefill_draft_head_trace.inc"
#endif
template<class Fn> Fn stock(const char* name) {
    auto fn = reinterpret_cast<Fn>(dlsym(RTLD_NEXT, name));
    if (!fn) std::abort();
    return fn;
}
}

#ifdef QFN_CAPTURE_EXPERT_PARTIALS
#include "prefill_chain_projection.inc"

void final_mixer_input(const void* residual,const void* carry,const void* x,int rows,bool inject,cudaStream_t stream) {
    auto& t=final_head;
    if (t.prefix.empty() || !t.error.empty()) return;
    if (t.phase!=HeadTrace::waiting || !residual || !carry || residual==carry || !x || rows!=1 || inject || !stream) {
        t.error="unexpected single-row final mixer inputs"; return;
    }
    t.stream=stream; t.x=x; t.phase=HeadTrace::mixing;
    head_copy(t,t.host->residual,residual,sizeof(t.host->residual));
    head_copy(t,t.host->carry,carry,sizeof(t.host->carry));
}
void final_mixer_output() {
    auto& t=final_head;
    if (t.phase!=HeadTrace::mixing || !t.error.empty()) return;
    head_copy(t,t.host->mixed,t.x,sizeof(t.host->mixed));
    t.phase=HeadTrace::mixed;
}
void Worker::head(int rows,int* dst,bool draft) {
    using Fn=void(*)(Worker*,int,int*,bool);
    static auto run=stock<Fn>("_ZN5flash6Worker4headEiPib");
#ifdef QFN_PREFILL_QKV
    if (!pf_ && draft && dlm_.q && dmap_ && dlm_.n==16384 && dlm_.k==H)
        prefill_trace::consume_chain_final_mixer(p_.rank,rows,x_,dst,st_);
#endif
    auto& t=pf_?final_head:chained_head;
    const bool watch=draft && !t.prefix.empty() && t.error.empty();
    if (watch) {
        if (t.phase!=HeadTrace::mixed || rows!=1 || t.stream!=st_ || t.x!=x_ || dst!=motok_ ||
            !dlm_.q || !dmap_ || dlm_.n!=16384 || dlm_.k!=H || !logits_ || !pairs_ || !pairs_all_)
            t.error="final head does not consume the balanced single-row mixer output";
        else {
            head_copy(t,t.host->head_input,x_,sizeof(t.host->head_input));
            head_copy(t,t.host->map,dmap_,sizeof(t.host->map));
            t.phase=HeadTrace::head;
        }
    }
    run(this,rows,dst,draft);
    if (watch && t.phase==HeadTrace::head && t.error.empty()) {
        head_copy(t,t.host->logits,logits_,sizeof(t.host->logits));
        head_copy(t,t.host->pair,pairs_,sizeof(t.host->pair));
        head_copy(t,t.host->gathered,pairs_all_,sizeof(t.host->gathered));
        head_copy(t,&t.host->id,dst,sizeof(int));
        t.phase=HeadTrace::finished;
    }
}
#endif

void Worker::prefill_batch(const int* tokens, int pos, int n, const bf16* ple, int* out,
                           const int* shifted, bool last, int* draft) {
    using Fn = void(*)(Worker*, const int*, int, int, const bf16*, int*, const int*, bool, int*);
    static auto run = stock<Fn>("_ZN5flash6Worker13prefill_batchEPKiiiPK13__nv_bfloat16PiS2_bS6_");
#ifdef QFN_PREFILL_PROJECTIONS
    if (shifted && draft) prefill_trace::begin(pos,n,p_.rank);
#endif
#ifdef QFN_CAPTURE_EXPERT_PARTIALS
    if (last && shifted && draft) start_final_head(p_.rank);
#endif
    run(this, tokens, pos, n, ple, out, shifted, last, draft);
#ifdef QFN_CAPTURE_EXPERT_PARTIALS
    if (last && shifted && draft) {
        if (*draft==-2 && final_head.phase==HeadTrace::waiting && !final_head.prefix.empty()) {
            if (final_head.host) CUDA_CHECK(cudaFreeHost(final_head.host));
            final_head=HeadTrace{};
        } else finish_head(final_head,true);
    }
#endif
#ifdef QFN_PREFILL_PROJECTIONS
    prefill_trace::end();
#endif
    if (!std::getenv("QFN_PREFILL_HANDOFF") || !shifted || !draft) return;
    if (pos < 0 || pos >= prompt_length || n <= 0 || n > prompt_length - pos ||
        last != (pos + n == prompt_length)) std::abort();
    save(filename(p_.rank,pos,"tokens"), tokens, n * sizeof(int));
    save(filename(p_.rank,pos,"shifted"), shifted, n * sizeof(int));
    int header[] = {n, last, last ? *out : -1, *draft == -2};
    save(filename(p_.rank,pos,"batch"), header, sizeof(header));
    if (last && *draft != -2) {
        save(filename(p_.rank,pos,"draft"), draft, sizeof(int));
        save_carry(filename(p_.rank,pos,"carry"), Rmin_, st_);
    }
}

void Worker::prefill_batch_mtp(const int* shifted, int pos, int n, int* draft) {
    using Fn = void(*)(Worker*, const int*, int, int, int*);
    static auto run = stock<Fn>("_ZN5flash6Worker17prefill_batch_mtpEPKiiiPi");
#ifdef QFN_PREFILL_PROJECTIONS
    prefill_trace::begin(pos,n,p_.rank);
#endif
#ifdef QFN_CAPTURE_EXPERT_PARTIALS
    if (pos+n==prompt_length) start_final_head(p_.rank);
#endif
    run(this, shifted, pos, n, draft);
#ifdef QFN_CAPTURE_EXPERT_PARTIALS
    if (pos+n==prompt_length) finish_head(final_head,true);
#endif
#ifdef QFN_PREFILL_PROJECTIONS
    prefill_trace::end();
#endif
    if (!std::getenv("QFN_PREFILL_HANDOFF")) return;
    if (pos < 0 || pos >= prompt_length || n <= 0 || n > prompt_length - pos) std::abort();
    save(filename(p_.rank,pos,"fallback-input"), shifted, n * sizeof(int));
    if (pos + n == prompt_length) {
        save(filename(p_.rank,pos,"draft"), draft, sizeof(int));
        save_carry(filename(p_.rank,pos,"carry"), Rmin_, st_);
    }
}

void Worker::forward_mtp(const int* tokens, int pos, int m, bool chain, int* out) {
    using Fn = void(*)(Worker*, const int*, int, int, bool, int*);
    static auto run = stock<Fn>("_ZN5flash6Worker11forward_mtpEPKiiibPi");
    bool observe = std::getenv("QFN_PREFILL_HANDOFF") && chain && m == 1 &&
                   (pos == prompt_length || pos == prompt_length + 1);
    const int source=observe ? tokens[0] : 0;
    if (observe) {
        CUDA_CHECK(cudaSetDevice(dev_));
#ifdef QFN_CAPTURE_EXPERT_PARTIALS
        start_chain_row(p_.rank,pos,source,st_);
        start_chained_head(p_.rank,pos,x_,st_);
#ifdef QFN_PREFILL_QKV
        prefill_trace::begin_chain_receive(p_.rank,pos,qbuf_,xqseq_,xseq_,motok_,st_);
#endif
#endif
        save_carry(filename(p_.rank,pos,"chain-input"), Rmin_, st_);
    }
    run(this, tokens, pos, m, chain, out);
    if (observe) {
#ifdef QFN_CAPTURE_EXPERT_PARTIALS
#ifdef QFN_PREFILL_QKV
        prefill_trace::end_chain_receive();
#endif
        finish_head(chained_head,false);
        finish_chain_row();
#endif
        int ids[] = {source, out[0]};
        save(filename(p_.rank,pos,"chain-ids"), ids, sizeof(ids));
        save_carry(filename(p_.rank,pos,"chain-output"), Rmin_, st_);
    }
}
}

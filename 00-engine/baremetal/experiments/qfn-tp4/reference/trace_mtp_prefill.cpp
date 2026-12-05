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
template<class Fn> Fn stock(const char* name) {
    auto fn = reinterpret_cast<Fn>(dlsym(RTLD_NEXT, name));
    if (!fn) std::abort();
    return fn;
}
}

void Worker::prefill_batch(const int* tokens, int pos, int n, const bf16* ple, int* out,
                           const int* shifted, bool last, int* draft) {
    using Fn = void(*)(Worker*, const int*, int, int, const bf16*, int*, const int*, bool, int*);
    static auto run = stock<Fn>("_ZN5flash6Worker13prefill_batchEPKiiiPK13__nv_bfloat16PiS2_bS6_");
#ifdef QFN_PREFILL_PROJECTIONS
    if (shifted && draft) prefill_trace::begin(pos,n,p_.rank);
#endif
    run(this, tokens, pos, n, ple, out, shifted, last, draft);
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
    run(this, shifted, pos, n, draft);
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
    if (observe) {
        CUDA_CHECK(cudaSetDevice(dev_));
        save_carry(filename(p_.rank,pos,"chain-input"), Rmin_, st_);
    }
    run(this, tokens, pos, m, chain, out);
    if (observe) {
        int ids[] = {tokens[0], out[0]};
        save(filename(p_.rank,pos,"chain-ids"), ids, sizeof(ids));
        save_carry(filename(p_.rank,pos,"chain-output"), Rmin_, st_);
    }
}
}

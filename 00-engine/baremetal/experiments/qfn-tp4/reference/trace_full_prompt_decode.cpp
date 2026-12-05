// Record stock tensors consumed by the first self-fed row after batched prefill.
#include "flash.h"
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <string>
#include <vector>

namespace flash {
namespace {
thread_local bool capture_row = false;
thread_local int detail_layer = -1;

template<class T>
T stock(const char* name) {
    auto address = dlsym(RTLD_NEXT, name);
    if (!address) std::abort();
    return reinterpret_cast<T>(address);
}

void save(int layer, int rank, const char* label, const void* data, size_t bytes, cudaStream_t stream) {
    std::vector<unsigned char> host(bytes);
    CUDA_CHECK(cudaMemcpyAsync(host.data(), data, bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const std::string path = std::string(std::getenv("QFN_DECODE_CAPTURE")) + "/l" +
        std::to_string(layer) + "-r" + std::to_string(rank) + "-" + label;
    FILE* out = std::fopen(path.c_str(), "wbx");
    if (!out || std::fwrite(host.data(), 1, bytes, out) != bytes || std::fclose(out)) std::abort();
}
}

void Worker::forward(const int* tokens, int pos, int m, const bf16* ple, int* out, float* logits, int commit) {
    using Fn = void (*)(Worker*, const int*, int, int, const bf16*, int*, float*, int);
    static auto original = stock<Fn>("_ZN5flash6Worker7forwardEPKiiiPK13__nv_bfloat16PiPfi");
    capture_row = pos == 1094 && m == 1 && std::getenv("QFN_DECODE_CAPTURE");
    original(this, tokens, pos, m, ple, out, logits, commit);
    if (capture_row)
        std::fprintf(stderr, "SELF-FED rank=%d position=%d input=%d output=%d\n", p_.rank, pos, tokens[0], out[0]);
    capture_row = false;
    detail_layer = -1;
}

void Worker::gdn(Layer& layer, int li, int pos, int m) {
    using Fn = void (*)(Worker*, Layer&, int, int, int);
    static auto original = stock<Fn>("_ZN5flash6Worker3gdnERNS_5LayerEiii");
    if (capture_row) {
        detail_layer = li <= 6 && std::getenv("QFN_DECODE_DETAIL") ? li : -1;
        if (detail_layer >= 0) {
            save(li, p_.rank, "att-residual.f32", R_, RW*sizeof(float), st_);
            save(li, p_.rank, "att-inject.f32", inj_, 4*sizeof(float), st_);
            save(li, p_.rank, "att-input.f16", xh_, H*sizeof(__half), st_);
        }
        const int vl = p_.v1 - p_.v0, kl = p_.k1 - p_.k0;
        save(li, p_.rank, "input.bf16", x_, H * sizeof(bf16), st_);
        save(li, p_.rank, "history.f32", layer.conv_hist, 3 * (2*kl*DK + vl*DV) * sizeof(float), st_);
        save(li, p_.rank, "state.f32", layer.S, vl * DK * DV * sizeof(float), st_);
        if (li == 0) {
            save(li, p_.rank, "position-commit.i32", posd_, 2 * sizeof(int), st_);
            save(li, p_.rank, "embedding.f32", R_, RW * sizeof(float), st_);
        }
    }
    original(this, layer, li, pos, m);
    if (capture_row && detail_layer >= 0)
        save(li, p_.rank, "att-part.f32", part_, H*sizeof(float), st_);
}

void Worker::qsa(Layer& layer, int li, int pos, int m) {
    using Fn = void (*)(Worker*, Layer&, int, int, int);
    static auto original = stock<Fn>("_ZN5flash6Worker3qsaERNS_5LayerEiii");
    if (capture_row) {
        detail_layer = li <= 6 && std::getenv("QFN_DECODE_DETAIL") ? li : -1;
        save(li, p_.rank, "input.bf16", x_, H * sizeof(bf16), st_);
        if (detail_layer >= 0) {
            save(li, p_.rank, "att-residual.f32", R_, RW*sizeof(float), st_);
            save(li, p_.rank, "att-inject.f32", inj_, 4*sizeof(float), st_);
            save(li, p_.rank, "att-input.f16", xh_, H*sizeof(__half), st_);
        }
    }
    original(this, layer, li, pos, m);
    if (capture_row && detail_layer >= 0)
        save(li, p_.rank, "att-part.f32", part_, H*sizeof(float), st_);
}

void Worker::moe(Layer& layer, int m) {
    using Fn = void (*)(Worker*, Layer&, int);
    static auto original = stock<Fn>("_ZN5flash6Worker3moeERNS_5LayerEi");
    if (capture_row && detail_layer >= 0) {
        save(detail_layer, p_.rank, "moe-residual.f32", R_, RW*sizeof(float), st_);
        save(detail_layer, p_.rank, "moe-inject.f32", inj_, 4*sizeof(float), st_);
        save(detail_layer, p_.rank, "moe-input.bf16", x_, H*sizeof(bf16), st_);
    }
    original(this, layer, m);
    if (capture_row && detail_layer >= 0)
        save(detail_layer, p_.rank, "moe-part.f32", part_, H*sizeof(float), st_);
}

void Worker::ple(Layer& layer, int pos, int m, const bf16* rows) {
    using Fn = void (*)(Worker*, Layer&, int, int, const bf16*);
    static auto original = stock<Fn>("_ZN5flash6Worker3pleERNS_5LayerEiiPK13__nv_bfloat16");
    if (capture_row) {
        save(PLE_LAYER, p_.rank, "ngram.bf16", pler_, H * sizeof(bf16), st_);
        save(PLE_LAYER, p_.rank, "ple-history.f32", layer.ple_hist, 9 * RW * sizeof(float), st_);
    }
    original(this, layer, pos, m, rows);
}
}

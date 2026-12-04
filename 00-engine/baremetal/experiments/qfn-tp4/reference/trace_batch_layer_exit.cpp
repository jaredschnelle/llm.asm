#include "flash.h"
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <string>
#include <vector>

namespace {
constexpr int prompt_rows = 1094;

void save(const char* directory, int rank, int offset, const char* field,
          const void* device, size_t bytes, cudaStream_t stream) {
    std::vector<unsigned char> data(bytes);
    CUDA_CHECK(cudaMemcpyAsync(data.data(), device, bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto path = std::string(directory) + "/r" + std::to_string(rank) + "-" +
                      std::to_string(offset) + "-" + field;
    auto* file = std::fopen(path.c_str(), "wbx");
    if (!file || std::fwrite(data.data(), 1, bytes, file) != bytes || std::fclose(file)) {
        std::fprintf(stderr, "could not save %s\n", path.c_str());
        std::abort();
    }
}
}

namespace flash {
void Worker::moe(Layer& layer, int rows) {
    using Moe = void (*)(Worker*, Layer&, int);
    static auto original = reinterpret_cast<Moe>(dlsym(RTLD_NEXT, "_ZN5flash6Worker3moeERNS_5LayerEi"));
    if (!original) std::abort();
    static thread_local int offset = 0;
    const char* directory = std::getenv("QFN_CAPTURE_LAYER_EXIT");
    if (!directory || !pf_ || &layer != &L_[0] || offset >= prompt_rows) {
        original(this, layer, rows);
        return;
    }
    const size_t count = std::min(rows, prompt_rows - offset);
    save(directory, p_.rank, offset, "attention-residual.f32", R_, count * RW * sizeof(float), st_);
    save(directory, p_.rank, offset, "ff-inject.f32", inj_, count * HC * sizeof(float), st_);
    save(directory, p_.rank, offset, "ff-input.bf16", x_, count * H * sizeof(bf16), st_);
    save(directory, p_.rank, offset, "ff-input.f16", xh_, count * H * sizeof(half), st_);
    original(this, layer, rows);
    if (std::getenv("QFN_CAPTURE_ROUTER")) {
        if (!layer.router8.q || moe_pre_) {
            std::fprintf(stderr, "unexpected layer-zero prefill router\n");
            std::abort();
        }
        save(directory, p_.rank, offset, "router-logits.f32", rlog_, count * 528 * sizeof(float), st_);
        save(directory, p_.rank, offset, "expert-ids.i32", gsel_, count * TOPK * sizeof(int), st_);
        save(directory, p_.rank, offset, "expert-weights.f32", gw_, count * TOPK * sizeof(float), st_);
        save(directory, p_.rank, offset, "shared-weight.f32", gsh_, count * sizeof(float), st_);
    }
    save(directory, p_.rank, offset, "expert-partial.f32", part_, count * H * sizeof(float), st_);
    std::fprintf(stderr, "EXIT TRACE moe rank=%d offset=%d native=%d saved=%zu\n", p_.rank, offset, rows, count);
    offset += count;
}

void Worker::ple(Layer& layer, int pos, int rows, const bf16* inputs) {
    using Ple = void (*)(Worker*, Layer&, int, int, const bf16*);
    static auto original = reinterpret_cast<Ple>(dlsym(RTLD_NEXT, "_ZN5flash6Worker3pleERNS_5LayerEiiPK13__nv_bfloat16"));
    if (!original) std::abort();
    static_assert(PLE_LAYER == 1);
    static thread_local int offset = 0;
    const char* directory = std::getenv("QFN_CAPTURE_LAYER_EXIT");
    if (directory && pf_ && &layer == &L_[1] && offset < prompt_rows) {
        const size_t count = std::min(rows, prompt_rows - offset);
        save(directory, p_.rank, offset, "layer-exit.f32", R_, count * RW * sizeof(float), st_);
        std::fprintf(stderr, "EXIT TRACE ple rank=%d offset=%d native=%d saved=%zu\n", p_.rank, offset, rows, count);
        offset += count;
    }
    original(this, layer, pos, rows, inputs);
}
}

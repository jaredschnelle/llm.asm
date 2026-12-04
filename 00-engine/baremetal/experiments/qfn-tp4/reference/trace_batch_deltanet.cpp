#include "flash.h"
#include <cupti.h>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <filesystem>
#include <string>
#include <vector>

namespace {
thread_local bool record_launches;
thread_local int capture_position;
CUpti_SubscriberHandle subscriber;

void CUPTIAPI on_launch(void*, CUpti_CallbackDomain, CUpti_CallbackId, const void* event) {
    const auto* data = static_cast<const CUpti_CallbackData*>(event);
    if (!record_launches || data->callbackSite != CUPTI_API_ENTER) return;
    const auto* p = static_cast<const cudaLaunchKernel_v7000_params*>(data->functionParams);
    const std::string tag = capture_position ? "GDN CHUNK " + std::to_string(capture_position) : "GDN LAUNCH";
    std::fprintf(stderr, "%s %s %u %u %u %u %u %u %zu\n", tag.c_str(),
                 data->symbolName ? data->symbolName : "(unknown)",
                 p->gridDim.x, p->gridDim.y, p->gridDim.z, p->blockDim.x, p->blockDim.y,
                 p->blockDim.z, p->sharedMem);
}

__attribute__((constructor)) void start_profile() {
    if (!std::getenv("QFN_PROFILE_GDN")) return;
    if (cuptiSubscribe(&subscriber, on_launch, nullptr) != CUPTI_SUCCESS ||
        cuptiEnableCallback(1, subscriber, CUPTI_CB_DOMAIN_RUNTIME_API,
                            CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000) != CUPTI_SUCCESS) {
        std::fprintf(stderr, "cannot enable the CUDA kernel launch callback\n");
        std::abort();
    }
}
}

namespace flash {
void Worker::gdn(Layer& layer, int li, int pos, int rows) {
    using Gdn = void (*)(Worker*, Layer&, int, int, int);
    static auto stock = reinterpret_cast<Gdn>(dlsym(RTLD_NEXT, "_ZN5flash6Worker3gdnERNS_5LayerEiii"));
    if (!stock) std::abort();
    static thread_local int next_position = 0;
    const char* directory = std::getenv("QFN_CAPTURE_GDN");
    const char* selected = std::getenv("QFN_GDN_LAYER");
    const int selected_layer = selected ? std::atoi(selected) : 0;
    const bool all_chunks = std::getenv("QFN_GDN_ALL_CHUNKS") != nullptr;
    if (!directory || !pf_ || li != selected_layer || next_position >= 1094 ||
        (!all_chunks && (next_position || pos != 0 || rows != 512))) {
        stock(this, layer, li, pos, rows);
        return;
    }
    // The bulk loop passes zero to gdn for every chunk. Its stream supplies
    // the actual absolute position in posd_ alongside the commit count.
    int chunk_position = pos;
    if (all_chunks) {
        CUDA_CHECK(cudaMemcpyAsync(&chunk_position, posd_, sizeof(chunk_position), cudaMemcpyDeviceToHost, st_));
        CUDA_CHECK(cudaStreamSynchronize(st_));
        if (chunk_position != next_position) {
            std::fprintf(stderr, "unexpected DeltaNet chunk position %d, expected %d\n", chunk_position, next_position);
            std::abort();
        }
    }
    next_position += rows;
    const size_t count = rows;
    const int kl = p_.k1 - p_.k0, vl = p_.v1 - p_.v0;
    const int channels = 2 * kl * DK + vl * DV;
    const int stride = channels + vl * DV;
    std::filesystem::path output(directory);
    if (chunk_position != 0) {
        output /= std::to_string(chunk_position);
        std::filesystem::create_directories(output);
    }
    auto save = [&](const char* field, const void* tensor, size_t bytes) {
        std::vector<unsigned char> data(bytes);
        CUDA_CHECK(cudaMemcpyAsync(data.data(), tensor, bytes, cudaMemcpyDeviceToHost, st_));
        CUDA_CHECK(cudaStreamSynchronize(st_));
        std::string path = (output / ("r" + std::to_string(p_.rank) + "-" + field)).string();
        auto* file = std::fopen(path.c_str(), "wbx");
        if (!file || std::fwrite(data.data(), 1, bytes, file) != bytes || std::fclose(file)) {
            std::fprintf(stderr, "cannot save %s\n", path.c_str());
            std::exit(2);
        }
    };
    save("x.bf16", x_, count * H * 2);
    if (all_chunks) {
        save("entry-history.f32", layer.conv_hist, 3 * channels * 4);
        save("entry-state.f32", layer.S, size_t(vl) * DK * DV * 4);
    }
    capture_position = chunk_position;
    record_launches = p_.rank == 0 && std::getenv("QFN_PROFILE_GDN");
    stock(this, layer, li, pos, rows);
    record_launches = false;
    save("projection.f32", proj_, count * stride * 4);
    save("ab-gates.f32", proj2_, count * 2 * vl * 4);
    save("convolution.f32", qbuf_, count * channels * 4);
    save("history.f32", layer.conv_hist, 3 * channels * 4);
    save("qk.f32", dnqk_, count * 2 * kl * DK * 4);
    save("decay-beta.f32", dngb_, count * 2 * vl * 4);
    save("state.f32", layer.S, size_t(vl) * DK * DV * 4);
    save("recurrent.f32", gates_, count * vl * DV * 4);
    save("normalized.bf16", ab_, count * vl * DV * 2);
    save("partial.f32", part_, count * H * 4);
    std::fprintf(stderr, "GDN CAPTURE rank=%d rows=%d pos=%d k=%d..%d v=%d..%d\n",
                 p_.rank, rows, chunk_position, p_.k0, p_.k1, p_.v0, p_.v1);
}
}

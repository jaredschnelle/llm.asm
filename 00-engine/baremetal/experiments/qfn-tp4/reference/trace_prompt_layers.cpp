// Observe the actual input to both attention paths, including gathered rows.
#include "flash.h"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <string>
#include <vector>

extern "C" unsigned char* SHA256(const unsigned char*, size_t, unsigned char*);

namespace flash {
static void trace_input(int li, int m, int rank, const int* posd, const void* input, cudaStream_t stream) {
    if (m <= MAXM || li < 0 || li >= LAYERS) return;
    int position = -1;
    CUDA_CHECK(cudaMemcpyAsync(&position,posd,sizeof(position),cudaMemcpyDeviceToHost,stream));
    std::vector<unsigned char> data(size_t(m)*H*2);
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
    std::fprintf(stderr,"PREFILL LAYER %d %d %d %d %s\n",li,rank,position,m,hex.c_str());
}

using Attention = void (*)(Worker*, Layer&, int, int, int);
void Worker::gdn(Layer& layer, int li, int pos, int m) {
    static auto stock = reinterpret_cast<Attention>(dlsym(RTLD_NEXT,"_ZN5flash6Worker3gdnERNS_5LayerEiii"));
    if (!stock) std::abort();
    if (pf_) trace_input(li,m,p_.rank,posd_,x_,st_);
    stock(this,layer,li,pos,m);
}

void Worker::qsa(Layer& layer, int li, int pos, int m) {
    static auto stock = reinterpret_cast<Attention>(dlsym(RTLD_NEXT,"_ZN5flash6Worker3qsaERNS_5LayerEiii"));
    if (!stock) std::abort();
    if (pf_) trace_input(li,m,p_.rank,posd_,x_,st_);
    stock(this,layer,li,pos,m);
}
}

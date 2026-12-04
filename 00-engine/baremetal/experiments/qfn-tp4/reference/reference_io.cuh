// Layer 0 reference for the TP4 decay/update projections and deferred DeltaNet recurrence.
#include "flash/flash.h"
#include <cuda.h>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace fs = std::filesystem;
constexpr int heads = 12, dim = 128, hidden = 2560, width = 2*heads, padded = 32;
constexpr int channels = 2560, state_words = heads*dim*dim, record = 258;
constexpr int bank_words = flash::MAXP*heads*record;
static_assert(flash::MAXP == 17 && flash::H == hidden);

void require(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }
void ck(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
void ck(CUresult e) {
    if (e != CUDA_SUCCESS) { const char* s=nullptr; cuGetErrorString(e,&s); throw std::runtime_error(s?s:"CUDA error"); }
}
template<class T> struct Device {
    T* p = nullptr;
    size_t count;
    explicit Device(size_t n) : count(n) { ck(cudaMalloc(&p,n*sizeof(T))); ck(cudaMemset(p,0,n*sizeof(T))); }
    Device(const Device&) = delete;
    ~Device() { cudaFree(p); }
    void put(const std::vector<T>& v) {
        require(v.size()==count,"Upload size mismatch");
        ck(cudaMemcpy(p,v.data(),count*sizeof(T),cudaMemcpyHostToDevice));
    }
    std::vector<T> get(size_t n) const {
        require(n<=count,"Readback size mismatch");
        std::vector<T> v(n);
        ck(cudaMemcpy(v.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost));
        return v;
    }
};
template<class T> std::vector<T> read(const fs::path& f,size_t n) {
    require(fs::file_size(f)==n*sizeof(T),"Upstream file length mismatch");
    std::vector<T> v(n);
    std::ifstream in(f,std::ios::binary);
    in.exceptions(std::ios::badbit|std::ios::failbit);
    in.read(reinterpret_cast<char*>(v.data()),n*sizeof(T));
    return v;
}
template<class T> void append(std::ofstream& f,const std::vector<T>& v) {
    f.write(reinterpret_cast<const char*>(v.data()),v.size()*sizeof(T));
}
const bf16* tensor(const SafeTensors& st,const std::string& name,const std::vector<long long>& shape) {
    const auto& t=st.get("model.language_model.layers.0.linear_attn."+name);
    require(t.dtype=="BF16" && t.shape==shape,"Checkpoint type or shape differs");
    return reinterpret_cast<const bf16*>(t.data);
}

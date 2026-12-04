// Check the four firmware kernels on stock rank projections before UEFI boot.
#include "sparse.cu"
#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>
namespace fs=std::filesystem;
void cuda_ok(cudaError_t rc) {
    if (rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
template<class T> T* alloc(size_t n) {
    T* p=nullptr;
    cuda_ok(cudaMallocManaged(&p,n*sizeof(T)));
    std::memset(p,0,n*sizeof(T));
    return p;
}
void load(const fs::path& path,void* p,size_t bytes) {
    std::ifstream f(path,std::ios::binary);
    if (fs::file_size(path)!=bytes || !f.read((char*)p,bytes)) throw std::runtime_error(path.string());
}
void same(const fs::path& path,const void* p,size_t bytes) {
    std::vector<unsigned char> ref(bytes);
    load(path,ref.data(),bytes);
    auto actual=static_cast<const unsigned char*>(p);
    for (size_t i=0;i<bytes;i++) if (actual[i]!=ref[i])
        throw std::runtime_error(path.string()+" byte "+std::to_string(i)+" got "+
                                 std::to_string(actual[i])+" expected "+std::to_string(ref[i]));
}
struct Rank {
    float *proj=alloc<float>(4*4096),*index=alloc<float>(4*640),*q=alloc<float>(4*28*256);
    unsigned char* kv=alloc<unsigned char>(4160);
    float *iq=alloc<float>(4*4*128),*tail=alloc<float>(32*128),*part=alloc<float>(4*24*258);
    bf16 *pool=alloc<bf16>(128),*combined=alloc<bf16>(4*1536);
    ~Rank() {
        for(void* ptr:std::array<void*,9>{proj,index,q,kv,iq,tail,part,pool,combined}) cudaFree(ptr);
    }
};
int main(int argc,char** argv) try {
    if(argc!=3) throw std::runtime_error("usage: verify_sparse_opening KERNEL_DIR TRACE_DIR");
    const fs::path kernels=argv[1], trace=argv[2];
    std::array<Rank,4> ranks;
    auto norms=alloc<bf16>(768);
    constexpr size_t n=4*24*258;
    auto parts=alloc<float>(4*n);
    for(int layer=3;layer<48;layer+=4) {
        char prefix[16];
        snprintf(prefix,sizeof(prefix),"L%02d",layer);
        load(kernels/(std::string(prefix)+"-norms.bin"),norms,1536);
        auto file=[&](int r,const std::string& field) {
            return trace/(std::string(prefix)+"-r"+std::to_string(r)+"-"+field+".bin");
        };
        for(int r=0;r<4;r++) {
            auto& v=ranks[r];
            load(file(r,"qsa-proj"),v.proj,65536);
            load(file(r,"qsa-index"),v.index,10240);
            qs_prep<<<dim3(10,4),256>>>(v.proj,norms,v.q,v.kv,r);
            qs_index<<<1,128>>>(v.index,norms+512,v.iq,v.tail,v.pool,r);
            cuda_ok(cudaDeviceSynchronize());
            if(layer==3) {
                same(file(r,"qsa-index-query"),v.iq,8192);
                same(file(r,"qsa-index-tail"),v.tail,2048);
                if(r==0) {
                    same(file(r,"qsa-k"),v.kv,2048); same(file(r,"qsa-v"),v.kv+2048,2048);
                    same(file(r,"qsa-ks"),v.kv+4096,32); same(file(r,"qsa-vs"),v.kv+4128,32);
                    same(file(r,"qsa-index-pooled"),v.pool,256);
                }
            }
            for(int t=0;t<4;t++) {
                int off=(t*28+r*6)*256;
                if(layer==3) same(file(r,"qsa-q-row"+std::to_string(t)),v.q+off,6144);
                for(int dst=0;dst<4;dst++) if(dst!=r) std::memcpy(ranks[dst].q+off,v.q+off,6144);
            }
        }
        for(int r=0;r<4;r++) {
            auto& v=ranks[r];
            qs_attention<<<dim3(2,4),32>>>(v.q,v.kv,v.part,r);
            cuda_ok(cudaDeviceSynchronize());
            if(layer==3) same(file(r,"qsa-softmax-part"),v.part,n*4);
            std::memcpy(parts+r*n,v.part,n*4);
        }
        for(int r=0;r<4;r++) {
            auto& v=ranks[r];
            qs_combine<<<dim3(6,4),256>>>(parts,v.proj,v.combined,r);
            cuda_ok(cudaDeviceSynchronize());
            same(file(r,"qsa-combined"),v.combined,12288);
        }
        std::cout<<prefix<<" matches all four stock BF16 combined outputs.\n";
    }
    cudaFree(parts); cudaFree(norms);
    return 0;
} catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}

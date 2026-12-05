// Trace the pinned stock worker. The host receives logits and optional row checksums.
#include "flash.h"
#include <algorithm>
#include <cstdlib>
#include <cstdio>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <vector>

namespace flash {
namespace {
thread_local int start = -1;
thread_local int rows = 0;

bool matches_prompt(const int* tokens,int pos,int count) {
    static const std::vector<int> expected=[] {
        auto path=std::filesystem::path(std::getenv("QFN_VERIFY_CAPTURE"))/"prompt.ids";
        std::ifstream in(path);
        std::vector<int> ids;
        std::string id;
        while (std::getline(in,id,',')) ids.push_back(std::stoi(id));
        if (int(ids.size())!=std::atoi(std::getenv("QFN_VERIFY_LENGTH"))) std::abort();
        return ids;
    }();
    return pos>=0 && count>0 && size_t(pos)+size_t(count)<=expected.size() &&
           std::equal(tokens,tokens+count,expected.begin()+pos);
}

template<class T> T next(const char* name) {
    auto p = dlsym(RTLD_NEXT, name);
    if (!p) std::abort();
    return reinterpret_cast<T>(p);
}

__global__ void crc_rows(const unsigned char* input, int stride, unsigned* result) {
    int row = blockIdx.x;
    // One thread handles a complete row. Only diagnostic fixture generation uses this kernel.
    unsigned crc = ~0u;
    for (int b = 0; b < stride; ++b) {
        crc ^= input[size_t(row)*stride+b];
        for (int bit=0; bit<8; ++bit) crc=(crc>>1)^(0xedb88320u & (0u-(crc&1)));
    }
    result[row]=~crc;
}

void write_device(const std::string& file, const void* device, size_t bytes, cudaStream_t stream) {
    std::vector<char> data(bytes);
    CUDA_CHECK(cudaMemcpyAsync(data.data(),device,bytes,cudaMemcpyDeviceToHost,stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto path = std::filesystem::path(std::getenv("QFN_VERIFY_CAPTURE"))/file;
    if (std::filesystem::exists(path)) {
        std::ifstream in(path,std::ios::binary);
        std::vector<char> previous{std::istreambuf_iterator<char>(in),std::istreambuf_iterator<char>()};
        if (previous!=data) { std::fprintf(stderr,"Reference replay changed: %s\n",path.c_str()); std::abort(); }
        return;
    }
    FILE* out = std::fopen(path.c_str(),"wb");
    if (!out || std::fwrite(data.data(),1,bytes,out)!=bytes || std::fclose(out)) std::abort();
}

void fingerprint(int rank,int layer,const void* x,int m,cudaStream_t stream) {
    if (start<0 || !std::getenv("QFN_VERIFY_FINGERPRINTS")) return;
    thread_local unsigned* crc=nullptr;
    if (!crc) CUDA_CHECK(cudaMalloc(&crc,512*sizeof(*crc)));
    if (m<1 || m>512) std::abort();
    crc_rows<<<m,1,0,stream>>>((const unsigned char*)x,H*2,crc);
    CUDA_CHECK(cudaGetLastError());
    write_device("p"+std::to_string(start)+"-n"+std::to_string(m)+"-l"+std::to_string(layer)+"-r"+std::to_string(rank)+".crc",crc,m*4,stream);
}
}

void Worker::prefill(const int* t,int pos,int m,const bf16* ple,int* out,const int* mt,int* draft) {
    using F=void(*)(Worker*,const int*,int,int,const bf16*,int*,const int*,int*);
    static auto real=next<F>("_ZN5flash6Worker7prefillEPKiiiPK13__nv_bfloat16PiS2_S6_");
    start=matches_prompt(t,pos,m) ? pos : -1; rows=m; real(this,t,pos,m,ple,out,mt,draft); start=-1;
}
void Worker::prefill_batch(const int* t,int pos,int n,const bf16* ple,int* out,const int* mt,bool last,int* draft) {
    using F=void(*)(Worker*,const int*,int,int,const bf16*,int*,const int*,bool,int*);
    static auto real=next<F>("_ZN5flash6Worker13prefill_batchEPKiiiPK13__nv_bfloat16PiS2_bS6_");
    start=matches_prompt(t,pos,n) ? pos : -1; rows=n; real(this,t,pos,n,ple,out,mt,last,draft); start=-1;
}
void Worker::forward(const int* t,int pos,int m,const bf16* ple,int* out,float* logits,int commit) {
    using F=void(*)(Worker*,const int*,int,int,const bf16*,int*,float*,int);
    static auto real=next<F>("_ZN5flash6Worker7forwardEPKiiiPK13__nv_bfloat16PiPfi");
    const int length=std::atoi(std::getenv("QFN_VERIFY_LENGTH"));
    const int outputs=std::atoi(std::getenv("QFN_VERIFY_OUTPUTS"));
    start=(m==1 && pos>=length && pos<length+outputs-1) ? pos : -1;
    rows=m; real(this,t,pos,m,ple,out,logits,commit); start=-1;
}
void Worker::gdn(Layer& l,int li,int pos,int m) {
    using F=void(*)(Worker*,Layer&,int,int,int);
    static auto real=next<F>("_ZN5flash6Worker3gdnERNS_5LayerEiii");
    if (li>=0 && start>=0) {
        int saved=start;
        if (pf_) {
            CUDA_CHECK(cudaMemcpyAsync(&start,posd_,sizeof(int),cudaMemcpyDeviceToHost,st_));
            CUDA_CHECK(cudaStreamSynchronize(st_));
        }
        fingerprint(p_.rank,li,x_,m,st_); start=saved;
    }
    real(this,l,li,pos,m);
}
void Worker::qsa(Layer& l,int li,int pos,int m) {
    using F=void(*)(Worker*,Layer&,int,int,int);
    static auto real=next<F>("_ZN5flash6Worker3qsaERNS_5LayerEiii");
    if (li>=0 && start>=0) {
        int saved=start;
        if (pf_) {
            CUDA_CHECK(cudaMemcpyAsync(&start,posd_,sizeof(int),cudaMemcpyDeviceToHost,st_));
            CUDA_CHECK(cudaStreamSynchronize(st_));
        }
        fingerprint(p_.rank,li,x_,m,st_); start=saved;
    }
    real(this,l,li,pos,m);
}
void Worker::head(int m,int* dst,bool draft) {
    using F=void(*)(Worker*,int,int*,bool);
    static auto real=next<F>("_ZN5flash6Worker4headEiPib");
    real(this,m,dst,draft);
    if (draft || start<0) return;
    if (m!=1 || lm_.n!=62080) std::abort();
    int pos=start+rows-1;
    if (pos < std::atoi(std::getenv("QFN_VERIFY_LENGTH"))-1) return;
    // The head normalizes just the last row of prefill.
    int saved=start; start=pos;
    fingerprint(p_.rank,48,x_,1,st_); start=saved;
    write_device("p"+std::to_string(pos)+"-r"+std::to_string(p_.rank)+".f32",logits_,size_t(lm_.n)*4,st_);
}
}

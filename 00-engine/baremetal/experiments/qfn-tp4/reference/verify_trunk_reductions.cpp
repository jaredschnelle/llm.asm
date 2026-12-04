// Independent BF16 wire sums and gated residual updates for the stock opening.
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
namespace fs = std::filesystem;
using Floats = std::vector<float>;
constexpr int h=2560, streams=4, words=4*h, residual_words=words*streams;
Floats read(const fs::path& p, size_t n) {
    if (fs::file_size(p) != n*sizeof(float)) throw std::runtime_error(p.string());
    Floats data(n);
    std::ifstream f(p,std::ios::binary);
    if (!f.read(reinterpret_cast<char*>(data.data()),data.size()*sizeof(float)))
        throw std::runtime_error(p.string());
    return data;
}
float wire(float x) {
    auto b=std::bit_cast<uint32_t>(x);
    return std::bit_cast<float>((b+0x7fff+((b>>16)&1u))&0xffff0000u);
}
void same(float got, float want, int layer, const char* field, size_t i) {
    if (std::bit_cast<uint32_t>(got)!=std::bit_cast<uint32_t>(want))
        throw std::runtime_error("layer "+std::to_string(layer)+" "+field+" word "+std::to_string(i));
}
int main(int argc,char** argv) try {
    if (argc!=2) throw std::runtime_error("usage: verify_trunk_reductions TRACED_RUN");
    const fs::path run=argv[1];
    auto trunk=read(run/"opening.f32",48*residual_words);
    int checked_dn=0, checked_qsa=0;
    const bool sparse_trace=fs::exists(run/"trace"/"L03-r0-qsa-part.bin");
    for (int li=0;li<48;++li) {
        auto path=[&](int r,const char* field) {
            char name[128];
            snprintf(name,sizeof(name),"L%02d-r%d-%s.bin",li,r,field);
            return run/"trace"/name;
        };
        auto sum=[&](const char* partial,const char* output) {
            Floats expected(words,0);
            for(int r=0;r<4;r++) {
                auto v=read(path(r,partial),words);
                for(int i=0;i<words;i++) expected[i]+=wire(v[i]);
            }
            for(int r=0;r<4;r++) {
                auto got=read(path(r,output),words);
                for(int i=0;i<words;i++) same(got[i],0.0f+wire(expected[i]),li,output,i);
            }
        };
        sum("expert-part","expert-sum");
        if ((li+1)%4 != 0) {
            sum("dn-part","attn-sum");
            checked_dn++;
        } else if (sparse_trace) {
            sum("qsa-part","attn-sum");
            checked_qsa++;
        }
        auto mr=read(path(0,"mlp-r"),residual_words);
        auto mg=read(path(0,"mlp-inj"),16);
        auto ms=read(path(0,"expert-sum"),words);
        for(int i=0;i<residual_words;i++) {
            const auto v=std::fma(mg[i/h],ms[(i/(streams*h))*h+i%h],mr[i]);
            same(v,trunk[size_t(li)*residual_words+i],li,"layer exit",i);
        }
    }
    std::cout<<"PASS "<<checked_dn<<" DeltaNet, "<<checked_qsa<<" sparse-attention and 48 expert collectives, all four ranks; "
             <<48*residual_words<<" stock layer-exit residual words matched independent FP32 FMA.\n";
} catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}

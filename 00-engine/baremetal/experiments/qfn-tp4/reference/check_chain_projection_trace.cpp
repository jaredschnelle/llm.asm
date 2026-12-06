// Run the stock observer against a deferred host copy queue, without opening a GPU.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace fs=std::filesystem;
constexpr int H=2560, RW=4*H;
using cudaStream_t=void*;
constexpr int cudaHostAllocPortable=1, cudaMemcpyDeviceToHost=2, cudaMemcpyDefault=4;
#define CUDA_CHECK(expr) do { if ((expr)!=0) std::abort(); } while(false)
struct Copy { void* dst; const void* src; size_t bytes; cudaStream_t st; };
std::vector<Copy> copies;
int allocations=0, synchronizations=0;
int cudaHostAlloc(void** ptr,size_t bytes,int flags) {
    assert(flags==cudaHostAllocPortable);
    *ptr=std::calloc(1,bytes);
    ++allocations;
    return *ptr?0:1;
}
int cudaFreeHost(void* ptr) {
    assert(copies.empty()); std::free(ptr); --allocations; return 0;
}
int cudaMemcpyAsync(void* dst,const void* src,size_t bytes,int kind,cudaStream_t st) {
    assert(kind==cudaMemcpyDeviceToHost && st);
    copies.push_back({dst,src,bytes,st});
    return 0;
}
int cudaMemcpy(void* dst,const void* src,size_t bytes,int kind) {
    assert(kind==cudaMemcpyDefault && copies.empty());
    std::memcpy(dst,src,bytes); return 0;
}
int cudaStreamSynchronize(cudaStream_t st) {
    for (const auto& c:copies) {
        assert(c.st==st);
        std::memcpy(c.dst,c.src,c.bytes);
    }
    copies.clear(); ++synchronizations; return 0;
}
void save(const std::string& path,const void* data,size_t bytes) {
    assert(!fs::exists(path) && copies.empty());
    std::ofstream f(path,std::ios::binary);
    f.write(static_cast<const char*>(data),bytes);
    assert(f.good());
}
#include "prefill_chain_projection.inc"

std::vector<char> read(const fs::path& path) {
    std::ifstream f(path,std::ios::binary);
    assert(f.good());
    return {std::istreambuf_iterator<char>(f),std::istreambuf_iterator<char>()};
}

int main(int argc,char** argv) {
    assert(argc==4);
    fs::path input(argv[1]),out(argv[2]);
    const std::string mode=argv[3];
    assert(fs::create_directory(out));
    const bool prepared=mode.starts_with("prepared-");
    const bool heads=prepared || mode.starts_with("heads-");
    const fs::path ready=out/"prepared";
    if (prepared) {
        assert(fs::create_directory(ready));
        setenv("QFN_PREFILL_CHAIN_PREPARED",ready.c_str(),1);
    } else unsetenv("QFN_PREFILL_CHAIN_PREPARED");
    const bool mixer=heads || mode.starts_with("mixer-");
    const fs::path projected=out/"heads";
    if (heads) {
        assert(fs::create_directory(projected));
        setenv("QFN_PREFILL_CHAIN_HEADS",projected.c_str(),1);
    } else unsetenv("QFN_PREFILL_CHAIN_HEADS");
    const fs::path mixed=out/"qsa";
    if (mixer) {
        assert(fs::create_directory(mixed));
        setenv("QFN_PREFILL_CHAIN_MIXER",mixed.c_str(),1);
    } else unsetenv("QFN_PREFILL_CHAIN_MIXER");
    if (mode=="disabled") unsetenv("QFN_PREFILL_CHAIN_PROJECTION");
    else setenv("QFN_PREFILL_CHAIN_PROJECTION",out.c_str(),1);
    for (int rank=0;rank<4;++rank) for (int pos=64;pos<=65;++pos) {
        std::string pre="r"+std::to_string(rank)+"-p"+std::to_string(pos)+"-";
        auto bytes=read(input/(pre+"token"));
        int token; std::memcpy(&token,bytes.data(),4);
        auto embedding=read(input/(pre+"embedding"));
        std::vector<uint16_t> table(size_t(token+1)*H,0xdead);
        std::memcpy(table.data()+size_t(token)*H,embedding.data(),embedding.size());
        auto carry=read(input/(pre+"carry")), en=read(input/(pre+"en")), hn=read(input/(pre+"hn"));
        auto fe=read(input/(pre+"fe")), fh=read(input/(pre+"fh")), sum=read(input/(pre+"combined"));
        cudaStream_t stream=&sum;
        int before=synchronizations;
        start_chain_row(rank,pos,token,stream);
        auto sample=[&] {
            chain_projection_input(rank,1,mode!="wrong-phase",&token,&pos,table.data(),carry.data(),
                                   en.data(),hn.data(),fe.data(),fh.data(),sum.data(),stream);
        };
        float inj[4]={.25f,.5f,.75f,1.f};
        std::vector<uint16_t> x(H),xh(H);
        for (int i=0;i<H;++i) {
            const int j=(i&~63)|(i&1)|((i>>2)&14)|((i&6)<<3);
            const int k=(i+pos)%8;
            x[i]=0x3f80+16*k;
            xh[j]=0x2c00+128*k;
        }
        auto consume=[&] {
            chain_qsa_input(rank,1,&pos,sum.data(),inj,x.data(),xh.data(),
                            mode=="mixer-wrong-stream" ? nullptr : stream);
        };
        std::vector<float> qkv(4096),index(640);
        for (int i=0;i<4096;++i) qkv[i]=float(i+pos+(i<3072 ? rank*4096 : 0));
        for (int i=0;i<640;++i) index[i]=float(-i-pos);
        std::vector<float> qb(28*256);
        std::vector<uint8_t> kcache(18*512,0xde),vcache(18*512,0xad);
        std::vector<float> ks(18*2,-1.f),vs(18*2,-1.f);
        int base=mode=="prepared-nonzero-base" ? 1 : 0;
        for (int i=0;i<24*256;++i) qb[i]=float(i+pos);
        for (int i=0;i<1024;++i) {
            const int h=i/256;
            float scale=1<<h;
            qb[24*256+i]=(i%2 ? -448.f : 448.f)*scale;
            if (prepared && i>=512) qkv[3072+i]=qb[24*256+i];
            if (rank==(pos%4)) {
                (i<512 ? kcache : vcache)[(pos/4)*512+i%512]=i%2 ? 0xfe : 0x7e;
                (i<512 ? ks : vs)[(pos/4)*2+(h%2)]=scale;
            }
        }
        auto prepare=[&] {
            chain_prepared_output(rank,6*rank,qb.data(),rank%2 || base ? &base : nullptr,
                                  4,rank,mode=="prepared-bad-stripe" ? 0 : 1,rank%2,
                                  kcache.data(),vcache.data(),ks.data(),vs.data(),
                                  mode=="prepared-wrong-stream" ? nullptr : stream);
        };
        auto output=[&] {
            chain_qsa_output(rank,1,(mode=="heads-deferred" || mode=="prepared-deferred"),6*rank,6*(rank+1)+(mode=="heads-bad-layout"),
                             4096,640,&pos,x.data(),qkv.data(),index.data(),
                             mode=="heads-wrong-stream" ? nullptr : stream);
        };
        if (mode=="mixer-early") consume();
        if (mode!="missing") sample();
        if (mode=="heads-early") output();
        if (mixer && mode!="mixer-early" && mode!="mixer-missing") consume();
        if (mode=="mixer-duplicate") consume();
        if (mode=="prepared-early") prepare();
        if (heads && mode!="heads-early" && mode!="heads-missing") output();
        if (mode=="heads-duplicate") output();
        if (prepared && mode!="prepared-early" && mode!="prepared-missing") prepare();
        if (mode=="prepared-duplicate") prepare();
        if (mode=="duplicate") sample();
        assert(before==synchronizations);
        finish_chain_row();
        assert(allocations==0 && copies.empty());
        if (prepared && mode!="prepared-valid")
            assert(fs::exists(ready/(pre+"error")) && !fs::exists(ready/(pre+"prepared-q")));
        if (!prepared && heads && mode!="heads-valid")
            assert(fs::exists(projected/(pre+"error")) && !fs::exists(projected/(pre+"qkv")));
        if (mixer && !heads && mode!="mixer-valid")
            assert(fs::exists(mixed/(pre+"error")) && !fs::exists(mixed/(pre+"x")));
        if (mode=="valid" || mixer) {
            for (auto field:{"token","position","embedding","carry","en","hn","fe","fh","combined"})
                assert(read(input/(pre+field))==read(out/(pre+field)));
        } else if (mode!="disabled") {
            assert(fs::exists(out/(pre+"error")) && !fs::exists(out/(pre+"combined")));
        }
    }
    if (mode=="disabled") assert(fs::is_empty(out) && synchronizations==0);
}

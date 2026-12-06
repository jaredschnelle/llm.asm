// Replay CUPTI's launch arguments and the completed stock buffers using ordinary memory.
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
using cudaStream_t=void*;
int cudaStreamSynchronize(cudaStream_t st){assert(st);return 0;}
constexpr int cudaMemcpyDefault=4;
int cudaMemcpy(void* dst,const void* src,size_t size,int kind){
    assert(kind==cudaMemcpyDefault);std::memcpy(dst,src,size);return 0;
}
#define CUDA_CHECK(expr) assert((expr)==0)
void write_file(const std::string& path,const void* data,size_t size){
    assert(!std::filesystem::exists(path));std::ofstream f(path,std::ios::binary);
    f.write(static_cast<const char*>(data),size);assert(f.good());
}
#include "prefill_chain_router_args.h"
#include "prefill_chain_router.inc"

int main(int argc,char** argv){
    assert(argc==4);
    const std::string fixture=argv[1],dir=argv[2],fault=argv[3];
    for(int pos:{64,65}) for(int rank=0;rank<4;rank++){
        std::string prefix="r"+std::to_string(rank)+"-p"+std::to_string(pos)+"-";
        auto bytes=[&](const char* field,void* dst,size_t n){
            std::ifstream f(fixture+"/"+prefix+field,std::ios::binary);
            f.read(static_cast<char*>(dst),n);assert(size_t(f.gcount())==n);
        };
        std::array<uint16_t,2560> x;std::array<float,528> logits;std::array<int,10> ids;
        std::array<float,10> w;float shared;int count;
        bytes("input",x.data(),sizeof(x));bytes("logits",logits.data(),sizeof(logits));bytes("ids",ids.data(),sizeof(ids));
        bytes("weights",w.data(),sizeof(w));bytes("shared",&shared,4);bytes("count",&count,4);
        std::vector<int> slots(count);bytes("local",slots.data(),count*4);
        std::vector<float> live(count),jw(count*32,-123.f);bytes("job-weights",live.data(),count*4);
        std::vector<std::array<uint64_t,4>> jobs(count);
        const uint64_t base=0x2400000000;
        for(int i=0;i<count;i++){
            const uint64_t a=base+uint64_t(slots[i])*506880;
            jobs[i]={a,a+327680,a+337920,a+501760};
            jw[i*32]=live[i];
        }
        std::array<int,2565> map;for(int i=0;i<2565;i++)map[i]=(i%4==rank?i/4:-1);
        int m=1,ndev=642;unsigned counter=0;
        const void* cold[2]={nullptr,nullptr};
        prefill_trace::ChainRouterArgs b{&rank,&pos,x.data(),&base,&counter,logits.data(),ids.data(),w.data(),&shared,
            nullptr,map.data(),reinterpret_cast<const void*>(base),nullptr,nullptr,ndev,jobs.data(),jw.data(),&count,nullptr};
        auto orig=b;
        ChainRouter r;r.prefix=dir+"/"+prefix;r.position=pos+(fault=="position");
        r.begin(orig,&pos,rank,55,fault!="producer",&m);
        void* args[]={&b.q,&b.scale,&b.input,&m,&b.partials,&b.counter,&b.logits,&b.ids,&b.weights,&b.shared,
                      &b.stats,&b.map,&b.groups,&cold,&ndev,&b.jobs,&b.job_weights,&b.count,&b.cold_count};
        auto grid=std::array<unsigned,7>{9,5,1,512,1,1,0};
        if(fault=="grid") grid[1]=1;
        if(fault=="null") args[18]=nullptr;
        if(fault=="width") m=4;
        if(fault=="input") b.input=b.q;
        if(fault=="jobs") b.jobs=b.groups;
        if(fault=="cold") cold[1]=&count;
        if(fault!="missing")r.launch(fault=="kernel"?"k_route2":ChainRouter::kernel,grid,args,fault!="stream");
        if(fault=="duplicate")r.launch(ChainRouter::kernel,grid,args,true);
        if(fault=="unfenced")counter=1;
        if(fault=="count")count=56;
        if(fault=="map")++map[rank];
        if(fault=="slot")jobs[0][0]+=1;
        if(fault=="scale")jobs[0][1]+=2;
        if(fault=="down")jobs[0][2]+=4;
        if(fault=="down-scale")jobs[0][3]+=2;
        r.end(&m);r.finish();
    }
}

// Exercise the actual capture code with CUPTI-format arguments and strided host buffers.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
using cudaStream_t=void*;
constexpr int cudaMemcpyDefault=4;
int cudaStreamSynchronize(cudaStream_t stream){assert(stream);return 0;}
int cudaMemcpy(void* dst,const void* src,size_t n,int kind){
    assert(kind==cudaMemcpyDefault);std::memcpy(dst,src,n);return 0;
}
int cudaMemcpy2D(void* dst,size_t to,const void* src,size_t from,size_t width,size_t height,int kind){
    assert(width==256 && to==256 && from==8192);
    for(size_t i=0;i<height;++i)
        cudaMemcpy(static_cast<char*>(dst)+i*to,static_cast<const char*>(src)+i*from,width,kind);
    return 0;
}
#define CUDA_CHECK(expr) assert((expr)==0)
void write_file(const std::string& path,const void* data,size_t n){
    assert(!std::filesystem::exists(path));
    std::ofstream f(path,std::ios::binary);f.write(static_cast<const char*>(data),n);assert(f.good());
}
#include "prefill_chain_router_args.h"
#include "prefill_chain_router.inc"
#include "prefill_chain_experts.inc"

int main(int argc,char** argv){
    assert(argc==7);
    const std::string src=argv[1],out=argv[2],fault=argv[3];
    const int pos=std::stoi(argv[4]),rank=std::stoi(argv[5]),count=std::stoi(argv[6]);
    const auto prefix="r"+std::to_string(rank)+"-p"+std::to_string(pos)+"-";
    auto read=[&](const char* field,void* data,size_t n){
        std::ifstream f(src+"/"+prefix+field,std::ios::binary);
        f.read(static_cast<char*>(data),n);assert(size_t(f.gcount())==n);
    };
    std::array<uint16_t,2560> xh;std::array<float,2560> partial;
    read("xh",xh.data(),sizeof(xh));read("partial",partial.data(),sizeof(partial));
    std::vector<uint16_t> dense(count*128),acts(count*32*128,0x7e00);
    read("gate",dense.data(),dense.size()*2);
    for(int i=0;i<count;++i)std::copy_n(dense.data()+i*128,128,acts.data()+i*32*128);
    int marker=0,m=1,n=count;
    ChainRouter router;router.active=true;router.seen=fault!="router";router.capacity=650;
    auto& b=router.buffers;b.jobs=&marker;b.count=&n;b.job_weights=&rank;
    const void *x=xh.data(),*a=acts.data(),*p=partial.data();
    ChainExperts e;e.prefix=out+"/"+prefix;
    e.begin(x,a,p,fault!="producer");
    const void* j=b.jobs;const void* w=b.job_weights;const void* c=b.count;
    void* gu[]={&j,&c,&w,&x,&a,&m};
    void* dn[]={&j,&c,&a,&p,&m};
    std::array<unsigned,7> gg={16,55,1,128,1,1,0},dg={160,1,1,32,1,1,0};
    if(fault=="grid")gg[1]=1;
    if(fault=="down-grid")dg[3]=256;
    if(fault=="width")m=2;
    if(fault=="jobs")j=x;
    if(fault=="weights")w=p;
    if(fault=="input")x=a;
    if(fault=="activation")gu[4]=&p;
    if(fault=="partial")dn[3]=&a;
    if(fault=="down-input")dn[2]=&x;
    if(fault=="null")gu[5]=nullptr;
    if(fault=="quant")e.launch("k_xh_to_q",gg,gu,true,router);
    if(fault!="missing-gate")e.launch(ChainExperts::gate_kernel,gg,gu,fault!="stream",router);
    if(fault=="duplicate")e.launch(ChainExperts::gate_kernel,gg,gu,true,router);
    if(fault!="missing-down")e.launch(fault=="variant"?"k_moe_dn":ChainExperts::down_kernel,dg,dn,true,router);
    router.active=false;router.done=fault!="unfenced";
    if(fault=="count")n=56;
    e.end(router,&marker);e.finish();
    assert(std::filesystem::exists(e.prefix+"error")==(fault!="valid"));
}

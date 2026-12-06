// Exercise the carry callback using the stock CUDA launch ABI and host memory.
#include <array>
#include <cassert>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
using cudaStream_t=void*;
constexpr int cudaMemcpyDefault=4;
int cudaStreamSynchronize(cudaStream_t stream){assert(stream);return 0;}
int cudaMemcpy(void* dst,const void* src,size_t n,int mode){
    assert(mode==cudaMemcpyDefault);std::memcpy(dst,src,n);return 0;
}
#define CUDA_CHECK(expr) assert((expr)==0)
void write_file(const std::string& path,const void* data,size_t n){
    assert(!std::filesystem::exists(path));std::ofstream f(path,std::ios::binary);
    f.write(static_cast<const char*>(data),n);assert(f.good());
}
#include "prefill_chain_carry.inc"

int main(int argc,char** argv){
    assert(argc==3);
    const std::string folder=argv[1],fault=argv[2];
    for (int pos:{64,65}) for (int rank=0;rank<4;++rank){
        std::array<float,10240> src,dst{};
        for(size_t i=0;i<src.size();++i)src[i]=float((i+1)*pos)*.03125f;
        const void *from=src.data(),*to=dst.data(),*selector=nullptr;
        int fallback=0;
        void* args[]={&to,&from,&selector,&fallback};
        ChainCarry carry;
        carry.prefix=folder+"/r"+std::to_string(rank)+"-p"+std::to_string(pos)+"-";
        if(fault=="alias")to=from;
        if(fault=="selector")selector=&rank;
        if(fault=="row")fallback=1;
        if(fault=="parameter")args[2]=nullptr;
        std::array<unsigned,7> grid{20,1,1,512,1,1,0};
        if(fault=="grid")--grid[0];
        if(fault!="missing")carry.launch(fault=="other"?"k_copy_rows_b":ChainCarry::kernel,grid,args,
                                         fault!="stream",fault=="source"?dst.data():src.data());
        if(fault=="duplicate")carry.launch(ChainCarry::kernel,grid,args,true,src.data());
        dst=src;
        if(fault=="short")dst.back()=0;
        if(fault!="no-mixer")carry.capture(fault!="consumer",from,fault=="destination"?src.data():dst.data(),&rank);
        carry.finish();
        assert(std::filesystem::exists(carry.prefix+"error")==(fault!="valid"));
    }
}

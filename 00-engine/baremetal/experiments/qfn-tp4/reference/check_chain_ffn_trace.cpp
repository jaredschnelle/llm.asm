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
    assert(!std::filesystem::exists(path));
    std::ofstream file(path,std::ios::binary);
    file.write(static_cast<const char*>(data),size);assert(file.good());
}
#include "prefill_chain_ffn.inc"

int main(int argc,char** argv){
    assert(argc==3);
    std::string dir=argv[1],mode=argv[2];
    for(int pos:{64,65}) for(int rank=0;rank<4;++rank){
        ChainFFN f;
        f.prefix=dir+"/r"+std::to_string(rank)+"-p"+std::to_string(pos)+"-";
        std::array<float,10240> res;res.fill(float(pos));
        std::array<float,4> gate{.25f,.5f,1.f,2.f};
        std::array<uint16_t,2560> x,xh;x.fill(0x3f80);xh.fill(0x2c00);
        const void *q=&pos,*s=&rank,*norm=&dir,*r=res.data(),*g=gate.data(),*bp=x.data(),*hp=xh.data();
        int m=1;
        void* mid[5]{};mid[4]=&g;
        if (pos==64) {
            auto name="_ZN5flash12k_hc_mid_decEPKfPfP6__halfS2_S2_S1_S1_NS_8SteerArgE";
            f.launch(name,{1,1,1,512,1,1,0},mid,true);
            if(mode=="duplicate-mid") f.launch(name,{1,1,1,512,1,1,0},mid,true);
            if(mode!="duplicate-gate") g=nullptr;
        }
        void* up[]={&q,&s,nullptr,nullptr,&r,&norm,&g,&bp,&hp,&m};
        std::array<unsigned,7> grid{80,1,1,256,1,1,0};
        if(mode=="grid") ++grid[0];
        if(mode=="alias") hp=bp;
        if(mode=="weight") q=nullptr;
        if(mode=="rows") ++m;
        if(mode=="null") up[7]=nullptr;
        f.launch(mode=="unknown"?"unexpected":ChainFFN::up_kernel,grid,up,mode!="stream");
        if(mode=="duplicate-up") f.launch(ChainFFN::up_kernel,grid,up,true);
        f.capture(false,mode!="unmatched",res.data(),gate.data(),x.data(),xh.data(),&m);
        if(mode=="changed-x") ++x.front();
        if(mode=="changed-gate") ++gate.back();
        if(mode=="changed-res") ++res.back();
        if(mode=="changed-xh") ++xh.front();
        if(mode!="missing-consumer")
            f.capture(true,true,res.data(),gate.data(),mode=="other-pointer"?xh.data():x.data(),xh.data(),&m);
        f.finish();
    }
}

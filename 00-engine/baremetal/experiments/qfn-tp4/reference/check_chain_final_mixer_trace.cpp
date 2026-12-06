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

#include "prefill_chain_final_mixer.h"
namespace flash { struct SteerArg {int li=-1;}; }
using prefill_trace::FinalMixerBuffers;
#include "prefill_chain_final_mixer.inc"

int main(int argc,char** argv) {
    assert(argc==3);
    const std::string dir=argv[1],fault=argv[2];
    for (int pos:{64,65}) for (int rank=0;rank<4;++rank) {
        ChainFinalMixer obs;
        obs.prefix=dir+"/r"+std::to_string(rank)+"-p"+std::to_string(pos)+"-";
        int token=0,m=1,stream=0;
        obs.draft_output=&token;
        std::array<float,10240> res;
        res.fill(float(pos));
        std::array<uint16_t,2560> x,xh;
        x.fill(0x3f80);xh.fill(0x2c00);
        int buffers[10]{};
        FinalMixerBuffers b={buffers,buffers+1,buffers+2,buffers+3,buffers+4,res.data(),buffers+5,
                             buffers+6,buffers+7,buffers+8,buffers+9,&m,x.data(),xh.data()};
        obs.begin(b,fault!="carry");
        const void* nil=nullptr;
        const void* injection=fault=="injection"?b.injection:nullptr;
        const void* pending=fault=="pending"?b.hu:nullptr;
        void* down[]={&b.down_weights,&b.down_scales,&b.residual,&b.partial,&m,&pending,&b.injection};
        const auto grid=std::array<unsigned,7>{21,10,1,fault=="threads"?256u:128u,1,1,0};
        if (fault!="missing-down")
            obs.launch(fault=="wrong-variant"?"k_hcd_s_other":ChainFinalMixer::down,grid,down,fault!="stream");
        if (fault=="duplicate") obs.launch(ChainFinalMixer::down,grid,down,true);
        flash::SteerArg steering;
        if (fault=="steer") steering.li=3;
        size_t size=fault=="extent"?4096:3276800;
        void* mid[]={&b.partial,&b.residual,&b.hidden,&b.inverse,&injection,&nil,&b.injection,&steering,&b.up_weights,&size,&m};
        const bool prefetch=pos==64;
        if (fault=="mid-pointer") mid[1]=&nil;
        obs.launch(prefetch?ChainFinalMixer::prefetch:ChainFinalMixer::mid,{prefetch?9u:1u,1,1,512,1,1,0},mid,true);
        void* up[]={&b.up_weights,&b.up_scales,&b.hu,&b.hss,&b.residual,&b.norm,&nil,&b.x,&b.xh,&m,&nil,&b.hidden,&b.inverse};
        if (fault=="up-weight") up[1]=&b.norm;
        if (fault=="up-output") up[8]=&b.x;
        if (fault=="parameter") up[5]=nullptr;
        if (fault=="width") m=4;
        if (fault=="nonfinite") xh.back()=0x7c00;
        obs.launch(ChainFFN::up_kernel,{80,1,1,256,1,1,0},up,true);
        obs.output(fault!="pending-after",&stream);
        if (fault=="mutate-head") ++x.back();
        if (fault!="missing-head")
            obs.consume(fault=="head-pointer"?xh.data():x.data(),fault=="destination"?&m:&token,fault!="head-width",&stream);
        obs.finish();
    }
}

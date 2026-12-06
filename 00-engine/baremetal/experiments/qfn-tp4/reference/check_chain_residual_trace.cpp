// Run the stock observer with ordinary memory and simulated launch callbacks.
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
using cudaStream_t=void*;
struct Comm {int ngpu,ll_hidden; bool p2p;};
struct CommCounters {unsigned* epoch;};
struct SteerArg {int li;};
int cudaStreamSynchronize(cudaStream_t stream) {assert(stream);return 0;}
constexpr int cudaMemcpyDefault=4;
int cudaMemcpy(void* dst,const void* src,size_t n,int kind) {
    assert(kind==cudaMemcpyDefault);std::memcpy(dst,src,n);return 0;
}
#define CUDA_CHECK(expr) assert((expr)==0)
void write_file(const std::string& name,const void* data,size_t n) {
    assert(!std::filesystem::exists(name));
    std::ofstream file(name,std::ios::binary);
    file.write(static_cast<const char*>(data),n);assert(file.good());
}
#include "prefill_chain_residual.inc"

static float wire(float value) {
    auto bits=std::bit_cast<uint32_t>(value);
    return std::bit_cast<float>((bits+32767+((bits>>16)&1))&0xffff0000u);
}
static float projected(int pos,int rank,int col) {
    return float(pos+col%147+1)*std::array<float,4>{.07f,-.011f,.43f,-.31f}[rank];
}
int main(int argc,char** argv) {
    assert(argc==3 || argc==4);
    const bool expert=argc==4 && std::string(argv[3])=="expert";
    std::string dir=argv[1],fault=argv[2];
    for (int pos:{64,65}) for (int rank=0;rank<4;rank++) {
        ChainResidual r;
        r.explicit_flush=expert;
        r.prefix=dir+"/r"+std::to_string(rank)+"-p"+std::to_string(pos)+"-";
        std::array<float,2560> part{},y{};
        std::array<float,4> inj{.1f,-.7f,1.4f,.005f};
        std::array<float,10240> before{},alternate{};
        for (int i=0;i<2560;i++) part[i]=projected(pos,rank,i);
        for (int i=0;i<10240;i++) before[i]=float(i%39-12)*.049f;
        float* out=y.data();const float* partial=part.data();
        unsigned epoch=55;
        Comm comm{4,2560,pos==65};CommCounters ctr{&epoch};SteerArg steer{-1};
        int width=2560,index=17+(pos-64),owner=rank;float eps=0;
        const void* nil=nullptr;
        void* params[]={&out,&partial,&width,&comm,&owner,&ctr,&index,&nil,&eps,&nil,&nil,&steer};
        if (fault=="initial") y[1]=1;
        r.begin_write(fault!="unmatched",rank,index,partial,out,&epoch);
        if (fault=="wrong-owner") ++owner;
        if (fault=="wrong-index") ++index;
        if (fault=="wrong-width") --width;
        if (fault=="wrong-input") partial=out;
        if (fault=="wrong-output") out=part.data();
        if (fault=="steered") steer.li=2;
        if (fault=="norm") nil=&epoch;
        const std::string kernel=std::string("_ZN39_GLOBAL__N__eb309c52_7_comm_cu_bd8028f121allreduce_ll16_kernelILi")+
            (pos==64?"1":"2")+"ELi0EEEvPfPKfi4Commi12CommCountersiPK13__nv_bfloat16fPS6_P6__half8SteerArg";
        std::array<unsigned,7> grid{1,1,1,768,1,1,0};
        if (fault=="wrong-grid") ++grid[0];
        if (fault!="missing") r.launch(fault=="kernel"?"allreduce_other":kernel.c_str(),grid,params,fault=="stream"?nullptr:&epoch);
        if (fault=="duplicate") r.launch(kernel.c_str(),grid,params,&epoch);
        r.end_write(fault!="not-pending");
        for (int i=0;i<2560;i++) {
            float sum=0;
            for (int g=0;g<4;g++) sum+=wire(projected(pos,g,i));
            y[i]=wire(sum);
        }
        if (fault=="changed-sum") y.back()+=1;
        r.begin_read(true,fault=="other-sum"?part.data():y.data(),before.data(),inj.data());
        const float *res=before.data(),*gate=inj.data(),*sum=y.data();
        if (fault=="wrong-gate") gate=res;
        if ((pos==64 || expert) && fault!="mixed-consumer") {
            void* consume[]={&res,&gate,&sum};
            std::array<unsigned,7> flush_grid{1,1,1,512,1,1,0};
            if (fault=="flush-grid") flush_grid[3]=256;
            r.launch("_ZN5flash10k_hc_writeEPfPKfS0_",flush_grid,consume,fault=="flush-stream"?nullptr:&epoch);
            if (fault=="flush-duplicate") r.launch("_ZN5flash10k_hc_writeEPfPKfS0_",flush_grid,consume,&epoch);
        } else {
            void* consume[]={&nil,&res,&nil,&nil,&gate,&sum,&gate,&steer};
            r.launch("k_hcd_s",grid,consume,&epoch);
            r.launch("_ZN5flash12k_hc_mid_decEPKfPfP6__halfS2_S2_S1_S1_NS_8SteerArgE",grid,consume,&epoch);
        }
        for (int i=0;i<10240;i++) before[i]=std::fma(inj[i/2560],y[i%2560],before[i]);
        y.fill(0.f);
        if (fault=="uncleared") y.back()=1;
        if (fault=="changed-residual") before[77]+=1;
        r.end_read(fault!="unconsumed",fault=="wrong-residual"?alternate.data():before.data());
        r.finish();
    }
}

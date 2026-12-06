// Exercise the stock callback and ring snapshot on ordinary memory.
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
namespace fs=std::filesystem;
using cudaStream_t=void*;
constexpr int cudaMemcpyDefault=4;
int cudaStreamSynchronize(cudaStream_t s) { assert(s); return 0; }
int cudaMemcpy(void* dst,const void* src,size_t n,int mode) {
    assert(mode==cudaMemcpyDefault);
    std::memcpy(dst,src,n);
    return 0;
}
#define CUDA_CHECK(expr) assert((expr)==0)
namespace flash { struct Plan { int ngpu,rank,q0,q1; }; constexpr int PFM=512; }
struct QueryExchangeArgs { float* recv[4]; unsigned* flags[4]; unsigned *seq,*done,*scnt; };
constexpr char send_query[]="_ZN5flash8k_qxsendEPKfiNS_4XchgENS_4PlanE";
constexpr char tc2_float[]="_ZN5flash14k_qsa_attn_tc2ILi2ELb0EEEvPKfPKhS4_S2_S2_PKiNS_7AttnDstENS_4PlanENS_4XchgEiS6_NS_5KvMapE";
void write_file(const std::string& path,const void* buf,size_t n) {
    assert(!fs::exists(path));
    std::ofstream f(path,std::ios::binary);
    f.write(static_cast<const char*>(buf),n); assert(f.good());
}
#include "prefill_chain_receive.inc"

int main(int argc,char** argv) {
    assert(argc==3);
    const fs::path root=argv[1];const std::string mode=argv[2];
    const size_t stride=flash::PFM*1536;
    std::vector<float> slots(8*stride,-1);
    float q=0;
    const float* qp=&q;
    for (int pos:{64,65}) for (int rank=0;rank<4;++rank) {
        auto& r=chained_receiver;
        unsigned sequence=pos==64 ? UINT32_MAX : 0;
        const unsigned next=sequence+1;
        unsigned flags[4]={next,next,next,next};
        flags[rank]=next-1;
        r.prefix=root.string()+"/r"+std::to_string(rank)+"-p"+std::to_string(pos)+"-";
        r.before=sequence; r.rank=rank; r.sequence=&sequence; r.queries=qp; r.stream=&q;
        QueryExchangeArgs send{},receive{};
        send.seq=receive.seq=&sequence;
        // The consumer reads an address replaced by the stock host-pull path.
        send.recv[rank]=&q;
        receive.recv[rank]=slots.data();receive.flags[rank]=flags;
        flash::Plan plan{4,rank,rank*6,rank*6+6};
        int rows=1; bool half=false;
        void* args[17]{}; args[0]=&qp;args[1]=&rows;args[2]=&send;args[3]=&plan;
        if (mode!="missing-send") r.launch(send_query,{3,1,1,256,1,1,0},args,&q);
        args[7]=&plan;args[8]=&receive;args[9]=&rows;args[14]=&half;
        const char* kernel=tc2_float;
        std::array<unsigned,7> grid{12,1,2,128,1,1,50688};
        if (pos==65 || mode=="half") {
            kernel="_ZN5flash9k_qsa_decEPKfPKhS3_S1_S1_PKiNS_7AttnDstENS_4PlanENS_4XchgES5_S5_iS5_S5_bNS_5KvMapES5_";
            grid={2,1,4,128,1,1,49152};
            half=mode=="half";
        } else if (rank%2) {
            kernel="_ZN5flash12k_qsa_attn_bEPKfPKhS3_S1_S1_PKiPfNS_4PlanENS_4XchgES5_S5_iS5_";
            grid={24,1,1,256,1,1,0};
        }
        if (mode=="wrong-grid") grid[1]=2;
        if (mode=="wrong-sequence") receive.seq=nullptr;
        r.launch(kernel,grid,args,mode=="wrong-stream" ? nullptr : &q);
        if (mode=="duplicate") r.launch(kernel,grid,args,&q);
        for (int owner=0;owner<4;++owner) {
            auto off=((next%2)*4+owner)*stride;
            for (int i=0;i<1536;++i) slots[off+i]=float(pos*100000+owner*1536+i);
        }
        sequence=mode=="no-advance" ? next-1 : next;
        if (mode=="stale") --flags[(rank+1)%4];
        r.finish();
    }
}

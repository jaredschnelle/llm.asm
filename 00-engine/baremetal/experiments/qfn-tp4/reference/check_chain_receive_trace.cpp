#include <algorithm>
// Exercise the stock callback and ring snapshot on ordinary memory.
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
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
int cudaMemcpy2D(void* dst,size_t to,const void* src,size_t from,size_t width,size_t height,int kind) {
    for(size_t i=0;i<height;++i)
        cudaMemcpy(static_cast<char*>(dst)+i*to,static_cast<const char*>(src)+i*from,width,kind);
    return 0;
}
#define CUDA_CHECK(expr) assert((expr)==0)
namespace flash { struct Plan { int ngpu,rank,q0,q1; int period=4,own0=0,own=1; }; constexpr int PFM=512; }
struct QueryExchangeArgs { float* recv[4]; unsigned* flags[4]; unsigned *seq,*done,*scnt; };
constexpr char send_query[]="_ZN5flash8k_qxsendEPKfiNS_4XchgENS_4PlanE";
constexpr char tc2_float[]="_ZN5flash14k_qsa_attn_tc2ILi2ELb0EEEvPKfPKhS4_S2_S2_PKiNS_7AttnDstENS_4PlanENS_4XchgEiS6_NS_5KvMapE";
void write_file(const std::string& path,const void* buf,size_t n) {
    assert(!fs::exists(path));
    std::ofstream f(path,std::ios::binary);
    f.write(static_cast<const char*>(buf),n); assert(f.good());
}
struct Comm {int ngpu,ll_hidden; bool p2p;};
struct CommCounters {unsigned* epoch;};
struct SteerArg {int li;};
#include "prefill_chain_router_args.h"
#include "prefill_chain_final_mixer.h"
using prefill_trace::FinalMixerBuffers;
namespace flash { using ::SteerArg; }
#include "prefill_chain_receive.inc"

int main(int argc,char** argv) {
    assert(argc==3);
    const fs::path root=argv[1];const std::string mode=argv[2];
    const size_t stride=flash::PFM*1536;
    std::vector<float> slots(8*stride,-1);
    const bool projection=mode.starts_with("projection-");
    const bool combine=projection || mode.starts_with("combine-");
    if (projection) fs::create_directory(root/"output");
    const bool score=combine || mode.starts_with("score-");
    std::vector<float> inbox(combine ? 8*flash::PFM*6*258 : 0,-7.f);
    if (combine) fs::create_directory(root/"combine");
    if (score) fs::create_directory(root/"score");
    float q=0;
    const float* qp=&q;
    for (int pos:{64,65}) for (int rank=0;rank<4;++rank) {
        auto& r=chained_receiver;
        unsigned sequence=pos==64 ? UINT32_MAX : 0;
        const unsigned next=sequence+1;
        unsigned flags[4]={next,next,next,next};
        flags[rank]=next-1;
        r.prefix=root.string()+"/r"+std::to_string(rank)+"-p"+std::to_string(pos)+"-";
        if (score) r.score.prefix=(root/"score"/fs::path(r.prefix).filename()).string();
        r.before=sequence; r.rank=rank; r.sequence=&sequence; r.queries=qp; r.stream=&q;
        QueryExchangeArgs send{},receive{};
        send.seq=receive.seq=&sequence;
        // The consumer reads an address replaced by the stock host-pull path.
        send.recv[rank]=&q;
        receive.recv[rank]=slots.data();receive.flags[rank]=flags;
        flash::Plan plan{4,rank,rank*6,rank*6+6};
        plan.period=256; plan.own0=64*rank; plan.own=64;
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
        std::array<std::array<float,24*258>,4> parts{};
        std::array<const float*,8> dst{};
        int split_count=int(grid[2]);
        for (int i=0;i<split_count;++i) dst[i]=parts[i].data();
        bool basic=grid[0]==24,dec=grid[0]==2;
        const int* selection=mode=="score-sparse"?&rows:nullptr;
        if (score) {
            args[6]=basic ? static_cast<void*>(&dst[0]) : static_cast<void*>(&dst);
            if (basic || dec) args[9]=&selection;
            if (mode=="score-alias" && split_count>1) dst[1]=dst[0];
        }
        if (mode=="wrong-grid") grid[1]=2;
        if (mode=="wrong-sequence") receive.seq=nullptr;
        r.launch(kernel,grid,args,mode=="wrong-stream" ? nullptr : &q);
        if (score) {
            void* merge_args[]={&dst,&split_count};
            const char* merge="_ZN5flash12k_attn_mergeENS_7AttnDstEi";
            if (mode=="score-changed-dest") dst[0]=&q;
            if (split_count>1 && mode!="score-no-merge") {
                if (mode=="score-wrong-count") ++split_count;
                r.launch(merge,{24,1,1,256,1,1,0},merge_args,&q);
                if (mode=="score-extra-merge") r.launch(merge,{24,1,1,256,1,1,0},merge_args,&q);
            }
            const int keys=std::max(0,std::min(64,pos+1-rank*64));
            for (int head=0;head<24;++head) {
                if (keys) for (int i=0;i<256;++i) parts[0][head*258+i]=float(rank+pos+head+i);
                parts[0][head*258+256]=keys ? float(head) : -std::numeric_limits<float>::infinity();
                parts[0][head*258+257]=float(keys);
            }
            std::array<float,4096> qkv{};
            std::array<uint16_t,1536> out{};
            unsigned part_seq=sequence;
            if (combine) {
                r.combine.prefix=(root/"combine"/fs::path(r.prefix).filename()).string();
                r.combine.sequence=&part_seq;r.combine.before=part_seq;
                for (unsigned i=0;i<qkv.size();++i) qkv[i]=float(rank+pos+i);
                for (unsigned i=0;i<out.size();++i) out[i]=0x3f00+(i%64);
                unsigned ready[4]={next,next,next,next};
                QueryExchangeArgs wire{},local{};
                wire.seq=local.seq=&part_seq;wire.recv[rank]=&q;
                local.recv[rank]=inbox.data();local.flags[rank]=ready;
                for (int owner=0;owner<4;++owner) {
                    const int count=std::clamp(pos+1-owner*64,0,64);
                    auto at=inbox.data()+((next%2)*4+owner)*flash::PFM*6*258;
                    for (int i=0;i<6;++i) {
                        for (int d=0;d<256;++d) at[i*258+d]=count ? float(owner+pos+rank*6+i+d) : 0.f;
                        at[i*258+256]=count ? float(rank*6+i) : -std::numeric_limits<float>::infinity();
                        at[i*258+257]=float(count);
                    }
                }
                const float* orig=parts[0].data();const float* proj=qkv.data();const uint16_t* output=out.data();
                int ld=4096,ldo=1536,gate=1536;
                void* sender[]={&orig,&rows,&wire,&plan};
                void* consumer[]={&orig,&rows,&proj,&ld,&output,&ldo,&local,&plan,&gate};
                if (mode!="combine-missing-send")
                    r.launch("_ZN5flash7k_xsendEPKfiNS_4XchgENS_4PlanE",{3,1,1,256,1,1,0},sender,&q);
                if (mode=="combine-wrong-src") orig=&q;
                if (mode=="combine-wrong-offset") ++gate;
                if (mode=="combine-wrong-stride") --ld;
                if (mode=="combine-wrong-seq") local.seq=&sequence;
                constexpr char comb[]="_ZN5flash11k_qsa_comb2EPKfiS1_iP13__nv_bfloat16iNS_4XchgENS_4PlanEi";
                r.launch(comb,{6,1,1,256,1,1,0},consumer,mode=="combine-wrong-stream"?nullptr:&q);
                if (mode=="combine-duplicate") r.launch(comb,{6,1,1,256,1,1,0},consumer,&q);
                if (projection) {
                    r.projection.prefix=(root/"output"/fs::path(r.prefix).filename()).string();
                    std::array<float,2560> result{};
                    const void *qaddr=&plan,*saddr=&ld,*input=out.data(),*dest=result.data();
                    int width=1536,outwidth=2560;
                    void* arguments[]={&qaddr,&saddr,&width,&input,&ldo,&dest,&outwidth,&rows};
                    std::array<unsigned,7> geom{160,1,1,160,1,1,0};
                    r.projection.begin(r.combine.valid && r.combine.output==input && mode!="projection-unmatched",
                                       qaddr,saddr,input,dest,&q);
                    if (mode=="projection-grid") ++geom[0];
                    if (mode=="projection-weight") qaddr=saddr;
                    if (mode=="projection-scale") saddr=qaddr;
                    if (mode=="projection-input") input=qaddr;
                    if (mode=="projection-output") dest=qaddr;
                    if (mode=="projection-k") --width;
                    if (mode=="projection-ldy") --outwidth;
                    if (mode=="projection-null") arguments[7]=nullptr;
                    if (mode!="projection-missing")
                        r.launch(mode=="projection-kernel" ? "unknown" : ChainOutput::kernel,geom,arguments,
                                 mode=="projection-stream" ? nullptr : &q);
                    if (mode=="projection-duplicate") r.launch(ChainOutput::kernel,geom,arguments,&q);
                    for (size_t i=0;i<result.size();i++) result[i]=float(i+pos+rank);
                    r.projection.capture();
                }
                part_seq=mode=="combine-no-advance"?sequence:next;
                if (mode=="combine-stale") --ready[(rank+1)%4];
                r.score.capture(parts[0].data(),rank%2,&q,true);
                r.combine.capture(rank,mode=="combine-wrong-bank"?&q:qkv.data(),
                                  mode=="combine-wrong-output"?nullptr:out.data(),&q,r.score.valid);
            }
            if (!combine && mode!="score-missing-return")
                r.score.capture(mode=="score-wrong-bank"?&q:parts[0].data(),rank%2,&q,mode!="score-deferred");
        }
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

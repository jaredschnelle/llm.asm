// Build once as a stub stock DSO and once as the CPU driver. Both use the stock ABI.
#ifdef QFN_STOCK_COLLECTIVE_STUB
#include "flash.h"
extern "C" bool queue_control_collective(float*,int,int,int,cudaStream_t,bool);
bool allreduce_add_hc(float* residual,const float*,const float*,int rows,int width,const Comm&,int rank,
                      const CommCounters&,cudaStream_t stream,int,bool owned) {
    return queue_control_collective(residual,rows,width,rank,stream,owned);
}
#else
#include "prefill_projection_trace.cpp"
#include <cassert>
#ifdef QFN_CAPTURE_EXPERT_PARTIALS
#include <cmath>
#endif
#include <filesystem>
#include <functional>

namespace fs=std::filesystem;
namespace {
const auto copy_stream=reinterpret_cast<cudaStream_t>(1);
const auto compute_stream=reinterpret_cast<cudaStream_t>(2);
std::vector<std::function<void()>> commands;
std::string fault;
#ifdef QFN_CAPTURE_FFN_MIXER
const auto ffn_stream=reinterpret_cast<cudaStream_t>(3);
std::vector<std::function<void()>> ffn_commands;
std::string ffn_mode;
#ifdef QFN_CAPTURE_ROUTER
std::string router_fault;
#endif
#endif
bool in_collective=false;
int position=0, calls=0, drains=0;
}

extern "C" cudaError_t cudaHostAlloc(void** ptr,size_t bytes,unsigned flags) {
    assert(!in_collective && flags==cudaHostAllocPortable);
    if (fault=="unavailable-storage") return cudaErrorMemoryAllocation;
    *ptr=std::malloc(bytes);
    return *ptr?cudaSuccess:cudaErrorMemoryAllocation;
}
extern "C" cudaError_t cudaFreeHost(void* ptr) {
    assert(!in_collective);
    std::free(ptr);
    return cudaSuccess;
}
extern "C" cudaError_t cudaMemcpyAsync(void* dst,const void* src,size_t n,cudaMemcpyKind kind,cudaStream_t stream) {
    assert(kind==cudaMemcpyDeviceToHost);
#ifdef QFN_CAPTURE_FFN_MIXER
    if (stream==ffn_stream) {
        ffn_commands.push_back([=]{std::memcpy(dst,src,n);});
        return cudaSuccess;
    }
#endif
    if (stream==copy_stream && fault=="copy-error") return cudaErrorInvalidValue;
    if (stream==copy_stream) commands.push_back([=]{std::memcpy(dst,src,n);});
    else { assert(stream==compute_stream); std::memcpy(dst,src,n); }
    return cudaSuccess;
}
extern "C" cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
    assert(!in_collective);
#ifdef QFN_CAPTURE_FFN_MIXER
    if (stream==ffn_stream) {
        // Simulate the stock consumer's wait on the collective stream event.
        for (auto& command:commands) command();
        commands.clear();
        for (auto& command:ffn_commands) command();
        ffn_commands.clear();
        return cudaSuccess;
    }
#endif
    if (stream==copy_stream) {
        for (auto& command:commands) command();
        commands.clear();
        ++drains;
    } else assert(stream==compute_stream);
    return cudaSuccess;
}
extern "C" bool queue_control_collective(float* residual,int rows,int width,int rank,cudaStream_t stream,bool owned) {
    assert(in_collective && width==flash::H && stream==copy_stream);
    ++calls;
    if (fault=="declined") return false;
    const int start_token=position;
    commands.push_back([=]{
        for (int row=owned?rows*rank/4:0;row<(owned?rows*(rank+1)/4:rows);++row) {
            // The four fixture projections are (token % 16) + rank, with gate 2.
            const float added=8*((start_token+row)%16)+12;
            for (int i=0;i<flash::RW;++i) residual[size_t(row)*flash::RW+i]+=added;
        }
    });
    return true;
}

#ifdef QFN_CAPTURE_FFN_MIXER
void simulate_ffn(float* R,float* injection,uint16_t* x,uint16_t* xh,int rank,int pos,int rows,bool owned) {
    using namespace prefill_trace;
    in_collective=true; // no host synchronization or pinning during the consumer
    if (!begin_ffn(rank,R+(ffn_mode=="wrong-residual"),injection,x,xh,
                   rows+(ffn_mode=="wrong-count"),ffn_stream,owned)) {
        in_collective=false;
        return;
    }
    auto issue=[&](const char* name,std::array<unsigned,7> dims,std::array<void*,9> args) {
        launch(name,dims,args.data(),ffn_mode=="wrong-stream"?compute_stream:ffn_stream);
    };
    int n=rows;
    std::array<int,6> storage{};
    void *u=&storage[0], *ss=&storage[1], *hh=&storage[2], *rinv=&storage[3];
    void *fu=ffn_mode=="floating"?nullptr:&storage[4], *fs=ffn_mode=="floating"?nullptr:&storage[5];
    size_t u_count=size_t(n)*4*336, ss_count=size_t(n)*4;
    issue("_ZN5flash9k_hcd_pf2EPK5uint4PK13__nv_bfloat16PKfPfiS8_PyS9_",
          {3,16,unsigned((n+31)/32),224,1,1,0},{nullptr,nullptr,&R,&u,&n,&ss,&fu,&fs});
    if (ffn_mode!="floating") {
        issue("_ZN5flash9k_fx_to_fEPyPfm",{256,1,1,256,1,1,0},{&fu,&u,&u_count});
        issue("_ZN5flash9k_fx_to_fEPyPfm",{64,1,1,256,1,1,0},{&fs,&ss,&ss_count});
    }
    issue("_ZN5flash11k_hc_mid_pfEPKfS1_P6__halfPfS4_",{unsigned(n),1,1,352,1,1,0},
          {&u,&ss,&hh,&rinv,&injection});
    uint16_t* output=x+(ffn_mode=="wrong-output");
    if (ffn_mode!="missing-up")
        issue("_ZN5flash9k_hcu_pf2EPK5uint4PK6__halfS5_PKfS7_PK13__nv_bfloat16PS8_PS3_i",
              {80,1,1,256,1,1,0},{nullptr,nullptr,ffn_mode=="wrong-scratch"?&u:&hh,&rinv,&R,nullptr,&output,&xh,&n});
    ffn_commands.push_back([=]{
        for (int i=0;i<rows;++i) {
            int t=pos+i;
            uint16_t bf=0x3f80+(t%4)*0x80,half=0x2c00+(t%4)*0x400;
#ifdef QFN_CAPTURE_ROUTER
            // Round through FP16 to a BF16 midpoint. Recasting that midpoint
            // rounds down to 0x3f80, while the direct BF16 rounded up.
            if (!router_fault.empty() && t%4==0) { bf=0x3f81; half=0x2c04; }
#endif
            std::fill_n(x+size_t(i)*flash::H,flash::H,bf);
            if (xh) std::fill_n(xh+size_t(i)*flash::H,flash::H,half);
            std::fill_n(injection+size_t(i)*4,4,float(t%7+1));
        }
    });
    end_ffn();
    in_collective=false;
}
#endif

#ifdef QFN_CAPTURE_ROUTER
#include "check_prefill_router_trace.inc"
#endif

#ifdef QFN_CAPTURE_EXPERT_PARTIALS
#include "check_expert_residual_trace.inc"
#endif
int main(int argc,char** argv) {
#ifdef QFN_CAPTURE_EXPERT_PARTIALS
    if (argc==5 && std::string(argv[1])=="--expert-residual")
        return control_expert_residual(argv[2],std::stoi(argv[3]),argv[4]);
#endif
    using namespace prefill_trace;
#ifdef QFN_CAPTURE_FFN_MIXER
#ifdef QFN_CAPTURE_ROUTER
    assert(argc>=5 && argc<=7);
    if (argc==7) router_fault=argv[6];
#else
    assert(argc==5 || argc==6);
#endif
    if (argc>=6) ffn_mode=argv[5];
#else
    assert(argc==5);
#endif
    const fs::path dir=argv[1];
    const int length=std::stoi(argv[2]);
    assert(length==64 || length==1094);
    const bool owned=std::stoi(argv[3])!=0;
    fault=argv[4];
    const auto cap=dir/"collective", proj=dir/"projection", mix=dir/"mixer";
    for (auto path:{cap,proj,mix}) fs::create_directories(path);
    std::vector<float> residual(size_t(length)*flash::RW),gate(size_t(length)*4+1,2.f);
    std::vector<float> partials(size_t(length)*flash::H), x(size_t(length)*flash::H);
#ifdef QFN_CAPTURE_FFN_MIXER
    const auto ffn_dir=dir/"ffn";
    std::vector<uint16_t> mixed(size_t(length)*flash::H), packed(mixed.size());
    std::vector<float> injection(size_t(length)*4);
    if (!ffn_mode.empty()) fs::create_directories(ffn_dir);
#endif
    Comm comm; comm.ngpu=4;
    CommCounters ctr{};
    for (int rank=0;rank<4;++rank) {
        for (int i=0;i<length;++i) {
            std::fill_n(&residual[size_t(i)*flash::RW],flash::RW,float(i%31));
            std::fill_n(&partials[size_t(i)*flash::H],flash::H,float(i%16+rank));
        }
        start=0; batch=length;
        start_reductions(fault=="disabled"?nullptr:cap.c_str(),start,batch,rank);
#ifdef QFN_CAPTURE_FFN_MIXER
        if (!ffn_mode.empty()) start_ffn(ffn_dir.c_str());
#ifdef QFN_CAPTURE_ROUTER
        if (!router_fault.empty()) {
            fs::create_directories(dir/"router");
            start_router((dir/"router").c_str());
#ifdef QFN_CAPTURE_JOBS
            if (std::getenv("QFN_CONTROL_JOBS")) {
                fs::create_directories(dir/"jobs");
                start_jobs((dir/"jobs").c_str(),length);
#ifdef QFN_CAPTURE_EXPERT_PARTIALS
                if (std::getenv("QFN_CONTROL_EXPERTS")) {
                    fs::create_directories(dir/"experts");
                    start_experts((dir/"experts").c_str());
                }
#endif
            }
#endif
        }
#endif
#endif
        int submissions=0;
        for (int pos=0;pos<length;) {
            int rows=std::min(length-pos,1024);
            auto* R=residual.data()+size_t(pos)*flash::RW;
            const auto* inj=gate.data()+size_t(pos)*4;
            auto* part=partials.data()+size_t(pos)*flash::H;
            int first=owned?rows*rank/4:0, stop=owned?rows*(rank+1)/4:rows;
            std::string prefix="r"+std::to_string(rank)+"-p"+std::to_string(pos)+"-";
            mixer={(mix/prefix).string(),stop-first,compute_stream,{},pos+first,rank,owned,
                   R+size_t(first)*flash::RW};
            finish_mixer(inj+size_t(first)*4+(fault=="wrong-mixer"),x.data(),nullptr);
            for (int off=0;off<rows;) {
                int tile_rows=std::min(rows-off,512);
                prefix="r"+std::to_string(rank)+"-p"+std::to_string(pos+off)+"-";
                auto& a=attn_output;
                a.prefix=(proj/prefix).string();
                a.position=pos+off; a.rank=rank; a.rows=tile_rows;
                a.output=part+size_t(off)*flash::H;
                snapshot(a.prefix+"projected",a.output,flash::H*sizeof(float),a.rows,compute_stream);
                a.valid=fault!="invalid-projection";
                a.combines=a.projections=1;
                a.launches.push_back({});
                close_output();
                off+=tile_rows;
            }
            if (fault=="late-expert") before_draft_experts();
            position=pos;
            const int previous_drains=drains, previous_calls=calls;
            in_collective=true;
            const bool accepted=allreduce_add_hc(R,inj,part+(fault=="wrong-partial"),rows,flash::H,comm,
                                                  rank,ctr,copy_stream,24,owned);
            in_collective=false;
            assert(accepted==(fault!="declined") && drains==previous_drains && calls==previous_calls+1);
#ifdef QFN_CAPTURE_FFN_MIXER
            if (!ffn_mode.empty() && ffn_mode!="missing-call" &&
                    (owned || ffn_mode=="separate" || pos+rows==length)) {
                int offset=(owned || ffn_mode=="separate")?pos+first:0;
                int count=(owned || ffn_mode=="separate")?stop-first:length;
                simulate_ffn(residual.data()+size_t(offset)*flash::RW,injection.data()+size_t(offset)*4,
                             mixed.data()+size_t(offset)*flash::H,
                             ffn_mode=="no-xh"?nullptr:packed.data()+size_t(offset)*flash::H,
                             rank,offset,count,owned);
            }
#endif
            ++submissions;
            pos+=rows;
        }
        before_draft_experts();
#ifdef QFN_CAPTURE_ROUTER
        if (!router_fault.empty()) simulate_router(rank,length,owned,residual.data(),mixed.data());
#endif
        end();
        // When observation was declined or disabled the application owns the stream drain.
        if (!commands.empty()) cudaStreamSynchronize(copy_stream);
        const auto error=cap/("r"+std::to_string(rank)+"-p0-error");
        assert(fs::exists(error)==(fault!="ok" && fault!="disabled"));
        assert(submissions==(length==64?1:2));
    }
}
#endif

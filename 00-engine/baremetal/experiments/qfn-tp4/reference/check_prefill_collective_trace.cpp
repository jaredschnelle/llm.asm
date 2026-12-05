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
#include <filesystem>
#include <functional>

namespace fs=std::filesystem;
namespace {
const auto copy_stream=reinterpret_cast<cudaStream_t>(1);
const auto compute_stream=reinterpret_cast<cudaStream_t>(2);
std::vector<std::function<void()>> commands;
std::string fault;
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
    if (stream==copy_stream && fault=="copy-error") return cudaErrorInvalidValue;
    if (stream==copy_stream) commands.push_back([=]{std::memcpy(dst,src,n);});
    else { assert(stream==compute_stream); std::memcpy(dst,src,n); }
    return cudaSuccess;
}
extern "C" cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
    assert(!in_collective);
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

int main(int argc,char** argv) {
    using namespace prefill_trace;
    assert(argc==5);
    const fs::path dir=argv[1];
    const int length=std::stoi(argv[2]);
    assert(length==64 || length==1094);
    const bool owned=std::stoi(argv[3])!=0;
    fault=argv[4];
    const auto cap=dir/"collective", proj=dir/"projection", mix=dir/"mixer";
    for (auto path:{cap,proj,mix}) fs::create_directories(path);
    std::vector<float> residual(size_t(length)*flash::RW),gate(size_t(length)*4+1,2.f);
    std::vector<float> partials(size_t(length)*flash::H), x(size_t(length)*flash::H);
    Comm comm; comm.ngpu=4;
    CommCounters ctr{};
    for (int rank=0;rank<4;++rank) {
        for (int i=0;i<length;++i) {
            std::fill_n(&residual[size_t(i)*flash::RW],flash::RW,float(i%31));
            std::fill_n(&partials[size_t(i)*flash::H],flash::H,float(i%16+rank));
        }
        start=0; batch=length;
        start_reductions(fault=="disabled"?nullptr:cap.c_str(),start,batch,rank);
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
            ++submissions;
            pos+=rows;
        }
        before_draft_experts();
        end();
        // When observation was declined or disabled the application owns the stream drain.
        if (!commands.empty()) cudaStreamSynchronize(copy_stream);
        const auto error=cap/("r"+std::to_string(rank)+"-p0-error");
        assert(fs::exists(error)==(fault!="ok" && fault!="disabled"));
        assert(submissions==(length==64?1:2));
    }
}
#endif

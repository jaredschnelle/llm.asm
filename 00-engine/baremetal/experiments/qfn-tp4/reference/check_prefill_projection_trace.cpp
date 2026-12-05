// CPU regression driver for the CUPTI decoder and boundary sampler. All pointers
// reference host arrays. Link the two copy operations locally for this test only.
#include "prefill_projection_trace.cpp"
#include <cassert>
#include <bit>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>

static cudaStream_t expected_stream=nullptr;

extern "C" cudaError_t cudaMemcpyAsync(void* dst,const void* src,size_t n,cudaMemcpyKind kind,cudaStream_t stream) {
    assert(!expected_stream || stream==expected_stream);
    assert(kind==cudaMemcpyDeviceToHost);
    std::memcpy(dst,src,n);
    return cudaSuccess;
}
extern "C" cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
    assert(!expected_stream || stream==expected_stream);
    return cudaSuccess;
}

namespace prefill_trace {
void emit(const char* name, int x,int y,int threads,void** args,int api,cudaStream_t stream=nullptr,unsigned z=1,unsigned smem=0) {
    CUpti_CallbackData call{};
    call.callbackSite=CUPTI_API_ENTER;
    call.symbolName=name;
    auto X=unsigned(x),Y=unsigned(y),T=unsigned(threads);
    cuLaunchKernel_params regular{nullptr,X,Y,z,T,1,1,smem,stream,args,nullptr};
    cuLaunchKernel_ptsz_params ptsz{nullptr,X,Y,z,T,1,1,smem,stream,args,nullptr};
    CUlaunchConfig config{};
    config.hStream=stream;
    config.sharedMemBytes=smem;
    config.gridDimX=X; config.gridDimY=Y; config.gridDimZ=z;
    config.blockDimX=T; config.blockDimY=config.blockDimZ=1;
    cuLaunchKernelEx_params ex{&config,nullptr,args,nullptr};
    cuLaunchKernelEx_ptsz_params exptsz{&config,nullptr,args,nullptr};
    const void* params[]={&regular,&ptsz,&ex,&exptsz};
    CUpti_CallbackId ids[]={CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel,CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz,
                            CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx,CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz};
    call.functionParams=params[api];
    callback(nullptr,CUPTI_CB_DOMAIN_DRIVER_API,ids[api],&call);
}

// The direct and packed W8 APIs place their FP32 destination and row count at
// different parameter indices. Exercise the real CUPTI decoder on each form.
void check_small_launches() {
    int word=0;
    const void* dst=&word;
    batch=32;
    tile.rows=32;
    for (int api=0;api<4;api++) {
        int rows=8;
        void* direct[8]={nullptr,nullptr,nullptr,nullptr,nullptr,&dst,nullptr,&rows};
        emit("gemv_w8_kernel",160,1,160,direct,api);
        assert(tile.launches.back().output==dst && tile.launches.back().rows==8);
        for (int nt : {2,3,4}) {
            rows=8*nt;
            emit("xpack_kernel",10*nt,1,256,nullptr,api);
            assert(tile.launches.back().output==nullptr && tile.launches.back().rows==0);
            void* packed[7]={nullptr,nullptr,nullptr,nullptr,&dst,nullptr,&rows};
            emit("gemv_w8p_kernel",160,1,160,packed,api);
            assert(tile.launches.back().output==dst && tile.launches.back().rows==rows);
        }
    }
    end();
}


#ifdef QFN_PREFILL_QKV
// A split GEMV must advance the BF16 source and FP32 destination by the
// same number of rows, even though the two row widths differ.
void check_index_split() {
    const int rows=36, k=flash::H, width=640;
    std::vector<uint16_t> x(rows*k);
    std::vector<float> y(rows*width);
    int dummy_weight;
    const void* weights=&dummy_weight;
    auto stream=reinterpret_cast<cudaStream_t>(uintptr_t(1));
    auto submit=[&](int source_row,int destination_row,int count) {
        const void* source=x.data()+source_row*k;
        const void* destination=y.data()+destination_row*width;
        int columns=k, ldy=width;
        size_t split_stride=0;
        void* args[]={&weights,&columns,&source,&columns,&destination,&ldy,&count,&split_stride};
        emit(count==32?"gemv_w16_kernelILi4EE":"gemv_w16_kernelILi1EE",40,1,256,args,3,stream);
    };
    for (int tail_destination : {32,0,31}) {
        batch=rows;
        idx={"test",weights,x.data(),y.data(),rows,stream,true,false,true,0,{}};
        submit(0,0,32);
        submit(32,tail_destination,4);
        emit("k_qsa_prep",1,rows,256,nullptr,3,stream);
        assert(idx.valid==(tail_destination==32));
    }
    end();
}
#endif

void mock_activations(int token,uint16_t* x,uint16_t* xh) {
    for(int col=0;col<flash::H;col++) {
        float v=float((token+col)%181-90)/8;
        x[col]=uint16_t(std::bit_cast<uint32_t>(v)>>16);
        int perm=(col&~63)|(col&1)|((col>>2)&14)|((col&6)<<3);
        xh[perm]=std::bit_cast<uint16_t>(static_cast<_Float16>(v/16));
    }
}

#ifdef QFN_PREFILL_QKV
void check_query_dispatch() {
    constexpr int rank=2;
    int pos=0,rows=64;
    float q=0,ring=0,outbox=0;
    unsigned seq=0,flag=0,other_flag=0;
    auto stream=reinterpret_cast<cudaStream_t>(uintptr_t(1));
    const int* location=&pos;
    const float* buffer=&q;
    const void* none=nullptr;
    const std::vector<std::string> faults={"ok","staged send","no producer","duplicate producer","consumer first","duplicate consumer",
            "wrong width","wrong stream","bad rows","wrong position","wrong local ring","wrong local flags",
            "wrong counter","wrong plan","missing owner prep","incomplete local queries","wrong sender grid",
            "wrong reader grid","null args","wrong query","outbox passed as consumer","unsupported consumer"};
    for (int api=0;api<4;++api) for (const auto& fault:faults) {
        bool staged=fault=="outbox passed as consumer" || fault=="staged send";
        QueryExchangeArgs tx{},rx{};
        tx.recv[rank]=staged?&outbox:&ring;
        tx.flags[rank]=&flag;tx.seq=&seq;
        rx=tx; rx.recv[rank]=&ring;
        flash::Plan plan;plan.rank=rank;plan.ngpu=4;plan.q0=6*rank;plan.q1=plan.q0+6;
        qkv.stream=stream;qkv.rows=rows;
        heads.rank=rank;heads.primary=1;heads.buffer=&q;heads.position=&pos;
        heads.peer_mask=staged?0:15^(1<<rank);
        receiver={"test",&ring,&flag,&seq};
        const char* name=staged?send_half:local_half;
        const char* consumer=tc2_half;
        int count=rows;
        buffer=&q;location=&pos;
        if (fault=="bad rows") ++count;
        if (fault=="wrong query") buffer=&ring;
        if (fault=="wrong plan") plan.q1=6;
        if (fault=="missing owner prep") heads.primary=0;
        if (fault=="incomplete local queries") heads.peer_mask=0;
        if (fault=="wrong position") location=nullptr;
        if (fault=="wrong local ring") tx.recv[rank]=&outbox;
        if (fault=="wrong local flags") tx.flags[rank]=&other_flag;
        if (fault=="wrong counter") rx.seq=&other_flag;
        if (fault=="wrong width") consumer=tc2_float;
        if (fault=="outbox passed as consumer") rx.recv[rank]=&outbox;
        if (fault=="unsupported consumer") consumer="unknown_consumer";
        void* producer[]={&buffer,&count,&tx,&plan};
        void* reader[]={&buffer,&none,&none,&none,&none,&location,&none,&plan,&rx,&count,&none,&none};
        auto produce=[&]{emit(name,3,fault=="wrong sender grid"?1:16,256,
                              fault=="null args"?nullptr:producer,api,stream);};
        auto consume=[&]{emit(consumer,12,2,128,reader,api,fault=="wrong stream"?nullptr:stream,
                              1,fault=="wrong reader grid"?0:50688);};
        batch=rows;
        if (fault=="consumer first") consume();
        if (fault!="no producer") produce();
        if (fault=="duplicate producer") produce();
        consume();
        if (fault=="duplicate consumer") consume();
        assert((receiver.valid && receiver.producer!=0 && receiver.consumers==1)==(fault=="ok" || fault=="staged send"));
        end();
    }
}

void emit_preparation(int rank,int owner,int rows,cudaStream_t stream,const void* src,
                      const void* qn,const void* kn,const int* position,float* buffer) {
    flash::Plan plan;
    plan.rank=rank; plan.ngpu=4; plan.q0=6*rank; plan.q1=plan.q0+6;
    int ld=owner==rank?4096:4608, count=6, first=6*owner;
    const void* none=nullptr;
    void* args[]={&src,&ld,&qn,&kn,&position,&buffer,&none,&none,&none,&none,&plan,&count,&first,&none,&none,&none};
    emit(prep_kernel,owner==rank?10:6,rows,256,args,rank,stream);
}
#endif

#ifdef QFN_PREFILL_QKV
void check_partial_dispatch() {
    constexpr int rank=2;
    int rows=64;
    float output=0, other=0;
    auto stream=reinterpret_cast<cudaStream_t>(uintptr_t(1));
    for (int api=0;api<4;++api) {
        for (const std::string fault : {"ok","defer","no producer","other destination","second split",
                "other source","different rows","wrong stripe","wrong send stream","wrong send grid",
                "wrong combine grid","no send","duplicate send","combine first","missing combine",
                "duplicate combine","wrong combine width","deferred full precision","deferred with combine",
                "unsupported scorer","duplicate scorer","wrong rank","no args"}) {
            const bool deferred=fault=="defer" || fault.starts_with("deferred");
            const bool half=deferred && fault!="deferred full precision";
            batch=rows; qkv.rows=rows; qkv.stream=stream; heads.rank=rank; receiver.consumers=1;
            partial={"test",&output};
            flash::Plan plan{};
            plan.rank=rank; plan.ngpu=4; plan.q0=rank*6; plan.q1=plan.q0+6;
            plan.period=64; plan.own0=32; plan.own=16;
            std::array<float*,8> dst{fault=="other destination"?&other:&output};
            if (fault=="second split") dst[1]=&other;
            void* score[]={nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,dst.data(),&plan};
            const float* source=fault=="other source"?&other:&output;
            int count=fault=="different rows"?rows+1:rows;
            void* send[]={&source,&count,nullptr,&plan};
            void* combine[]={&source,&count,nullptr,nullptr,nullptr,nullptr,nullptr,&plan};
            auto produce=[&]{emit(fault=="unsupported scorer"?"unknown":tc2_float,12,2,128,score,api,stream,1,50688);};
            auto ship=[&]{emit(half?send_part16:send_part,3,fault=="wrong send grid"?15:16,256,
                               fault=="no args"?nullptr:send,api,fault=="wrong send stream"?nullptr:stream);};
            auto merge=[&]{emit(half || fault=="wrong combine width"?combine_part16:combine_part,
                                6,rows,fault=="wrong combine grid"?128:256,combine,api,stream);};
            if (fault!="no producer") produce();
            if (fault=="duplicate scorer") produce();
            if (fault=="wrong stripe") ++plan.own0;
            if (fault=="wrong rank") ++plan.rank;
            if (fault=="combine first") merge();
            if (fault!="no send") ship();
            if (fault=="duplicate send") ship();
            if ((!deferred && fault!="missing combine") || fault=="deferred with combine") merge();
            if (fault=="duplicate combine") merge();
            assert(partial.complete(deferred)==(fault=="ok" || fault=="defer"));
            end();
        }
    }
}

void check_output_dispatch() {
    float scores=0,gates=0,bad=0;
    uint16_t combined=0,elsewhere=0;
    int rows=64,rank=2;
    auto stream=reinterpret_cast<cudaStream_t>(uintptr_t(3));
    for (int api=0;api<4;++api) {
        for (const std::string fault : {"ok","no combine","duplicate","wrong width","wrong stream","wrong grid",
                "wrong partial","wrong gate","wrong input stride","wrong destination","wrong output stride",
                "wrong gate offset","wrong rank","wrong row count","null arguments","wrong projection input",
                "wrong projection rows","wrong projection stream","null projection output"}) {
            batch=rows;
            auto& a=attn_output;
            a.prefix="test";a.rank=rank;a.rows=rows;a.stream=stream;
            a.scores=&scores;a.gates=&gates;a.combined=&combined;
            partial.send_width=2;
            flash::Plan plan{};
            plan.ngpu=4;plan.rank=fault=="wrong rank"?1:rank;plan.q0=rank*6;plan.q1=plan.q0+6;
            int ld=fault=="wrong input stride"?1536:4096;
            int ldo=fault=="wrong output stride"?2560:1536;
            int off=fault=="wrong gate offset"?0:1536;
            int n=fault=="wrong row count"?rows-1:rows;
            const float* src=fault=="wrong partial"?&bad:&scores;
            const float* gate=fault=="wrong gate"?&bad:&gates;
            const void* dst=fault=="wrong destination"?&elsewhere:&combined;
            void* args[]={&src,&n,&gate,&ld,&dst,&ldo,nullptr,&plan,&off};
            auto submit=[&]{emit(fault=="wrong width"?combine_part:combine_part16,6,rows,
                fault=="wrong grid"?128:256,fault=="null arguments"?nullptr:args,
                api,fault=="wrong stream"?nullptr:stream);};
            if (fault!="no combine") submit();
            if (fault=="duplicate") submit();
            if (fault=="ok") {
                assert(a.valid && a.combines==1 && a.width==2);
            } else {
                assert(!begin_output_rows(fault=="wrong projection input"?&elsewhere:&combined,
                    fault=="null projection output"?nullptr:&bad,fault=="wrong projection rows"?63:rows,
                    fault=="wrong projection stream"?nullptr:stream));
            }
            end();
        }
    }
    // Keep both slots occupied, then resume them in reverse order. A back
    // with mismatched state must invalidate that slot's receipt.
    for (const std::string fault : {"ok","scores","gates","rank","rows","stream","destination"}) {
        for (int slot=0;slot<2;++slot) {
            auto& a=output_pending[slot];
            a.prefix=std::to_string(slot);a.slot=slot;a.deferred=true;
            a.scores=&scores;a.gates=&gates;a.stream=stream;a.rank=rank;a.rows=rows;
        }
        for (int slot : {1,0}) {
            assert(resume_output(slot,fault=="scores"?&bad:&scores,fault=="gates"?&bad:&gates,
                                 fault=="destination"?nullptr:&combined,fault=="rank"?1:rank,
                                 fault=="rows"?1:rows,fault=="stream"?nullptr:stream));
            assert(attn_output.valid==(fault=="ok") && attn_output.slot==slot &&
                   attn_output.prefix==std::to_string(slot) && output_pending[slot].prefix.empty());
            attn_output=OutputTrace{};
        }
        end();
    }
}

void emit_output_combine(int rank,int pos,int rows,cudaStream_t stream,const float* scores,
                         const float* gates,uint16_t* combined) {
    flash::Plan plan{};
    plan.rank=rank; plan.ngpu=4; plan.q0=6*rank; plan.q1=plan.q0+6;
    plan.period=768; plan.own=192; plan.own0=rank*192;
    int stride=4096,width=1536,gate=1536;
    QueryExchangeArgs exchange{};
    void* args[]={&scores,&rows,&gates,&stride,&combined,&width,&exchange,&plan,&gate};
    emit(pos==1024?combine_part:combine_part16,6,rows,256,args,rank,stream);
}

void mock_output_rows(int rank,int pos,int rows,cudaStream_t stream,uint16_t* combined,float* projected) {
    const bool observing=begin_output_rows(combined,projected,rows,stream);
    assert(observing);
    // Change both endpoint inputs after the entry snapshot.
    for (int off : {0,rows-1}) std::fill_n(combined+off*1536,1536,0xffff);
    int k=1536,n=2560;
    void* args[]={nullptr,nullptr,&k,&n,nullptr,nullptr,&projected,&n,&rows};
    if (pos==512)
        emit("k_rows_gemmILb1ELi32E",40,(rows+31)/32,128,args,rank,stream);
    else {
        emit("k_x_to_r8",rows,1,96,nullptr,rank,stream);
        emit("k_rows_q",(rows+127)/128,20,256,args,rank,stream,1,101376);
    }
    for (int off : {0,rows-1}) for(int j=0;j<2560;++j)
        projected[off*2560+j]=float(rank*10000+(pos+off)*8-j);
    finish_output_rows();
    for (int off : {0,rows-1}) std::fill_n(projected+off*2560,2560,-9999.f);
}

void mock_partial_exchange(int rank,int pos,int rows,cudaStream_t stream,flash::Plan& plan,float* data,
                           const float* gates,uint16_t* combined) {
    const bool half=pos!=1024;
    const float* src=data;
    QueryExchangeArgs exchange{};
    void* send[]={&src,&rows,&exchange,&plan};
    emit(half?send_part16:send_part,3,std::min(16,(rows+3)/4),256,send,rank,stream);
    if (pos!=512) emit_output_combine(rank,pos,rows,stream,src,gates,combined);
    for (int off : {0,rows-1}) {
        const int length=pos+off+1;
        const int keys=(length/plan.period)*plan.own+
                       std::clamp(length%plan.period-plan.own0,0,plan.own);
        for (int h=0;h<24;++h) {
            float* head=data+(off*24+h)*258;
            for (int j=0;j<256;++j) head[j]=keys?float((pos+off)*8+rank+h+j):0.f;
            head[256]=keys?float(-7+h):-std::numeric_limits<float>::infinity();
            head[257]=float(keys);
        }
    }
}
#endif

void observe_attention(int rank) {
    auto stream=reinterpret_cast<cudaStream_t>(uintptr_t(1+rank));
    expected_stream=stream;
    for(int pos : {0,512,1024}) {
        if(pos!=512) {
            start=next_qsa=pos;
            batch=pos==0 ? 1024 : 70;
        }
        int rows=std::min(batch,512);
        std::vector<uint16_t> x(rows*flash::H,0xffff),xh(rows*flash::H,0xffff);
        for(int i : {0,rows-1})
            mock_activations(pos+i,x.data()+i*flash::H,xh.data()+i*flash::H);
        sample_qsa(rank,&pos,rows,x.data(),xh.data(),stream);
#ifdef QFN_PREFILL_QKV
        if (std::getenv("QFN_PREFILL_QKV")) {
            std::vector<float> output(rows*4096,-999.f);
            std::vector<float> index(rows*640,-999.f);
            const void* weight=&rows;
            std::vector<float> qb(rows*28*256,-777.f), extras(18*256);
            uint16_t qn=1, kn=2;
            bind_prepared_heads(rank,qb.data(),extras.data(),&qn,&kn,&pos,nullptr);
            const bool capture_slots=std::getenv("QFN_PREFILL_QUERY_RECEIVE")!=nullptr;
            std::vector<float> ring(capture_slots?2*4*flash::PFM*6*flash::HD:0,-991.f);
            unsigned seq=pos==0?6:pos==512?17:0xffffffffu;
            std::array<unsigned,4> flags{};
            if (capture_slots) bind_query_receiver(ring.data(),flags.data(),&seq);
            const bool capture_part=std::getenv("QFN_PREFILL_ATTENTION_PARTIALS")!=nullptr;
            std::vector<float> scores(capture_part?rows*24*258:0,-993.f);
            bind_attention_partials(scores.data());
            const bool capture_out=std::getenv("QFN_PREFILL_ATTENTION_OUTPUT")!=nullptr;
            const int slot=(rank+pos/512)%2;
            std::vector<uint16_t> combined(capture_out?rows*1536:0);
            std::vector<float> projected(capture_out?rows*2560:0);
            bind_attention_output(output.data(),combined.data(),slot);
            if (capture_out)
                for (int off : {0,rows-1}) for (int j=0;j<1536;++j)
                    combined[off*1536+j]=0x3800+((rank*47+pos+off+j)%1024);
            bind_index(weight,index.data(),640,flash::H);
            assert(!begin_qkv(xh.data(),output.data(),rows,stream,6*rank,6*(rank+1)));
            assert(!begin_qkv(x.data(),output.data(),rows-1,stream,6*rank,6*(rank+1)));
            assert(!begin_qkv(x.data(),output.data(),rows,nullptr,6*rank,6*(rank+1)));
            assert(begin_qkv(x.data(),output.data(),rows,stream,6*rank,6*(rank+1)));
            const void* dest=output.data();
            void* args[9]={nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,&dest,nullptr,&rows};
            emit("off_stream",1,1,1,nullptr,rank);
            emit("k_x_to_r8",rows,1,160,nullptr,rank,stream);
            emit("k_rows_q",(rows+127)/128,32,256,args,rank,stream,1,101376);
            for (int i : {0,rows-1})
                for (int col=0;col<4096;col++)
                    output[i*4096+col]=float(4*((pos+i)*4096+col)+(col<3072 ? rank : 0));
            finish_qkv();
            if (std::getenv("QFN_PREFILL_INDEX")) {
                const void *input=x.data(), *result=index.data(), *scales=nullptr;
                int k=flash::H, ld=640;
                void* matrix[]={&weight,&scales,&k,&ld,&input,&k,&result,&ld,&rows};
                emit("off_stream",1,1,1,nullptr,rank);
                emit("k_rows_gemmILb0ELi32E",10,(rows+31)/32,128,matrix,rank,stream);
                emit_preparation(rank,rank,rows,stream,output.data(),&qn,&kn,&pos,qb.data());
                void* reader[]={&result,&ld};
                emit("k_idx_prep_rows",rows,1,128,reader,rank,stream);
                // Exercise both actual policies. Later query-only launches
                // fill foreign heads; the owner slice and replicated K/V stay live.
                if (pos!=512 && !(capture_slots && pos==1024)) for (int peer=0;peer<4;++peer) {
                    if (peer==rank) continue;
                    const float* src=extras.data()+(peer-(peer>rank))*6*256;
                    emit_preparation(rank,peer,rows,stream,src,&qn,&kn,&pos,qb.data());
                }
                for (int row : {0,rows-1}) {
                    float* dest=qb.data()+row*28*256;
                    for (int i=0;i<1536;++i)
                        dest[rank*1536+i]=float(4*((pos+row)*4096+i)+rank+1);
                    for (int i=0;i<1024;++i)
                        dest[24*256+i]=output[row*4096+3072+i]+(i<512 ? 0.5f : 0.f);
                }
                if (capture_slots) {
                    // The simulated consumer reads its own ring, including for remote sends.
                    int mode=pos==0?3:pos==512?2:1;
                    QueryExchangeArgs exchange{};
                    exchange.recv[rank]=ring.data(); exchange.flags[rank]=flags.data(); exchange.seq=&seq;
                    const float* source=qb.data();
                    flash::Plan plan;
                    plan.rank=rank;plan.ngpu=4;plan.q0=rank*6;plan.q1=rank*6+6;
                    const int* where=&pos;const void* none=nullptr;
                    void* producer[]={&source,&rows,&exchange,&plan};
                    plan.period=768; plan.own=192; plan.own0=rank*plan.own;
                    std::array<float*,8> outputs{scores.data()};
                    void* reader[]={&source,&none,&none,&none,&none,&where,outputs.data(),&plan,&exchange,&rows,&none,&none};
                    emit(mode==1?send_query:mode==2?send_half:local_half,3,std::min(16,(rows+3)/4),256,producer,rank,stream);
                    emit(mode==1?tc2_float:tc2_half,12,(rows+31)/32,128,reader,rank,stream,1,50688);
                    if (capture_part) mock_partial_exchange(rank,pos,rows,stream,plan,scores.data(),output.data(),combined.data());
                    ++seq;
                    for (int owner=0;owner<4;++owner) {
                        if (owner!=rank) flags[owner]=seq;
                        float* slot=ring.data()+((seq%2)*4+owner)*flash::PFM*1536;
                        for (int row : {0,rows-1}) for (int col=0;col<1536;++col) {
                            float v=float(2*(pos+row)+(col%197)+owner)/32.f;
                            if (mode==3 && rank==1 && owner==2 && row==0 && col==0) v+=0.5f;
                            if (owner==rank || mode==3)
                                qb[(row*28+6*owner)*256+col]=v;
                            if (owner==rank) continue;
                            if (mode==1) slot[row*1536+col]=v;
                            else {
                                auto value=static_cast<_Float16>(v/16.f);
                                std::memcpy(reinterpret_cast<unsigned char*>(slot)+2*(row*1536+col),&value,2);
                            }
                        }
                    }
                }
                for (int row : {0,rows-1})
                    for (int col=0;col<640;col++) index[row*640+col]=float((pos+row)*640+col);
            }
            std::fill(output.begin(),output.end(),-998.f);
            if (capture_out && pos!=512)
                mock_output_rows(rank,pos,rows,stream,combined.data(),projected.data());
            end_qsa(pos==512);
            if (capture_out && pos==512) {
                assert(!resume_output(slot^1,scores.data(),output.data(),combined.data(),rank,rows,stream));
                assert(resume_output(slot,scores.data(),output.data(),combined.data(),rank,rows,stream));
                emit_output_combine(rank,pos,rows,stream,scores.data(),output.data(),combined.data());
                mock_output_rows(rank,pos,rows,stream,combined.data(),projected.data());
                close_output();
                assert(!resume_output(slot,scores.data(),output.data(),combined.data(),rank,rows,stream));
            }
            assert(!begin_qkv(x.data(),output.data(),rows,stream,6*rank,6*(rank+1)));
        }
#endif
    }
    end();
    sample_qsa(rank,nullptr,1,nullptr,nullptr,stream);
    expected_stream=nullptr;
}

void observe(int rank,int pos,int n,const std::vector<int>& tokens,bool owned) {
    // Only first and last rows get copied. Scratch values depend on position,
    // so swapping the head/tail or lane order changes the independent add check.
    std::vector<float> fe(n*flash::H),fh(n*flash::RW),out(n*flash::RW);
    std::vector<unsigned short> en(n*flash::H,0x3f80),hn(n*flash::RW,0x4000);
    for (int i : {0,n-1}) {
        for (int j=0;j<flash::H;j++) fe[i*flash::H+j]=float(j+pos+i)*0.125f;
        for (int j=0;j<flash::RW;j++) {
            fh[i*flash::RW+j]=float(j-213)*0.5f;
            out[i*flash::RW+j]=fe[i*flash::H+j%flash::H]+fh[i*flash::RW+j];
        }
    }
    // Split at 1024 like the stock unit policy; keep the base of the final
    // batch nonzero to exercise absolute position recovery on the fallback.
    start=owned ? 0 : 1024;
    batch=owned ? 1024 : 70;
    const void* ptrs[]={nullptr,tokens.data()+pos,nullptr,nullptr,nullptr,en.data(),hn.data()};
    void* args[7];
    for(int i=0;i<7;i++) args[i]=&ptrs[i];
    emit("k_mtp_prep",n,5,256,args,rank);
    const void* dest=fe.data();
    int matrix_rows=n;
    void* product_args[9]={nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,&dest,nullptr,&matrix_rows};
    emit("k_rows_gemm",40,(n+31)/32,128,product_args,rank);
    dest=fh.data(); matrix_rows=n*flash::HC;
    emit("k_rows_q",(matrix_rows+127)/128,20,256,product_args,rank);
    ptrs[0]=fe.data(); ptrs[1]=fh.data(); ptrs[2]=out.data();
    emit("k_mtp_comb",n,1,512,args,rank);
    auto stream=reinterpret_cast<cudaStream_t>(uintptr_t(1+rank));
    if (sample(rank,tokens.data()+start,out.data(),n,stream,owned)) {
        // The production wrapper calls finish_mixer only after the stock work returns.
        std::vector<float> injection(n*flash::HC);
        std::vector<uint16_t> x(n*flash::H),xh(n*flash::H);
        for (int i : {0,n-1}) {
            for(int lane=0;lane<flash::HC;lane++) injection[i*flash::HC+lane]=float(pos+i+lane);
            mock_activations(pos+i,x.data()+i*flash::H,xh.data()+i*flash::H);
        }
        emit("off_stream",1,1,1,nullptr,rank);
        emit("k_hcd_pf2",3,16,224,nullptr,rank,stream,(n+31)/32);
        if (owned) {
            emit("k_fx_to_f",256,1,256,nullptr,rank,stream);
            emit("k_fx_to_f",64,1,256,nullptr,rank,stream);
        }
        emit("k_hc_mid_pf",n,1,352,nullptr,rank,stream);
        emit("k_hcu_pf2",80,1,256,nullptr,rank,stream);
        finish_mixer(injection.data(),x.data(),xh.data());
        assert(mixer.rows==0);
    }
    assert(tile.rows==0);
    end();
}
}

// A one-row dispatch may have only the required BF16 destination.
void check_optional_mixer(const std::string& directory) {
    using namespace prefill_trace;
    const std::string prefix=directory+"/single-";
    std::vector<uint16_t> x(flash::H,0x4000);
    mixer={prefix,1,nullptr,{}};
    finish_mixer(nullptr,x.data(),nullptr);
    std::ifstream geometry(prefix+"launches");
    std::string fields;
    assert(std::getline(geometry,fields) && fields=="outputs x");
    std::ifstream stored(prefix+"x",std::ios::binary);
    std::vector<uint16_t> actual(x.size());
    assert(stored.read(reinterpret_cast<char*>(actual.data()),actual.size()*2) && actual==x);
    assert(stored.peek()==std::ifstream::traits_type::eof());
    assert(!std::ifstream(prefix+"xh") && !std::ifstream(prefix+"inj"));
}

int main(int argc,char** argv) {
    if (argc<4 || argc>6) return 2;
    if (argc==6) check_optional_mixer(argv[5]);
    if (argc>=5) setenv("QFN_PREFILL_MIXER",argv[4],1);
    prefill_trace::check_small_launches();
#ifdef QFN_PREFILL_QKV
    prefill_trace::check_index_split();
    prefill_trace::check_query_dispatch();
    prefill_trace::check_partial_dispatch();
    prefill_trace::check_output_dispatch();
#endif
    std::ifstream input(argv[1]);
    std::vector<int> ids; std::string field;
    while(std::getline(input,field,',')) ids.push_back(std::stoi(field));
    assert(ids.size()==1094);
    ids.erase(ids.begin()); ids.push_back(std::stoi(argv[2]));
    setenv("QFN_PREFILL_PROJECTIONS",argv[3],1);
    for(int rank=0;rank<4;rank++) {
        prefill_trace::observe(rank,256*rank,256,ids,true);
        prefill_trace::observe(rank,1024,70,ids,false);
        prefill_trace::observe_attention(rank);
    }
}

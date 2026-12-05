// CPU regression driver for the CUPTI decoder and boundary sampler. All pointers
// reference host arrays. Link the two copy operations locally for this test only.
#include "prefill_projection_trace.cpp"
#include <cassert>
#include <bit>
#include <cstdint>
#include <fstream>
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
                if (pos!=512) for (int peer=0;peer<4;++peer) {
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
                for (int row : {0,rows-1})
                    for (int col=0;col<640;col++) index[row*640+col]=float((pos+row)*640+col);
            }
            std::fill(output.begin(),output.end(),-998.f);
            end_qsa();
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

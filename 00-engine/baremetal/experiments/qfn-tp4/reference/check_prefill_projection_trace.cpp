// CPU regression driver for the CUPTI decoder and boundary sampler. All pointers
// reference host arrays. Link the two copy operations locally for this test only.
#include "prefill_projection_trace.cpp"
#include <cassert>
#include <fstream>
#include <sstream>

extern "C" cudaError_t cudaMemcpyAsync(void* dst,const void* src,size_t n,cudaMemcpyKind kind,cudaStream_t) {
    assert(kind==cudaMemcpyDeviceToHost);
    std::memcpy(dst,src,n);
    return cudaSuccess;
}
extern "C" cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }

namespace prefill_trace {
void emit(const char* name, int x,int y,int threads,void** args,int api) {
    CUpti_CallbackData call{};
    call.callbackSite=CUPTI_API_ENTER;
    call.symbolName=name;
    unsigned smem=0;
    auto X=unsigned(x),Y=unsigned(y),T=unsigned(threads);
    cuLaunchKernel_params regular{nullptr,X,Y,1,T,1,1,smem,nullptr,args,nullptr};
    cuLaunchKernel_ptsz_params ptsz{nullptr,X,Y,1,T,1,1,smem,nullptr,args,nullptr};
    CUlaunchConfig config{};
    config.gridDimX=X; config.gridDimY=Y; config.gridDimZ=1;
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
    sample(rank,tokens.data()+start,out.data(),n,nullptr,owned);
    assert(tile.rows==0);
    end();
}
}

int main(int argc,char** argv) {
    if (argc!=4) return 2;
    prefill_trace::check_small_launches();
    std::ifstream input(argv[1]);
    std::vector<int> ids; std::string field;
    while(std::getline(input,field,',')) ids.push_back(std::stoi(field));
    assert(ids.size()==1094);
    ids.erase(ids.begin()); ids.push_back(std::stoi(argv[2]));
    setenv("QFN_PREFILL_PROJECTIONS",argv[3],1);
    for(int rank=0;rank<4;rank++) {
        prefill_trace::observe(rank,256*rank,256,ids,true);
        prefill_trace::observe(rank,1024,70,ids,false);
    }
}

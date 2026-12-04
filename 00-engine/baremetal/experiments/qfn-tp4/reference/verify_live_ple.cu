// Run the stock layer 1 n-gram injection on the actual opening after layer 0.
#include "reference_io.cuh"
#include <cstring>
using namespace flash;

constexpr int rows=4;
const std::string prefix="model.language_model.layers.1.ple.";

template<class T>
void load_tensor(const SafeTensors& st, const std::string& name, const char* dtype,
                 std::vector<long long> shape, Device<T>& out) {
    const auto& t=st.get(prefix+name);
    require(t.dtype==dtype && t.shape==shape && t.nbytes==out.count*sizeof(T),"PLE tensor layout differs");
    ck(cudaMemcpy(out.p,t.data,t.nbytes,cudaMemcpyHostToDevice));
}

struct Projection {
    int n;
    Device<uint4> q;
    Device<bf16> scales;
    Projection(const SafeTensors& st, const std::string& name, int out) :
        n(out), q(n*H/32), scales(n*H/128) {
        Device<int32_t> raw(n*H/8);
        Device<bf16> scale(n*H/128);
        load_tensor(st,name+".weight_packed","I32",{n,H/8},raw);
        load_tensor(st,name+".weight_scale","BF16",{n,H/128},scale);
        repack_w4(raw.p,scale.p,n,H,q.p,scales.p,nullptr);
        ck(cudaDeviceSynchronize());
    }
    void run(const Device<__half>& xh, Device<float>& y) {
        gemv_w4h(W4{q.p,scales.p,n,H,false},xh.p,H,y.p,n,rows,nullptr);
    }
};

template<class T>
void check_or_save(const fs::path& out, const char* name, const Device<T>& memory, bool first) {
    auto values=memory.get(memory.count);
    const auto filename=out/name;
    if(first) {
        std::ofstream file(filename,std::ios::binary);
        file.exceptions(std::ios::failbit|std::ios::badbit);
        append(file,values);
    } else {
        const auto expected=read<T>(filename,values.size());
        require(!std::memcmp(expected.data(),values.data(),values.size()*sizeof(T)),"PLE differs across GPUs");
    }
}

int main(int argc,char** argv) try {
    require(argc==6,"Usage: verify MODEL_LAYER CUBIN NGRAM_ROWS LAYER0_RESIDUAL NEW_DIR");
    const fs::path output=argv[5];
    require(fs::create_directory(output),"Use a fresh output directory");
    SafeTensors st; st.open(argv[1]);
    const auto gathered=read<bf16>(argv[3],rows*H);
    const auto input=read<float>(argv[4],rows*RW);
    int rank=0;
    for(const char* pci:{"0000:84:00.0","0000:81:00.0","0000:83:00.0","0000:82:00.0"}) {
        int gpu;
        ck(cudaDeviceGetByPCIBusId(&gpu,pci)); ck(cudaSetDevice(gpu)); ck(cudaFree(nullptr));
        CUmodule module;
        CUfunction gate,conv;
        ck(cuModuleLoad(&module,argv[2]));
        ck(cuModuleGetFunction(&gate,module,"_ZN5flash10k_ple_gateEPKfS1_S1_PK13__nv_bfloat16S4_S4_PfS5_"));
        ck(cuModuleGetFunction(&conv,module,"_ZN5flash10k_ple_convEPKfS1_PK13__nv_bfloat16PfS5_PKiS5_ib"));
        Device<bf16> x(rows*H),nk(RW),nq(RW),nc(RW),cw(RW*4);
        load_tensor(st,"norm_key.weight","BF16",{RW},nk);
        load_tensor(st,"norm_query.weight","BF16",{RW},nq);
        load_tensor(st,"norm_conv.weight","BF16",{RW},nc);
        load_tensor(st,"conv1d.weight","BF16",{RW,1,4},cw);
        Projection kp(st,"key_proj",RW), vp(st,"value_proj",H);
        Device<__half> xh(rows*H);
        Device<float> key(rows*RW),val(rows*H),r(rows*RW),gv(rows*RW),gvn(rows*RW);
        x.put(gathered); r.put(input);
        xh_pack(x.p,H,H,rows,xh.p,H,nullptr);
        kp.run(xh,key); vp.run(xh,val);
        void* gate_args[]={&key.p,&val.p,&r.p,&nk.p,&nq.p,&nc.p,&gv.p,&gvn.p};
        ck(cuLaunchKernel(gate,HC,rows,1,256,1,1,0,nullptr,gate_args,nullptr));
        Device<float> history(9*RW),pending(rows*RW);
        Device<int> commits(1);
        int m=rows; bool now=false;
        ck(cudaMemset(history.p,0,history.count*4));
        ck(cudaMemset(pending.p,0xff,pending.count*4));
        ck(cudaMemset(commits.p,0,sizeof(int)));
        void* args[]={&gv.p,&gvn.p,&cw.p,&history.p,&pending.p,&commits.p,&r.p,&m,&now};
        ck(cuLaunchKernel(conv,RW/256,1,1,256,1,1,0,nullptr,args,nullptr));
        ck(cudaDeviceSynchronize());
        auto result=r.get(r.count), hist=history.get(history.count);
        auto pend=pending.get(pending.count), expected=gvn.get(gvn.count);
        require(memcmp(result.data(),input.data(),result.size()*4)!=0,"Residual did not change");
        for(float f:result) require(std::isfinite(f),"Nonfinite PLE output");
        for(float f:hist) require(f==0 && !std::signbit(f),"Opening committed history changed");
        require(!memcmp(pend.data(),expected.data(),pend.size()*4),"Pending history differs from the normalized gate");
        const bool first=rank==0;
        check_or_save(output,"key.q",kp.q,first); check_or_save(output,"key.s",kp.scales,first);
        check_or_save(output,"val.q",vp.q,first); check_or_save(output,"val.s",vp.scales,first);
        check_or_save(output,"x.f16",xh,first); check_or_save(output,"key.f32",key,first); check_or_save(output,"val.f32",val,first);
        check_or_save(output,"gate.f32",gv,first); check_or_save(output,"pending.f32",pending,first);
        check_or_save(output,"residual.f32",r,first);
        ck(cuModuleUnload(module));
        std::cout<<"PASS opening layer 1 PLE on rank "<<rank++<<", 40960 residuals and deferred history words\n";
    }
} catch(const std::exception& e) { std::cerr<<e.what()<<"\n"; return 1; }

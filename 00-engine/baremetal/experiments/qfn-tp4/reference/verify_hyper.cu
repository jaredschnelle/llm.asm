// Exercise the original loader and the stock decode kernels against the offline hyperconnection bundle.
#include "reference_io.cuh"
#include <iomanip>
#include <sstream>
#include <unistd.h>
using namespace flash;

const bf16* B(const SafeTensors& st,const std::string& key) {
    const auto& t=st.get(key);
    require(t.dtype=="BF16","Unexpected checkpoint dtype");
    return static_cast<const bf16*>(static_cast<const void*>(t.data));
}
constexpr int down_bytes=HCD_ROWS*RW, up_bytes=RW*LOWRANK;
constexpr int down_scales=down_bytes/128, up_scales=up_bytes/64;
constexpr size_t bundle_bytes=RW*2+down_bytes+down_scales*2+up_bytes+up_scales*2;
struct Stock {
    Device<bf16> norm{RW}, ds{down_scales};
    Device<uint4> dq{down_bytes/16}, uq{up_bytes/16};
    Device<__half> us{up_scales};
};
void verify(const SafeTensors& st,const std::string& pre,bool inject,const fs::path& file,Stock& w) {
    const auto bytes=read<char>(file,bundle_bytes);
    size_t cursor=0;
    auto compare=[&](const void* p,size_t n,const char* part) {
        if(n>bytes.size()-cursor || std::memcmp(bytes.data()+cursor,p,n))
            throw std::runtime_error(file.filename().string()+" differs in "+part);
        cursor+=n;
    };
    auto* norm=B(st,pre+"hc_norm.weight");
    compare(norm,RW*2,"norm"); ck(cudaMemcpy(w.norm.p,norm,RW*2,cudaMemcpyHostToDevice));
    auto verify_down=[&](const std::vector<bf16>& dh) {
        Device<bf16> src(dh.size()); src.put(dh);
        quantize_w8(src.p,HCD_ROWS,RW,w.dq.p,w.ds.p,nullptr);
        auto q=w.dq.get(w.dq.count); auto s=w.ds.get(w.ds.count);
        compare(q.data(),down_bytes,"down weights"); compare(s.data(),down_scales*2,"down scales");
    };
#include "stock_hc_loader.inc"
    compare(qb.data(),qb.size(),"up weights"); compare(sb.data(),sb.size()*2,"up scales");
    require(cursor==bytes.size(),"Unexpected trailing data");
    ck(cudaMemcpy(w.uq.p,qb.data(),qb.size(),cudaMemcpyHostToDevice)); w.us.put(sb);
}

void save(const fs::path& file,const void* p,size_t n) {
    std::ofstream out(file,std::ios::binary); out.exceptions(std::ios::failbit|std::ios::badbit);
    out.write(static_cast<const char*>(p),n);
}

struct MixedRows {
    std::vector<bf16> x;
    std::vector<__half> xhalf;
    std::vector<float> gate;
};

struct Mixer {
    CUmodule module;
    CUfunction down, mid, up;
    explicit Mixer(const fs::path& cubin) {
        ck(cuModuleLoad(&module,cubin.c_str()));
        ck(cuModuleGetFunction(&down,module,"_ZN5flash7k_hcd_sILi1EEEvPK5uint4PK13__nv_bfloat16PKfPfiS8_S8_"));
        ck(cuModuleGetFunction(&mid,module,"_ZN5flash12k_hc_mid_decEPKfPfP6__halfS2_S2_S1_S1_NS_8SteerArgE"));
        ck(cuModuleGetFunction(&up,module,"_ZN5flash5k_hcuILi1EEEvPK5uint4PK6__halfPKfS8_S8_PK13__nv_bfloat16PfPS9_PS4_iSC_S6_S8_"));
    }
    ~Mixer() { cuModuleUnload(module); }
    Mixer(const Mixer&) = delete;

    MixedRows run(Stock& w, const std::vector<float>& residual, int m) {
        require(m >= 1 && m <= 4 && residual.size() == size_t(m)*RW, "Invalid decode mixer dimensions");
        for (float value : residual) require(std::isfinite(value), "Non-finite mixer input");
        Device<float> r(m*RW),partial(m*HC*10*HCD_ROWS),rinv(m*HC),inj(m*HC);
        Device<__half> hh(m*LOWRANK),xh(m*H);
        Device<bf16> x(m*H);
        r.put(residual);
        ck(cudaMemset(x.p,0xff,x.count*sizeof(bf16)));
        ck(cudaMemset(xh.p,0xff,xh.count*sizeof(__half)));
        ck(cudaMemset(inj.p,0xff,inj.count*sizeof(float)));
        void* nil=nullptr;
        void* da[]={&w.dq.p,&w.ds.p,&r.p,&partial.p,&m,&nil,&nil};
        ck(cuLaunchKernel(down,HCD_ROWS/16,HC*20/2/4,1,128,1,1,0,nullptr,da,nullptr));
        flash::SteerArg steer{};
        void* ma[]={&partial.p,&r.p,&hh.p,&rinv.p,&inj.p,&nil,&nil,&steer};
        ck(cuLaunchKernel(mid,m,1,1,512,1,1,0,nullptr,ma,nullptr));
        void* ua[]={&w.uq.p,&w.us.p,&nil,&nil,&r.p,&w.norm.p,&nil,&x.p,&xh.p,&m,&nil,&hh.p,&rinv.p};
        ck(cuLaunchKernel(up,((RW/16)+7)/8,1,1,256,1,1,0,nullptr,ua,nullptr));
        ck(cudaDeviceSynchronize());
        auto xx=x.get(x.count); auto xhalf=xh.get(xh.count); auto gate=inj.get(inj.count);
        for(auto v:xx) require(std::isfinite(__bfloat162float(v)),"Non-finite mixed input");
        for(auto v:xhalf) require(std::isfinite(__half2float(v)),"Non-finite FP16 mixed input");
        for(auto v:gate) require(std::isfinite(v),"Non-finite injection gate");
        require(r.get(r.count)==residual,"HC unexpectedly modified its input residual");
        return {std::move(xx), std::move(xhalf), std::move(gate)};
    }
};

void layer0(Stock& w,const fs::path& cubin,const fs::path& source,const fs::path& folder) {
    // The saved input is the first stream of verified stock k_embed, in prompt order.
    auto single=read<float>(source,3212*H);
    const auto ids=read<int>(source.parent_path()/"decode-ids.i32",3212);
    const auto diff=std::mismatch(ids.begin(),ids.begin()+1094,ids.begin()+1606);
    require(diff.first!=ids.begin()+1094,"Expected a differing prompt token");
    const int first_diff=static_cast<int>(diff.first-ids.begin());
    std::vector<bf16> previous;
    Mixer mixer(cubin);
    for(int start:{0,std::min(first_diff,1090)}) for(int which=0;which<2;++which) {
        int m=4;
        std::vector<float> residual(m*RW);
        for(int t=0;t<m;++t) for(int s=0;s<HC;++s)
            std::copy_n(single.data()+(which*1606+start+t)*H,H,residual.data()+t*RW+s*H);
        const auto [xx, xhalf, gate] = mixer.run(w, residual, m);
        if(which==0) previous=xx;
        else {
            for(int t=0;t<m;++t) {
                const bool equal=std::memcmp(previous.data()+t*H,xx.data()+t*H,H*sizeof(bf16))==0;
                require(equal==(ids[start+t]==ids[1606+start+t]),"Mixed inputs disagree with prompt row identity");
            }
        }
        std::string prefix="prompt-"+std::to_string(which)+"-pos-"+std::to_string(start)+"-";
        save(folder/(prefix+"x.bf16"),xx.data(),xx.size()*2);
        save(folder/(prefix+"xh.f16"),xhalf.data(),xhalf.size()*2);
        save(folder/(prefix+"inject.f32"),gate.data(),gate.size()*4);
        std::cout<<"Layer 0 stock hyperconnection, November prompt "<<which<<", positions "<<start<<" through "<<start+3
                 <<": 4 rows, BF16 and FP16 inputs + injection coefficients saved\n";
    }
    std::cout<<"PASS first differing position "<<first_diff<<", token IDs "<<*diff.first<<" and "<<*diff.second
             <<"; distinct mixed row verified, shared tokens matched exactly.\n";
}

int main(int argc,char** argv) try {
    if (argc == 8 && (std::string(argv[1]) == "--mtp-attention" || std::string(argv[1]) == "--mtp-attention-single")) {
        const int max_rows = std::string(argv[1]) == "--mtp-attention-single" ? 1 : 4;
        const fs::path model=argv[2], pack=argv[3], inputs=argv[5], out=argv[7];
        require(!fs::exists(out), "Use a new draft mixer output directory");
        const fs::path partial=out.string()+".partial-"+std::to_string(getpid());
        int gpu;
        ck(cudaDeviceGetByPCIBusId(&gpu,argv[6]));
        ck(cudaSetDevice(gpu));
        ck(cudaFree(nullptr));
        SafeTensors mtp;
        mtp.open((model/"mtp.safetensors").string());
        mtp.open((model/"mtp-int4.safetensors").string());
        Stock weights;
        verify(mtp,"mtp.layers.0.attn_hyper_connection.",true,pack/"mtp-attn.bin",weights);
        Mixer mixer(argv[4]);
        require(fs::create_directory(partial), "Could not create draft mixer capture directory");
        for (int m=1; m<=max_rows; ++m) {
            const auto name="rows-"+std::to_string(m);
            const auto residual=read<float>(inputs/name/"draft-residual.f32",size_t(m)*RW);
            const auto mixed=mixer.run(weights,residual,m);
            const auto dir=partial/name;
            require(fs::create_directory(dir), "Could not create row output");
            save(dir/"x.bf16",mixed.x.data(),mixed.x.size()*sizeof(bf16));
            save(dir/"xh.f16",mixed.xhalf.data(),mixed.xhalf.size()*sizeof(__half));
            save(dir/"inject.f32",mixed.gate.data(),mixed.gate.size()*sizeof(float));
        }
        fs::rename(partial,out);
        std::cout<<"PASS stock draft attention mixer on "<<argv[6]<<" for row counts 1 through "<<max_rows<<"\n";
        return 0;
    }
    require(argc==6,"Usage: verify_hyper MODEL PACKED FLASH_CUBIN EMBED_REFERENCE NEW_OUTPUT");
    const fs::path model=argv[1],pack=argv[2],out=argv[5];
    require(fs::create_directory(out),"Use a new output directory");
    int gpu; ck(cudaDeviceGetByPCIBusId(&gpu,"0000:81:00.0")); ck(cudaSetDevice(gpu)); ck(cudaFree(nullptr));
    Stock w;
    for(int i=0;i<LAYERS;++i) {
        std::ostringstream number; number<<std::setw(2)<<std::setfill('0')<<i;
        SafeTensors st; st.open((model/("layer-"+number.str()+".safetensors")).string());
        for(const std::string kind:{"attn","mlp"}) {
            auto pre="model.language_model.layers."+std::to_string(i)+"."+kind+"_hyper_connection.";
            verify(st,pre,true,pack/("L"+number.str()+"-"+kind+".bin"),w);
            if(i==0 && kind=="attn") layer0(w,argv[3],argv[4],out);
        }
    }
    SafeTensors base,mtp; base.open((model/"base.safetensors").string());
    verify(base,"model.language_model.hyper_connection_mixer.",false,pack/"final.bin",w);
    mtp.open((model/"mtp-int4.safetensors").string());
    for(const std::string kind:{"attn","mlp"})
        verify(mtp,"mtp.layers.0."+kind+"_hyper_connection.",true,pack/("mtp-"+kind+".bin"),w);
    verify(mtp,"mtp.hyper_connection_mixer.",false,pack/"mtp-final.bin",w);
    std::cout<<"PASS 100 hyperconnections: "<<100*bundle_bytes<<" bytes matched the pinned host loader and CUDA quantizer.\n";
} catch(const std::exception& e) {std::cerr<<e.what()<<"\n";return 1;}

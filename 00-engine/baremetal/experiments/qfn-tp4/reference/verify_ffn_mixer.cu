// Compare Chevron's fused pending-update mixer against a separately updated residual.
#include "reference_io.cuh"
#include <algorithm>
#include <cstring>
using namespace flash;


struct Mixer {
    Device<bf16> norm{RW}, ds{HCD_ROWS*RW/128};
    Device<uint4> dq{HCD_ROWS*RW/16}, uq{RW*LOWRANK/16};
    Device<__half> us{RW*LOWRANK/64};
};
struct Outputs {
    std::vector<float> r, gate, pending;
    std::vector<bf16> x;
    std::vector<__half> xh;
};
template<class T> void write_bytes(std::ofstream& out, const std::vector<T>& v) {
    out.write(reinterpret_cast<const char*>(v.data()), v.size()*sizeof(T));
}
template<class T> bool same(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size()==b.size() && std::memcmp(a.data(),b.data(),a.size()*sizeof(T))==0;
}

int main(int argc, char** argv) try {
    const bool captured = argc>1 && std::string(argv[1])=="--rows";
    require(captured ? argc==10 : argc==7,"Usage: verify PACKED_MIXER CUBIN EMBED_REFERENCE ATTENTION_GATE REDUCED OUTPUT or --rows ROWS PACKED_MIXER CUBIN BEFORE GATE SUM EXPECTED NEW_OUTPUT");
    const int rows = captured ? std::stoi(argv[2]) : 4;
    require(rows>=1 && rows<=4,"Expected one through four rows");
    if (captured) argv+=2;
    const fs::path output = argv[captured ? 7 : 6];
    require(!fs::exists(output),"Use a fresh output file");
    int gpu;
    ck(cudaDeviceGetByPCIBusId(&gpu,"0000:81:00.0")); ck(cudaSetDevice(gpu)); ck(cudaFree(nullptr));
    Mixer w;
    std::ifstream weights(argv[1],std::ios::binary);
    auto upload = [&](auto& device) {
        using T = std::remove_pointer_t<decltype(device.p)>;
        std::vector<T> data(device.count);
        weights.read(reinterpret_cast<char*>(data.data()), data.size()*sizeof(T));
        require(bool(weights),"Incomplete FFN mixer weights");
        device.put(data);
    };
    upload(w.norm); upload(w.dq); upload(w.ds); upload(w.uq); upload(w.us);
    require(weights.peek()==std::ifstream::traits_type::eof(),"Trailing weights");
    auto prior=read<float>(argv[4],rows*HC);
    auto y=read<float>(argv[5],(captured?rows:7)*H);
    y.resize(rows*H);
    std::vector<float> residual(rows*RW), expected(rows*RW);
    if (captured) {
        residual=read<float>(argv[3],rows*RW);
        expected=read<float>(argv[6],rows*RW);
    } else {
        const auto first=read<float>(argv[3],3212*H);
        for(int t=0;t<rows;t++) for(int stream=0;stream<HC;stream++)
            std::copy_n(first.data()+t*H,H,residual.data()+t*RW+stream*H);
    }
    for(int t=0;t<rows;t++) for(int stream=0;stream<HC;stream++) for(int d=0;d<H;d++) {
        const auto i=t*RW+stream*H+d;
        const float updated=std::fma(prior[t*HC+stream],y[t*H+d],residual[i]);
        require(std::isfinite(updated),"Nonfinite attention residual");
        if (captured) require(std::memcmp(&updated,&expected[i],4)==0,"Independent residual differs from the supplied capture");
        else expected[i]=updated;
    }
    CUmodule module;
    CUfunction down,mid,up;
    ck(cuModuleLoad(&module,argv[2]));
    ck(cuModuleGetFunction(&down,module,"_ZN5flash7k_hcd_sILi1EEEvPK5uint4PK13__nv_bfloat16PKfPfiS8_S8_"));
    ck(cuModuleGetFunction(&mid,module,"_ZN5flash12k_hc_mid_decEPKfPfP6__halfS2_S2_S1_S1_NS_8SteerArgE"));
    ck(cuModuleGetFunction(&up,module,"_ZN5flash5k_hcuILi1EEEvPK5uint4PK6__halfPKfS8_S8_PK13__nv_bfloat16PfPS9_PS4_iSC_S6_S8_"));
    if (captured) {
        CUfunction write;
        ck(cuModuleGetFunction(&write,module,"_ZN5flash10k_hc_writeEPfPKfS0_"));
        Device<float> r(rows*RW),gate(rows*HC),accumulator(rows*H);
        r.put(residual); gate.put(prior); accumulator.put(y);
        void* args[]={&r.p,&gate.p,&accumulator.p};
        ck(cuLaunchKernel(write,rows,1,1,512,1,1,0,nullptr,args,nullptr));
        ck(cudaDeviceSynchronize());
        require(same(r.get(r.count),expected),"Stock k_hc_write disagrees with the expected residual");
        require(same(accumulator.get(accumulator.count),std::vector<float>(rows*H)),"Stock k_hc_write failed to clear the accumulator");
    }
    auto run = [&](bool fused) {
        Device<float> r(rows*RW), gate(rows*HC), pending(rows*H), part(rows*HC*10*HCD_ROWS), rinv(rows*HC);
        Device<__half> hh(rows*LOWRANK), xh(rows*H); Device<bf16> x(rows*H);
        r.put(fused?residual:expected); gate.put(prior);
        if(fused) pending.put(y);
        float* yp=fused?pending.p:nullptr;
        void* nil=nullptr;
        int m=rows;
        void* da[]={&w.dq.p,&w.ds.p,&r.p,&part.p,&m,&yp,&gate.p};
        ck(cuLaunchKernel(down,HCD_ROWS/16,10,1,128,1,1,0,nullptr,da,nullptr));
        flash::SteerArg steer{}; steer.li=-1;
        void* ma[]={&part.p,&r.p,&hh.p,&rinv.p,&gate.p,&yp,&gate.p,&steer};
        ck(cuLaunchKernel(mid,rows,1,1,512,1,1,0,nullptr,ma,nullptr));
        void* ua[]={&w.uq.p,&w.us.p,&nil,&nil,&r.p,&w.norm.p,&nil,&x.p,&xh.p,&m,&yp,&hh.p,&rinv.p};
        ck(cuLaunchKernel(up,80,1,1,256,1,1,0,nullptr,ua,nullptr)); ck(cudaDeviceSynchronize());
        return Outputs{r.get(r.count),gate.get(gate.count),pending.get(pending.count),x.get(x.count),xh.get(xh.count)};
    };
    auto fused=run(true), independent=run(false);
    if (!captured) require(!same(residual,expected),"Pending update had no effect");
    require(same(fused.r,expected),"Fused residual differs from independent multiply-add");
    require(same(fused.pending,std::vector<float>(rows*H)),"Consumed accumulator was not cleared");
    require(same(fused.gate,independent.gate)&&same(fused.x,independent.x)&&same(fused.xh,independent.xh),
            "Fused and standalone mixer outputs differ");
    if (captured) {
        for (auto value : fused.x) require(std::isfinite(__bfloat162float(value)),"Nonfinite BF16 mixer output");
        for (auto value : fused.xh) require(std::isfinite(__half2float(value)),"Nonfinite FP16 mixer output");
        for (auto value : fused.gate) require(std::isfinite(value),"Nonfinite injection gate");
    }
    std::ofstream out(output,std::ios::binary); out.exceptions(std::ios::badbit|std::ios::failbit);
    write_bytes(out,fused.r); write_bytes(out,fused.gate); write_bytes(out,fused.x); write_bytes(out,fused.xh);
    out.close(); ck(cuModuleUnload(module));
    std::cout<<"PASS "<<rows*RW<<" updated residuals, "<<rows*HC<<" gates, "<<rows*H
             <<" BF16 and "<<rows*H<<" FP16 activations, "<<rows*H<<" cleared accumulator words\n";
} catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}

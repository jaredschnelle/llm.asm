// Verify the pending FFN residual update that Chevron flushes before layer 1's PLE.
#include "reference_io.cuh"
#include <cstring>
int main(int argc,char** argv) try {
    require(argc==5 && !fs::exists(argv[4]),"Usage: verify MIXER_FIXTURE EXPERT_SUM CUBIN NEW_REFERENCE");
    constexpr int m=4, streams=4, h=2560;
    const auto fixture=read<char>(argv[1],204864);
    const auto sum=read<float>(argv[2],m*h);
    std::vector<float> r(m*streams*h), inj(m*streams);
    std::memcpy(r.data(),fixture.data(),r.size()*4);
    std::memcpy(inj.data(),fixture.data()+r.size()*4,inj.size()*4);
    auto reference=r;
    for(int t=0;t<m;t++) for(int s=0;s<streams;s++) for(int d=0;d<h;d++) {
        size_t i=(t*streams+s)*h+d;
        reference[i]=std::fma(inj[t*streams+s],sum[t*h+d],r[i]);
    }
    for(const char* pci:{"0000:84:00.0","0000:81:00.0","0000:83:00.0","0000:82:00.0"}) {
        int gpu; ck(cudaDeviceGetByPCIBusId(&gpu,pci)); ck(cudaSetDevice(gpu)); ck(cudaFree(nullptr));
        CUmodule mod; CUfunction update;
        ck(cuModuleLoad(&mod,argv[3])); ck(cuModuleGetFunction(&update,mod,"_ZN5flash10k_hc_writeEPfPKfS0_"));
        Device<float> res(r.size()),gate(inj.size()),y(sum.size()); res.put(r);gate.put(inj);y.put(sum);
        void* args[]={&res.p,&gate.p,&y.p};
        ck(cuLaunchKernel(update,m,1,1,512,1,1,0,nullptr,args,nullptr)); ck(cudaDeviceSynchronize());
        auto result=res.get(res.count), cleared=y.get(y.count);
        require(!std::memcmp(result.data(),reference.data(),result.size()*4),"Stock residual differs");
        for(float v:cleared) require(v==0.f && !std::signbit(v),"Accumulator did not clear to positive zero");
        ck(cuModuleUnload(mod));
    }
    std::ofstream out(argv[4],std::ios::binary); out.exceptions(std::ios::badbit|std::ios::failbit);
    append(out,reference); out.close();
    std::cout<<"PASS stock layer 0 exit residual on four GPUs, 40960 FP32 words and 10240 cleared accumulator words each\n";
} catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}

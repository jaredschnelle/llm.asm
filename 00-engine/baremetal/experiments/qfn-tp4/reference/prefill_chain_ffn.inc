// Bind the mixer producer to the same draft MoE's inputs before scratch reuse.
struct ChainFFN {
    static constexpr char up_kernel[]="_ZN5flash5k_hcuILi1EEEvPK5uint4PK6__halfPKfS8_S8_PK13__nv_bfloat16PfPS9_PS4_iSC_S6_S8_";
    std::string prefix;
    const void *q=nullptr,*scale=nullptr,*norm=nullptr,*residual=nullptr,*gate=nullptr,*bf16=nullptr,*fp16=nullptr;
    static constexpr std::array<size_t,4> sizes={40960,16,5120,5120};
    static constexpr std::array<const char*,4> fields={"residual","injection","x","xh"};
    std::array<std::vector<unsigned char>,4> produced;
    bool mid=false,up=false,ready=false,done=false,valid=true;

    void launch(const char* name,std::array<unsigned,7> grid,void** args,bool matched) {
        if (prefix.empty() || !name) return;
        const bool is_mid=!std::strcmp(name,"_ZN5flash12k_hc_mid_decEPKfPfP6__halfS2_S2_S1_S1_NS_8SteerArgE") ||
                          !std::strcmp(name,"_ZN5flash20k_stargate_hc_mid_pfEPKfPfP6__halfS2_S2_S1_S1_NS_8SteerArgEPKcmi");
        const bool is_up=!std::strcmp(name,up_kernel);
        if (!is_mid && !is_up) return;
        valid &= matched && !ready && !up && args;
        if (!valid) return;
        auto ptr=[&](int i){const void* value;std::memcpy(&value,args[i],sizeof(value));return value;};
        if (is_mid) {
            valid &= !mid && args[4] && grid[3]==512;
            if (valid) {gate=ptr(4);valid &= gate!=nullptr;}
            mid=true;
            return;
        }
        valid &= grid==std::array<unsigned,7>{80,1,1,256,1,1,0};
        for (int i:{0,1,4,5,6,7,8,9}) valid &= args[i]!=nullptr;
        if (!valid) return;
        q=ptr(0); scale=ptr(1); residual=ptr(4); norm=ptr(5); bf16=ptr(7); fp16=ptr(8);
        if (!mid) gate=ptr(6);
        else valid &= ptr(6)==nullptr;
        valid &= q && scale && residual && norm && gate && bf16 && fp16 && bf16!=fp16 &&
                 *static_cast<const int*>(args[9])==1;
        up=true;
    }
    void capture(bool consumer,bool matched,const void* res,const void* inj,const void* x,const void* xh,cudaStream_t stream) {
        if (prefix.empty()) return;
        valid &= matched && stream && up && !done && ready==consumer && res==residual && inj==gate && x==bf16 && xh==fp16;
        if (!valid) return;
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const void* pointers[]={res,inj,x,xh};
        for (size_t i=0;i<sizes.size();++i) {
            std::vector<unsigned char> raw(sizes[i]);
            CUDA_CHECK(cudaMemcpy(raw.data(),pointers[i],raw.size(),cudaMemcpyDefault));
            if (consumer) {
                if (raw!=produced[i]) {valid=false;return;}
                write_file(prefix+fields[i],raw.data(),raw.size());
            } else produced[i]=std::move(raw);
        }
        if (consumer) done=true; else ready=true;
    }
    void finish() {
        if (!prefix.empty() && (!done || !valid)) {
            const char error[]="Missing or inconsistent chained FFN mixer producer or MoE consumer";
            write_file(prefix+"error",error,sizeof(error)-1);
        }
    }
};

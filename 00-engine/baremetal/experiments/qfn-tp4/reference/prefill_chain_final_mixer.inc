// Observe the single-row mixer between the explicit carry copy and the draft head.
struct ChainFinalMixer {
    static constexpr char down[]="_ZN5flash7k_hcd_sILi1EEEvPK5uint4PK13__nv_bfloat16PKfPfiS8_S8_";
    static constexpr char mid[]="_ZN5flash12k_hc_mid_decEPKfPfP6__halfS2_S2_S1_S1_NS_8SteerArgE";
    static constexpr char prefetch[]="_ZN5flash20k_stargate_hc_mid_pfEPKfPfP6__halfS2_S2_S1_S1_NS_8SteerArgEPKcmi";
    enum Phase { waiting,down_stage,mid_stage,up_stage,produced,head,complete };
    Phase phase=waiting;
    FinalMixerBuffers buffers{};
    const int* draft_output=nullptr;
    std::string prefix;
    bool valid=true,uses_prefetch=false;
    std::array<unsigned char,5120> row{};

    void begin(const FinalMixerBuffers& b,bool matched) {
        if (prefix.empty()) return;
        valid &= matched && phase==waiting && draft_output && b.down_weights && b.down_scales && b.up_weights &&
                 b.up_scales && b.norm && b.residual && b.partial && b.hidden && b.inverse && b.hu && b.hss &&
                 b.injection && b.x && b.xh && b.x!=b.xh;
        buffers=b;
        phase=down_stage;
    }
    void launch(const char* name,const std::array<unsigned,7>& grid,void** args,bool matched) {
        if (prefix.empty() || !valid || !name || phase<down_stage || phase>produced) return;
        if (!std::strstr(name,"k_hcd") && !std::strstr(name,"hc_mid") && !std::strstr(name,"k_hcu")) return;
        const auto& b=buffers;
        auto ptr=[&](int i,const void* expected){
            const void* actual;
            if (!args[i]) return false;
            std::memcpy(&actual,args[i],sizeof(actual));
            return actual==expected;
        };
        auto geometry=[&](unsigned x,unsigned y,unsigned threads){
            return grid==std::array<unsigned,7>{x,y,1,threads,1,1,0};
        };
        if (!args || !matched) {valid=false;return;}
        if (phase==down_stage && !std::strcmp(name,down)) {
            valid=geometry(21,10,128) && ptr(0,b.down_weights) && ptr(1,b.down_scales) &&
                  ptr(2,b.residual) && ptr(3,b.partial) && args[4] && *static_cast<const int*>(args[4])==1 &&
                  ptr(5,nullptr) && ptr(6,b.injection);
            phase=mid_stage;
        } else if (phase==mid_stage && (!std::strcmp(name,mid) || !std::strcmp(name,prefetch))) {
            uses_prefetch=!std::strcmp(name,prefetch);
            valid=geometry(uses_prefetch?9:1,1,512) && ptr(0,b.partial) && ptr(1,b.residual) &&
                  ptr(2,b.hidden) && ptr(3,b.inverse) && ptr(4,nullptr) && ptr(5,nullptr) && ptr(6,b.injection) &&
                  args[7] && static_cast<const flash::SteerArg*>(args[7])->li<0;
            if (uses_prefetch)
                valid &= ptr(8,b.up_weights) && args[9] && *static_cast<const size_t*>(args[9])==3276800 &&
                         args[10] && *static_cast<const int*>(args[10])==1;
            phase=up_stage;
        } else if (phase==up_stage && !std::strcmp(name,ChainFFN::up_kernel)) {
            valid=geometry(80,1,256) && ptr(0,b.up_weights) && ptr(1,b.up_scales) &&
                  ptr(2,b.hu) && ptr(3,b.hss) && ptr(4,b.residual) && ptr(5,b.norm) &&
                  ptr(6,nullptr) && ptr(7,b.x) && ptr(8,b.xh) && args[9] && *static_cast<const int*>(args[9])==1 &&
                  ptr(10,nullptr) && ptr(11,b.hidden) && ptr(12,b.inverse);
            phase=produced;
        } else valid=false;
    }
    void output(bool matched,cudaStream_t st) {
        if (prefix.empty()) return;
        valid &= matched && phase==produced && st;
        if (!valid) return;
        std::array<unsigned char,40960> residual;
        std::array<unsigned char,5120> xh;
        CUDA_CHECK(cudaStreamSynchronize(st));
        CUDA_CHECK(cudaMemcpy(residual.data(),buffers.residual,residual.size(),cudaMemcpyDefault));
        CUDA_CHECK(cudaMemcpy(row.data(),buffers.x,row.size(),cudaMemcpyDefault));
        CUDA_CHECK(cudaMemcpy(xh.data(),buffers.xh,xh.size(),cudaMemcpyDefault));
        const unsigned variant=uses_prefetch?1:0;
        write_file(prefix+"residual",residual.data(),residual.size());
        write_file(prefix+"x",row.data(),row.size());
        write_file(prefix+"xh",xh.data(),xh.size());
        write_file(prefix+"prefetch",&variant,sizeof(variant));
        phase=head;
    }
    void consume(const void* x,const int* dst,bool matched,cudaStream_t st) {
        if (prefix.empty()) return;
        valid &= matched && phase==head && st && x==buffers.x && dst==draft_output;
        if (!valid) return;
        std::array<unsigned char,5120> current;
        CUDA_CHECK(cudaStreamSynchronize(st));
        CUDA_CHECK(cudaMemcpy(current.data(),x,current.size(),cudaMemcpyDefault));
        valid=current==row;
        if (valid) write_file(prefix+"head-input",current.data(),current.size());
        phase=complete;
    }
    void finish() const {
        if (!prefix.empty() && (!valid || phase!=complete)) {
            const char error[]="Missing or inconsistent chained final mixer or draft-head input";
            write_file(prefix+"error",error,sizeof(error)-1);
        }
    }
};

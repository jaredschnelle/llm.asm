// hc_write launches the collective. hc_read or an explicit flush consumes y_.
struct ChainResidual {
    std::string prefix,consumer_kernels;
    const float *partial=nullptr,*sum=nullptr,*residual=nullptr,*injection=nullptr;
    const void* updated=nullptr;
    cudaStream_t stream=nullptr;
    int owner=-1,index=-1;
    unsigned mode=0;
    bool explicit_flush=false;
    bool peer_flag=false,writing=false,waiting=false,reading=false,done=false,valid=true;

    template<size_t N>
    void snapshot(const char* field,const float* device) {
        std::array<float,N> host;
        CUDA_CHECK(cudaMemcpy(host.data(),device,sizeof(host),cudaMemcpyDefault));
        write_file(prefix+field,host.data(),sizeof(host));
    }
    void begin_write(bool matched,int rank,int idx,const float* part,const float* y,cudaStream_t st) {
        valid &= matched && !writing && !waiting && !reading && !done && part && y && part!=y && st;
        writing=true; owner=rank; index=idx; partial=part; sum=y; stream=st;
        if (!valid) return;
        CUDA_CHECK(cudaStreamSynchronize(stream));
        snapshot<2560>("partial",partial);
        snapshot<2560>("initial",sum);
    }
    void launch(const char* name,std::array<unsigned,7> grid,void** args,cudaStream_t st) {
        if (!name) return;
        if (reading && explicit_flush &&
            (st!=stream || std::strcmp(name,"_ZN5flash10k_hc_writeEPfPKfS0_") ||
             grid!=std::array<unsigned,7>{1,1,1,512,1,1,0})) {
            valid=false;return;
        }
        if (reading && st==stream) {
            consumer_kernels+=name; consumer_kernels+='\n';
            const bool flush=!std::strcmp(name,"_ZN5flash10k_hc_writeEPfPKfS0_");
            const bool mid=!std::strcmp(name,"_ZN5flash12k_hc_mid_decEPKfPfP6__halfS2_S2_S1_S1_NS_8SteerArgE");
            const bool prefetch=!std::strcmp(name,"_ZN5flash20k_stargate_hc_mid_pfEPKfPfP6__halfS2_S2_S1_S1_NS_8SteerArgEPKcmi");
            const bool down=!std::strcmp(name,"_ZN5flash5k_hcdILi1EEEvPK5uint4PK13__nv_bfloat16PKfPfS9_iS8_S8_S9_");
            if (flush || mid || prefetch || down) {
                const int yidx=flush?2:down?6:5, ridx=flush?0:down?2:1, iidx=flush?1:down?7:6;
                valid &= args && args[yidx] && args[ridx] && args[iidx];
                if (!valid) return;
                auto ptr=[&](int i){const void* value;std::memcpy(&value,args[i],sizeof(value));return value;};
                // A down kernel may follow flush_y with its optional pending input disabled.
                if (!ptr(yidx)) return;
                valid &= !updated && ptr(yidx)==sum && ptr(ridx)==residual && ptr(iidx)==injection;
                if (down) valid &= args[8] && args[5] && *static_cast<const int*>(args[5])==1;
                if (!valid) return;
                updated=down ? ptr(8) : residual;
            }
        }
        if (!writing || !std::strstr(name,"allreduce")) return;
        constexpr char base[]="_ZN39_GLOBAL__N__eb309c52_7_comm_cu_bd8028f121allreduce_ll16_kernelILi";
        constexpr char tail[]="ELi0EEEvPfPKfi4Commi12CommCountersiPK13__nv_bfloat16fPS6_P6__half8SteerArg";
        const std::string symbol=name;
        const unsigned observed=symbol==std::string(base)+"1"+tail ? 1U : symbol==std::string(base)+"2"+tail ? 2U : 0U;
        valid &= !mode && observed && st==stream && args && grid==std::array<unsigned,7>{1,1,1,768,1,1,0};
        if (!valid) return;
        for (int i=0;i<12;++i) if (!args[i]) { valid=false;return; }
        auto ptr=[&](int i){const void* value;std::memcpy(&value,args[i],sizeof(value));return value;};
        const auto& comm=*static_cast<const Comm*>(args[3]);
        valid &= ptr(0)==sum && ptr(1)==partial && *static_cast<const int*>(args[2])==2560 &&
                 comm.ngpu==4 && comm.ll_hidden==2560 && (observed==1 || comm.p2p) &&
                 *static_cast<const int*>(args[4])==owner && static_cast<const CommCounters*>(args[5])->epoch &&
                 index>=0 && index<1023 && *static_cast<const int*>(args[6])==index && !ptr(7) &&
                 *static_cast<const float*>(args[8])==0.f && !ptr(9) && !ptr(10) &&
                 static_cast<const SteerArg*>(args[11])->li<0;
        mode=observed; peer_flag=comm.p2p;
    }
    void end_write(bool pending) {
        valid &= writing && mode && pending;
        writing=false; waiting=true;
    }
    void begin_read(bool matched,const float* y,const float* before,const float* gate) {
        valid &= matched && waiting && !reading && !done && y==sum && before && gate;
        waiting=false; reading=true; residual=before; injection=gate;
        if (!valid) return;
        CUDA_CHECK(cudaStreamSynchronize(stream));
        snapshot<2560>("sum",sum);
        snapshot<10240>("before",residual);
        snapshot<4>("injection",injection);
    }
    void end_read(bool consumed,const float* after) {
        valid &= reading && consumed && after && updated==after && !consumer_kernels.empty();
        reading=false; done=true;
        if (!valid) return;
        CUDA_CHECK(cudaStreamSynchronize(stream));
        snapshot<10240>("after",after);
        snapshot<2560>("cleared",sum);
        const unsigned layout[]={unsigned(owner),unsigned(index),mode,unsigned(peer_flag)};
        write_file(prefix+"layout",layout,sizeof(layout));
        write_file(prefix+"consumer",consumer_kernels.data(),consumer_kernels.size());
    }
    void finish() {
        if (!prefix.empty() && (!done || !valid)) {
            const char error[]="Missing or inconsistent chained reduction";
            write_file(prefix+"error",error,sizeof(error)-1);
        }
    }
};

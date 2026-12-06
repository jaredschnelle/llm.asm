// Observe only the two short-row expert launches belonging to the selected draft MoE.
struct ChainExperts {
    static constexpr char gate_kernel[]="_ZN5flash8k_moe_guILi1EEEvPKNS_6MoeJobEPKiPKfPK6__halfPS8_i";
    static constexpr char down_kernel[]="_ZN5flash11k_moe_dn_32ILi1EEEvPKNS_6MoeJobEPKiPK6__halfPfi";
    std::string prefix;
    const void *input=nullptr,*activation=nullptr,*partial=nullptr;
    bool active=false,gate=false,down=false,done=false,valid=true;

    void begin(const void* xh,const void* act,const void* part,bool matched) {
        if (prefix.empty()) return;
        valid &= matched && !active && !done && xh && act && part && xh!=act && act!=part && xh!=part;
        input=xh;activation=act;partial=part;active=true;
    }

    void launch(const char* name,std::array<unsigned,7> grid,void** args,bool matched,const ChainRouter& router) {
        if (!active || !name) return;
        if (std::strstr(name,"k_xh_to_q")) {valid=false;return;}
        if (!std::strstr(name,"k_moe_")) return;
        valid &= matched && router.active && router.valid && router.seen && args;
        if (!valid) return;
        const auto& b=router.buffers;
        const bool is_gate=!std::strcmp(name,gate_kernel);
        if (is_gate) {
            valid &= !gate && !down && grid==std::array<unsigned,7>{16,unsigned(std::min(router.capacity,55)),1,128,1,1,0};
        } else {
            valid &= !std::strcmp(name,down_kernel) && gate && !down && grid==std::array<unsigned,7>{160,1,1,32,1,1,0};
        }
        if (!valid) return;
        const void* expected[]={b.jobs,b.count,is_gate?b.job_weights:activation,is_gate?input:partial,activation};
        int pointers=is_gate?5:4;
        for (int i=0;i<pointers;++i) {
            if (!args[i]) {valid=false;return;}
            const void* value;
            std::memcpy(&value,args[i],sizeof(value));
            valid &= value==expected[i];
        }
        valid &= args[pointers] && *static_cast<const int*>(args[pointers])==1;
        if (!valid) return;
        write_file(prefix+(is_gate?"gate-grid":"down-grid"),grid.data(),sizeof(grid));
        if (is_gate) gate=true; else down=true;
    }

    void end(const ChainRouter& router,cudaStream_t st) {
        if (prefix.empty()) return;
        valid &= active && !done && gate && down && router.done && router.valid && st;
        done=true;active=false;
        if (!valid) return;
        // Router end fenced the same stream after the MoE returned.
        int n;
        CUDA_CHECK(cudaMemcpy(&n,router.buffers.count,sizeof(n),cudaMemcpyDefault));
        if (n<1 || n>55 || n>router.capacity) {valid=false;return;}
        std::array<uint16_t,2560> xh;
        std::array<float,2560> out;
        std::vector<uint16_t> rows(n*128);
        CUDA_CHECK(cudaMemcpy(xh.data(),input,sizeof(xh),cudaMemcpyDefault));
        CUDA_CHECK(cudaMemcpy2D(rows.data(),128*2,activation,32*128*2,128*2,n,cudaMemcpyDefault));
        CUDA_CHECK(cudaMemcpy(out.data(),partial,sizeof(out),cudaMemcpyDefault));
        write_file(prefix+"xh",xh.data(),sizeof(xh));
        write_file(prefix+"gate",rows.data(),rows.size()*sizeof(rows[0]));
        write_file(prefix+"partial",out.data(),sizeof(out));
    }

    void finish() const {
        if (!prefix.empty() && (!done || !valid)) {
            const char message[]="Incomplete or inconsistent chained gate/up and DN32 down projection";
            write_file(prefix+"error",message,sizeof(message)-1);
        }
    }
};

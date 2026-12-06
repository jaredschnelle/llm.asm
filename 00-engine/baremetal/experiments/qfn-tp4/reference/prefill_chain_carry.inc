// Bind the copy of the flushed residual to the carry allocation seen by the final mixer.
struct ChainCarry {
    static constexpr char kernel[]="_ZN5flash10k_copy_rowEPfPKfPKii";
    std::string prefix;
    const void *src=nullptr,*dst=nullptr;
    bool seen=false,done=false,valid=true;

    void launch(const char* name,std::array<unsigned,7> grid,void** args,bool matched,const void* after) {
        if (prefix.empty() || !name || !std::strstr(name,"k_copy_row")) return;
        valid &= !done && !seen && matched && after && !std::strcmp(name,kernel) && args &&
                 grid==std::array<unsigned,7>{20,1,1,512,1,1,0};
        seen=true;
        if (!valid) return;
        for (int i=0;i<4;++i) if (!args[i]) {valid=false;return;}
        const void* selector;
        std::memcpy(&dst,args[0],sizeof(dst));std::memcpy(&src,args[1],sizeof(src));
        std::memcpy(&selector,args[2],sizeof(selector));
        valid &= dst && dst!=src && src==after && !selector && *static_cast<const int*>(args[3])==0;
        if (valid) write_file(prefix+"geometry",grid.data(),sizeof(grid));
    }

    void capture(bool matched,const void* residual,const void* carry,cudaStream_t st) {
        if (prefix.empty()) return;
        valid &= matched && seen && !done && st && src==residual && dst==carry;
        done=true;
        if (!valid) return;
        std::array<float,10240> source,copy;
        CUDA_CHECK(cudaStreamSynchronize(st));
        CUDA_CHECK(cudaMemcpy(source.data(),src,sizeof(source),cudaMemcpyDefault));
        CUDA_CHECK(cudaMemcpy(copy.data(),dst,sizeof(copy),cudaMemcpyDefault));
        valid=std::memcmp(source.data(),copy.data(),sizeof(source))==0;
        if (valid) write_file(prefix+"carry",copy.data(),sizeof(copy));
    }

    void finish() const {
        if (!prefix.empty() && (!done || !valid)) {
            const char message[]="Missing or inconsistent draft carry before final mixer";
            write_file(prefix+"error",message,sizeof(message)-1);
        }
    }
};

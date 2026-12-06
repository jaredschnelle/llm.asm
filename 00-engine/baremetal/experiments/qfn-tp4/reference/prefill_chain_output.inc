// Observe rows8 while the original QSA still owns the combined row and part_.
struct ChainOutput {
    static constexpr char kernel[]="_ZN39_GLOBAL__N__39fc4bb9_7_gemv_cu_3620744614gemv_w8_kernelEPK5uint4PK13__nv_bfloat16iS5_iPfii";
    std::string prefix;
    const void *weights=nullptr,*scales=nullptr,*input=nullptr,*output=nullptr;
    cudaStream_t stream=nullptr;
    std::array<unsigned,7> geometry{};
    bool active=false,seen=false,done=false,valid=true;

    void begin(bool matched,const void* q,const void* s,const void* x,const void* y,cudaStream_t st) {
        valid &= matched && !active && !done && q && s && x && y && st;
        active=true;
        weights=q; scales=s; input=x; output=y; stream=st;
        if (valid) {
            std::array<uint16_t,1536> row;
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaMemcpy(row.data(),input,sizeof(row),cudaMemcpyDefault));
            write_file(prefix+"input",row.data(),sizeof(row));
        }
    }
    void launch(const char* name,std::array<unsigned,7> grid,void** args,cudaStream_t st) {
        if (!active) return;
        valid &= !seen && name && !std::strcmp(name,kernel) && st==stream && args;
        seen=true;
        if (!valid) return;
        for (unsigned i=0;i<8;i++) if (!args[i]) { valid=false; return; }
        auto ptr=[&](int i){ const void* value; std::memcpy(&value,args[i],sizeof(value)); return value; };
        auto number=[&](int i){ return *static_cast<const int*>(args[i]); };
        valid &= grid[0]==160 && grid[1]==1 && grid[2]==1 && grid[3]>=32 && grid[3]<=256 &&
                 grid[3]%32==0 && grid[4]==1 && grid[5]==1 && grid[6]==0 &&
                 ptr(0)==weights && ptr(1)==scales && number(2)==1536 && ptr(3)==input &&
                 number(4)==1536 && ptr(5)==output && number(6)==2560 && number(7)==1;
        geometry=grid;
    }
    void capture() {
        valid &= active && seen;
        active=false; done=true;
        if (!valid) return;
        std::array<float,2560> row;
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(row.data(),output,sizeof(row),cudaMemcpyDefault));
        write_file(prefix+"output",row.data(),sizeof(row));
        write_file(prefix+"geometry",geometry.data(),sizeof(geometry));
    }
    void finish() {
        if (!prefix.empty() && (!done || !valid)) {
            const char error[]="Missing or inconsistent chained W8 output projection";
            write_file(prefix+"error",error,sizeof(error)-1);
        }
    }
};

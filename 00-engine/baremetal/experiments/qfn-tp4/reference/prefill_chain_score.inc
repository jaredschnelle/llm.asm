// Observe the partial written by the chained attention kernel and its split merge.
// Copy it at QSA return, before a later draft reuses the working bank.
struct ChainScore {
    std::string prefix;
    std::array<const float*,8> destinations{};
    unsigned splits=0,kind=0,merges=0;
    int period=0,first=0,width=0;
    bool valid=true,finished=false;

    void producer(unsigned consumer,std::array<unsigned,7> grid,const flash::Plan& plan,void** args) {
        if (prefix.empty()) return;
        valid &= !kind && !finished && grid[2]>=1 && grid[2]<=destinations.size();
        if (!valid) return;
        splits=grid[2]; kind=consumer;
        period=plan.period; first=plan.own0; width=plan.own;
        if (kind==1) destinations[0]=*static_cast<const float* const*>(args[6]);
        else std::memcpy(destinations.data(),args[6],sizeof(destinations));
        if (kind!=3) valid &= *static_cast<const int* const*>(args[9])==nullptr;
        for (unsigned i=0;i<destinations.size();++i) {
            valid &= (destinations[i]!=nullptr)==(i<splits);
            for (unsigned j=0;j<i && i<splits;++j) valid &= destinations[j]!=destinations[i];
        }
    }

    void merge(std::array<unsigned,7> grid,void** args,bool stream_matches) {
        if (prefix.empty()) return;
        ++merges;
        if (!args || !stream_matches || finished || splits<=1 || merges!=1) {valid=false;return;}
        valid &= grid==std::array<unsigned,7>{24,1,1,256,1,1,0} &&
                 *static_cast<const int*>(args[1])==int(splits) &&
                 std::memcmp(destinations.data(),args[0],sizeof(destinations))==0;
    }

    void capture(const float* bank,unsigned bank_id,cudaStream_t stream,bool matched) {
        if (prefix.empty()) return;
        valid &= matched && !finished && kind && bank && bank==destinations[0] && bank_id<=1 &&
                 merges==unsigned(splits>1);
        finished=true;
        if (!valid) return;
        std::array<float,24*258> row;
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(row.data(),bank,sizeof(row),cudaMemcpyDefault));
        write_file(prefix+"partial",row.data(),sizeof(row));
        const int layout[]={int(kind),int(splits),int(merges),int(bank_id),period,first,width};
        write_file(prefix+"layout",layout,sizeof(layout));
    }
    void finish() {
        if (!prefix.empty() && (!valid || !finished)) {
            const char error[]="Missing or inconsistent chained attention score or split merge";
            write_file(prefix+"error",error,sizeof(error)-1);
        }
    }
};

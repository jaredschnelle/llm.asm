// The single-row producer sends six heads per receiver. Observe the slots
// actually passed to the consumer, including any stock xpull redirection.
struct ChainCombine {
    std::string prefix;
    const unsigned *sequence=nullptr,*flags=nullptr;
    const float *inbox=nullptr,*projection=nullptr;
    const uint16_t* output=nullptr;
    unsigned before=0;
    bool sent=false,combined=false,finished=false,valid=true;

    void launch(bool send,std::array<unsigned,7> grid,void** args,int rank,bool matched,const ChainScore& scores) {
        if (prefix.empty()) return;
        valid &= matched && scores.valid && scores.kind && !scores.finished &&
                 scores.merges==unsigned(scores.splits>1) && !finished && args;
        if (!valid) return;
        const auto& p=*static_cast<const flash::Plan*>(args[send?3:7]);
        QueryExchangeArgs x;
        std::memcpy(&x,args[send?2:6],sizeof(x));
        valid &= *static_cast<const float* const*>(args[0])==scores.destinations[0] &&
                 *static_cast<const int*>(args[1])==1 && sequence && x.seq==sequence &&
                 p.rank==rank && p.ngpu==4 && p.q0==rank*6 && p.q1==rank*6+6 &&
                 p.period==scores.period && p.own0==scores.first && p.own==scores.width;
        if (send) {
            valid &= !sent && !combined && grid==std::array<unsigned,7>{3,1,1,256,1,1,0};
            sent=true;
        } else {
            projection=*static_cast<const float* const*>(args[2]);
            output=*static_cast<const uint16_t* const*>(args[4]);
            valid &= sent && !combined && grid==std::array<unsigned,7>{6,1,1,256,1,1,0} &&
                     *static_cast<const int*>(args[3])==4096 && *static_cast<const int*>(args[5])==1536 &&
                     *static_cast<const int*>(args[8])==1536 && projection && output && x.recv[rank] && x.flags[rank];
            combined=true; inbox=x.recv[rank]; flags=x.flags[rank];
        }
    }

    void capture(int rank,const float* qkv,const void* gated,cudaStream_t stream,bool matched) {
        if (prefix.empty()) return;
        valid &= matched && combined && !finished && projection==qkv && output==gated;
        finished=true;
        if (!valid) return;
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const unsigned expected=before+1;
        unsigned after,first[4],last[4];
        CUDA_CHECK(cudaMemcpy(&after,sequence,sizeof(after),cudaMemcpyDefault));
        CUDA_CHECK(cudaMemcpy(first,flags,sizeof(first),cudaMemcpyDefault));
        valid &= after==expected;
        for (int owner=0;owner<4;++owner) if (owner!=rank) valid &= first[owner]==expected;
        if (!valid) return;
        for (int owner=0;owner<4;++owner) if (owner!=rank) {
            std::array<float,6*258> slice;
            const size_t slot=(expected%2)*4+owner;
            CUDA_CHECK(cudaMemcpy(slice.data(),inbox+slot*flash::PFM*slice.size(),sizeof(slice),cudaMemcpyDefault));
            write_file(prefix+"from-"+std::to_string(owner),slice.data(),sizeof(slice));
        }
        CUDA_CHECK(cudaMemcpy(last,flags,sizeof(last),cudaMemcpyDefault));
        for (int owner=0;owner<4;++owner) if (owner!=rank) valid &= last[owner]==expected;
        if (!valid) return;
        std::array<float,1536> gate;
        std::array<uint16_t,1536> result;
        CUDA_CHECK(cudaMemcpy(gate.data(),projection+1536,sizeof(gate),cudaMemcpyDefault));
        CUDA_CHECK(cudaMemcpy(result.data(),output,sizeof(result),cudaMemcpyDefault));
        write_file(prefix+"gates",gate.data(),sizeof(gate));
        write_file(prefix+"combined",result.data(),sizeof(result));
        const unsigned layout[]={before,after,expected%2,first[0],first[1],first[2],first[3],last[0],last[1],last[2],last[3]};
        write_file(prefix+"layout",layout,sizeof(layout));
    }
    void finish() {
        if (!prefix.empty() && (!valid || !finished)) {
            const char error[]="Missing or inconsistent single-row partial exchange or combine";
            write_file(prefix+"error",error,sizeof(error)-1);
        }
    }
};

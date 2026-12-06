// Capture the first two single-row inputs after prefill. Queue copies at the
// first draft attention mixer and write files after the stock call returns.
namespace {
struct ChainRow {
    int token, position;
    uint16_t embedding[H], en[H], hn[RW];
    float carry[RW], fe[H], fh[RW], combined[RW];
};
struct ChainObservation {
    ChainRow* row=nullptr;
    cudaStream_t stream=nullptr;
    int token=-1, rank=-1;
    bool seen=false, invalid=false;
    std::string prefix;
};
thread_local ChainObservation chain_row;

void start_chain_row(int rank,int position,int token,cudaStream_t stream) {
    const char* folder=std::getenv("QFN_PREFILL_CHAIN_PROJECTION");
    if (!folder) return;
    if (chain_row.row || token<0 || token>=248320) std::abort();
    chain_row.prefix=std::string(folder)+"/r"+std::to_string(rank)+"-p"+std::to_string(position)+"-";
    chain_row.token=token;
    chain_row.rank=rank;
    chain_row.stream=stream;
    CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&chain_row.row),sizeof(ChainRow),cudaHostAllocPortable));
}

void finish_chain_row() {
    auto& c=chain_row;
    if (!c.row) return;
    CUDA_CHECK(cudaStreamSynchronize(c.stream));
    if (!c.seen || c.invalid) {
        const char error[]="Missing or duplicated first attention mixer";
        save(c.prefix+"error",error,sizeof(error)-1);
    } else {
        auto field=[&](const char* name,const auto& data){save(c.prefix+name,&data,sizeof(data));};
        const auto& r=*c.row;
        field("token",r.token); field("position",r.position); field("embedding",r.embedding);
        field("carry",r.carry); field("en",r.en); field("hn",r.hn);
        field("fe",r.fe); field("fh",r.fh); field("combined",r.combined);
    }
    CUDA_CHECK(cudaFreeHost(c.row));
    c=ChainObservation{};
}
}

void chain_projection_input(int rank,int rows,bool inject,const int* tokens,const int* position,
                            const void* embedding,const void* carry,const void* en,const void* hn,
                            const void* fe,const void* fh,const void* combined,cudaStream_t stream) {
    auto& c=chain_row;
    if (!c.row) return;
    if (rank!=c.rank || rows!=1 || !inject || stream!=c.stream || c.seen) {
        c.invalid=true;
        return;
    }
    c.seen=true;
    auto copy=[&](auto& dest,const void* src) {
        CUDA_CHECK(cudaMemcpyAsync(&dest,src,sizeof(dest),cudaMemcpyDeviceToHost,stream));
    };
    auto& r=*c.row;
    copy(r.token,tokens); copy(r.position,position);
    copy(r.embedding,static_cast<const uint16_t*>(embedding)+size_t(c.token)*H);
    copy(r.carry,carry); copy(r.en,en); copy(r.hn,hn);
    copy(r.fe,fe); copy(r.fh,fh); copy(r.combined,combined);
}

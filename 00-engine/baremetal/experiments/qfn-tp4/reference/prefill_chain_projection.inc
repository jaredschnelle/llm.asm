// Capture the first two single-row inputs after prefill. Queue copies at the
// first draft attention mixer and write files after the stock call returns.
namespace {
struct ChainRow {
    int token, position;
    uint16_t embedding[H], en[H], hn[RW];
    float carry[RW], fe[H], fh[RW], combined[RW];
};
struct ChainMixerRow {
    int position;
    float residual[RW],injection[4];
    uint16_t x[H],xh[H];
};
struct ChainHeadsRow {
    int position,layout[2];
    uint16_t x[H];
    float qkv[4096],index[640];
};
#include "prefill_chain_prepared.inc"
struct ChainObservation {
    ChainPreparedObservation prepared;
    ChainHeadsRow* heads=nullptr;
    bool heads_seen=false, heads_invalid=false;
    std::string heads_prefix;
    ChainMixerRow* mixer=nullptr;
    bool mixer_seen=false, mixer_invalid=false;
    std::string mixer_prefix;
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
    const std::string suffix="/r"+std::to_string(rank)+"-p"+std::to_string(position)+"-";
    chain_row.prefix=std::string(folder)+suffix;
    if (const char* mixer=std::getenv("QFN_PREFILL_CHAIN_MIXER")) {
        chain_row.mixer_prefix=std::string(mixer)+suffix;
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&chain_row.mixer),sizeof(ChainMixerRow),cudaHostAllocPortable));
    }
    if (const char* folder=std::getenv("QFN_PREFILL_CHAIN_HEADS")) {
        if (!chain_row.mixer) std::abort();
        chain_row.heads_prefix=std::string(folder)+suffix;
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&chain_row.heads),sizeof(ChainHeadsRow),cudaHostAllocPortable));
    }
    if (const char* dir=std::getenv("QFN_PREFILL_CHAIN_PREPARED")) {
        if (!chain_row.heads) std::abort();
        chain_row.prepared.begin(dir,suffix,position);
    }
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
    if (c.mixer) {
        if (!c.mixer_seen || c.mixer_invalid || c.invalid) {
            const char error[]="Unexpected chained QSA consumer";
            save(c.mixer_prefix+"error",error,sizeof(error)-1);
        } else {
            const auto& m=*c.mixer;
            auto field=[&](const char* name,const auto& data){save(c.mixer_prefix+name,&data,sizeof(data));};
            field("position",m.position); field("residual",m.residual); field("injection",m.injection);
            field("x",m.x); field("xh",m.xh);
        }
        CUDA_CHECK(cudaFreeHost(c.mixer));
    }
    if (c.prepared.row) {
        const bool valid=c.seen && c.mixer_seen && c.heads_seen && !c.invalid && !c.mixer_invalid &&
                         !c.heads_invalid && c.heads->position==c.prepared.position;
        c.prepared.finish(valid);
    }
    if (c.heads) {
        if (!c.heads_seen || c.heads_invalid || c.mixer_invalid || c.invalid) {
            const char error[]="Missing, deferred or inconsistent chained QSA projection";
            save(c.heads_prefix+"error",error,sizeof(error)-1);
        } else {
            const auto& h=*c.heads;
            auto field=[&](const char* name,const auto& data){save(c.heads_prefix+name,&data,sizeof(data));};
            field("position",h.position); field("query-heads",h.layout); field("x",h.x);
            field("qkv",h.qkv); field("index",h.index);
        }
        CUDA_CHECK(cudaFreeHost(c.heads));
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

void chain_qsa_input(int rank,int rows,const int* position,const void* residual,const void* injection,
                     const void* x,const void* xh,cudaStream_t stream) {
    auto& c=chain_row;
    if (!c.mixer) return;
    if (!c.seen || c.mixer_seen || rows!=1 || rank!=c.rank || stream!=c.stream ||
        !position || !residual || !injection || !x || !xh) {
        c.mixer_invalid=true;
        return;
    }
    c.mixer_seen=true;
    auto copy=[&](auto& dest,const void* src) {
        CUDA_CHECK(cudaMemcpyAsync(&dest,src,sizeof(dest),cudaMemcpyDeviceToHost,stream));
    };
    auto& m=*c.mixer;
    copy(m.position,position); copy(m.residual,residual); copy(m.injection,injection); copy(m.x,x); copy(m.xh,xh);
}

void chain_qsa_output(int rank,int rows,bool deferred,int q0,int q1,int ld,int index_width,
                      const int* position,const void* x,const float* qkv,const float* index,cudaStream_t stream) {
    auto& c=chain_row;
    if (!c.heads) return;
    if (!c.mixer_seen || c.heads_seen || c.mixer_invalid || deferred || rows!=1 || rank!=c.rank ||
        stream!=c.stream || q0!=6*rank || q1!=q0+6 || ld!=4096 || index_width!=640 ||
        !position || !x || !qkv || !index) {
        c.heads_invalid=true;
        return;
    }
    c.heads_seen=true;
    auto& h=*c.heads;
    h.layout[0]=q0;
    h.layout[1]=q1;
    auto copy=[&](auto& dest,const void* src) {
        CUDA_CHECK(cudaMemcpyAsync(&dest,src,sizeof(dest),cudaMemcpyDeviceToHost,stream));
    };
    copy(h.position,position); copy(h.x,x); copy(h.qkv,qkv); copy(h.index,index);
}

bool chain_watches_prepared() { return chain_row.prepared.row!=nullptr; }

void chain_prepared_output(int rank,int q0,const float* qb,const int* base,int period,int first,int width,
                           bool mapped,const uint8_t* k,const uint8_t* v,const float* ks,const float* vs,
                           cudaStream_t stream) {
    auto& c=chain_row;
    auto& p=c.prepared;
    if (!p.row) return;
    if (!c.heads_seen || c.heads_invalid || p.seen || rank!=c.rank || stream!=c.stream ||
        q0!=6*rank || !qb || !k || !v || !ks || !vs || first<0 || width<=0 ||
        period<=0 || width>period || first>period-width) {
        p.invalid=true;
        return;
    }
    p.seen=true;
    p.period=period; p.first=first; p.width=width; p.mapped=mapped;
    p.k=k; p.v=v; p.ks=ks; p.vs=vs;
    if (base) CUDA_CHECK(cudaMemcpyAsync(&p.row->base,base,sizeof(int),cudaMemcpyDeviceToHost,stream));
    CUDA_CHECK(cudaMemcpyAsync(p.row->query,qb+q0*256,sizeof(p.row->query),cudaMemcpyDeviceToHost,stream));
    CUDA_CHECK(cudaMemcpyAsync(p.row->kv,qb+24*256,sizeof(p.row->kv),cudaMemcpyDeviceToHost,stream));
}

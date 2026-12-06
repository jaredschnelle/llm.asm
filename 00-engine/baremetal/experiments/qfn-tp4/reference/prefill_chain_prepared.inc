// Prepared Q/K/V are ephemeral. Copy them at QSA return. Read the committed
// owner cache slot once that worker's stream has finished the single-row call.
struct ChainPreparedRow {
    int base;
    float query[6*256],kv[4*256];
};
struct ChainPreparedObservation {
    ChainPreparedRow* row=nullptr;
    std::string prefix;
    int position=0,period=0,first=0,width=0,mapped=0;
    const uint8_t *k=nullptr,*v=nullptr;
    const float *ks=nullptr,*vs=nullptr;
    bool seen=false,invalid=false;

    void begin(const char* dir,const std::string& suffix,int pos) {
        prefix=std::string(dir)+suffix;
        position=pos;
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&row),sizeof(*row),cudaHostAllocPortable));
        row->base=0;
    }

    void finish(bool valid) {
        if (!row) return;
        if (valid && seen && !invalid && row->base==0) {
            const int local=position%period-first;
            const int slot=(0<=local && local<width) ? position/period*width+local : -1;
            const int layout[]={position,row->base,period,first,width,mapped,slot};
            save(prefix+"layout",layout,sizeof(layout));
            save(prefix+"prepared-q",row->query,sizeof(row->query));
            save(prefix+"prepared-kv",row->kv,sizeof(row->kv));
            if (slot>=0) {
                // Streaming writes through to the host planes. Unified addressing
                // also handles resident device planes and pinned RAM mode.
                uint8_t cache[1040];
                CUDA_CHECK(cudaMemcpy(cache,k+size_t(slot)*512,512,cudaMemcpyDefault));
                CUDA_CHECK(cudaMemcpy(cache+512,v+size_t(slot)*512,512,cudaMemcpyDefault));
                CUDA_CHECK(cudaMemcpy(cache+1024,ks+size_t(slot)*2,8,cudaMemcpyDefault));
                CUDA_CHECK(cudaMemcpy(cache+1032,vs+size_t(slot)*2,8,cudaMemcpyDefault));
                save(prefix+"cache",cache,sizeof(cache));
            }
        } else {
            const char error[]="Unexpected chained preparation or cache layout";
            save(prefix+"error",error,sizeof(error)-1);
        }
        CUDA_CHECK(cudaFreeHost(row));
    }
};

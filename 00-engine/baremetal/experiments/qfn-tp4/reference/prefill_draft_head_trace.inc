// One matched prefill prediction, sampled on its producer stream. Drain after
// prefill returns so that no collective waits on this observer's host thread.
struct HeadSamples {
    float residual[RW],carry[RW],logits[16384],pair[2],gathered[8];
    uint16_t mixed[H],head_input[H];
    int map[16384],id;
};
struct HeadTrace {
    enum Phase { waiting,mixing,mixed,head,finished };
    std::string prefix,error;
    HeadSamples* host=nullptr;
    cudaStream_t stream=nullptr;
    const void* x=nullptr;
    Phase phase=waiting;
};
thread_local HeadTrace final_head,chained_head;

void start_head(HeadTrace& t,const std::string& prefix) {
    if (!t.prefix.empty()) std::abort();
    t.prefix=prefix;
    if (cudaHostAlloc(reinterpret_cast<void**>(&t.host),sizeof(HeadSamples),cudaHostAllocPortable)!=cudaSuccess)
        t.error="final head pinned storage unavailable";
}
void start_final_head(int rank) {
    if (const char* path=std::getenv("QFN_PREFILL_FINAL_HEAD"))
        start_head(final_head,std::string(path)+"/r"+std::to_string(rank)+"-");
}
void start_chained_head(int rank,int pos,const void* x,cudaStream_t stream) {
    if (const char* path=std::getenv("QFN_PREFILL_CHAIN_DRAFT_HEAD")) {
        start_head(chained_head,std::string(path)+"/r"+std::to_string(rank)+"-p"+std::to_string(pos)+"-");
        chained_head.stream=stream;
        chained_head.x=x;
        chained_head.phase=HeadTrace::mixed;
    }
}
void head_copy(HeadTrace& t,void* dest,const void* src,size_t bytes) {
    if (t.error.empty() && (!src || cudaMemcpyAsync(dest,src,bytes,cudaMemcpyDeviceToHost,t.stream)!=cudaSuccess))
        t.error="final head readback failed";
}
void finish_head(HeadTrace& t,bool include_mixer) {
    if (t.prefix.empty()) return;
    if (t.stream && cudaStreamSynchronize(t.stream)!=cudaSuccess) t.error="final head stream failed";
    if (t.error.empty() && t.phase!=HeadTrace::finished) t.error="missing final mixer or draft head";
    if (t.error.empty()) {
        auto& h=*t.host;
        auto field=[&](const char* name,const auto& buf){save(t.prefix+name,&buf,sizeof(buf));};
        if (include_mixer) {
            field("residual",h.residual); field("carry",h.carry); field("mixed",h.mixed);
        }
        field("head-input",h.head_input); field("logits",h.logits); field("map",h.map);
        field("pair",h.pair); field("gathered",h.gathered); field("id",h.id);
    } else save(t.prefix+"error",t.error.data(),t.error.size());
    if (t.host) CUDA_CHECK(cudaFreeHost(t.host));
    t=HeadTrace{};
}

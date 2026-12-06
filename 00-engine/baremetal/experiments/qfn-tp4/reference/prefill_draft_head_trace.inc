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
thread_local HeadTrace final_head;

void start_final_head(int rank) {
    const char* path=std::getenv("QFN_PREFILL_FINAL_HEAD");
    if (!path) return;
    auto& t=final_head;
    t.prefix=std::string(path)+"/r"+std::to_string(rank)+"-";
    if (cudaHostAlloc(reinterpret_cast<void**>(&t.host),sizeof(HeadSamples),cudaHostAllocPortable)!=cudaSuccess)
        t.error="final head pinned storage unavailable";
}
void head_copy(void* dest,const void* src,size_t bytes) {
    auto& t=final_head;
    if (t.error.empty() && (!src || cudaMemcpyAsync(dest,src,bytes,cudaMemcpyDeviceToHost,t.stream)!=cudaSuccess))
        t.error="final head readback failed";
}
void finish_final_head() {
    auto& t=final_head;
    if (t.prefix.empty()) return;
    if (t.stream && cudaStreamSynchronize(t.stream)!=cudaSuccess) t.error="final head stream failed";
    if (t.error.empty() && t.phase!=HeadTrace::finished) t.error="missing final mixer or draft head";
    if (t.error.empty()) {
        auto& h=*t.host;
        auto field=[&](const char* name,const auto& buf){save(t.prefix+name,&buf,sizeof(buf));};
        field("residual",h.residual); field("carry",h.carry); field("mixed",h.mixed);
        field("head-input",h.head_input); field("logits",h.logits); field("map",h.map);
        field("pair",h.pair); field("gathered",h.gathered); field("id",h.id);
    } else save(t.prefix+"error",t.error.data(),t.error.size());
    if (t.host) CUDA_CHECK(cudaFreeHost(t.host));
    t=HeadTrace{};
}

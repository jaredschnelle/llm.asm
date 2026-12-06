// Observe the actual collective after Worker::moe. One expert partition may feed
// multiple reduce-scatter units. Read on the stream that owns the collective.
thread_local ResidualTrace expert_reduction;

bool before_expert_collective(float* residual,const float* injection,const float* partial,int rows,
                              int width,int ranks,int rank,cudaStream_t stream,int blocks,bool owned) {
    auto& t=expert_reduction;
    if (t.folder.empty() || !t.error.empty() || experts.parts.empty() || t.cursor==start+batch) return false;
    const auto& p=experts.parts.back();
    if (experts.active || !experts.error.empty() || p.stage!=ExpertStage::done || !ffn.error.empty() ||
        rank!=t.rank || ranks!=4 || width!=flash::H || rows<12 || rows>start+batch-t.cursor ||
        blocks<=0 || !t.buffer || t.units.size()>=size_t(t.capacity) || !residual || !injection ||
        t.cursor<p.pos || rows>p.rows-(t.cursor-p.pos) ||
        partial!=static_cast<const float*>(p.partial)+size_t(t.cursor-p.pos)*flash::H) {
        t.error="collective does not consume the completed draft expert partition";
        return false;
    }
    int first=owned?rows*rank/4:0,stop=owned?rows*(rank+1)/4:rows;
    // Check both producer pointers over every local row, even when a single
    // replicated FFN mixer call spans multiple reduction units.
    for (int i=first;i<stop;) {
        const int token=t.cursor+i;
        auto c=std::find_if(ffn.calls.begin(),ffn.calls.end(),[&](const FfnCall& call) {
            return call.pos<=token && token-call.pos<call.rows;
        });
        if (c==ffn.calls.end() ||
            c->residual+size_t(token-c->pos)*flash::RW!=residual+size_t(i)*flash::RW ||
            c->injection+size_t(token-c->pos)*flash::HC!=injection+size_t(i)*flash::HC) {
            t.error="expert collective residual or injection differs from the FFN mixer";
            return false;
        }
        i+=std::min(stop-i,c->rows-(token-c->pos));
    }
    record_collective_inputs(t,residual,injection,partial,rows,width,stream,blocks,owned);
    return true;
}

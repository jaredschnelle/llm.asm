// Sparse D2H receipts on the collective stream. The host drains them after prefill.
struct ResidualRows {
    float partials[8][flash::H];
    float before[2][flash::RW], inject[2][flash::HC], after[2][flash::RW];
};
struct ProjectionSpan { int pos, rows, rank; const float* ptr; };
struct ResidualMixerSpan {
    int pos, rows, rank;
    bool owned;
    const float *residual, *inject;
};
struct ResidualUnit {
    int pos, rows, partial_count, local_count, local_first, blocks;
    bool owned, accepted;
    cudaStream_t stream;
    float* residual;
};
struct ResidualTrace {
    std::string folder, error;
    int rank=0, cursor=0, capacity=0;
    bool readback_failed=false;
    ResidualRows* buffer=nullptr;
    std::vector<ProjectionSpan> projections;
    std::vector<ResidualMixerSpan> mixers;
    std::vector<ResidualUnit> units;
};
thread_local ResidualTrace reduction;

void allocate_reduction_trace(ResidualTrace& reduction,const char* folder,int pos,int rows,int rank) {
    if (!folder || rows<=0) return;
    reduction.folder=folder;
    reduction.rank=rank;
    reduction.cursor=pos;
    // Stock allreduce_hc_ok requires at least three rows per rank for a fused call.
    reduction.capacity=rows/12;
    if (reduction.capacity && cudaHostAlloc(reinterpret_cast<void**>(&reduction.buffer),
            size_t(reduction.capacity)*sizeof(ResidualRows),cudaHostAllocPortable)!=cudaSuccess)
        reduction.error="could not allocate pinned readback storage";
}

void start_reductions(const char* folder,int pos,int rows,int rank) {
    allocate_reduction_trace(reduction,folder,pos,rows,rank);
}

void copy_row(ResidualTrace& reduction,float* dst,const float* base,int row,int width,cudaStream_t stream) {
    if (reduction.readback_failed) return;
    auto rc=cudaMemcpyAsync(dst,base+size_t(row)*width,width*sizeof(float),cudaMemcpyDeviceToHost,stream);
    if (rc!=cudaSuccess) {
        reduction.readback_failed=true;
        reduction.error="could not queue draft residual readback";
    }
}

void record_collective_inputs(ResidualTrace& t,float* residual,const float* injection,const float* partial,
                              int rows,int width,cudaStream_t stream,int blocks,bool owned) {
    const int first=owned?rows*t.rank/4:0, stop=owned?rows*(t.rank+1)/4:rows;
    auto& dst=t.buffer[t.units.size()];
    int count=0;
    for (int owner=0; owner<(owned?4:1); ++owner) {
        const int a=owned?rows*owner/4:0, b=owned?rows*(owner+1)/4:rows;
        copy_row(t,dst.partials[count++],partial,a,width,stream);
        copy_row(t,dst.partials[count++],partial,b-1,width,stream);
    }
    for (int i=0;i<2;++i) {
        const int row=i?stop-1:first;
        copy_row(t,dst.before[i],residual,row,flash::RW,stream);
        copy_row(t,dst.inject[i],injection,row,flash::HC,stream);
    }
    t.units.push_back({t.cursor,rows,count,2,first,blocks,owned,false,stream,residual});
    t.cursor+=rows;
}

bool before_collective(float* residual,const float* injection,const float* partial,int rows,int width,
                       int ranks,int rank,cudaStream_t stream,int blocks,bool owned) {
    auto& t=reduction;
    if (t.folder.empty() || !t.error.empty() || t.projections.empty()) return false;
    if (rank<0 || rank>=4 || rank!=t.rank || ranks!=4 || width!=flash::H || rows<12 || blocks<=0 ||
        !residual || !injection || !partial || !t.buffer || t.units.size()>=size_t(t.capacity) ||
        t.cursor<start || rows>batch-(t.cursor-start)) {
        t.error="unsupported draft collective geometry";
        return false;
    }
    int placed=0;
    size_t used=0;
    while (used<t.projections.size() && placed<rows) {
        const auto& p=t.projections[used];
        if (p.rank!=rank || p.pos!=t.cursor+placed || p.rows<=0 || p.rows>rows-placed ||
            reinterpret_cast<uintptr_t>(p.ptr)!=reinterpret_cast<uintptr_t>(partial)+size_t(placed)*width*sizeof(float))
            break;
        placed+=p.rows;
        ++used;
    }
    if (placed!=rows) { t.error="collective does not consume complete draft projections"; return false; }
    const int first=owned?rows*rank/4:0, stop=owned?rows*(rank+1)/4:rows;
    const auto mix=std::find_if(t.mixers.begin(),t.mixers.end(),[&](const ResidualMixerSpan& m){
        return m.pos==t.cursor+first && m.rows==stop-first && m.rank==rank && m.owned==owned &&
               reinterpret_cast<uintptr_t>(m.residual)==reinterpret_cast<uintptr_t>(residual)+size_t(first)*flash::RW*sizeof(float) &&
               reinterpret_cast<uintptr_t>(m.inject)==reinterpret_cast<uintptr_t>(injection)+size_t(first)*flash::HC*sizeof(float);
    });
    if (mix==t.mixers.end()) { t.error="collective inputs do not match the draft mixer"; return false; }
    t.mixers.erase(mix);
    t.projections.erase(t.projections.begin(),t.projections.begin()+used);
    record_collective_inputs(t,residual,injection,partial,rows,width,stream,blocks,owned);
    return true;
}

void after_collective(ResidualTrace& t,bool accepted) {
    auto& unit=t.units.back();
    unit.accepted=accepted;
    if (!accepted) { t.error="stock declined the fused draft collective"; return; }
    auto& dst=t.buffer[t.units.size()-1];
    const int last=unit.owned?unit.rows*(t.rank+1)/4-1:unit.rows-1;
    copy_row(t,dst.after[0],unit.residual,unit.local_first,flash::RW,unit.stream);
    copy_row(t,dst.after[1],unit.residual,last,flash::RW,unit.stream);
}

void finish_reductions(ResidualTrace& t=reduction) {
    if (t.folder.empty()) return;
    std::vector<cudaStream_t> drained;
    for (const auto& u:t.units) {
        if (std::find(drained.begin(),drained.end(),u.stream)!=drained.end()) continue;
        if (cudaStreamSynchronize(u.stream)!=cudaSuccess) {
            t.readback_failed=true;
            t.error="draft readback stream did not complete";
        }
        drained.push_back(u.stream);
    }
    for (size_t i=0;!t.readback_failed && i<t.units.size();++i) {
        const auto& u=t.units[i];
        const auto& data=t.buffer[i];
        auto prefix=t.folder+"/r"+std::to_string(t.rank)+"-p"+std::to_string(u.pos)+"-";
        const int32_t layout[]={1,t.rank,u.pos,u.rows,u.owned,u.accepted,u.blocks};
        write_file(prefix+"layout",layout,sizeof(layout));
        write_file(prefix+"partials",data.partials,u.partial_count*sizeof(data.partials[0]));
        write_file(prefix+"before",data.before,u.local_count*sizeof(data.before[0]));
        write_file(prefix+"inject",data.inject,u.local_count*sizeof(data.inject[0]));
        if (u.accepted) write_file(prefix+"after",data.after,u.local_count*sizeof(data.after[0]));
    }
    if (t.error.empty() && (t.cursor!=start+batch || !t.projections.empty() || !t.mixers.empty()))
        t.error="incomplete draft reduction coverage";
    if (!t.error.empty()) write_file(t.folder+"/r"+std::to_string(t.rank)+"-p"+std::to_string(start)+"-error",
                                     t.error.data(),t.error.size());
    if (t.buffer) CUDA_CHECK(cudaFreeHost(t.buffer));
    t=ResidualTrace{};
}

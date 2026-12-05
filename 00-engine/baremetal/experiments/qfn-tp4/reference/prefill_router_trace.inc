// The draft's MoE partition can cover multiple attention reductions. Sample
// the two endpoints of each producer rank's rows on every receiving rank.
struct RouteRow {
    uint16_t x[flash::H];
    float logits[528];
    int ids[10];
    float weights[10],shared;
};
struct RoutePart {
    int pos,rows;
    cudaStream_t stream;
    const uint16_t* x;
    const float *logits,*weights,*shared;
    const int* ids;
    std::vector<int> tokens;
    size_t first;
    const void *w=nullptr,*s=nullptr,*quant=nullptr,*scales=nullptr;
    int stage=0;
    std::string launches;
};
struct RouterTrace {
    std::string folder,error;
    RouteRow* pinned=nullptr;
    size_t used=0,units=0;
    std::vector<RoutePart> parts;
    bool active=false;
};
thread_local RouterTrace router;

void start_router(const char* path) {
    if (!path) return;
    router.folder=path;
    if (!reduction.capacity || cudaHostAlloc(reinterpret_cast<void**>(&router.pinned),
            size_t(reduction.capacity)*8*sizeof(RouteRow),cudaHostAllocPortable)!=cudaSuccess)
        router.error="router readback storage unavailable";
}
void route_copy(RoutePart& p,int phase) {
    for (size_t i=0;i<p.tokens.size();++i) {
        RouteRow& row=router.pinned[p.first+i];
        size_t t=p.tokens[i]-p.pos;
        auto copy=[&](void* dst,const void* src,size_t bytes) {
            if (router.error.empty() && cudaMemcpyAsync(dst,static_cast<const char*>(src)+t*bytes,
                bytes,cudaMemcpyDeviceToHost,p.stream)!=cudaSuccess) router.error="router readback failed";
        };
        if (phase==0) copy(row.x,p.x,sizeof(row.x));
        else if (phase==1) copy(row.logits,p.logits,sizeof(row.logits));
        else {
            copy(row.ids,p.ids,sizeof(row.ids));
            copy(row.weights,p.weights,sizeof(row.weights));
            copy(&row.shared,p.shared,sizeof(row.shared));
        }
    }
}
bool open_router(int rank,const float* residual,const void* x,const float* logits,const int* ids,
                 const float* weights,const float* shared,int rows,cudaStream_t stream,bool prerouted) {
    if (router.folder.empty() || !router.error.empty() || !ffn.error.empty()) return false;
    if (router.active || prerouted || !router.pinned || rank!=reduction.rank || !residual || !x || !logits ||
        !ids || !weights || !shared || rows<=0 || router.units>=ffn.consumed) {
        router.error="missing FFN coverage or unsupported draft router inputs";
        return false;
    }
    int pos=reduction.units[router.units].pos;
    RoutePart part{pos,rows,stream,static_cast<const uint16_t*>(x),logits,weights,shared,ids,{},router.used};
    int covered=0;
    while (covered<rows && router.units<ffn.consumed) {
        size_t index=router.units;
        const auto& u=reduction.units[index];
        if (!u.accepted || u.pos!=pos+covered || u.rows>rows-covered ||
            u.residual!=residual+size_t(covered)*flash::RW) break;
        // Check this rank's producer view against its router view including a
        // joined replicated hc_read that starts before the current partition.
        auto producer=std::find_if(ffn.calls.begin(),ffn.calls.end(),
                                   [index](const auto& c){return c.begin<=index && index<c.end;});
        if (producer==ffn.calls.end() || (u.owned && !producer->xh) ||
            static_cast<const uint16_t*>(producer->x)+size_t(u.pos+u.local_first-producer->pos)*flash::H!=
            part.x+size_t(covered+u.local_first)*flash::H) break;
        for (int r=0;r<(u.owned?4:1);++r) {
            part.tokens.push_back(u.pos+(u.owned?u.rows*r/4:0));
            part.tokens.push_back(u.pos+(u.owned?u.rows*(r+1)/4:u.rows)-1);
        }
        covered+=u.rows;
        ++router.units;
    }
    if (covered!=rows || router.used+part.tokens.size()>size_t(reduction.capacity)*8) {
        router.error="router partition differs from FFN producer rows";
        return false;
    }
    router.used+=part.tokens.size();
    router.parts.push_back(std::move(part));
    router.active=true;
    return true;
}
bool router_projection(const void* x,float* y,const void* w,const void* s,int rows,cudaStream_t stream) {
    if (!router.active || !router.error.empty()) return false;
    auto& p=router.parts.back();
    if (p.stage || p.x!=x || p.logits!=y || p.rows!=rows || p.stream!=stream || !w || !s) {
        router.error="router projection tensor binding differs"; return false;
    }
    p.w=w; p.s=s; p.stage=1;
    route_copy(p,0);
    return true;
}
void end_router_projection() {
    auto& p=router.parts.back();
    if (!router.error.empty()) return;
    if (p.stage!=3) router.error="incomplete W8 router projection";
    else route_copy(p,1);
}
void router_launch(const char* name,std::array<unsigned,7> dims,void** args,cudaStream_t stream) {
    if (!router.active || !router.error.empty()) return;
    auto& p=router.parts.back();
    if (p.stage==5) return; // expert execution follows the routing job list
    bool valid=args && stream==p.stream;
    auto ptr=[&](int i){return args[i]?*static_cast<const void* const*>(args[i]):nullptr;};
    auto n=[&](int i){return args[i]?*static_cast<const int*>(args[i]):-1;};
    const unsigned m=p.rows;
    using Dim=std::array<unsigned,7>;
    if (valid && p.stage==1 && !std::strcmp(name,"_ZN5flash9k_x_to_r8EPK13__nv_bfloat16iiPaP6float2")) {
        p.quant=ptr(3); p.scales=ptr(4);
        valid=dims==Dim{m,1,1,160,1,1,0} && ptr(0)==p.x && n(1)==2560 && n(2)==2560 && p.quant && p.scales;
    } else if (valid && p.stage==2 && !std::strcmp(name,"_ZN5flash8k_rows_qEPK5uint4PK13__nv_bfloat16iiPKaPK6float2Pfii")) {
        valid=dims==Dim{(m+127)/128,5,1,256,1,1,101376} && ptr(0)==p.w && ptr(1)==p.s && n(2)==2560 &&
              n(3)==528 && ptr(4)==p.quant && ptr(5)==p.scales && ptr(6)==p.logits && n(7)==528 && n(8)==p.rows;
    } else if (valid && p.stage==3 && !std::strcmp(name,"_ZN5flash11k_topk_rowsEPKfiPiPfS3_S2_i")) {
        valid=dims==Dim{m,1,1,512,1,1,0} && ptr(0)==p.logits && n(1)==1 && ptr(2)==p.ids &&
              ptr(3)==p.weights && ptr(4)==p.shared && n(6)==p.rows;
    } else if (valid && p.stage==4 && !std::strcmp(name,"_ZN5flash9k_jobs_pfEiPKiPKcNS_7ColdTabEiS1_PKfS6_PNS_5PfJobEPiPfS9_S9_")) {
        valid=dims==Dim{1,1,1,512,1,1,0} && n(0)==p.rows && ptr(5)==p.ids && ptr(6)==p.weights && ptr(7)==p.shared;
    } else valid=false;
    if (!valid) { router.error="unsupported router launch or tensor binding: "+std::string(name); return; }
    ++p.stage;
    p.launches+=name;
    for (auto d:dims) p.launches+=" "+std::to_string(d);
    p.launches+="\n";
}
void close_router() {
    auto& p=router.parts.back();
    if (p.stage!=5 && router.error.empty()) router.error="missing routing or expert job dispatch";
    if (router.error.empty()) route_copy(p,2);
    router.active=false;
}
void finish_router() {
    if (router.folder.empty()) return;
    for (const auto& p:router.parts)
        if (cudaStreamSynchronize(p.stream)!=cudaSuccess) router.error="router stream did not complete";
    if (router.error.empty() && (router.active || router.parts.empty() || router.units!=reduction.units.size()))
        router.error="incomplete router partition coverage";
    std::string prefix=router.folder+"/r"+std::to_string(reduction.rank)+"-";
    if (router.error.empty()) {
        for (const auto& p:router.parts) {
            auto path=prefix+"p"+std::to_string(p.pos)+"-";
            int32_t layout[]={1,reduction.rank,p.pos,p.rows};
            write_file(path+"layout",layout,sizeof(layout));
            write_file(path+"tokens",p.tokens.data(),p.tokens.size()*sizeof(int));
            write_file(path+"launches",p.launches.data(),p.launches.size());
            write_file(path+"samples",router.pinned+p.first,p.tokens.size()*sizeof(RouteRow));
        }
    } else write_file(prefix+"error",router.error.data(),router.error.size());
    if (router.pinned) CUDA_CHECK(cudaFreeHost(router.pinned));
    router=RouterTrace{};
}
static_assert(sizeof(RouteRow)==2560*2+528*4+10*4*2+4);

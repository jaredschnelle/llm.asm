// The quantizer overwrites XH in place. Snapshot its inputs on entry to
// Worker::moe, and its INT8 output and the rank partial before the return.
struct ExpertRow {
    uint16_t xh[flash::H];
    int8_t quant[flash::H];
    float scales[flash::H/64][2],partial[flash::H];
};
struct ExpertSlots { const void* first; int rows; const void* second; };
enum class ExpertStage { quant, gate_up, down, slot_down, slot_sum, convert, done };
struct ExpertPart {
    int pos,rows;
    cudaStream_t stream;
    const char* xh;
    const void *activation,*partial,*fixed;
    ExpertSlots slots;
    std::vector<int> tokens;
    size_t first;
    ExpertStage stage=ExpertStage::quant;
    int path=0,tile=0,activation_rows=0;
};
struct ExpertTrace {
    std::string folder,error;
    ExpertRow* pinned=nullptr;
    size_t used=0,capacity=0;
    bool active=false;
    std::vector<ExpertPart> parts;
};
thread_local ExpertTrace experts;

void start_experts(const char* folder) {
    if (!folder) return;
    experts.folder=folder;
    experts.capacity=size_t(reduction.capacity)*8;
    if (!experts.capacity || cudaHostAlloc(reinterpret_cast<void**>(&experts.pinned),experts.capacity*sizeof(ExpertRow),
                                          cudaHostAllocPortable)!=cudaSuccess)
        experts.error="expert readback allocation failed";
}
void expert_copy(const ExpertPart& p,bool before) {
    for (size_t i=0;i<p.tokens.size();++i) {
        auto& sample=experts.pinned[p.first+i];
        auto t=size_t(p.tokens[i]-p.pos);
        auto row=p.xh+t*sizeof(sample.xh);
        auto copy=[&](void* dst,const void* src,size_t n) {
            if (experts.error.empty() && cudaMemcpyAsync(dst,src,n,cudaMemcpyDeviceToHost,p.stream)!=cudaSuccess)
                experts.error="expert row readback failed";
        };
        if (before) copy(sample.xh,row,sizeof(sample.xh));
        else {
            copy(sample.quant,row,sizeof(sample.quant));
            copy(sample.scales,row+sizeof(sample.quant),sizeof(sample.scales));
            copy(sample.partial,static_cast<const float*>(p.partial)+t*flash::H,sizeof(sample.partial));
        }
    }
}
void watch_experts(const char* name,std::array<unsigned,7> dims,void** args,cudaStream_t stream) {
    if (!experts.active || !experts.error.empty() || !jobtrace.error.empty()) return;
    auto& p=experts.parts.back();
    const auto& j=jobtrace.parts.back();
    using Dim=std::array<unsigned,7>;
    auto ptr=[&](int i){return args[i]?*static_cast<const void* const*>(args[i]):nullptr;};
    auto val=[&](int i){return args[i]?*static_cast<const int*>(args[i]):-1;};
    auto slots=[&](int i){
        ExpertSlots s{}; if(!args[i]) return false;
        std::memcpy(&s,args[i],sizeof(s));
        return s.first && s.first==p.slots.first && s.rows==p.slots.rows && s.second==p.slots.second;
    };
    if (!args) { experts.error="missing expert launch arguments";return; }
    unsigned m=p.rows,b=j.bound;
    bool ok=false;
    using S=ExpertStage;
    if (!std::strcmp(name,"_ZN5flash9k_xh_to_qILi64EEEvPK6__halfPaP6float2")) {
        ok=p.stage==S::quant && j.phase==2 && dims==Dim{m,1,1,160,1,1,0} &&
           ptr(0)==p.xh && ptr(1)==p.xh && ptr(2)==p.xh+flash::H;
        p.stage=S::gate_up;
    } else if (!std::strcmp(name,"_ZN5flash10k_moe_gu_qILi64ELi1EEEvPKNS_5PfJobEPKiS5_PKfPKaPK6float2P6__half")) {
        ok=p.stage==S::gate_up && j.phase==3 && dims==Dim{2*b,1,1,256,1,1,0} &&
           ptr(4)==p.xh && ptr(5)==p.xh+flash::H && ptr(6)==p.activation;
        p.stage=S::down;
    } else if (!std::strcmp(name,"_ZN5flash11k_moe_dn_pfILi2EEEvPKNS_5PfJobEPKiS5_PK6__halfPfPy")) {
        ok=p.stage==S::down && !j.inverse && dims==Dim{20,b,1,128,1,1,0} && ptr(0)==j.jobs &&
           ptr(1)==j.count && ptr(2)==j.tokens && ptr(3)==p.activation && ptr(4)==p.partial && ptr(5)==p.fixed;
        p.path=p.fixed?2:1; p.stage=p.fixed?S::convert:S::done;
    } else if (!std::strcmp(name,"_ZN5flash9k_fx_to_fEPyPfm")) {
        ok=p.stage==S::convert && dims==Dim{256,1,1,256,1,1,0} && ptr(0)==p.fixed && ptr(1)==p.partial &&
           args[2] && *static_cast<const size_t*>(args[2])==size_t(m)*flash::H;
        p.stage=S::done;
    } else if (!std::strcmp(name,"_ZN5flash10k_act_to_qEP6__halfi")) {
        int n=val(1);
        ok=p.stage==S::down && j.inverse && !p.fixed && ptr(0)==p.activation && n>=p.rows*11 &&
           n<=p.rows*11*flash::NGRP && n%(p.rows*11)==0 && dims==Dim{(unsigned(n)*8+255)/256,1,1,256,1,1,0};
        p.activation_rows=n; p.stage=S::slot_down;
    } else if (!std::strcmp(name,"_ZN5flash10k_moe_dn_qILi1EEEvPKNS_5PfJobEPKiPK6__halfNS_7SlotBufE") ||
               !std::strcmp(name,"_ZN5flash10k_moe_dn_qILi2EEEvPKNS_5PfJobEPKiPK6__halfNS_7SlotBufE")) {
        p.tile=std::strstr(name,"ILi1E")?1:2;
        ok=p.stage==S::slot_down && dims==Dim{40u/unsigned(p.tile),b,1,128,1,1,0} &&
           ptr(0)==j.jobs && ptr(1)==j.count && ptr(2)==p.activation && slots(3);
        p.stage=S::slot_sum;
    } else if (!std::strcmp(name,"_ZN5flash9k_moe_sumENS_7SlotBufEPKiiS2_Pf")) {
        ok=p.stage==S::slot_sum && dims==Dim{m,1,1,320,1,1,0} && slots(0) && ptr(1)==j.inverse &&
           val(2)==p.rows*10 && ptr(3)==j.map && ptr(4)==p.partial;
        p.path=3; p.stage=S::done;
    } else return;
    if (!ok || stream!=p.stream) experts.error="unexpected expert launch or tensor binding: "+std::string(name);
}
void capture_experts() {
    if (!experts.active) return;
    experts.active=false;
    if (!experts.error.empty()) return;
    auto& p=experts.parts.back();
    if (p.stage!=ExpertStage::done || !jobtrace.error.empty() || !router.error.empty()) {
        experts.error="incomplete expert dispatch"; return;
    }
    expert_copy(p,false);
}
void finish_experts() {
    if (experts.folder.empty()) return;
    if (experts.parts.empty() || experts.active) experts.error="incomplete expert capture";
    for (const auto& p:experts.parts)
        if (cudaStreamSynchronize(p.stream)!=cudaSuccess) experts.error="expert stream did not complete";
    auto base=experts.folder+"/r"+std::to_string(reduction.rank)+"-";
    if (experts.error.empty()) {
        for (const auto& p:experts.parts) {
            auto file=base+"p"+std::to_string(p.pos)+"-";
            int layout[]={1,reduction.rank,p.pos,p.rows,p.path,p.tile,p.activation_rows};
            write_file(file+"layout",layout,sizeof(layout));
            write_file(file+"tokens",p.tokens.data(),p.tokens.size()*sizeof(int));
            write_file(file+"samples",experts.pinned+p.first,p.tokens.size()*sizeof(ExpertRow));
        }
    } else write_file(base+"error",experts.error.data(),experts.error.size());
    if (experts.pinned) CUDA_CHECK(cudaFreeHost(experts.pinned));
    experts=ExpertTrace{};
}
static_assert(sizeof(ExpertRow)==18240 && sizeof(ExpertSlots)==24);

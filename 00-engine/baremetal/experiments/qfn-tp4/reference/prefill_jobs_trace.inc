// Observe only the accepted draft router partition. CUPTI callbacks inspect
// launch arguments. Device copies are queued after Worker::moe returns.
struct JobObservation {
    int rank,pos,rows,capacity,ncold,bound=0,ndev=0,phase=0;
    cudaStream_t stream;
    const void *jobs,*count,*tokens,*weights,*map,*groups,*ids,*gates,*shared,*optional_slots,*inverse=nullptr,*cold=nullptr;
    unsigned char* storage=nullptr;
};
struct JobTrace {
    std::string folder,error;
    std::vector<JobObservation> parts;
    unsigned char* buffer=nullptr;
    size_t used=0,capacity=0;
    bool active=false;
};
thread_local JobTrace jobtrace;
constexpr int job_groups=(flash::NE+1)*flash::NGRP;

void start_jobs(const char* folder,int rows) {
    if (!folder) return;
    jobtrace.folder=folder;
    // Per-partition metadata plus the worst live row lists. The job bound
    // includes whole local groups and at most five chunks per 64 row slots.
    size_t parts=reduction.capacity;
    jobtrace.capacity=parts*(4+job_groups*12+(std::max(flash::MAXJOB_PF,job_groups)+flash::NGRP)*sizeof(flash::PfJob))
        +size_t(rows)*(53*4+flash::NGRP*11*sizeof(flash::PfJob)/64+1);
    if (!parts || cudaHostAlloc(reinterpret_cast<void**>(&jobtrace.buffer),jobtrace.capacity,cudaHostAllocPortable)!=cudaSuccess)
        jobtrace.error="job readback allocation failed";
}

void watch_jobs(const char* name,std::array<unsigned,7> dims,void** args,cudaStream_t stream) {
    if (!jobtrace.active || !jobtrace.error.empty()) return;
    auto& p=jobtrace.parts.back();
    const bool build=!std::strcmp(name,"_ZN5flash9k_jobs_pfEiPKiPKcNS_7ColdTabEiS1_PKfS6_PNS_5PfJobEPiPfS9_S9_");
    const bool trap=!std::strcmp(name,"_ZN5flash9k_jobtrapEPKii");
    const bool consume=!std::strcmp(name,"_ZN5flash10k_moe_gu_qILi64ELi1EEEvPKNS_5PfJobEPKiS5_PKfPKaPK6float2P6__half");
    if (!(build || trap || consume)) return;
    using Dim=std::array<unsigned,7>;
    bool ok=args && stream==p.stream;
    auto ptr=[&](int i){return args[i]?*static_cast<const void* const*>(args[i]):nullptr;};
    auto num=[&](int i){return args[i]?*static_cast<const int*>(args[i]):-1;};
    if (ok && build) {
        p.ndev=num(4); p.inverse=ptr(12);
        p.cold=args[3]?static_cast<const flash::ColdTab*>(args[3])->ptr:nullptr;
        ok=p.phase==0 && dims==Dim{1,1,1,512,1,1,0} && num(0)==p.rows && ptr(1)==p.map &&
           ptr(2)==p.groups && (!p.inverse || p.inverse==p.optional_slots) && args[3] && p.ndev>=0 && (!p.ncold || p.cold) &&
           ptr(5)==p.ids && ptr(6)==p.gates && ptr(7)==p.shared &&
           ptr(8)==p.jobs && ptr(9)==p.tokens && ptr(10)==p.weights && ptr(11)==p.count;
    } else if (ok && trap) {
        ok=p.phase==1 && dims==Dim{1,1,1,1,1,1,0} && ptr(0)==p.count && num(1)==p.bound;
    } else if (ok && consume) {
        ok=p.phase==2 && dims==Dim{2u*unsigned(p.bound),1,1,256,1,1,0} &&
           ptr(0)==p.jobs && ptr(1)==p.count && ptr(2)==p.tokens && ptr(3)==p.weights;
    }
    if (ok) ++p.phase;
    else jobtrace.error="unexpected job producer, bound or expert consumer binding";
}

// Separate pinned snapshots preserve earlier partitions when the worker reuses
// its job and route buffers. Only initialized descriptors are published.
void capture_jobs() {
    if (!jobtrace.active) return;
    jobtrace.active=false;
    auto& p=jobtrace.parts.back();
    if (jobtrace.error.empty() && (p.phase!=3 || !router.error.empty())) jobtrace.error="incomplete draft job dispatch";
    if (!jobtrace.error.empty()) return;
    size_t routes=size_t(p.rows)*10*sizeof(int),shared=size_t(p.rows)*sizeof(float);
    size_t bytes=sizeof(int)+job_groups*sizeof(int)+size_t(p.ncold)*8+size_t(p.bound)*sizeof(flash::PfJob)
                 +2*(routes+shared)+2*routes+shared+(p.inverse?routes:0);
    if (bytes>jobtrace.capacity-jobtrace.used) { jobtrace.error="job readback capacity exceeded"; return; }
    p.storage=jobtrace.buffer+jobtrace.used;
    jobtrace.used+=bytes;
    auto out=p.storage;
    auto copy=[&](const void* src,size_t n) {
        if (n && jobtrace.error.empty() && cudaMemcpyAsync(out,src,n,cudaMemcpyDeviceToHost,p.stream)!=cudaSuccess)
            jobtrace.error="job readback failed";
        out+=n;
    };
    copy(p.count,4); copy(p.map,job_groups*4); copy(p.cold,size_t(p.ncold)*8);
    copy(p.jobs,p.bound*sizeof(flash::PfJob)); copy(p.tokens,routes+shared); copy(p.weights,routes+shared);
    copy(p.ids,routes); copy(p.gates,routes); copy(p.shared,shared); if (p.inverse) copy(p.inverse,routes);
}

bool publish_jobs(const JobObservation& p,const std::string& path) {
    auto cur=p.storage;
    auto take=[&](size_t bytes){auto start=cur;cur+=bytes;return start;};
    int count; std::memcpy(&count,take(4),4);
    if (count<0 || count>p.bound) return false;
    auto map=reinterpret_cast<const int*>(take(job_groups*4));
    auto cold=take(p.ncold*8);
    std::map<uintptr_t,int> addresses;
    for (int g=0;g<job_groups;++g) {
        int local=map[g];
        if (local==-1) continue;
        if (local<0 || local>=job_groups) return false;
        uintptr_t a;
        if (local<p.ndev) a=reinterpret_cast<uintptr_t>(p.groups)+size_t(local)*flash::GRP_BYTES;
        else {
            if (local-p.ndev>=p.ncold) return false;
            std::memcpy(&a,cold+size_t(local-p.ndev)*8,8); a&=~uintptr_t(1);
        }
        if (!a || !addresses.emplace(a,g).second) return false;
    }
    auto raw=take(p.bound*sizeof(flash::PfJob));
    std::vector<int> normalized;
    for (int i=0;i<count;++i) {
        flash::PfJob j; std::memcpy(&j,raw+i*sizeof(j),sizeof(j));
        uintptr_t base=reinterpret_cast<uintptr_t>(j.w.gq);
        auto it=addresses.find(base);
        if (it==addresses.end() || reinterpret_cast<uintptr_t>(j.w.gs)!=base+flash::GG_Q ||
            reinterpret_cast<uintptr_t>(j.w.dq)!=base+flash::GG_Q+flash::GG_S ||
            reinterpret_cast<uintptr_t>(j.w.ds)!=base+flash::GG_Q+flash::GG_S+flash::GD_Q) return false;
        normalized.insert(normalized.end(),{it->second,j.off,j.n,j.aoff,j.ng});
    }
    int layout[]={1,p.rank,p.pos,p.rows,p.bound,count,int(p.inverse!=nullptr)};
    write_file(path+"layout",layout,sizeof(layout)); write_file(path+"map",map,job_groups*4);
    write_file(path+"jobs",normalized.data(),normalized.size()*4);
    auto save=[&](const char* key,int words){write_file(path+key,take(size_t(words)*4),size_t(words)*4);};
    save("tokens",11*p.rows); save("weights",11*p.rows);
    save("ids",10*p.rows); save("gates",10*p.rows); save("shared",p.rows);
    if (p.inverse) save("inverse",10*p.rows);
    return true;
}
void finish_jobs() {
    if (jobtrace.folder.empty()) return;
    std::string base=jobtrace.folder+"/r"+std::to_string(reduction.rank)+"-";
    if (jobtrace.parts.empty() || jobtrace.active) jobtrace.error="missing draft job capture";
    for (auto& p:jobtrace.parts) {
        if (cudaStreamSynchronize(p.stream)!=cudaSuccess) jobtrace.error="job stream did not complete";
        if (jobtrace.error.empty() && (!p.storage || !publish_jobs(p,base+"p"+std::to_string(p.pos)+"-")))
            jobtrace.error="invalid job count or expert group address";

    }
    if (!jobtrace.error.empty()) write_file(base+"error",jobtrace.error.data(),jobtrace.error.size());
    if (jobtrace.buffer) CUDA_CHECK(cudaFreeHost(jobtrace.buffer));
    jobtrace=JobTrace{};
}

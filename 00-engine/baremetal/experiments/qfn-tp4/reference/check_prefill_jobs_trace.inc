// The fixture emits the stock launch ABI and queues its row-list writes on
// the simulated worker stream. Alternate resident groups with cold storage.
#ifdef QFN_CAPTURE_EXPERT_PARTIALS
#include "check_expert_partials_trace.inc"
#endif
struct JobFixture {
#ifdef QFN_CAPTURE_EXPERT_PARTIALS
    ExpertFixture expert;
    bool audit_experts=std::getenv("QFN_CONTROL_EXPERTS");
#endif
    int cap=3072,count=0,ndev=300;
    std::vector<int> map,tokens,inverse;
    std::vector<float> weights;
    std::vector<uintptr_t> cold;
    std::vector<flash::PfJob> jobs;
    const char* groups=reinterpret_cast<const char*>(0x800000000ULL);
    JobFixture(int rank,int length):
#ifdef QFN_CAPTURE_EXPERT_PARTIALS
        expert(rank,length),
#endif
        map(513*5,-1),tokens(length*11),inverse(length*10),weights(length*11),
                                    cold(342),jobs(cap) {
        for (int g=rank;g<513*5;g+=4) map[g]=g/4;
        for (size_t i=0;i<cold.size();++i) cold[i]=(0x200000000ULL+i*flash::GRP_BYTES)|1;
    }
    void bind() {
        prefill_trace::bind_jobs(cap,cap,cold.size(),jobs.data(),&count,tokens.data(),weights.data(),
                                map.data(),groups,inverse.data());
    }
    void generate(int n,const int* ids,const float* gates,const float* shared,bool slot) {
        int off=0,act=0; count=0;
        std::vector<std::vector<int>> hits(513);
        for (int i=n*10;i--;) hits[ids[i]].push_back(i);
        for (int t=0;t<n;++t) hits[512].push_back(t);
        for (int e=0;e<=512;++e) {
            int rows=hits[e].size(),local=0;
            for (int g=0;g<5;++g) local+=map[e*5+g]>=0;
            for (int j=0;j<rows;++j) {
                int i=hits[e][j],t=e==512?i:i/10;
                tokens[off+j]=t; weights[off+j]=e==512?shared[t]:gates[i];
                if (slot && e!=512) inverse[i]=local?off+j:-1;
            }
            for (int k=0;k<rows;k+=64) {
                int l=0;
                for (int g=0;g<5;++g) {
                    int ix=map[e*5+g]; if (ix<0) continue;
                    uintptr_t a=ix<ndev?uintptr_t(groups)+size_t(ix)*flash::GRP_BYTES:cold[ix-ndev]&~uintptr_t(1);
                    auto& job=jobs.at(count++);
                    job.w={reinterpret_cast<const uint4*>(a),reinterpret_cast<const __half*>(a+flash::GG_Q),
                           reinterpret_cast<const uint4*>(a+flash::GG_Q+flash::GG_S),
                           reinterpret_cast<const __half*>(a+flash::GG_Q+flash::GG_S+flash::GD_Q)};
                    job.off=off+k; job.n=std::min(64,rows-k); job.aoff=act+l*rows+k; job.ng=l?0:local;
                    ++l;
                }
            }
            act+=rows*local; off+=rows;
        }
        if (router_fault=="job-address") jobs[0].w.ds=nullptr;
        if (router_fault=="job-count") count=cap+1;
    }
    void issue(int n,int* sel,float* gw,float* shared,bool slot) {
        int* gm=map.data();auto* jb=jobs.data();int *tl=tokens.data(),*cnt=&count,*inv=slot?inverse.data():nullptr;
        if (router_fault=="job-inverse") inv=cnt;
        float* wl=weights.data();flash::ColdTab table(cold.data(),nullptr);
        void* make[]={&n,&gm,&groups,&table,&ndev,&sel,&gw,&shared,&jb,&tl,&wl,&cnt,&inv};
        using prefill_trace::launch;
        launch("_ZN5flash9k_jobs_pfEiPKiPKcNS_7ColdTabEiS1_PKfS6_PNS_5PfJobEPiPfS9_S9_",
               {1,1,1,512,1,1,0},make,ffn_stream);
        ffn_commands.push_back([=,this]{generate(n,sel,gw,shared,slot);});
        int bound=router_fault=="job-bound"?cap+1:cap;
        void* trap[]={&cnt,&bound};
        launch("_ZN5flash9k_jobtrapEPKii",{1,1,1,1,1,1,0},trap,ffn_stream);
#ifdef QFN_CAPTURE_EXPERT_PARTIALS
        void *x=nullptr,*scale=nullptr,*act=nullptr;
        if (audit_experts) {
            expert.quantize(); x=expert.xh.data();scale=static_cast<char*>(x)+2560;act=expert.scratch;
            if (router_fault=="gate-scale") scale=x;
        }
        void* gu[]={&jb,&cnt,router_fault=="job-source"?&cnt:&tl,&wl,&x,&scale,&act};
#else
        void* gu[]={&jb,&cnt,router_fault=="job-source"?&cnt:&tl,&wl};
#endif
        if (router_fault!="job-missing-consumer")
            launch("_ZN5flash10k_moe_gu_qILi64ELi1EEEvPKNS_5PfJobEPKiS5_PKfPKaPK6float2P6__half",
                   {2u*unsigned(bound),1,1,256,1,1,0},gu,ffn_stream);
#ifdef QFN_CAPTURE_EXPERT_PARTIALS
        if (audit_experts) expert.down(jb,cnt,tl,inv,gm,bound);
#endif
    }
};

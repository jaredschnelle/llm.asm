#ifdef QFN_CAPTURE_JOBS
#include "check_prefill_jobs_trace.inc"
#endif
// Simulate the stock router stream with queued memory writes. Any blocking
// readback inside a simulated stock call fails the harness's existing guard.
void simulate_router(int rank,int length,bool owned,float* residual,uint16_t* mixed) {
    using namespace prefill_trace;
    int cols=528,width=2560,one=1;
    std::vector<float> logits(size_t(length)*528),weights(size_t(length)*10),shared(length);
    std::vector<int> ids(size_t(length)*10);
    int backing[4]{};
    void *w=&backing[0],*s=&backing[1],*q=&backing[2],*sc=&backing[3];
#ifdef QFN_CAPTURE_JOBS
    JobFixture jobs(rank,length);
    const bool audit_jobs=std::getenv("QFN_CONTROL_JOBS");
#endif
    for (int pos=0;pos<length;) {
        int rows=ffn_mode=="separate"?std::min(1024,length-pos):length;
        float *R=residual+size_t(pos)*flash::RW,*log=logits.data(),*gw=weights.data(),*sh=shared.data();
        int* sel=ids.data();
        uint16_t* x=mixed+size_t(pos)*flash::H;
        in_collective=true;
        // All-gather delivers remote XH rows before the real router runs.
        if (owned) ffn_commands.push_back([=]{
            for (int i=0;i<rows;++i)
                std::fill_n(x+size_t(i)*flash::H,flash::H,uint16_t(0x3f80+((i+pos)%4)*0x80));
        });
        bool selected=begin_router(rank,R+(router_fault=="wrong-residual"),x,log,sel,gw,sh,rows,
                                   ffn_stream,router_fault=="prerouted");
#ifdef QFN_CAPTURE_JOBS
        if (selected && audit_jobs) jobs.bind();
#ifdef QFN_CAPTURE_EXPERT_PARTIALS
        if (selected && audit_jobs && jobs.audit_experts) jobs.expert.bind(pos,rows,length==64 || pos>0);
#endif
#endif
        auto issue=[&](const char* name,std::array<unsigned,7> dims,std::array<void*,10> args) {
            launch(name,dims,args.data(),router_fault=="wrong-stream"?compute_stream:ffn_stream);
        };
        if (selected && router_projection(x,log,w,s,rows,ffn_stream)) {
            auto m=unsigned(rows);
            issue("_ZN5flash9k_x_to_r8EPK13__nv_bfloat16iiPaP6float2",
                  {m,1,1,160,1,1,0},{&x,&width,&width,&q,&sc});
            issue("_ZN5flash8k_rows_qEPK5uint4PK13__nv_bfloat16iiPKaPK6float2Pfii",
                  {(m+127)/128,5,1,256,1,1,101376},{&w,&s,&width,&cols,
                      router_fault=="wrong-quant"?&s:&q,&sc,&log,&cols,&rows});
            ffn_commands.push_back([=]{
                for (int i=0;i<rows;++i) {
                    float* row=log+size_t(i)*528;
                    std::fill_n(row,528,0.f);
                    row[(pos+i)%512]=1.f;
                }
            });
            end_router_projection();
            issue("_ZN5flash11k_topk_rowsEPKfiPiPfS3_S2_i",{m,1,1,512,1,1,0},
                  {&log,&one,&sel,&gw,&sh,nullptr,&rows});
            ffn_commands.push_back([=]{
                for (int i=0;i<rows;++i) {
                    int hot=(pos+i)%512;
                    sel[i*10]=hot;
                    gw[i*10]=0.23196931668407392f; // exp(1)/(exp(1)+9)
                    for (int k=1;k<10;++k) {
                        sel[i*10+k]=k-1+(k-1>=hot);
                        gw[i*10+k]=0.08533674259065849f;
                    }
                    sh[i]=.5f;
                }
            });
#ifdef QFN_CAPTURE_JOBS
            if (audit_jobs) jobs.issue(rows,sel,gw,sh,length==64 || pos>0);
            else
#endif
            if (router_fault!="missing-job")
                issue("_ZN5flash9k_jobs_pfEiPKiPKcNS_7ColdTabEiS1_PKfS6_PNS_5PfJobEPiPfS9_S9_",
                      {1,1,1,512,1,1,0},{&rows,nullptr,nullptr,nullptr,nullptr,&sel,
                        router_fault=="wrong-job"?&log:&gw,&sh});
            end_router();
        }
        in_collective=false;
        pos+=rows;
    }
    // The stock invocation has returned. Drain before the fixture releases
    // its vectors, as the real worker keeps them alive until prefill ends.
    cudaStreamSynchronize(ffn_stream);
}

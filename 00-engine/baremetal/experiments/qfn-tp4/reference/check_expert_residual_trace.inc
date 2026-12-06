// CPU fixture for the stock-ABI interposer. Simulate two collective calls
// consuming different offsets of one completed expert output allocation.
int control_expert_residual(const fs::path& folder,int length,const std::string& mode) {
    using namespace prefill_trace;
    assert(length==64 || length==1094);
    fs::create_directories(folder);
    fault=mode;
    Comm comm{}; comm.ngpu=4;
    CommCounters ctr{};
    std::vector<float> residual(size_t(length)*flash::RW), injection(size_t(length)*flash::HC,2.f);
    std::vector<float> partial(size_t(length)*flash::H+1);
    for (int rank=0;rank<4;++rank) {
        start=0;
        batch=length;
        for (int t=0;t<length;++t) {
            std::fill_n(residual.data()+size_t(t)*flash::RW,flash::RW,float(t%31));
            std::fill_n(partial.data()+size_t(t)*flash::H,flash::H,float(t%16+rank));
        }
        allocate_reduction_trace(expert_reduction,folder.c_str(),0,length,rank);
        ExpertPart p{};
        p.pos=0; p.rows=length; p.partial=partial.data(); p.stage=ExpertStage::done;
        experts.parts.push_back(p);
        // A replicated FFN producer can feed several observed owner layouts.
        FfnCall mixer{};
        mixer.pos=0; mixer.rows=length; mixer.residual=residual.data(); mixer.injection=injection.data();
        ffn.calls.push_back(mixer);
        const int cut=length==64?32:1024;
        for (int pos : {0,cut}) {
            const int rows=pos==0?cut:length-cut;
            position=pos;
            int before_calls=calls, before_drains=drains;
            if (mode=="unfinished") experts.active=true;
            in_collective=true;
            allreduce_add_hc(residual.data()+size_t(pos)*flash::RW,
                             injection.data()+size_t(pos)*flash::HC+(mode=="wrong-injection"),
                             partial.data()+size_t(pos)*flash::H+(mode=="wrong-partial"),rows,flash::H,
                             comm,rank,ctr,copy_stream,24,pos!=0);
            in_collective=false;
            assert(calls==before_calls+1 && drains==before_drains);
        }
        finish_reductions(expert_reduction);
        if (!commands.empty()) cudaStreamSynchronize(copy_stream);
        experts=ExpertTrace{};
        ffn=FfnTrace{};
        assert(fs::exists(folder/("r"+std::to_string(rank)+"-p0-error"))==(mode!="ok"));
    }
    return 0;
}

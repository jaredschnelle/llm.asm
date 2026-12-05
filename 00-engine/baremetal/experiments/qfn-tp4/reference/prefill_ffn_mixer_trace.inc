// A stock hc_read can consume several replicated collective units; hc_rows consumes
// just one rank's contiguous owner span. Keep every producer endpoint in both cases.
struct FfnSamples {
    float input[2][flash::RW], injection[2][flash::HC];
    uint16_t x[2][flash::H], xh[2][flash::H];
};
struct FfnCall {
    size_t begin,end;
    int pos,rows;
    cudaStream_t stream;
    const float *residual,*injection;
    const void *x,*xh;
    std::string launches;
    const void *hu=nullptr,*ss=nullptr,*fixed_u=nullptr,*fixed_ss=nullptr,*hh=nullptr,*rinv=nullptr;
    bool saw_down=false,saw_mid=false,saw_up=false;
    int conversions=0;
};
struct FfnTrace {
    std::string folder,error;
    FfnSamples* samples=nullptr;
    size_t consumed=0;
    std::vector<FfnCall> calls;
    bool observing=false;
};
thread_local FfnTrace ffn;

void start_ffn(const char* folder) {
    if (!folder) return;
    ffn.folder=folder;
    if (!reduction.capacity || cudaHostAlloc(reinterpret_cast<void**>(&ffn.samples),
            size_t(reduction.capacity)*sizeof(FfnSamples),cudaHostAllocPortable)!=cudaSuccess)
        ffn.error="FFN mixer readback storage unavailable";
}

void record_ffn_launch(const char* name,std::array<unsigned,7> geometry,void** args,cudaStream_t stream) {
    if (!ffn.observing || !ffn.error.empty()) return;
    auto& c=ffn.calls.back();
    if (stream!=c.stream || !args) { ffn.error="unexpected FFN mixer launch stream or arguments"; return; }
    auto ptr=[&](int i){return args[i]?*static_cast<const void* const*>(args[i]):nullptr;};
    auto count=[&](int i){return args[i]?*static_cast<const int*>(args[i]):-1;};
    const bool down=!std::strcmp(name,"_ZN5flash9k_hcd_pf2EPK5uint4PK13__nv_bfloat16PKfPfiS8_PyS9_");
    const bool mid=!std::strcmp(name,"_ZN5flash11k_hc_mid_pfEPKfS1_P6__halfPfS4_");
    const bool up=!std::strcmp(name,"_ZN5flash9k_hcu_pf2EPK5uint4PK6__halfS5_PKfS7_PK13__nv_bfloat16PS8_PS3_i");
    const bool convert=!std::strcmp(name,"_ZN5flash9k_fx_to_fEPyPfm");
    if (!(down || mid || up || convert) || (down && (ptr(2)!=c.residual || count(4)!=c.rows)) ||
        (mid && ptr(4)!=c.injection) || (up && (ptr(4)!=c.residual || ptr(6)!=c.x ||
                                                ptr(7)!=c.xh || count(8)!=c.rows))) {
        ffn.error="unexpected FFN mixer kernel or tensor binding";
        return;
    }
    bool bound=true;
    if (down) {
        c.hu=ptr(3); c.ss=ptr(5); c.fixed_u=ptr(6); c.fixed_ss=ptr(7);
        bound=!c.saw_down && c.hu && c.ss && bool(c.fixed_u)==bool(c.fixed_ss);
        c.saw_down=true;
    } else if (convert) {
        const bool first=c.conversions==0;
        const auto elements=size_t(c.rows)*flash::HC*(first?336:1);
        bound=c.saw_down && !c.saw_mid && c.conversions<2 && c.fixed_u &&
              ptr(0)==(first?c.fixed_u:c.fixed_ss) && ptr(1)==(first?c.hu:c.ss) &&
              args[2] && *static_cast<const size_t*>(args[2])==elements;
        ++c.conversions;
    } else if (mid) {
        c.hh=ptr(2); c.rinv=ptr(3);
        bound=c.saw_down && !c.saw_mid && c.conversions==(c.fixed_u?2:0) &&
              ptr(0)==c.hu && ptr(1)==c.ss && c.hh && c.rinv;
        c.saw_mid=true;
    } else {
        bound=c.saw_mid && !c.saw_up && ptr(2)==c.hh && ptr(3)==c.rinv;
        c.saw_up=true;
    }
    if (!bound) { ffn.error="broken stock FFN mixer scratch dependency"; return; }
    c.launches+=name;
    for (auto dim:geometry) c.launches+=" "+std::to_string(dim);
    c.launches+="\n";
}

void queue_ffn_rows(FfnCall& c,bool input) {
    auto copy=[&](auto& dst,const void* src,int row){
        if (!src || !ffn.error.empty()) return;
        auto ptr=static_cast<const unsigned char*>(src)+size_t(row)*sizeof(dst);
        if (cudaMemcpyAsync(dst,ptr,sizeof(dst),cudaMemcpyDeviceToHost,c.stream)!=cudaSuccess)
            ffn.error="could not queue FFN mixer readback";
    };
    for (size_t i=c.begin;i<c.end;++i) {
        const auto& u=reduction.units[i];
        auto& data=ffn.samples[i];
        int low=u.pos+u.local_first-c.pos;
        int high=u.pos+(u.owned?u.rows*(reduction.rank+1)/4:u.rows)-1-c.pos;
        for (int e=0;e<2;++e) {
            int row=e?high:low;
            if (input) copy(data.input[e],c.residual,row);
            else {
                copy(data.injection[e],c.injection,row);
                copy(data.x[e],c.x,row);
                copy(data.xh[e],c.xh,row);
            }
        }
    }
}

void finish_ffn() {
    if (ffn.folder.empty()) return;
    for (const auto& c:ffn.calls)
        if (cudaStreamSynchronize(c.stream)!=cudaSuccess) ffn.error="FFN readback stream did not complete";
    if (ffn.error.empty() && (ffn.observing || !ffn.consumed || ffn.consumed!=reduction.units.size()))
        ffn.error="incomplete stock FFN mixer coverage";
    auto prefix=ffn.folder+"/r"+std::to_string(reduction.rank)+"-";
    if (ffn.error.empty()) {
        for (const auto& c:ffn.calls) {
            write_file(prefix+"c"+std::to_string(c.pos)+"-launches",c.launches.data(),c.launches.size());
            for (size_t i=c.begin;i<c.end;++i) {
                const auto& u=reduction.units[i];
                const auto& d=ffn.samples[i];
                auto path=prefix+"p"+std::to_string(u.pos)+"-";
                const int32_t layout[]={1,reduction.rank,u.pos,u.rows,u.owned,c.pos,c.rows,c.xh!=nullptr};
                write_file(path+"layout",layout,sizeof(layout));
                write_file(path+"input",d.input,sizeof(d.input));
                write_file(path+"inj",d.injection,sizeof(d.injection));
                write_file(path+"x",d.x,sizeof(d.x));
                if (c.xh) write_file(path+"xh",d.xh,sizeof(d.xh));
            }
        }
    } else {
        write_file(prefix+"p"+std::to_string(start)+"-error",ffn.error.data(),ffn.error.size());
    }
    if (ffn.samples) CUDA_CHECK(cudaFreeHost(ffn.samples));
    ffn=FfnTrace{};
}

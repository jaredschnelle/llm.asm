// Exercise in-place reuse by enqueuing distinct XH and partials per
// partition. Retain storage until the simulated worker stream has drained.
struct ExpertFixture {
    int rank,pos=0,rows=0;
    std::vector<uint16_t> xh;
    std::vector<float> partial;
    int scratch[4]{};
    enum Mode { floating=1,fixed,slot };
    Mode mode=floating;
    int tt=2;
    ExpertFixture(int r,int length):rank(r),xh(size_t(length)*2560),partial(size_t(length)*2560) {}

    void bind(int first,int n,bool use_slots) {
        pos=first; rows=n;
        mode=use_slots?slot:(ffn_mode=="separate"?floating:fixed);
        tt=first?1:2;
        int start=pos;
        bool missing=ffn_mode=="no-xh";
        ffn_commands.push_back([=,this]{
            for (int i=0;i<n;++i) {
                int t=start+i;
                uint16_t half=t%4?0x2c00+(t%4)*0x400:0x2c04;
                for (int col=0;col<2560;++col) {
                    static constexpr uint16_t pattern[]={0,0x8000,0x3c00,0xbc00,0x0400,0x0001,0x4780,0xc200,
                                                          0x323f,0x4141,0x3712,0x2071,0x2b21,0x4081,0x657f,0xb502};
                    xh[size_t(i)*2560+col]=missing?(col<64?0:pattern[(col+t)%16]):half;
                }
            }
        });
        prefill_trace::bind_experts(xh.data(),scratch,partial.data(),mode==fixed?scratch+1:nullptr,
                                    scratch+2,500,scratch+3);
    }
    void quantize() {
        uint16_t* x=xh.data(); auto* q=reinterpret_cast<int8_t*>(x); auto* scales=q+2560;
        void* args[]={&x,&q,&scales};
        if (router_fault=="quant-alias") ++scales;
        prefill_trace::launch("_ZN5flash9k_xh_to_qILi64EEEvPK6__halfPaP6float2",
                             {unsigned(rows),1,1,160,1,1,0},args,ffn_stream);
        int n=rows;
        ffn_commands.push_back([=]{
            for (int i=0;i<n;++i) {
                std::array<int8_t,2560> out{};
                float scale_pairs[80];
                for (int g=0;g<40;++g) {
                    float vals[64],peak=0;
                    for (int k=0;k<64;++k) {
                        _Float16 v; std::memcpy(&v,x+i*2560+g*64+k,2); vals[k]=static_cast<float>(v);
                        peak=std::max(peak,std::abs(vals[k]));
                    }
                    float sc=peak>0?peak*(1.f/127.f):1.f;
                    uint32_t bits;std::memcpy(&bits,&sc,4);bits&=~3u;std::memcpy(&sc,&bits,4);
                    float inv=peak>0?1.f/sc:0.f;
                    for (int k=0;k<64;++k)
                        out[g*64+k]=std::nearbyint(vals[(k&~3)+((k&1)<<1)+((k&2)>>1)]*inv);
                    scale_pairs[2*g]=sc*16.f;scale_pairs[2*g+1]=-12582912.f*scale_pairs[2*g];
                }
                std::memcpy(q+size_t(i)*5120,out.data(),2560);
                std::memcpy(q+size_t(i)*5120+2560,scale_pairs,320);
            }
        });
    }
    void down(flash::PfJob* jobs,int* count,int* tl,int* inv,int* gm,int bound) {
        using prefill_trace::launch;
        void* act=scratch,*fx=mode==fixed?scratch+1:nullptr;
        auto* out=partial.data(); unsigned m=rows,b=bound;
        if (router_fault=="wrong-partial") ++out;
        if (mode==slot) {
            int nact=rows*22,shoff=rows*10;
            void* qa[]={&act,&nact};
            launch("_ZN5flash10k_act_to_qEP6__halfi",{(unsigned(nact)*8+255)/256,1,1,256,1,1,0},qa,ffn_stream);
            prefill_trace::ExpertSlots slots{scratch+2,500,scratch+3};
            void* dn[]={&jobs,&count,&act,&slots};
            const char* symbol=tt==1?"_ZN5flash10k_moe_dn_qILi1EEEvPKNS_5PfJobEPKiPK6__halfNS_7SlotBufE":
                                     "_ZN5flash10k_moe_dn_qILi2EEEvPKNS_5PfJobEPKiPK6__halfNS_7SlotBufE";
            launch(symbol,{40u/unsigned(tt),b,1,128,1,1,0},dn,ffn_stream);
            if (router_fault=="stale-slot") slots.rows++;
            void* sum[]={&slots,&inv,&shoff,&gm,&out};
            launch("_ZN5flash9k_moe_sumENS_7SlotBufEPKiiS2_Pf",{m,1,1,320,1,1,0},sum,ffn_stream);
        } else {
            void* dn[]={&jobs,&count,&tl,&act,&out,&fx};
            launch("_ZN5flash11k_moe_dn_pfILi2EEEvPKNS_5PfJobEPKiS5_PK6__halfPfPy",{20,b,1,128,1,1,0},dn,ffn_stream);
            if (mode==fixed && router_fault!="missing-convert") {
                size_t elements=size_t(rows)*2560;void* convert[]={&fx,&out,&elements};
                launch("_ZN5flash9k_fx_to_fEPyPfm",{256,1,1,256,1,1,0},convert,ffn_stream);
            }
        }
        int start=pos,n=rows,r=rank;
        ffn_commands.push_back([=,this]{
            for (int i=0;i<n;++i) for (int k=0;k<2560;++k)
                partial[size_t(i)*2560+k]=float(10000*r+start+i)+float(k)/4096.f;
        });
    }
};

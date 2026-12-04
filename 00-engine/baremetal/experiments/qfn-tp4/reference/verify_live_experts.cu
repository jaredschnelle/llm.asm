// Execute Chevron's fused top-10 router and the resident expert groups from the live FFN input.
#include "reference_io.cuh"
#include <algorithm>
#include <array>
#include <cstring>
#include <numeric>
#include <sstream>
#include <iomanip>
using namespace flash;

constexpr int rows=4, router_width=528, max_jobs=NGRP*(rows*TOPK+1);
template<class T> void slice(std::vector<T>& dst,const std::vector<char>& data,size_t offset) {
    require(offset+dst.size()*sizeof(T)<=data.size(),"Invalid FFN input slice");
    std::memcpy(dst.data(),data.data()+offset,dst.size()*sizeof(T));
}
std::string group_file(int key) {
    std::ostringstream file;
    file<<"e"<<std::setw(3)<<std::setfill('0')<<key/NGRP<<"-g"<<key%NGRP<<".bin";
    return file.str();
}

int main(int argc,char** argv) try {
    const bool november=argc==7 && std::string(argv[6])=="--november-dn32";
    require(argc==6 || november,"Usage: verify MODEL_LAYER FUSED_MIXER GROUP_FILES CUBIN EMPTY_OUTPUT_DIR [--november-dn32]");
    const fs::path output=argv[5], files=argv[3];
    require(fs::create_directory(output),"Use a fresh output directory");
    SafeTensors st; st.open(argv[1]);
    std::vector<bf16> raw(router_width*H,__float2bfloat16(0.f));
    for(auto [name,count,offset] : {std::tuple<const char*,int,int>{"gate.weight",NE,0},
                                    {"shared_expert_gate.weight",1,NE}}) {
        const auto& t=st.get(std::string("model.language_model.layers.0.mlp.")+name);
        require(t.dtype=="BF16" && t.shape==std::vector<long long>{count,H},"Router weights differ");
        std::memcpy(raw.data()+offset*H,t.data,count*H*2);
    }
    auto mixer=read<char>(argv[2],204864);
    std::vector<bf16> mixed(rows*H); std::vector<__half> half_input(rows*H);
    size_t offset=rows*RW*4+rows*HC*4;
    slice(mixed,mixer,offset); slice(half_input,mixer,offset+rows*H*2);
    const char* pci[]={"0000:84:00.0","0000:81:00.0","0000:83:00.0","0000:82:00.0"};
    std::vector<int> first_ids; std::vector<float> first_logits,first_weights,first_shared;
    int checked_jobs=0;
    for(const auto& p:make_plan(4,{1,1,1,1})) {
        int gpu; ck(cudaDeviceGetByPCIBusId(&gpu,pci[p.rank])); ck(cudaSetDevice(gpu)); ck(cudaFree(nullptr));
        CUmodule mod; CUfunction route,gu,dn;
        ck(cuModuleLoad(&mod,argv[4]));
        ck(cuModuleGetFunction(&route,mod,"_ZN5flash9k_route_fEPK5uint4PK13__nv_bfloat16S5_iPfPjS6_PiS6_S6_S8_PKiPKcNS_7ColdTabEiPNS_6MoeJobES6_S8_S7_"));
        ck(cuModuleGetFunction(&gu,mod,"_ZN5flash8k_moe_guILi1EEEvPKNS_6MoeJobEPKiPKfPK6__halfPS8_i"));
        const char* dn_name=november?"_ZN5flash11k_moe_dn_32ILi1EEEvPKNS_6MoeJobEPKiPK6__halfPfi":
                                     "_ZN5flash8k_moe_dnILi1EEEvPKNS_6MoeJobEPKiPK6__halfPfi";
        ck(cuModuleGetFunction(&dn,mod,dn_name));
        Device<bf16> source(raw.size()), scales(raw.size()/128), x(rows*H);
        Device<uint4> q(raw.size()/16); Device<__half> xh(rows*H);
        source.put(raw); x.put(mixed); xh.put(half_input);
        quantize_w8(source.p,router_width,H,q.p,scales.p,nullptr); ck(cudaGetLastError());
        if(p.rank==0) {
            std::ofstream out(output/"router.bin",std::ios::binary);
            out.exceptions(std::ios::badbit|std::ios::failbit);
            append(out,q.get(q.count)); append(out,scales.get(scales.count)); out.close();
        }
        std::vector<int> map(p.gcard.size(),-1), keys;
        for(size_t i=0;i<p.gcard.size();++i) if(p.gcard[i]==p.rank) {map[i]=keys.size(); keys.push_back(i);}
        require(map.size()==(NE+1)*NGRP,"Unexpected expert placement");
        int ndev=keys.size(), m=rows;
        Device<int> gmap(map.size()),sel(rows*TOPK),nj(1); gmap.put(map);
        Device<char> groups(size_t(ndev)*GRP_BYTES);
        Device<unsigned> cnt(1); Device<float> part(5*33*32*4),logits(rows*router_width),weights(rows*TOPK),shared(rows);
        Device<MoeJob> jobs(max_jobs); Device<float> jw(max_jobs*MAXM);
        void* nil=nullptr; ColdTab cold{};
        void* ra[]={&q.p,&scales.p,&x.p,&m,&part.p,&cnt.p,&logits.p,&sel.p,&weights.p,&shared.p,&nil,
                    &gmap.p,&groups.p,&cold,&ndev,&jobs.p,&jw.p,&nj.p,&nil};
        ck(cuLaunchKernel(route,9,5,1,512,1,1,0,nullptr,ra,nullptr)); ck(cudaDeviceSynchronize());
        const auto ids=sel.get(sel.count); const auto lg=logits.get(logits.count), w=weights.get(weights.count), sh=shared.get(rows);
        if(p.rank==0) {first_ids=ids;first_logits=lg;first_weights=w;first_shared=sh;}
        else require(ids==first_ids && !memcmp(lg.data(),first_logits.data(),lg.size()*4)
                     && !memcmp(w.data(),first_weights.data(),w.size()*4) && !memcmp(sh.data(),first_shared.data(),rows*4),
                     "Expert choices or routing values differ across GPUs");
        std::vector<int> selected(NE+1,0); selected[NE]=1;
        for(int row=0;row<rows;row++) {
            std::array<int,NE> order; std::iota(order.begin(),order.end(),0);
            const float* rowlog=lg.data()+row*router_width;
            for(int e=0;e<=NE;e++) require(std::isfinite(rowlog[e]),"Non-finite router logit");
            std::stable_sort(order.begin(),order.end(),[&](int a,int b){return rowlog[a]>rowlog[b];});
            double den=0;
            for(int k=0;k<TOPK;k++) den+=std::exp(double(rowlog[order[k]]-rowlog[order[0]]));
            for(int k=0;k<TOPK;k++) {
                int e=ids[row*TOPK+k]; require(e==order[k],"Top-10 IDs differ from sorted logits");
                require(std::abs(w[row*TOPK+k]-std::exp(double(rowlog[e]-rowlog[order[0]]))/den)<1e-6,
                        "Router weight differs from independent softmax");
                selected[e]=1;
            }
            require(std::abs(sh[row]-1.0/(1.0+std::exp(-double(rowlog[NE]))))<1e-6,"Shared gate differs");
        }
        std::vector<int> live;
        for(int key:keys) if(selected[key/NGRP]) live.push_back(key);
        const int n=nj.get(1)[0]; require(n==int(live.size()) && n>0 && n<=max_jobs,"Unexpected job count");
        auto desc=jobs.get(n); auto jobw=jw.get(n*MAXM);
        std::vector<int> local_jobs;
        for(int j=0;j<n;j++) {
            int key=live[j], e=key/NGRP;
            local_jobs.push_back(map[key]);
            char* addr=groups.p+size_t(map[key])*GRP_BYTES;
            require((const void*)desc[j].gq==addr && (const void*)desc[j].gs==addr+GG_Q &&
                    (const void*)desc[j].dq==addr+GG_Q+GG_S && (const void*)desc[j].ds==addr+GG_Q+GG_S+GD_Q,
                    "Stock job pointers differ from expert/group order");
            for(int t=0;t<rows;t++) {
                float expect=e==NE?sh[t]:0.f;
                for(int k=0;k<TOPK;k++) if(ids[t*TOPK+k]==e) expect=w[t*TOPK+k];
                require(!memcmp(&expect,&jobw[j*MAXM+t],4),"Job row weight mismatch");
            }
            const auto bytes=read<char>(files/group_file(key),GRP_BYTES);
            ck(cudaMemcpy(addr,bytes.data(),bytes.size(),cudaMemcpyHostToDevice));
        }
        Device<__half> act(size_t(n)*MAXM*GRP);
        Device<float> y(rows*H);
        void* ga[]={&jobs.p,&nj.p,&jw.p,&xh.p,&act.p,&m};
        void* da[]={&jobs.p,&nj.p,&act.p,&y.p,&m};
        ck(cuLaunchKernel(gu,2*GRP/16,n,1,128,1,1,0,nullptr,ga,nullptr));
        ck(cuLaunchKernel(dn,H/16,1,1,november?32:256,1,1,0,nullptr,da,nullptr)); ck(cudaDeviceSynchronize());
        auto partial=y.get(y.count);
        require(std::all_of(partial.begin(),partial.end(),[](float v){return std::isfinite(v);}) &&
                std::any_of(partial.begin(),partial.end(),[](float v){return v!=0.f;}),"Invalid expert partial");
        std::ofstream f(output/("rank-"+std::to_string(p.rank)+".bin"),std::ios::binary);
        f.exceptions(std::ios::badbit|std::ios::failbit);
        append(f,lg); append(f,ids); append(f,w); append(f,sh); append(f,live); append(f,jobw); append(f,partial);
        std::ofstream metadata(output/("placement-"+std::to_string(p.rank)+".bin"),std::ios::binary);
        metadata.exceptions(std::ios::badbit|std::ios::failbit);
        append(metadata,map); append(metadata,keys); metadata.close();
        std::ofstream local(output/("jobs-"+std::to_string(p.rank)+".bin"),std::ios::binary);
        local.exceptions(std::ios::badbit|std::ios::failbit);
        append(local,local_jobs); local.close();
        checked_jobs+=n; f.close(); ck(cuModuleUnload(mod));
        std::cout<<"Rank "<<p.rank<<": "<<n<<" jobs, 40 expert IDs, 10240 FP32 output values\n";
    }
    std::cout<<"PASS stock top-10 IDs, routing weights and "<<checked_jobs<<" routed/shared group jobs; four GPU partial outputs saved\n";
} catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}

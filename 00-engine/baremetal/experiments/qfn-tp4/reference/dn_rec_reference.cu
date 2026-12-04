// Layer 0 reference for the TP4 decay/update projections and deferred DeltaNet recurrence.
#include "flash/flash.h"
#include <cuda.h>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace fs = std::filesystem;
constexpr int heads = 12, dim = 128, hidden = 2560, width = 2*heads, padded = 32;
constexpr int channels = 2560, state_words = heads*dim*dim, record = 258;
constexpr int bank_words = flash::MAXP*heads*record;
static_assert(flash::MAXP == 17 && flash::H == hidden);

void require(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }
void ck(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
void ck(CUresult e) {
    if (e != CUDA_SUCCESS) { const char* s=nullptr; cuGetErrorString(e,&s); throw std::runtime_error(s?s:"CUDA error"); }
}
template<class T> struct Device {
    T* p = nullptr;
    size_t count;
    explicit Device(size_t n) : count(n) { ck(cudaMalloc(&p,n*sizeof(T))); ck(cudaMemset(p,0,n*sizeof(T))); }
    Device(const Device&) = delete;
    ~Device() { cudaFree(p); }
    void put(const std::vector<T>& v) {
        require(v.size()==count,"Upload size mismatch");
        ck(cudaMemcpy(p,v.data(),count*sizeof(T),cudaMemcpyHostToDevice));
    }
    std::vector<T> get(size_t n) const {
        require(n<=count,"Readback size mismatch");
        std::vector<T> v(n);
        ck(cudaMemcpy(v.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost));
        return v;
    }
};
template<class T> std::vector<T> read(const fs::path& f,size_t n) {
    require(fs::file_size(f)==n*sizeof(T),"Upstream file length mismatch");
    std::vector<T> v(n);
    std::ifstream in(f,std::ios::binary);
    in.exceptions(std::ios::badbit|std::ios::failbit);
    in.read(reinterpret_cast<char*>(v.data()),n*sizeof(T));
    return v;
}
template<class T> void append(std::ofstream& f,const std::vector<T>& v) {
    f.write(reinterpret_cast<const char*>(v.data()),v.size()*sizeof(T));
}
const bf16* tensor(const SafeTensors& st,const std::string& name,const std::vector<long long>& shape) {
    const auto& t=st.get("model.language_model.layers.0.linear_attn."+name);
    require(t.dtype=="BF16" && t.shape==shape,"Checkpoint type or shape differs");
    return reinterpret_cast<const bf16*>(t.data);
}
void compare(const std::vector<float>& a,const std::vector<float>& b,const char* name) {
    require(a.size()==b.size(),"Comparison length mismatch");
    for(size_t i=0;i<a.size();++i) if(std::memcmp(&a[i],&b[i],4)!=0)
        throw std::runtime_error(std::string(name)+" differs at word "+std::to_string(i));
}
// Replay the old accepted prefix. Follow the stock warp's exact 16-lane reduction tree.
void commit(std::vector<float>& matrix,const float* bank,int accepted) {
    for(int row=0;row<accepted;++row) for(int h=0;h<heads;++h) {
        const float* pr=bank+(row*heads+h)*record;
        for(int col=0;col<dim;++col) {
            float* s=matrix.data()+(h*dim+col)*dim;
            float sum[16]{};
            for(int j=0;j<dim;++j) { s[j]*=pr[257]; sum[j/8]=std::fma(s[j],pr[j],sum[j/8]); }
            for(int offset=8;offset;offset/=2)
                for(int i=0;i<offset;++i) sum[i]+=sum[i+offset];
            const float update=(pr[128+col]-sum[0])*pr[256];
            for(int j=0;j<dim;++j) s[j]=std::fma(pr[j],update,s[j]);
        }
    }
}
void rank_reference(const flash::Plan& plan,const fs::path& root,const fs::path& conv,const fs::path& out,
                    const fs::path& cubin,const SafeTensors& st,const char* bdf) {
    const int rank=plan.rank;
    int device;
    ck(cudaDeviceGetByPCIBusId(&device,bdf)); ck(cudaSetDevice(device)); ck(cudaFree(nullptr));
    CUmodule module; CUfunction rec;
    ck(cuModuleLoad(&module,cubin.c_str()));
    ck(cuModuleGetFunction(&rec,module,"_ZN5flash10k_dn_rec_dEPKfiiiiiS1_S1_S1_PfS2_PKiPKjS2_ib"));
    int regs, shared, local;
    ck(cuFuncGetAttribute(&regs,CU_FUNC_ATTRIBUTE_NUM_REGS,rec));
    ck(cuFuncGetAttribute(&shared,CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,rec));
    ck(cuFuncGetAttribute(&local,CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,rec));
    int nk=plan.k1-plan.k0,nv=plan.v1-plan.v0,k0=plan.k0,v0=plan.v0;
    require(nk==4 && nv==heads && pick_warps(2,hidden/16)==8,"Unexpected Chevron launch shape");
    std::string prefix="L00-r"+std::to_string(rank);
    std::ofstream fixture(out/(prefix+"-rec.bin"),std::ios::binary);
    fixture.exceptions(std::ios::failbit|std::ios::badbit);
    std::vector<bf16> weight(padded*hidden,__float2bfloat16(0.f));
    for(int side=0;side<2;++side) {
        auto* w=tensor(st,side?"in_proj_a.weight":"in_proj_b.weight",{48,hidden});
        std::memcpy(weight.data()+side*heads*hidden,w+v0*hidden,heads*hidden*sizeof(bf16));
    }
    std::vector<float> av(heads),bias(heads);
    auto* al=tensor(st,"A_log",{48}); auto* db=tensor(st,"dt_bias",{48});
    for(int h=0;h<heads;++h) { av[h]=-std::exp(__bfloat162float(al[v0+h])); bias[h]=__bfloat162float(db[v0+h]); }
    Device<bf16> w(weight.size()), x(4*hidden);
    Device<uint4> packed(w16_bytes(padded,hidden)/sizeof(uint4));
    Device<float> gates(4*padded),ab(4*width),A(heads),dt(heads),cv(4*channels),S(state_words),
                  pending(2*bank_words),y(4*heads*dim);
    Device<int> pn(1); Device<unsigned> step(1);
    w.put(weight); x.put(read<bf16>(root/"embeddings.bin",4*hidden));
    repack_w16(w.p,padded,hidden,packed.p,0); ck(cudaGetLastError());
    gemv_w16(W16{packed.p,padded,hidden},x.p,hidden,gates.p,padded,4,0); ck(cudaGetLastError());
    auto padded_gate=gates.get(4*padded);
    std::vector<float> logical;
    for(int row=0;row<4;++row) {
        logical.insert(logical.end(),padded_gate.begin()+row*padded,padded_gate.begin()+row*padded+width);
        for(int j=width;j<padded;++j) require(padded_gate[row*padded+j]==0.f,"Nonzero padding");
    }
    ab.put(logical); A.put(av); dt.put(bias);
    append(fixture,packed.get(packed.count)); append(fixture,padded_gate); append(fixture,logical);
    append(fixture,av); append(fixture,bias);
    auto snapshots=read<float>(conv/(prefix+"-conv-states.bin"),28*channels);
    size_t cursor=0;
    std::vector<float> previous(2*bank_words),matrix(state_words);
    int window=0;
    struct Window { int start, rows, accepted; };
    for(auto [start,rows,accepted] : {Window{0,4,0},Window{2,2,2},Window{0,1,1}}) {
        unsigned parity=window%2;
        pn.put({accepted}); step.put({parity});
        ck(cudaMemcpy(cv.p,snapshots.data()+cursor,rows*channels*4,cudaMemcpyHostToDevice));
        cursor+=(rows+7)*channels;
        float* first=ab.p+start*width;
        int ch=channels; bool now=false;
        void* args[]={&cv.p,&ch,&nk,&nv,&k0,&v0,&first,&A.p,&dt.p,&S.p,&pending.p,&pn.p,&step.p,&y.p,&rows,&now};
        ck(cudaMemset(y.p,0xff,y.count*4));
        ck(cuLaunchKernel(rec,nv,16,1,128,1,1,0,nullptr,args,nullptr)); ck(cudaDeviceSynchronize());
        auto actual=S.get(S.count), updated=pending.get(pending.count), output=y.get(rows*heads*dim);
        commit(matrix,previous.data()+(1-parity)*bank_words,accepted);
        compare(matrix,actual,"independent accepted-prefix matrix");
        const size_t first_record=parity*bank_words, past=first_record+rows*heads*record;
        for(size_t j=0;j<updated.size();++j) {
            require(std::isfinite(updated[j]),"Nonfinite pending state");
            if(j<first_record || j>=past) require(std::memcmp(&updated[j],&previous[j],4)==0,"Unwritten pending row changed");
        }
        for(float z:output) require(std::isfinite(z),"Nonfinite recurrent output");
        append(fixture,output); append(fixture,actual); append(fixture,updated);
        previous=std::move(updated); ++window;
    }
    require(cursor==snapshots.size(),"Incomplete convolution input");
    fixture.close();
    ck(cuModuleUnload(module));
    std::cout<<"PASS rank "<<rank<<" pci "<<bdf<<" three windows, full matrix replay, two parity banks; kernel registers "
             <<regs<<", shared "<<shared<<", local "<<local<<" bytes\n";
}
int main(int argc,char** argv) try {
    require(argc==6,"Usage: rec MODEL GOLDEN CONV_REF CUBIN NEW_OUTPUT");
    fs::path out=argv[5]; require(fs::create_directory(out),"Use a new reference directory");
    SafeTensors st; st.open((fs::path(argv[1])/"layer-00.safetensors").string());
    const char* pci[]={"0000:84:00.0","0000:81:00.0","0000:83:00.0","0000:82:00.0"};
    for(auto p:flash::make_plan(4,{1,1,1,1})) rank_reference(p,argv[2],argv[3],out,argv[4],st,pci[p.rank]);
} catch(const std::exception& e) { std::cerr<<e.what()<<"\n"; return 1; }

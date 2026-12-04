// Characterize the stock four-rank block selector separately from Q/K projection and attention.
#include "flash/flash.h"
#include <cuda.h>
#include <array>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>

constexpr int ranks = 4, budget = flash::IDX_TOPB, block = flash::IDX_R;
constexpr int rows = 8, stride = 640;
static_assert(budget == 512 && block == 4);
// Visible token counts (including the query). Row 4 deliberately ties across the cutoff.
const std::array<int,rows> visible = {2048, 2050, 2051, 2052, 2052, 2053, 4096, 8200};
const std::array<const char*,ranks> buses = {"0000:84:00.0","0000:81:00.0","0000:83:00.0","0000:82:00.0"};

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}
void check(cudaError_t e) { require(e == cudaSuccess, cudaGetErrorString(e)); }
void check(CUresult e) {
    if (e != CUDA_SUCCESS) { const char* s = nullptr; cuGetErrorString(e,&s); throw std::runtime_error(s ? s : "CUDA error"); }
}
template<class T> struct Buffer {
    T* p{};
    size_t count;
    explicit Buffer(size_t n) : count(n) { check(cudaMalloc(&p,n*sizeof(T))); }
    Buffer(const Buffer&) = delete;
    ~Buffer() { cudaFree(p); }
    void put(const std::vector<T>& v) {
        require(v.size() == count,"Upload length"); check(cudaMemcpy(p,v.data(),count*sizeof(T),cudaMemcpyHostToDevice));
    }
    std::vector<T> get() const {
        std::vector<T> v(count); check(cudaMemcpy(v.data(),p,count*sizeof(T),cudaMemcpyDeviceToHost)); return v;
    }
};
unsigned score_key(float f) {
    unsigned u; std::memcpy(&u,&f,4); return u | 0x80000000u; // fixture scores are nonnegative
}
struct RankRows {
    std::vector<float> scores = std::vector<float>(rows*stride,-1000);
    std::vector<int> counts = std::vector<int>(rows,-1);
    std::vector<int> selected = std::vector<int>(rows*stride,-7);
    std::vector<unsigned> keys = std::vector<unsigned>(rows*budget);
};
std::array<RankRows,ranks> expected(const std::vector<flash::Plan>& plans) {
    std::array<RankRows,ranks> result;
    const std::array<int,rows> totals = {-1,-1,-1,512,513,512,512,512};
    for (int t=0; t<rows; ++t) {
        const int blocks = visible[t]/block;
        std::vector<float> all;
        std::array<std::vector<float>,ranks> local;
        for (int b=0; b<blocks; ++b) {
            const int pos = b*block;
            int owner = -1;
            for (const auto& plan : plans) {
                int pos_in_period = pos % plan.period;
                if (pos_in_period >= plan.own0 && pos_in_period < plan.own0+plan.own) {
                    require(owner == -1,"Overlapping KV stripes"); owner = plan.rank;
                }
            }
            require(owner >= 0,"Unowned KV stripe");
            float score = t == 4 ? 0.0f : float((b*1879+17*t)%4093);
            all.push_back(score); local[owner].push_back(score);
        }
        std::sort(all.begin(),all.end(),std::greater<float>());
        int selected_total = 0;
        for (int r=0; r<ranks; ++r) {
            auto& ref = result[r];
            const auto& scores = local[r];
            require(scores.size() <= stride,"Increase row stride");
            std::copy(scores.begin(),scores.end(),ref.scores.begin()+t*stride);
            if (blocks <= budget) continue;
            std::vector<float> sorted = scores;
            std::sort(sorted.begin(),sorted.end(),std::greater<float>());
            for (size_t j=0; j<std::min<size_t>(budget,sorted.size()); ++j) ref.keys[t*budget+j] = score_key(sorted[j]);
            int count=0;
            for (size_t j=0; j<scores.size(); ++j)
                if (scores[j] >= all[budget-1]) ref.selected[t*stride+count++] = int(j);
            ref.counts[t] = count; selected_total += count;
        }
        require((blocks <= budget ? -1 : selected_total) == totals[t],"CPU boundary expectation");
    }
    return result;
}
// Stock driver ABI of the exchange argument (flash_kernels.cuh).
struct Exchange { float* recv[ranks]{}; unsigned* flags[ranks]{}; unsigned* seq{}; unsigned* done{}; unsigned* send_count{}; };
static_assert(sizeof(Exchange)==88);
struct Card {
    int device;
    CUmodule module{};
    CUfunction local{}, select{};
    Buffer<float> scores{rows*stride};
    Buffer<int> positions{rows};
    Buffer<unsigned> keys{rows*budget};
    Card(int device_id,const char* cubin,const RankRows& ref) : device(device_id) {
        check(cuModuleLoad(&module,cubin));
        check(cuModuleGetFunction(&local,module,"_ZN5flash11k_idx_localILb0EEEvPfPKiNS_4PlanEiPjS3_"));
        check(cuModuleGetFunction(&select,module,"_ZN5flash12k_idx_selectEPKfPKjPKiNS_4PlanEiNS_4XchgEPiS8_S5_bNS_6KvPoolES5_S8_"));
        scores.put(ref.scores);
        std::vector<int> pos; for(int n : visible) pos.push_back(n-1); positions.put(pos);
    }
    ~Card() { cuModuleUnload(module); }
};
int main(int argc,char** argv) try {
    require(argc==2,"Pass the stock SM86 cubin or --cpu");
    auto plans=flash::make_plan(ranks,{1,1,1,1});
    auto ref=expected(plans);
    if (std::string(argv[1])=="--cpu") {
        std::cout<<"CPU reference PASS: 8 rows including 2051/2052, cutoff ties, and more than 512 local blocks.\n"; return 0;
    }
    std::array<std::unique_ptr<Card>,ranks> cards;
    std::array<std::vector<unsigned>,ranks> sent;
    int ld=stride; void* nil=nullptr;
    for (int r=0; r<ranks; ++r) {
        int device;
        check(cudaDeviceGetByPCIBusId(&device,buses[r])); check(cudaSetDevice(device)); check(cudaFree(nullptr));
        cards[r]=std::make_unique<Card>(device,argv[1],ref[r]);
        auto& c=*cards[r];
        void* args[]={&c.scores.p,&nil,&plans[r],&ld,&c.keys.p,&c.positions.p};
        check(cuLaunchKernel(c.local,rows,1,1,1024,1,1,stride*4,nullptr,args,nullptr));
        sent[r]=c.keys.get();
        for (int t=0; t<rows; ++t) {
            std::vector<unsigned> ordered(sent[r].begin()+t*budget,sent[r].begin()+(t+1)*budget);
            std::sort(ordered.begin(),ordered.end(),std::greater<unsigned>());
            require(std::equal(ordered.begin(),ordered.end(),ref[r].keys.begin()+t*budget),"Local top keys rank "+std::to_string(r));
        }
    }
    for (int r=0; r<ranks; ++r) {
        auto& c=*cards[r]; check(cudaSetDevice(c.device));
        // Deliver exactly the first stage's key words into each stock receive-buffer layout.
        // Seed sequence 1 so sequence 2 reads slot zero. Only the populated rows are consumed.
        Buffer<unsigned> inbox(ranks*flash::PFM*budget), flags(ranks), seq(1), done(1);
        for (int s=0; s<ranks; ++s)
            check(cudaMemcpy(inbox.p+s*flash::PFM*budget,sent[s].data(),rows*budget*4,cudaMemcpyHostToDevice));
        flags.put(std::vector<unsigned>(ranks,2)); seq.put({1}); done.put({0});
        Buffer<int> selected(rows*stride), counts(rows);
        selected.put(std::vector<int>(rows*stride,-7)); counts.put(std::vector<int>(rows,-9));
        Exchange x; x.recv[r]=reinterpret_cast<float*>(inbox.p); x.flags[r]=flags.p; x.seq=seq.p; x.done=done.p;
        bool encoded=false; flash::KvPool pool{};
        void* args[]={&c.scores.p,&c.keys.p,&nil,&plans[r],&ld,&x,&selected.p,&counts.p,&c.positions.p,&encoded,&pool,&nil,&nil};
        check(cuLaunchKernel(c.select,rows,1,1,1024,1,1,0,nullptr,args,nullptr));
        require(counts.get()==ref[r].counts && selected.get()==ref[r].selected,"Selected IDs/counts rank "+std::to_string(r));
        require(seq.get()[0]==2 && done.get()[0]==0,"Exchange counters");
        std::cout<<"PASS rank "<<r<<" stock Linux keys, selected IDs, counts, untouched slots across 8 rows\n";
    }
    for(auto& card:cards) { check(cudaSetDevice(card->device)); card.reset(); }
    std::cout<<"QSA selector PASS: stock SM86 local and global selection; host-staged keys, deterministic scores.\n";
} catch (const std::exception& e) { std::cerr<<e.what()<<"\n"; return 1; }

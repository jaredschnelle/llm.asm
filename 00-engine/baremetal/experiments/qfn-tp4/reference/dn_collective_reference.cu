// Submit the actual layer 0 output contributions to Chevron's four-rank allreduce_add.
#include "kernels/comm.cuh"
#include "kernels/watchdog.cuh"
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <thread>
#include <vector>

namespace fs=std::filesystem;
constexpr int h=2560, heads_width=1536, ranks=4;
constexpr int rows[]={4,2,1};
struct Barrier {
    std::mutex mu;
    std::condition_variable cv;
    int arrived=0, generation=0;
    void wait() {
        std::unique_lock lock(mu);
        int old=generation;
        if (++arrived==ranks) {arrived=0; ++generation; cv.notify_all();}
        else cv.wait(lock,[&]{return generation!=old;});
    }
};
float wire(float v) {
    uint32_t bits;
    memcpy(&bits,&v,4);
    bits=(bits+0x7fff+((bits>>16)&1))&0xffff0000u;
    memcpy(&v,&bits,4);
    return v;
}
template<class T> T* zero(size_t n) {
    T* p; CUDA_CHECK(cudaMalloc(&p,n*sizeof(T))); CUDA_CHECK(cudaMemset(p,0,n*sizeof(T))); return p;
}
int main(int argc,char** argv) try {
    const bool experts=argc==4 && std::string(argv[3])=="--experts";
    if((!experts && argc!=3) || fs::exists(argv[2])) throw std::runtime_error("Usage: collective LOCAL_OUTPUTS NEW_GOLDEN_FILE [--experts]");
    const int windows=experts?1:3;
    std::array<std::array<std::vector<float>,3>,ranks> parts;
    std::array<std::vector<float>,3> expected;
    int device_count; CUDA_CHECK(cudaGetDeviceCount(&device_count));
    if (device_count!=4) throw std::runtime_error("Select exactly four headless GPU UUIDs");
    int devices[ranks];
    const char* pci[]={"0000:84:00.0","0000:81:00.0","0000:83:00.0","0000:82:00.0"};
    for(int g=0;g<ranks;++g) {
        CUDA_CHECK(cudaDeviceGetByPCIBusId(&devices[g],pci[g]));
        if(devices[g]!=g) throw std::runtime_error("Visible GPU order differs from rank mapping");
        std::string filename=experts?"rank-"+std::to_string(g)+".bin":"L00-r"+std::to_string(g)+"-out.bin";
        std::ifstream f(fs::path(argv[1])/filename,std::ios::binary);
        f.exceptions(std::ios::badbit|std::ios::failbit);
        if(experts) f.seekg(-std::streamoff(4*h*4),std::ios::end);
        else f.seekg(256+h*heads_width/2+h*heads_width/64);
        for(int w=0;w<windows;++w) {
            if(!experts) f.seekg(rows[w]*heads_width*2,std::ios::cur);
            auto& data=parts[g][w];
            data.resize(rows[w]*h);
            f.read(reinterpret_cast<char*>(data.data()),data.size()*4);
        }
        if(!experts && f.tellg()!=2120960) throw std::runtime_error("Unexpected output fixture layout");
    }
    for(int w=0;w<windows;++w) {
        auto& v=expected[w]; v.resize(rows[w]*h);
        for(size_t j=0;j<v.size();++j) {
            float sum=0.f;
            for(int g=0;g<ranks;++g) sum+=wire(parts[g][w][j]);
            v[j]=0.f+wire(sum);
        }
    }
    auto comm=comm_create(ranks,64*h,h);
    bool peer=comm_enable_p2p(comm,devices);
    Barrier barrier;
    std::atomic<int> mismatches{0};
    std::vector<std::thread> workers;
    for(int g=0;g<ranks;++g) workers.emplace_back([&,g]{
        CUDA_CHECK(cudaSetDevice(g)); qe_wd_init(g,g);
        cudaStream_t stream;
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        qe_wd_stream(g,g,(void*)stream);
        CommCounters ctr{};
        ctr.seq=zero<unsigned>(1); ctr.done=zero<unsigned>(2); ctr.go=zero<unsigned>(1);
        ctr.bar=zero<unsigned>(2); ctr.ss=zero<float>(kCommBlocks*kMaxBatchRows);
        ctr.epoch=zero<unsigned>(1); ctr.ready=zero<unsigned>(4096);
        float* y=zero<float>(4*h); float* partial=zero<float>(4*h);
        barrier.wait();
        for(int w=0;w<windows;++w) {
            const size_t count=rows[w]*h;
            CUDA_CHECK(cudaMemcpyAsync(partial,parts[g][w].data(),count*4,cudaMemcpyHostToDevice,stream));
            CUDA_CHECK(cudaMemsetAsync(y,0,4*h*4,stream));
            comm_begin_unit(ctr,stream);
            CUDA_CHECK(cudaStreamSynchronize(stream)); barrier.wait();
            allreduce_add(y,partial,rows[w],h,comm,g,ctr,stream,nullptr,0.f,nullptr,0);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<float> got(count); CUDA_CHECK(cudaMemcpy(got.data(),y,count*4,cudaMemcpyDeviceToHost));
            for(size_t j=0;j<count;++j) if(memcmp(&got[j],&expected[w][j],4)) ++mismatches;
            barrier.wait();
        }
        for(void* p:{(void*)ctr.seq,(void*)ctr.done,(void*)ctr.go,(void*)ctr.bar,(void*)ctr.ss,(void*)ctr.epoch,
                     (void*)ctr.ready,(void*)y,(void*)partial}) CUDA_CHECK(cudaFree(p));
        CUDA_CHECK(cudaStreamDestroy(stream));
    });
    for(auto& t:workers)t.join();
    if(peer) comm_free_p2p(comm,devices);
    CUDA_CHECK(cudaFreeHost(comm.ll)); CUDA_CHECK(cudaFreeHost(comm.data)); CUDA_CHECK(cudaFreeHost(comm.flags));
    if(mismatches) throw std::runtime_error("Chevron versus CPU word mismatches: "+std::to_string(mismatches.load()));
    std::ofstream out(argv[2],std::ios::binary); out.exceptions(std::ios::badbit|std::ios::failbit);
    for(const auto& v:expected) out.write(reinterpret_cast<const char*>(v.data()),v.size()*4);
    std::cout<<"PASS stock four-rank allreduce_add and independent BF16 wire reduction; "
             <<(experts?"40960 FP32 words, four expert rows":"71680 FP32 words, widths 4,2,1")
             <<", Linux P2P "<<peer<<"\n";
} catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}

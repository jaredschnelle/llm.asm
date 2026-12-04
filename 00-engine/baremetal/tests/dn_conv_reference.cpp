// Produce rank-local layer 0 convolution fixtures from upstream checked projections.
#include "flash/flash.h"
#include <cuda.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
namespace fs = std::filesystem;
using Bytes = std::vector<char>;
constexpr int channels = 2560, stride = 4096, tokens = 4;
constexpr int row_bytes = channels * sizeof(float);

void check(CUresult code) {
    if (code != CUDA_SUCCESS) {
        const char* message = nullptr;
        cuGetErrorString(code,&message);
        throw std::runtime_error(message ? message : "CUDA driver error");
    }
}
struct Buffer {
    CUdeviceptr ptr;
    size_t size;
    explicit Buffer(size_t n) : size(n) { check(cuMemAlloc(&ptr,size)); }
    Buffer(const Buffer&) = delete;
    ~Buffer() { cuMemFree(ptr); }
    Bytes get(size_t n) const {
        if (n > size) throw std::runtime_error("Invalid readback length");
        Bytes out(n);
        check(cuMemcpyDtoH(out.data(),ptr,n));
        return out;
    }
};
void save(const fs::path& path,const Bytes& data) {
    std::ofstream f(path,std::ios::binary);
    f.exceptions(std::ios::failbit | std::ios::badbit);
    f.write(data.data(),data.size());
}
Bytes load(const fs::path& path,size_t size) {
    if (fs::file_size(path) != size) throw std::runtime_error(path.string()+": unexpected size");
    std::ifstream f(path,std::ios::binary);
    Bytes out(size);
    if (!f.read(out.data(),size)) throw std::runtime_error(path.string()+": read failed");
    return out;
}
Bytes weights(const TensorInfo& tensor,const flash::Plan& p) {
    if (tensor.dtype != "BF16" || tensor.shape != std::vector<long long>{10240,1,4})
        throw std::runtime_error("Invalid checkpoint convolution tensor");
    Bytes out;
    auto append = [&](int begin,int end) {
        out.insert(out.end(),tensor.data+begin*8,tensor.data+end*8);
    };
    const int keys = flash::LNK*flash::DK;
    append(p.k0*flash::DK,p.k1*flash::DK);
    append(keys+p.k0*flash::DK,keys+p.k1*flash::DK);
    append(2*keys+p.v0*flash::DV,2*keys+p.v1*flash::DV);
    if (out.size() != channels*8) throw std::runtime_error("Rank size mismatch");
    return out;
}

void oracle(CUfunction function, const Bytes& qkvz, const Bytes& cw, const fs::path& path) {
    Buffer proj(qkvz.size()), w(cw.size()), hist(3*row_bytes), pend(4*row_bytes);
    Buffer accepted(4), out(4*row_bytes);
    check(cuMemcpyHtoD(proj.ptr,qkvz.data(),proj.size));
    check(cuMemcpyHtoD(w.ptr,cw.data(),w.size));
    check(cuMemsetD8(hist.ptr,0,hist.size));
    check(cuMemsetD8(pend.ptr,0,pend.size));
    Bytes snapshots, cpu_hist(hist.size,0), cpu_pend(pend.size,0);
    struct Window { int start, rows, commit; };
    for (auto [start,m,n] : {Window{0,4,0},Window{2,2,2},Window{0,1,1}}) {
        CUdeviceptr first = proj.ptr + size_t(start)*stride*4;
        int ld = stride, ch = channels;
        unsigned char immediate = 0;
        check(cuMemcpyHtoD(accepted.ptr,&n,4));
        check(cuMemsetD8(out.ptr,0xff,out.size));
        void* params[] = {&first,&ld,&ch,&w.ptr,&hist.ptr,&pend.ptr,&accepted.ptr,&out.ptr,&m,&immediate};
        check(cuLaunchKernel(function,(channels+255)/256,1,1,256,1,1,0,nullptr,params,nullptr));
        check(cuCtxSynchronize());
        for (int j=0; j<n; ++j) {
            std::memmove(cpu_hist.data(),cpu_hist.data()+row_bytes,2*row_bytes);
            std::memcpy(cpu_hist.data()+2*row_bytes,cpu_pend.data()+j*row_bytes,row_bytes);
        }
        for (int j=0; j<m; ++j)
            std::memcpy(cpu_pend.data()+j*row_bytes,qkvz.data()+(start+j)*stride*4,row_bytes);
        if (cpu_hist != hist.get(hist.size) || cpu_pend != pend.get(pend.size))
            throw std::runtime_error("Stock kernel disagrees with accepted-prefix history");
        auto result = out.get(m*row_bytes);
        for (size_t b=0; b<result.size(); b+=4) {
            uint32_t bits;
            std::memcpy(&bits,result.data()+b,4);
            if ((bits & 0x7f800000) == 0x7f800000) throw std::runtime_error("Non-finite convolution output");
        }
        for (const Bytes* field : {&result,&cpu_hist,&cpu_pend})
            snapshots.insert(snapshots.end(),field->begin(),field->end());
    }
    save(path,snapshots);
}

int main(int argc,char** argv) try {
    if (argc != 5 && argc != 7)
        throw std::runtime_error("Usage: dn_conv_reference MODEL PROJECTION_DIR OUTPUT CUBIN [PCI_BDF KERNEL_SYMBOL]");
    const bool live = argc == 7;
    fs::path model(argv[1]), upstream(argv[2]), output(argv[3]);
    if (!fs::create_directory(output)) throw std::runtime_error("Use a new output directory");
    CUcontext ctx{}; CUmodule module{}; CUfunction kernel{};
    if (live) {
        CUdevice dev;
        check(cuInit(0)); check(cuDeviceGetByPCIBusId(&dev,argv[5]));
        check(cuDevicePrimaryCtxRetain(&ctx,dev)); check(cuCtxSetCurrent(ctx));
        check(cuModuleLoad(&module,argv[4])); check(cuModuleGetFunction(&kernel,module,argv[6]));
    }
    SafeTensors st;
    st.open((model/"layer-00.safetensors").string());
    const auto& cw = st.get("model.language_model.layers.0.linear_attn.conv1d.weight");
    for (auto p : flash::make_plan(4,{1,1,1,1})) {
        const auto prefix = "L00-r"+std::to_string(p.rank);
        Bytes part = weights(cw,p);
        Bytes proj = load(upstream/(prefix+"-golden.f32"),tokens*stride*4);
        save(output/(prefix+"-conv-weights.bin"),part);
        if (live) oracle(kernel,proj,part,output/(prefix+"-conv-states.bin"));
    }
    if (live) { check(cuModuleUnload(module)); std::cout<<"PASS stock convolution and independent history checks on three windows per rank\n"; }
    else std::cout<<"Packed layer 0 convolution weights for four ranks\n";
} catch (const std::exception& err) { std::cerr<<err.what()<<"\n"; return 1; }

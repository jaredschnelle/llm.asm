// Compare the offline rank files against the stock loader's rank plan and CUDA repacker.
#include "flash/flash.h"
#include <array>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace fs = std::filesystem;
using Bytes = std::vector<char>;

void ck(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
struct Device {
    char* data = nullptr;
    explicit Device(size_t n) { ck(cudaMalloc(&data, n)); }
    Device(const Device&) = delete;
    ~Device() { cudaFree(data); }
};
struct Rows { std::string tensor; int first, end; };

Bytes embeddings(const fs::path& model) {
    SafeTensors base;
    base.open((model / "base.safetensors").string());
    const auto& t = base.get("model.language_model.embed_tokens.weight");
    if (t.dtype != "BF16" || t.shape != std::vector<long long>{flash::VOCAB,flash::H})
        throw std::runtime_error("Unexpected embedding type or dimensions");
    Bytes x;
    for (int id : {0, 42, 4096, 248044}) {
        const char* row = t.data + size_t(id) * flash::H * 2;
        x.insert(x.end(), row, row + flash::H * 2);
    }
    return x;
}

void save(const fs::path& path, const Bytes& data) {
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.write(data.data(),data.size());
}

size_t compare(const fs::path& path, const SafeTensors& layer, const std::vector<Rows>& spans,
               int c0, int c1, const Bytes& x, const fs::path& golden) {
    Bytes q, s;
    int n = 0, k = c1 - c0;
    for (const auto& span : spans) {
        const auto& w = layer.get(span.tensor + ".weight_packed");
        const auto& b = layer.get(span.tensor + ".weight_scale");
        if (w.dtype != "I32" || b.dtype != "BF16" || w.shape.size() != 2 ||
            b.shape != std::vector<long long>{w.shape[0], w.shape[1]/16} ||
            span.first < 0 || span.first >= span.end || span.end > w.shape[0] ||
            c0 < 0 || c1 > w.shape[1]*8 || k <= 0 || k % 128 || c0 % 128)
            throw std::runtime_error("Unexpected dimensions: " + span.tensor);
        for (int row = span.first; row < span.end; ++row) {
            const char* wrow = w.data + row*w.shape[1]*4 + c0/2;
            const char* brow = b.data + row*b.shape[1]*2 + c0/64;
            q.insert(q.end(), wrow, wrow + k/2);
            s.insert(s.end(), brow, brow + k/64);
        }
        n += span.end - span.first;
    }
    Device rawq(q.size()), raws(s.size()), weights(q.size()), scales(s.size());
    ck(cudaMemcpy(rawq.data, q.data(), q.size(), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(raws.data, s.data(), s.size(), cudaMemcpyHostToDevice));
    repack_w4((int32_t*)rawq.data, (bf16*)raws.data, n, k, (uint4*)weights.data, (bf16*)scales.data, 0);
    ck(cudaGetLastError());
    Bytes ref(q.size() + s.size()), actual(ref.size());
    ck(cudaMemcpy(ref.data(), weights.data, q.size(), cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(ref.data() + q.size(), scales.data, s.size(), cudaMemcpyDeviceToHost));
    std::ifstream in(path, std::ios::binary);
    if (fs::file_size(path) != ref.size() || !in.read(actual.data(), actual.size()))
        throw std::runtime_error("Missing or truncated: " + path.string());
    auto mismatch = std::mismatch(ref.begin(), ref.end(), actual.begin());
    if (mismatch.first != ref.end()) throw std::runtime_error(path.string() + " byte " +
        std::to_string(mismatch.first-ref.begin()) + " differs from stock repack_w4");
    if (!golden.empty()) {
        const int m = 4;
        if (x.size() != size_t(m)*k*2 || pick_warps(n/16,k/128,true) != 8)
            throw std::runtime_error("Unexpected reference launch shape");
        Bytes result(size_t(m)*n*4);
        Device xd(x.size()), yd(result.size());
        ck(cudaMemcpy(xd.data, x.data(), x.size(), cudaMemcpyHostToDevice));
        ck(cudaMemset(yd.data, 0xff, result.size()));
        gemv_w4(W4{(uint4*)weights.data,(bf16*)scales.data,n,k,false},
                (bf16*)xd.data, k, (float*)yd.data, n, m, 0);
        ck(cudaGetLastError());
        ck(cudaMemcpy(result.data(), yd.data, result.size(), cudaMemcpyDeviceToHost));
        for (size_t b = 0; b < result.size(); b += 4) {
            uint32_t bits;
            memcpy(&bits, result.data()+b, sizeof(bits));
            if ((bits & 0x7f800000) == 0x7f800000) throw std::runtime_error("Non-finite reference");
        }
        save(golden, result);
    }
    return ref.size();
}

int main(int argc, char** argv) try {
    if (argc != 4) throw std::runtime_error("Usage: check_deltanet MODEL PACKED GOLDEN_DIR");
    fs::path model(argv[1]), packed(argv[2]), out(argv[3]);
    if (!fs::create_directory(out)) throw std::runtime_error("Golden directory already exists");
    setenv("QE_GEMV_NW_SMALL","8",1);
    auto plan = flash::make_plan(4,{1,1,1,1});
    const std::array<const char*,4> pci{"0000:82:00.0","0000:81:00.0","0000:83:00.0","0000:84:00.0"};
    auto x = embeddings(model);
    save(out / "embeddings.bin",x);
    size_t bytes = 0, matrices = 0;
    for (int i = 0; i < flash::LAYERS; ++i) {
        char id[8];
        snprintf(id,sizeof(id),"%02d",i);
        SafeTensors st;
        st.open((model / ("layer-"+std::string(id)+".safetensors")).string());
        auto base = "model.language_model.layers."+std::to_string(i)+".linear_attn.";
        if (!st.has(base+"in_proj_qkv.weight_packed")) continue;
        for (const auto& p : plan) {
            int device;
            ck(cudaDeviceGetByPCIBusId(&device,pci.at(p.rank)));
            ck(cudaSetDevice(device));
            auto qp = base+"in_proj_qkv", zp = base+"in_proj_z";
            auto name = "L"+std::string(id)+"-r"+std::to_string(p.rank)+"-";
            const int v0 = p.v0*flash::DV, v1 = p.v1*flash::DV;
            const int k0 = p.k0*flash::DK, k1 = p.k1*flash::DK, keys = flash::LNK*flash::DK;
            bytes += compare(packed/(name+"dn_in.bin"),st,{{qp,k0,k1},{qp,keys+k0,keys+k1},
                {qp,2*keys+v0,2*keys+v1},{zp,v0,v1}},0,flash::H,x,
                i == 0 ? out/(name+"golden.f32") : fs::path{});
            bytes += compare(packed/(name+"dn_out.bin"),st,{{base+"out_proj",0,flash::H}},v0,v1,x,{});
            matrices += 2;
        }
        std::cout << "Layer " << id << " PASS, cumulative " << matrices << " matrices, " << bytes << " bytes\n";
    }
    if (matrices != 288) throw std::runtime_error("Unexpected DeltaNet matrix count");
    std::cout << "PASS four PCI ranks, 36 layers, " << bytes << " bytes, zero mismatches\n";
    return 0;
} catch (const std::exception& err) {
    std::cerr << err.what() << '\n';
    return 1;
}

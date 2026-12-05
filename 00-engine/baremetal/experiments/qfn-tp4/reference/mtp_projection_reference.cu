// Run the original Chevron prepare/combine kernels and W8 projections on target residuals.
#include "reference_io.cuh"
#include <algorithm>
#include <cstring>
#include <unistd.h>

constexpr int hc = flash::HC, h = flash::H, rw = flash::RW;
static_assert(h == 2560 && hc == 4 && rw == h * hc);
const char* prep_name = "_ZN5flash10k_mtp_prepEPK13__nv_bfloat16PKiPKfS2_S2_PS0_S7_";
const char* combine_name = "_ZN5flash10k_mtp_combEPKfS1_Pf";

const bf16* weight(const SafeTensors& source, const std::string& key, std::vector<long long> shape) {
    const auto& item = source.get(key);
    require(item.dtype == "BF16" && item.shape == shape, "Unexpected checkpoint weight");
    return reinterpret_cast<const bf16*>(item.data);
}

struct StockProjection {
    Device<uint4> quant{size_t(h)*h/16};
    Device<bf16> scales{size_t(h)*h/128};
    W8 matrix{quant.p, scales.p, h, h};

    explicit StockProjection(const bf16* host) {
        Device<bf16> input(size_t(h)*h);
        ck(cudaMemcpy(input.p, host, input.count*sizeof(bf16), cudaMemcpyHostToDevice));
        quantize_w8(input.p, h, h, quant.p, scales.p, nullptr);
        ck(cudaDeviceSynchronize());
    }
};

template<class T> void save(const fs::path& dir, const char* name, Device<T>& buffer, size_t count) {
    auto data = buffer.get(count);
    for (auto v : data) require(std::isfinite(float(v)), "Non-finite MTP output");
    std::ofstream out(dir/name, std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    append(out, data);
}

int main(int argc, char** argv) try {
    const bool single = argc > 1 && std::string(argv[1]) == "--single-row";
    if (single) {
        --argc;
        ++argv;
    }
    const int rows = single ? 1 : 4;
    const bool inspect = argc == 4 && std::string(argv[1]) == "--check-inputs";
    require(inspect || argc == 7, "Usage: [--single-row] --check-inputs MODEL INPUTS or [--single-row] MODEL INPUTS STOCK_FLASH_CUBIN TEXT_CUBIN HEADLESS_BDF NEW_OUTPUT");
    const fs::path model = argv[inspect ? 2 : 1], inputs = argv[inspect ? 3 : 2];
    SafeTensors base, draft;
    base.open((model/"base.safetensors").string());
    draft.open((model/"mtp.safetensors").string());
    draft.open((model/"mtp-int4.safetensors").string());
    const auto* table = weight(base, "model.language_model.embed_tokens.weight", {248320,h});
    const auto* we = weight(draft, "mtp.pre_fc_norm_embedding.weight", {h});
    const auto* wh = weight(draft, "mtp.pre_fc_norm_hidden.weight", {rw});
    const auto* fce = weight(draft, "mtp.fc_embedding.weight", {h,h});
    const auto* fch = weight(draft, "mtp.fc_hidden.weight", {h,h});
    const auto ids = read<int>(inputs/"tokens.i32", rows);
    const auto embeddings = read<bf16>(inputs/"embedding.bf16", rows*h);
    const auto residual = read<float>(inputs/"target-residual.f32", rows*rw);
    for (float value : residual) require(std::isfinite(value), "Non-finite target residual");
    for (int row=0; row<rows; ++row) {
        require(ids[row]>=0 && ids[row]<248320, "Invalid target token");
        require(!std::memcmp(table+size_t(ids[row])*h, embeddings.data()+row*h, h*sizeof(bf16)),
                "Target embedding differs from the stock checkpoint loader");
    }
    if (inspect) {
        std::cout << (single ? "PASS one target ID, its checkpoint embedding, finite residual and draft source shapes\n"
                             : "PASS four target IDs, their checkpoint embeddings, finite residuals and draft source shapes\n");
        return 0;
    }

    const fs::path out = argv[6];
    require(!fs::exists(out), "Use a new projection output directory");
    int gpu;
    ck(cudaDeviceGetByPCIBusId(&gpu, argv[5]));
    ck(cudaSetDevice(gpu));
    ck(cudaFree(nullptr));
    gemv_workspace_init();  // Stock W8 packs activations when the hidden branch exceeds eight rows.
    CUmodule module;
    CUfunction prep, combine;
    ck(cuModuleLoad(&module, argv[3]));
    ck(cuModuleGetFunction(&prep, module, prep_name));
    ck(cuModuleGetFunction(&combine, module, combine_name));
    CUmodule native;
    CUfunction text_prep, text_combine;
    ck(cuModuleLoad(&native, argv[4]));
    ck(cuModuleGetFunction(&text_prep, native, prep_name));
    ck(cuModuleGetFunction(&text_combine, native, combine_name));
    StockProjection fc_embedding(fce), fc_hidden(fch);
    Device<int> tokens(rows);
    tokens.put(ids);
    // Keep the original token IDs and put only their embedding rows at their original offsets.
    Device<bf16> emb(size_t(*std::max_element(ids.begin(),ids.end())+1)*h);
    for (int row=0; row<rows; ++row)
        ck(cudaMemcpy(emb.p+size_t(ids[row])*h, embeddings.data()+row*h, h*sizeof(bf16), cudaMemcpyHostToDevice));
    Device<float> target(rows*rw);
    target.put(residual);
    Device<bf16> e_norm(h), h_norm(rw), en(rows*h), hn(rows*rw);
    ck(cudaMemcpy(e_norm.p, we, h*sizeof(bf16), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(h_norm.p, wh, rw*sizeof(bf16), cudaMemcpyHostToDevice));
    Device<float> fe(rows*h), fh(rows*rw), combined(rows*rw);
    void* prep_args[] = {&emb.p, &tokens.p, &target.p, &e_norm.p, &h_norm.p, &en.p, &hn.p};
    void* combine_args[] = {&fe.p, &fh.p, &combined.p};

    Device<bf16> compact(rows*h), nen(rows*h), nhn(rows*rw);
    Device<int> compact_ids(rows);
    compact.put(embeddings);
    std::vector<int> indices(rows);
    for (int row=0; row<rows; ++row) indices[row]=row;
    compact_ids.put(indices);
    Device<float> candidate(rows*rw);
    void* text_args[] = {&compact.p, &compact_ids.p, &target.p, &e_norm.p, &h_norm.p, &nen.p, &nhn.p};
    void* text_sum_args[] = {&fe.p, &fh.p, &candidate.p};
    const auto partial = out.parent_path() / (out.filename().string()+".partial-"+std::to_string(getpid()));
    require(fs::create_directory(partial), "Use a fresh capture directory");
    for (int m=1; m<=rows; ++m) {
        // Distinct poisons expose incomplete writes in either normalization kernel.
        ck(cudaMemset(en.p, 0xff, m*h*sizeof(bf16)));
        ck(cudaMemset(hn.p, 0xff, m*rw*sizeof(bf16)));
        ck(cudaMemset(nen.p, 0xa5, m*h*sizeof(bf16)));
        ck(cudaMemset(nhn.p, 0xa5, m*rw*sizeof(bf16)));
        ck(cudaMemset(fe.p, 0xff, m*h*sizeof(float)));
        ck(cudaMemset(fh.p, 0xff, m*rw*sizeof(float)));
        ck(cudaMemset(combined.p, 0xff, m*rw*sizeof(float)));
        ck(cudaMemset(candidate.p, 0xa5, m*rw*sizeof(float)));
        ck(cuLaunchKernel(text_prep, m,hc+1,1, 256,1,1, 0,nullptr, text_args,nullptr));
        ck(cuLaunchKernel(prep, m,hc+1,1, 256,1,1, 0,nullptr, prep_args,nullptr));
        // At Chevron's default FLASH_ROWS_GEMV threshold, all four decode sizes use GEMV.
        gemv_w8(fc_embedding.matrix, en.p, h, fe.p, h, m, nullptr);
        gemv_w8(fc_hidden.matrix, hn.p, h, fh.p, h, m*hc, nullptr);
        ck(cuLaunchKernel(combine, m,1,1, 512,1,1, 0,nullptr, combine_args,nullptr));
        ck(cudaDeviceSynchronize());
        ck(cuLaunchKernel(text_combine, m,1,1, 512,1,1, 0,nullptr, text_sum_args,nullptr));
        ck(cudaDeviceSynchronize());
        auto exact = [](const auto& ref, const auto& test) {
            return ref.size()==test.size() && !std::memcmp(ref.data(),test.data(),ref.size()*sizeof(ref[0]));
        };
        require(exact(en.get(m*h), nen.get(m*h)), "Text embedding normalization differs");
        require(exact(hn.get(m*rw), nhn.get(m*rw)), "Text residual normalization differs");
        require(exact(combined.get(m*rw), candidate.get(m*rw)), "Text projection sum differs");
        const auto a=fe.get(m*h), b=fh.get(m*rw), sum=combined.get(m*rw);
        for (int i=0; i<m*rw; ++i)
            require(sum[i] == a[(i/rw)*h+i%h]+b[i], "Unexpected per-channel projection sum");
        const auto dir = partial/("rows-"+std::to_string(m));
        require(fs::create_directory(dir), "Could not create row output");
        save(dir, "embedding-norm.bf16", en, m*h);
        save(dir, "hidden-norm.bf16", hn, m*rw);
        save(dir, "embedding-projection.f32", fe, m*h);
        save(dir, "hidden-projection.f32", fh, m*rw);
        save(dir, "draft-residual.f32", combined, m*rw);
    }
    ck(cuModuleUnload(native));
    ck(cuModuleUnload(module));
    fs::rename(partial, out);
    std::cout << (single ? "PASS stock single-row draft input projection on "
                         : "PASS stock draft input projection for one through four rows on ") << argv[5] << '\n';
} catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }

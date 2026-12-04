// Compile with Chevron's unmodified host ngram_row function (from flash_capi.cpp)
// included in ple_chevron_row.inc. Emit both ordinary and boundary-case histories.
#include "flash/flash.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
using namespace flash;
#include "ple_chevron_row.inc"

int main(int argc, char** argv) try {
    if (argc != 3 && argc != 4) throw std::runtime_error("Usage: ple_reference MODEL OUTPUT_DIRECTORY [TOKEN_IDS_I32]");
    namespace fs = std::filesystem;
    const fs::path model(argv[1]), output(argv[2]);
    SafeTensors st;
    const auto table = (model/"ngram_int8.safetensors").string();
    st.open(table);
    st.open((model/"layer-01.safetensors").string());
    if (!fs::create_directory(output)) throw std::runtime_error("Destination exists");
    std::ofstream meta(output/"ple_meta.inc"), tokens_file(output/"ple_tokens.bin",std::ios::binary);
    std::ofstream golden(output/"ple_expected.bin",std::ios::binary);
    for (auto* f : {&meta,&tokens_file,&golden}) f->exceptions(std::ios::failbit | std::ios::badbit);
    const std::string pre = "model.language_model.layers.1.ple.ple_embedding.";
    HostTables ht;
    const auto file_bytes = fs::file_size(table);
    meta << "%define PLE_FILE_BYTES " << file_bytes << "\n";
    auto config = [&](const std::string& name,const char* label,long long* data,size_t n) {
        const auto& t = st.get(pre+name);
        if (t.dtype != "I64" || t.nbytes != n*8) throw std::runtime_error("Unexpected " + name);
        memcpy(data,t.data,n*8);
        meta << label << ": dq ";
        for (size_t i=0; i<n; ++i) meta << (i ? "," : "") << data[i];
        meta << "\n";
    };
    config("layer_multipliers","ple_mult",ht.mult,3);
    config("ngram_heads_vocab_sizes","ple_sizes",ht.vsz,PLE_HEADS);
    config("ngram_heads_offsets","ple_offsets",ht.voff,PLE_HEADS);
    for (int head=0; head<PLE_HEADS; ++head)
        if (ht.vsz[head] <= 0 || ht.voff[head] < 0 || ht.voff[head]+ht.vsz[head] > 128LL*NGRAM_ROWS)
            throw std::runtime_error("Invalid head range");
    meta << "ple_shards: dq ";
    for (int shard=0; shard<128; ++shard) {
        const auto& t = st.get(pre+"ngram_q8.shard_"+std::to_string(shard));
        size_t offset;
        if (t.dtype != "U8" || t.shape != std::vector<long long>{NGRAM_ROWS,NGRAM_Q8_ROW} ||
            st.file_of(t.data,&offset) != table || offset+t.nbytes > file_bytes)
            throw std::runtime_error("Invalid INT8 shard " + std::to_string(shard));
        ht.ngram8.push_back((const uint8_t*)t.data);
        meta << (shard ? "," : "") << offset;
    }
    meta << "\n";
    std::vector<int> tokens{0,42,EOS,EOS,4096,kImgToken,kImgToken+5,IMAGE_PAD,0,0,1,1,1,EOS,12345};
    if (argc == 4) {
        const auto size = fs::file_size(argv[3]);
        if (!size || size % sizeof(int) || size / sizeof(int) > std::numeric_limits<int>::max())
            throw std::runtime_error("Invalid token file size");
        tokens.resize(size / sizeof(int));
        std::ifstream ids(argv[3],std::ios::binary);
        ids.exceptions(std::ios::badbit | std::ios::failbit);
        ids.read(reinterpret_cast<char*>(tokens.data()),size);
        for (int id : tokens) if (id < 0) throw std::runtime_error("Negative token ID");
    } else {
        std::mt19937 rng(3090);
        while (tokens.size() < 512) tokens.push_back(int(rng()%VOCAB));
    }
    tokens_file.write((char*)tokens.data(),tokens.size()*sizeof(int));
    std::vector<bf16> row(H);
    for (size_t t=0; t<tokens.size(); ++t) {
        ngram_row(ht,tokens,t,row.data());
        golden.write((char*)row.data(),row.size()*sizeof(bf16));
    }
    std::cout << tokens.size() << " token positions, " << tokens.size()*PLE_HEADS
              << " row lookups, " << tokens.size()*H << " expected BF16 words\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}

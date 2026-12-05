// Replay Chevron's four-rank prefill reduction and FP32 residual update on the CPU.
// Files contain consecutive rows. A caller may check a prefix of a larger capture.
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

constexpr size_t hidden = 2560;
constexpr size_t streams = 4;

std::vector<float> read_prefix(const std::string& path, size_t count) {
    std::vector<float> values(count);
    std::ifstream input(path, std::ios::binary);
    if (!input.read(reinterpret_cast<char*>(values.data()), count * sizeof(float)))
        throw std::runtime_error("missing or short tensor " + path);
    return values;
}

float wire(float value) {
    const auto bits = std::bit_cast<uint32_t>(value);
    if (!std::isfinite(value)) throw std::runtime_error("nonfinite reduction input");
    const auto rounded = (bits + 0x7fffU + ((bits >> 16) & 1U)) & 0xffff0000U;
    return std::bit_cast<float>(rounded);
}

void save(const std::filesystem::path& path,const std::vector<float>& values) {
    std::ofstream output(path,std::ios::binary);
    output.exceptions(std::ios::badbit|std::ios::failbit);
    output.write(reinterpret_cast<const char*>(values.data()),values.size()*sizeof(float));
    output.close();
}

int main(int argc, char** argv) try {
    const bool emit = argc > 1 && std::string(argv[1]) == "--emit";
    if (emit) { --argc; ++argv; }
    if (argc != 9)
        throw std::runtime_error("usage: verify_batch_residual [--emit] ROWS INPUT INJECTION EXPECTED_OR_NEW_DIR PART0 PART1 PART2 PART3");
    const int rows = std::stoi(argv[1]);
    if (rows < 1 || rows > 1094) throw std::runtime_error("row count outside prompt");
    const size_t words = static_cast<size_t>(rows) * hidden;
    const auto before = read_prefix(argv[2], words * streams);
    const auto injection = read_prefix(argv[3], rows * streams);
    const auto expected = emit ? std::vector<float>{} : read_prefix(argv[4], words * streams);
    std::vector<float> updated(emit ? words*streams : 0);
    std::vector<float> sum(words);
    for (int rank = 0; rank < 4; ++rank) {
        const auto partial = read_prefix(argv[5 + rank], words);
        for (size_t i = 0; i < words; ++i) sum[i] += wire(partial[i]);
    }
    for (float& value : sum) value = 0.f + wire(value);
    for (int row = 0; row < rows; ++row) {
        for (size_t stream = 0; stream < streams; ++stream) {
            for (size_t col = 0; col < hidden; ++col) {
                const size_t i = (row * streams + stream) * hidden + col;
                const auto got = std::fma(injection[row*streams + stream],
                                          sum[row*hidden + col], before[i]);
                if (emit) {
                    if (!std::isfinite(got)) throw std::runtime_error("nonfinite updated residual");
                    updated[i]=got;
                } else if (std::bit_cast<uint32_t>(got) != std::bit_cast<uint32_t>(expected[i])) {
                    std::cerr << "row " << row << ", stream " << stream << ", column " << col
                              << ", actual 0x" << std::hex << std::bit_cast<uint32_t>(got)
                              << ", expected 0x" << std::bit_cast<uint32_t>(expected[i]) << '\n';
                    return 1;
                }
            }
        }
    }
    if (emit) {
        const std::filesystem::path dir=argv[4];
        if (!std::filesystem::create_directory(dir)) throw std::runtime_error("use a fresh output directory");
        save(dir/"sum.f32",sum);
        save(dir/"residual.f32",updated);
        return 0;
    }
    std::cout << rows << " rows, " << words * streams << " residual words matched bit for bit\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}

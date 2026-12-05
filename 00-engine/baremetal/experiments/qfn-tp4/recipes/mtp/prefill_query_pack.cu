#include <cuda_fp16.h>

// Input starts at the first head owned by this rank in a 28-head prepared row.
// Output is one compact six-head payload per token for the observed exchange.
extern "C" __global__ void mtp_prefill_query_pack(const float* input, void* output, int row_bytes) {
    const unsigned row = blockIdx.y;
    const unsigned lane = blockIdx.x * 256 + threadIdx.x;
    const float value = input[row * 28 * 256 + lane];
    const unsigned destination = row * 6 * 256 + lane;
    if (row_bytes == 3072)
        static_cast<__half*>(output)[destination] = __float2half_rn(value * (1.f / 16.f));
    else
        static_cast<float*>(output)[destination] = value;
}

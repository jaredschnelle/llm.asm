#pragma once
#include <cuda_runtime.h>
namespace prefill_trace {
void begin(int pos, int rows);
void end();
bool sample(int rank, const int* batch_tokens, const float* residual, int rows, cudaStream_t stream, bool sharded);
void sample_qsa(int rank, const int* position, int rows, const void* x, const void* xh, cudaStream_t stream);
#ifdef QFN_PREFILL_QKV
void bind_index(const void* weights,const float* output,int width,int columns);
void end_qsa();
#endif
void finish_mixer(const float* injection, const void* x, const void* xh);
}

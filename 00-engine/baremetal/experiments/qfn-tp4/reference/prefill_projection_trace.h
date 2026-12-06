#pragma once
#include <cuda_runtime.h>
#include "prefill_chain_router_args.h"
#include "prefill_chain_final_mixer.h"
#ifdef QFN_CAPTURE_EXPERT_PARTIALS
namespace flash {
void final_mixer_input(const void* residual,const void* carry,const void* x,int rows,bool inject,cudaStream_t stream);
void final_mixer_output();
bool chain_watches_prepared();
void chain_prepared_output(int rank,int q0,const float* qb,const int* base,int period,int first,int width,
                           bool mapped,const uint8_t* k,const uint8_t* v,const float* ks,const float* vs,
                           cudaStream_t stream);
void chain_qsa_output(int rank,int rows,bool deferred,int q0,int q1,int ld,int index_width,
                      const int* position,const void* x,const float* qkv,const float* index,cudaStream_t stream);
void chain_qsa_input(int rank,int rows,const int* position,const void* residual,const void* injection,
                     const void* x,const void* xh,cudaStream_t stream);
void chain_projection_input(int rank,int rows,bool inject,const int* tokens,const int* position,
                            const void* embedding,const void* carry,const void* en,const void* hn,
                            const void* fe,const void* fh,const void* combined,cudaStream_t stream);
}
#endif
namespace prefill_trace {
#if defined(QFN_PREFILL_QKV) && defined(QFN_CAPTURE_EXPERT_PARTIALS)
void begin_chain_receive(int rank,int position,const float* queries,const unsigned* seq,const unsigned* part_seq,const int* draft_output,cudaStream_t stream);
void collect_chain_score(int rank,int rows,bool deferred,const float* bank,unsigned bank_id,const float* qkv,const void* gated,cudaStream_t stream);
bool begin_chain_residual_read(int rank,int rows,bool inject,bool pending,const float* y,const float* residual,
                               const float* gate,cudaStream_t stream);
void end_chain_residual_read(bool pending,const float* residual);
bool begin_expert_flush(int rank,int rows,bool pending,const float* y,const float* residual,
                        const float* injection,cudaStream_t stream);
void end_expert_flush(bool pending,const float* residual);
void chained_ffn_row(bool consumer,int rank,int rows,const void* res,const void* inj,const void* x,const void* xh,
                     const void* q,const void* scales,const void* norm,cudaStream_t stream);
bool begin_chain_router(const ChainRouterArgs& buffers,const void* xh,const void* act,const void* part,const int* pos,int rank,int rows,int capacity,cudaStream_t stream);
void end_chain_router(cudaStream_t stream);
void capture_chain_carry(int rank,int rows,bool inject,bool pending,const void* residual,const void* carry,cudaStream_t stream);
void begin_chain_final_mixer(const FinalMixerBuffers& buffers,cudaStream_t stream);
void end_chain_final_mixer(int rank,bool pending,const void* residual,cudaStream_t stream);
void consume_chain_final_mixer(int rank,int rows,const void* x,const int* dst,cudaStream_t stream);
void end_chain_receive();
#endif
void begin(int pos, int rows, int rank);
#ifdef QFN_CAPTURE_ATTENTION_RESIDUAL
void before_draft_experts();
#ifdef QFN_CAPTURE_FFN_MIXER
bool begin_ffn(int rank,const float* residual,const float* injection,const void* x,const void* xh,
               int rows,cudaStream_t stream,bool owned);
void end_ffn();
#ifdef QFN_CAPTURE_ROUTER
bool begin_router(int rank,const float* residual,const void* x,const float* logits,const int* ids,
                  const float* weights,const float* shared,int rows,cudaStream_t stream,bool prerouted);
#ifdef QFN_CAPTURE_JOBS
#ifdef QFN_CAPTURE_EXPERT_PARTIALS
void bind_experts(const void* xh,const void* activation,const void* partial,const void* fixed,
                  const void* slots,int slot_rows,const void* extra_slots);
#endif
void bind_jobs(int capacity,int grid_bound,int ncold,const void* jobs,const void* count,const void* tokens,
               const void* weights,const void* map,const void* groups,const void* optional_slots);
#endif
void end_router();
#endif
#endif

#endif

void end();
bool sample(int rank, const int* batch_tokens, const float* residual, int rows, cudaStream_t stream, bool sharded);
void sample_qsa(int rank, const int* position, int rows, const void* x, const void* xh, cudaStream_t stream);
#ifdef QFN_PREFILL_QKV
void bind_index(const void* weights,const float* output,int width,int columns);
void bind_prepared_heads(int rank,const float* buffer,const float* peer_queries,const void* q_norm,
                         const void* k_norm,const int* position,const int* row_base);
void bind_query_receiver(const float* buffer,const unsigned* flags,const unsigned* sequence);
void bind_attention_partials(const float* output);
void bind_attention_output(const float* gates,const void* combined,int slot);
void end_qsa(bool deferred);
#endif
void finish_mixer(const float* injection, const void* x, const void* xh);
}

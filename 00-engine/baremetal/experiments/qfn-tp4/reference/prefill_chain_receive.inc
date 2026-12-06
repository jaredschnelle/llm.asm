// Observe the receive pointers in the kernel arguments after any stock xpull
// redirection. Record the ring generation on both sides of the one-row QSA.
#include "prefill_chain_score.inc"
#include "prefill_chain_combine.inc"
#include "prefill_chain_output.inc"
#include "prefill_chain_residual.inc"
#include "prefill_chain_ffn.inc"
#include "prefill_chain_router.inc"
#include "prefill_chain_experts.inc"
#include "prefill_chain_carry.inc"
#include "prefill_chain_final_mixer.inc"
struct ChainReceive {
    ChainFinalMixer final_mixer;
    ChainRouter router;
    ChainExperts experts;
    ChainCarry carry;
    ChainFFN ffn;
    ChainResidual reduction,expert_sum;
    ChainOutput projection;
    ChainCombine combine;
    ChainScore score;
    int rank=0;
    std::string prefix;
    const float *queries=nullptr,*inbox=nullptr;
    const unsigned *sequence=nullptr,*flags=nullptr;
    cudaStream_t stream=nullptr;
    unsigned before=0,consumer=0;
    bool sent=false,valid=true;

    void launch(const char* name,std::array<unsigned,7> grid,void** args,cudaStream_t st) {
        final_mixer.launch(name,grid,args,valid && st==stream);
        router.launch(name,grid,args,valid && st==stream);
        experts.launch(name,grid,args,valid && st==stream,router);
        if (reduction.reading) ffn.launch(name,grid,args,valid && st==stream);
        reduction.launch(name,grid,args,st);
        expert_sum.launch(name,grid,args,st);
        if (expert_sum.done)
            carry.launch(name,grid,args,valid && expert_sum.valid && st==stream,expert_sum.updated);
        projection.launch(name,grid,args,st);
        if (prefix.empty() || !name) return;
        if (!std::strcmp(name,"_ZN5flash12k_attn_mergeENS_7AttnDstEi")) {
            score.merge(grid,args,st==stream);
            return;
        }
        if (!combine.prefix.empty()) {
            const bool partial_send=!std::strcmp(name,"_ZN5flash7k_xsendEPKfiNS_4XchgENS_4PlanE");
            if (partial_send || !std::strcmp(name,"_ZN5flash11k_qsa_comb2EPKfiS1_iP13__nv_bfloat16iNS_4XchgENS_4PlanEi")) {
                combine.launch(partial_send,grid,args,rank,valid && st==stream,score);
                return;
            }
            if (std::strstr(name,"k_xsend") || std::strstr(name,"k_qsa_comb")) combine.valid=false;
        }
        const bool send=!std::strcmp(name,send_query);
        constexpr char decode[]="_ZN5flash9k_qsa_decEPKfPKhS3_S1_S1_PKiNS_7AttnDstENS_4PlanENS_4XchgES5_S5_iS5_S5_bNS_5KvMapES5_";
        constexpr char basic[]="_ZN5flash12k_qsa_attn_bEPKfPKhS3_S1_S1_PKiPfNS_4PlanENS_4XchgES5_S5_iS5_";
        const unsigned kind=!std::strcmp(name,basic)?1:!std::strcmp(name,decode)?2:!std::strcmp(name,tc2_float)?3:0;
        if (!send && !kind) {
            if (std::strstr(name,"k_qxsend") || std::strstr(name,"k_qxlocal") || std::strstr(name,"k_qsa_attn") ||
                std::strstr(name,"k_qsa_dec") || std::strstr(name,"k_qsa_pfsel")) valid=false;
            return;
        }
        if (!args || stream!=st || !valid) { valid=false; return; }
        const auto& plan=*static_cast<const flash::Plan*>(args[send?3:7]);
        QueryExchangeArgs x;
        std::memcpy(&x,args[send?2:8],sizeof(x));
        valid &= plan.ngpu==4 && plan.rank==rank && plan.q0==rank*6 && plan.q1==plan.q0+6 &&
                 *static_cast<const float* const*>(args[0])==queries && x.seq==sequence;
        if (send) {
            valid &= !sent && !consumer && *static_cast<const int*>(args[1])==1 &&
                     grid==std::array<unsigned,7>{3,1,1,256,1,1,0};
            sent=true;
        } else {
            valid &= sent && !consumer && x.recv[rank] && x.flags[rank] &&
                     grid[0]==(kind==1?24U:kind==2?2U:12U) && grid[1]==1 && grid[2]>=1 &&
                     grid[3]==(kind==1?256U:128U) && grid[4]==1 && grid[5]==1;
            if (kind==1) valid &= grid[2]==1 && grid[6]==0;
            if (kind==2) valid &= !*static_cast<const bool*>(args[14]);
            if (kind==3) valid &= *static_cast<const int*>(args[9])==1;
            if (valid) score.producer(kind,grid,plan,args);
            consumer=kind; inbox=x.recv[rank]; flags=x.flags[rank];
        }
    }

    void finish() {
        if (prefix.empty()) return;
        unsigned after=0,first[4]{},last[4]{};
        const unsigned expected=before+1;
        if (valid && sent && consumer) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaMemcpy(&after,sequence,sizeof(after),cudaMemcpyDefault));
            CUDA_CHECK(cudaMemcpy(first,flags,sizeof(first),cudaMemcpyDefault));
            valid &= after==expected;
            for (int owner=0;owner<4;++owner) if (owner!=rank) valid &= first[owner]==expected;
            if (valid) {
                for (int owner=0;owner<4;++owner) if (owner!=rank) {
                    float row[6*256];
                    size_t slot=(expected%2)*4+owner;
                    CUDA_CHECK(cudaMemcpy(row,inbox+slot*flash::PFM*6*256,sizeof(row),cudaMemcpyDefault));
                    write_file(prefix+"from-"+std::to_string(owner),row,sizeof(row));
                }
                CUDA_CHECK(cudaMemcpy(last,flags,sizeof(last),cudaMemcpyDefault));
                for (int owner=0;owner<4;++owner) if (owner!=rank) valid &= last[owner]==expected;
            }
        } else valid=false;
        const unsigned data[]={unsigned(valid),consumer,before,after,expected%2,first[0],first[1],first[2],first[3],
                               last[0],last[1],last[2],last[3]};
        write_file(prefix+"layout",data,sizeof(data));
        score.finish();
        combine.finish();
        projection.finish();
        reduction.finish();
        ffn.finish();
        router.finish();
        experts.finish();
        expert_sum.finish();
        carry.finish();
        final_mixer.finish();
        *this=ChainReceive{};
    }
};
thread_local ChainReceive chained_receiver;

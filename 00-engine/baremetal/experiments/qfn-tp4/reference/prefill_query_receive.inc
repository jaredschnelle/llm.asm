// Decode only the matched four-rank TC2 consumer. Its local receive pointer can
// differ from the producer's outbox. CUPTI callbacks only inspect launch arguments.
struct QueryExchangeArgs {
    float* recv[4];
    unsigned* flags[4];
    unsigned *seq, *done, *scnt;
};
static_assert(sizeof(QueryExchangeArgs)==11*sizeof(void*));

constexpr char send_query[]="_ZN5flash8k_qxsendEPKfiNS_4XchgENS_4PlanE";
constexpr char send_half[]="_ZN5flash10k_qxsend16EPKfiNS_4XchgENS_4PlanE";
constexpr char local_half[]="_ZN5flash11k_qxlocal16EPKfiNS_4XchgENS_4PlanE";
constexpr char tc2_float[]="_ZN5flash14k_qsa_attn_tc2ILi2ELb0EEEvPKfPKhS4_S2_S2_PKiNS_7AttnDstENS_4PlanENS_4XchgEiS6_NS_5KvMapE";
constexpr char tc2_half[]="_ZN5flash14k_qsa_attn_tc2ILi2ELb1EEEvPKfPKhS4_S2_S2_PKiNS_7AttnDstENS_4PlanENS_4XchgEiS6_NS_5KvMapE";

struct QueryReceiver {
    std::string prefix;
    const float* buffer=nullptr;
    const unsigned *flags=nullptr, *sequence=nullptr;
    unsigned before=0;
    int producer=0, consumers=0;  // 1 = FP32 send, 2 = FP16 send, 3 = local FP16
    bool valid=true;
    std::string launches;
};
thread_local QueryReceiver receiver;

void observe_query_exchange(const char* name,std::array<unsigned,7> grid,void** args,cudaStream_t stream) {
    if (receiver.prefix.empty()) return;
    const int mode=!std::strcmp(name,send_query)?1:!std::strcmp(name,send_half)?2:!std::strcmp(name,local_half)?3:0;
    const bool half=!std::strcmp(name,tc2_half);
    if (mode || std::strstr(name,"k_qsa_attn") || std::strstr(name,"k_qsa_dec") || std::strstr(name,"k_qsa_pfsel")) {
        receiver.launches+=name;
        for (unsigned dim:grid) receiver.launches+=" "+std::to_string(dim);
        receiver.launches+=stream==qkv.stream?" main\n":" other\n";
    }
    if (!mode && !half && std::strcmp(name,tc2_float)) return;
    if (!args || stream!=qkv.stream) { receiver.valid=false; return; }
    const int rank=heads.rank;
    if (!receiver.valid || rank<0 || rank>=4) { receiver.valid=false; return; }
    const auto& plan=*static_cast<const flash::Plan*>(args[mode?3:7]);
    QueryExchangeArgs exchange;
    std::memcpy(&exchange,args[mode?2:8],sizeof(exchange));
    const auto buffer=*static_cast<const float* const*>(args[0]);
    const int rows=*static_cast<const int*>(args[mode?1:9]);
    receiver.valid &= buffer==heads.buffer && rows==qkv.rows && rows>8 && rows<=flash::PFM &&
                      plan.ngpu==4 && plan.rank==rank && plan.q0==rank*6 && plan.q1==plan.q0+6 &&
                      exchange.seq==receiver.sequence;
    if (mode) {
        receiver.valid &= !receiver.producer && !receiver.consumers && heads.primary==1 &&
                          heads.peer_mask==(mode==3?(15^(1<<rank)):0) &&
                          grid==std::array<unsigned,7>{3,unsigned(std::min(16,(rows+3)/4)),1,256,1,1,0};
        if (mode==3)
            receiver.valid &= exchange.recv[rank]==receiver.buffer && exchange.flags[rank]==receiver.flags;
        receiver.producer=mode;
    } else {
        ++receiver.consumers;
        receiver.valid &= receiver.consumers==1 && receiver.producer && (receiver.producer>1)==half &&
                          exchange.recv[rank]==receiver.buffer && exchange.flags[rank]==receiver.flags &&
                          *static_cast<const int* const*>(args[5])==heads.position &&
                          *static_cast<const int* const*>(args[10])==heads.row_base &&
                          grid==std::array<unsigned,7>{12,unsigned((rows+31)/32),1,128,1,1,50688};
    }
}

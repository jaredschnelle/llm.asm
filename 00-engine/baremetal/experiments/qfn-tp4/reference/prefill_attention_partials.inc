// AttnDst is a by-value array of eight split destinations. The supported TC2
// dispatch has grid.z == 1 and writes all 24 heads to its first destination.
struct PartialTrace {
    std::string prefix;
    const float* output=nullptr;
    int producers=0, send_width=0, combines=0;
    int period=0, first=0, owned=0;
    bool valid=true;

    bool complete(bool deferred) const {
        return valid && producers==1 && send_width &&
               (deferred ? send_width==2 && !combines : combines==1);
    }
};
thread_local PartialTrace partial;
constexpr char send_part[]="_ZN5flash7k_xsendEPKfiNS_4XchgENS_4PlanE";
constexpr char send_part16[]="_ZN5flash9k_xsend16EPKfiNS_4XchgENS_4PlanEi";
constexpr char combine_part[]="_ZN5flash11k_qsa_comb2EPKfiS1_iP13__nv_bfloat16iNS_4XchgENS_4PlanEi";
constexpr char combine_part16[]="_ZN5flash12k_qsa_comb16EPKfiS1_iP13__nv_bfloat16iNS_4XchgENS_4PlanEi";

void observe_partial(const char* name,std::array<unsigned,7> grid,void** args,cudaStream_t stream) {
    if (partial.prefix.empty()) return;
    const bool tc2=!std::strcmp(name,tc2_float) || !std::strcmp(name,tc2_half);
    const int send=!std::strcmp(name,send_part)?4:!std::strcmp(name,send_part16)?2:0;
    const int combine=!std::strcmp(name,combine_part)?4:!std::strcmp(name,combine_part16)?2:0;
    if (!tc2 && !send && !combine) return;
    if (!args || stream!=qkv.stream) { partial.valid=false; return; }
    const auto& plan=*static_cast<const flash::Plan*>(args[send?3:7]);
    partial.valid &= plan.rank==heads.rank && plan.ngpu==4 && plan.q0==6*plan.rank && plan.q1==plan.q0+6;
    const int rows=qkv.rows;
    if (tc2) {
        std::array<const float*,8> outputs;
        std::memcpy(outputs.data(),args[6],sizeof(outputs));
        ++partial.producers;
        partial.valid &= partial.producers==1 && !partial.send_width && receiver.valid && receiver.consumers==1 &&
                         outputs[0]==partial.output &&
                         std::all_of(outputs.begin()+1,outputs.end(),[](auto p){return p==nullptr;});
        partial.period=plan.period; partial.first=plan.own0; partial.owned=plan.own;
    } else {
        partial.valid &= partial.producers==1 && *static_cast<const float* const*>(args[0])==partial.output &&
                         *static_cast<const int*>(args[1])==rows && plan.period==partial.period &&
                         plan.own0==partial.first && plan.own==partial.owned;
        if (send) {
            partial.valid &= !partial.send_width && !partial.combines &&
                             grid==std::array<unsigned,7>{3,unsigned(std::min(16,(rows+3)/4)),1,256,1,1,0};
            partial.send_width=send;
        } else {
            ++partial.combines;
            partial.valid &= partial.send_width==combine && partial.combines==1 &&
                             grid==std::array<unsigned,7>{6,unsigned(rows),1,256,1,1,0};
        }
    }
}

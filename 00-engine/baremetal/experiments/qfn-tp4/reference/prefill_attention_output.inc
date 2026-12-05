// The front and back of a pipelined QSA chunk can be separated by another
// chunk. Keep its identity and the two source pointers until its slot returns.
struct OutputTrace {
    std::string prefix;
    int rank=0, rows=0, slot=0, width=0, combines=0, projections=0;
    cudaStream_t stream=nullptr;
    const float *scores=nullptr, *gates=nullptr;
    const void* combined=nullptr;
    float* output=nullptr;
    bool valid=true, deferred=false, projecting=false;
    std::vector<Launch> launches;
    int position=0;
};
thread_local OutputTrace attn_output;
thread_local std::array<OutputTrace,2> output_pending;

void observe_combine(const char* name,std::array<unsigned,7> grid,void** args,cudaStream_t stream) {
    auto& a=attn_output;
    if (a.prefix.empty()) return;
    const int width=!std::strcmp(name,combine_part)?4:!std::strcmp(name,combine_part16)?2:0;
    if (!width) return;
    ++a.combines;
    if (!args || !args[0] || !args[1] || !args[2] || !args[3] || !args[4] ||
        !args[5] || !args[7] || !args[8]) { a.valid=false; return; }
    const auto& p=*static_cast<const flash::Plan*>(args[7]);
    auto ptr=[&](int i){return *static_cast<const void* const*>(args[i]);};
    auto integer=[&](int i){return *static_cast<const int*>(args[i]);};
    const int expected=a.deferred?a.width:partial.send_width;
    a.valid &= a.combines==1 && !a.projections && stream==a.stream && expected==width &&
               ptr(0)==a.scores && ptr(2)==a.gates && ptr(4)==a.combined &&
               integer(1)==a.rows && integer(3)==4096 && integer(5)==1536 && integer(8)==1536 &&
               p.rank==a.rank && p.ngpu==4 && p.q0==6*a.rank && p.q1==p.q0+6 &&
               grid==std::array<unsigned,7>{6,unsigned(a.rows),1,256,1,1,0};
    a.width=width;
}

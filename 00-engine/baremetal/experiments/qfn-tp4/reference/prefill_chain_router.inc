// Inspect the single-row decode router that also emits the dispatch list for the experts.
struct ChainRouter {
    static constexpr char kernel[]="_ZN5flash9k_route_fEPK5uint4PK13__nv_bfloat16S5_iPfPjS6_PiS6_S6_S8_PKiPKcNS_7ColdTabEiPNS_6MoeJobES6_S8_S7_";
    std::string prefix;
    prefill_trace::ChainRouterArgs buffers{};
    int position=-1,owner=-1,capacity=0;
    bool active=false,seen=false,done=false,valid=true;

    void begin(const prefill_trace::ChainRouterArgs& b,const int* posptr,int rank,int limit,bool matched,cudaStream_t st) {
        valid &= !active && !done && matched && posptr && st && rank>=0 && rank<4 && limit>0 &&
                 b.q && b.scale && b.input && b.partials && b.counter && b.logits && b.ids && b.weights && b.shared &&
                 b.map && b.groups && b.resident>0 && b.jobs && b.job_weights && b.count;
        active=true;buffers=b;owner=rank;capacity=limit;
        if (!valid) return;
        CUDA_CHECK(cudaStreamSynchronize(st));
        int pos;
        CUDA_CHECK(cudaMemcpy(&pos,posptr,sizeof(pos),cudaMemcpyDefault));
        valid &= pos==position;
        if (!valid) return;
        write_file(prefix+"position",&pos,sizeof(pos));
        std::array<uint16_t,2560> x;
        CUDA_CHECK(cudaMemcpy(x.data(),b.input,sizeof(x),cudaMemcpyDefault));
        write_file(prefix+"input",x.data(),sizeof(x));
    }

    void launch(const char* name,std::array<unsigned,7> grid,void** args,bool matched) {
        if (!active || !name || (!std::strstr(name,"k_route") && !std::strstr(name,"k_topk"))) return;
        valid &= matched && !seen && !std::strcmp(name,kernel) && args && grid==std::array<unsigned,7>{9,5,1,512,1,1,0};
        seen=true;
        if (!valid) return;
        for (int i=0;i<19;++i) if (!args[i]) {valid=false;return;}
        const auto& b=buffers;
        const void* pointers[]={b.q,b.scale,b.input,nullptr,b.partials,b.counter,b.logits,b.ids,b.weights,
                                b.shared,b.stats,b.map,b.groups,nullptr,nullptr,b.jobs,b.job_weights,b.count,b.cold_count};
        for (int i=0;i<19;++i) {
            if (i==3 || i==13 || i==14) continue;
            const void* actual;
            std::memcpy(&actual,args[i],sizeof(actual));
            valid &= actual==pointers[i];
        }
        std::array<const void*,2> cold;
        std::memcpy(cold.data(),args[13],sizeof(cold));
        valid &= cold[0]==b.cold_ptr && cold[1]==b.cold_touch && *static_cast<const int*>(args[3])==1 &&
                 *static_cast<const int*>(args[14])==b.resident;
        if (valid) write_file(prefix+"geometry",grid.data(),sizeof(grid));
    }
    template<class T,size_t N>
    void snapshot(const char* field,const void* addr) {
        std::array<T,N> host;
        CUDA_CHECK(cudaMemcpy(host.data(),addr,sizeof(host),cudaMemcpyDefault));
        write_file(prefix+field,host.data(),sizeof(host));
    }
    void end(cudaStream_t st) {
        valid &= active && seen && !done && st;
        active=false;done=true;
        if (!valid) return;
        CUDA_CHECK(cudaStreamSynchronize(st));
        const auto& b=buffers;
        unsigned pending;int n;
        CUDA_CHECK(cudaMemcpy(&pending,b.counter,sizeof(pending),cudaMemcpyDefault));
        CUDA_CHECK(cudaMemcpy(&n,b.count,sizeof(n),cudaMemcpyDefault));
        valid &= !pending && n>=1 && n<=55 && n<=capacity;
        if (!valid) return;
        std::array<int,2565> map;
        CUDA_CHECK(cudaMemcpy(map.data(),b.map,sizeof(map),cudaMemcpyDefault));
        for (int i=0;i<2565;++i) if (map[i]!=(i%4==owner?i/4:-1)) {valid=false;return;}
        std::vector<std::array<uint64_t,4>> descriptors(n);
        std::vector<float> strided((n-1)*32+1),weights(n);
        std::vector<int> slots(n);
        CUDA_CHECK(cudaMemcpy(descriptors.data(),b.jobs,n*sizeof(descriptors[0]),cudaMemcpyDefault));
        CUDA_CHECK(cudaMemcpy(strided.data(),b.job_weights,strided.size()*sizeof(float),cudaMemcpyDefault));
        const uint64_t base=reinterpret_cast<uintptr_t>(b.groups);
        for (int i=0;i<n;++i) {
            const auto& row=descriptors[i];
            const auto delta=row[0]-base,slot=delta/506880;
            if (row[0]<base || delta%506880 || slot>=static_cast<unsigned>(b.resident) ||
                slot>=static_cast<unsigned>((2564-owner)/4+1) || row[1]-row[0]!=327680 ||
                row[2]-row[0]!=337920 || row[3]-row[0]!=501760) {valid=false;return;}
            slots[i]=static_cast<int>(slot);weights[i]=strided[i*32];
        }
        snapshot<float,528>("logits",b.logits);
        snapshot<int,10>("ids",b.ids);
        snapshot<float,10>("weights",b.weights);
        snapshot<float,1>("shared",b.shared);
        write_file(prefix+"count",&n,sizeof(n));
        write_file(prefix+"local",slots.data(),n*sizeof(int));
        write_file(prefix+"job-weights",weights.data(),n*sizeof(float));
    }
    void finish() {
        if (!prefix.empty() && (!done || !valid)) {
            const char error[]="Incomplete or inconsistent chained draft router observation";
            write_file(prefix+"error",error,sizeof(error)-1);
        }
    }
};

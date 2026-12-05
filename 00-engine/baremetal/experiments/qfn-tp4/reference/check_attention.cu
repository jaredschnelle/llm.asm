// Compare the offline files against Chevron's actual SM86 quantizer and W16 repacker.
#include "reference_io.cuh"
#include <algorithm>
#include <iomanip>
#include <optional>
#include <sstream>
#include <unistd.h>

const char* buses[]={"0000:84:00.0","0000:81:00.0","0000:83:00.0","0000:82:00.0"};
constexpr int hd=flash::HD, local_heads=flash::NQ/4, qkv_rows=(local_heads*2+2*flash::NKV)*hd;
static_assert(qkv_rows==4096 && local_heads==6 && hd==256);

const bf16* weight(const SafeTensors& st,const std::string& name,int n,int k) {
    const auto& item=st.get(name);
    require(item.dtype=="BF16" && item.shape==std::vector<long long>{n,k},"Checkpoint shape mismatch");
    return reinterpret_cast<const bf16*>(item.data);
}

void compare(const void* stock,const char* candidate,size_t bytes,const fs::path& file) {
    if(std::memcmp(stock,candidate,bytes)) {
        const auto* a=static_cast<const unsigned char*>(stock);
        size_t i=0;
        while(i<bytes && a[i]==static_cast<unsigned char>(candidate[i])) ++i;
        throw std::runtime_error(file.string()+" differs at buffer byte "+std::to_string(i));
    }
}

void save_rows(const fs::path& file,const std::vector<float>& output) {
    for(float value:output) require(std::isfinite(value),"Non-finite projection result");
    std::ofstream out(file,std::ios::binary);
    out.exceptions(std::ios::failbit|std::ios::badbit);
    append(out,output);
}

void verify_w8(const fs::path& file,const std::vector<bf16>& matrix,int n,int k,
               const bf16* input=nullptr,const fs::path& golden={},int rows=4) {
    Device<bf16> src(matrix.size()),scales(size_t(n)*(k/128));
    Device<uint4> quant(matrix.size()/sizeof(uint4));
    src.put(matrix);
    quantize_w8(src.p,n,k,quant.p,scales.p,nullptr);
    auto q=quant.get(quant.count); auto s=scales.get(scales.count);
    auto packed=read<char>(file,matrix.size()+s.size()*sizeof(bf16));
    compare(q.data(),packed.data(),matrix.size(),file);
    compare(s.data(),packed.data()+matrix.size(),s.size()*sizeof(bf16),file);
    if(input) {
        Device<float> y(rows*n);
        ck(cudaMemset(y.p,0xff,y.count*sizeof(float)));
        gemv_w8(W8{quant.p,scales.p,n,k},input,k,y.p,n,rows,nullptr);
        save_rows(golden,y.get(y.count));
    }
}

void verify_mtp_inputs(const fs::path& model, const fs::path& packed, const char* bus) {
    int device;
    ck(cudaDeviceGetByPCIBusId(&device, bus));
    ck(cudaSetDevice(device));
    SafeTensors st;
    st.open((model/"mtp.safetensors").string());
    st.open((model/"mtp-int4.safetensors").string());
    for (const std::string branch : {"embedding", "hidden"}) {
        const auto* fc = weight(st, "mtp.fc_" + branch + ".weight", hidden, hidden);
        const std::vector<bf16> matrix(fc, fc + size_t(hidden) * hidden);
        verify_w8(packed/("fc-" + branch + ".w8"), matrix, hidden, hidden);
        const long long width = branch == "hidden" ? flash::RW : hidden;
        const auto& norm = st.get("mtp.pre_fc_norm_" + branch + ".weight");
        require(norm.dtype == "BF16" && norm.shape == std::vector<long long>{width}, "Unexpected MTP normalization shape");
        const auto file = packed/("pre-fc-norm-" + branch + ".bf16");
        const auto bytes = read<char>(file, width * sizeof(bf16));
        compare(norm.data, bytes.data(), bytes.size(), file);
    }
    std::cout << "PASS both draft input W8 projections and both BF16 normalization tensors on " << bus << '\n';
}

std::vector<bf16> output_slice(const bf16* weight, const flash::Plan& plan) {
    std::vector<bf16> rows;
    rows.reserve(size_t(hidden)*local_heads*hd);
    for (int row=0; row<hidden; ++row) {
        const bf16* first=weight+size_t(row)*flash::NQ*hd+plan.q0*hd;
        rows.insert(rows.end(), first, first+(plan.q1-plan.q0)*hd);
    }
    return rows;
}

void verify_attention_layer(const SafeTensors& st, const std::string& pre, const std::string& layer,
                            const fs::path& packed, const std::vector<bf16>& embedding,
                            const fs::path& golden, const char* single_bus, size_t& count, size_t& bytes) {
    require(embedding.size()%hidden==0 && embedding.size()<=4*hidden,"Invalid attention decode dimensions");
    const int rows=static_cast<int>(embedding.size()/hidden);
    const auto* q=weight(st,pre+"q_proj.weight",2*flash::NQ*hd,hidden);
    const auto* k=weight(st,pre+"k_proj.weight",flash::NKV*hd,hidden);
    const auto* v=weight(st,pre+"v_proj.weight",flash::NKV*hd,hidden);
    const auto* o=weight(st,pre+"o_proj.weight",hidden,flash::NQ*hd);
    const int ix=(flash::IDX_NH+1)*flash::IDX_HD;
    const auto* iq=weight(st,pre+"indexer.index_qk_proj.weight",ix,hidden);
    for(const auto& p:flash::make_plan(4,{1,1,1,1})) {
        int device; ck(cudaDeviceGetByPCIBusId(&device,single_bus ? single_bus : buses[p.rank])); ck(cudaSetDevice(device)); ck(cudaFree(nullptr));
        std::optional<Device<bf16>> x;
        if (!embedding.empty()) {
            x.emplace(embedding.size());
            x->put(embedding);
        }
        const std::string label=layer+"-r"+std::to_string(p.rank);
        std::vector<bf16> matrix;
        matrix.reserve(qkv_rows*hidden);
        for(int part=0;part<2;++part) for(int h=p.q0;h<p.q1;++h) {
            const auto* b=q+size_t(2*h+part)*hd*hidden;
            matrix.insert(matrix.end(),b,b+hd*hidden);
        }
        for(const auto* src:{k,v}) matrix.insert(matrix.end(),src,src+flash::NKV*hd*hidden);
        require(matrix.size()==size_t(qkv_rows)*hidden,"Nonstandard plan");
        auto path=packed/(label+"-qkv.bin");
        verify_w8(path,matrix,qkv_rows,hidden,x ? x->p : nullptr,golden/(label+"-qkv.f32"),rows);
        bytes+=fs::file_size(path); ++count;
        matrix=output_slice(o,p);
        path=packed/(label+"-out.bin");
        verify_w8(path,matrix,hidden,local_heads*hd);
        bytes+=fs::file_size(path); ++count;
        if(p.rank==0 || x) {
            Device<bf16> source(size_t(ix)*hidden); source.put(std::vector<bf16>(iq,iq+source.count));
            Device<uint4> fragment(source.count*sizeof(bf16)/sizeof(uint4));
            repack_w16(source.p,ix,hidden,fragment.p,nullptr);
            path=packed/(layer+"-index.bin");
            auto ref=fragment.get(fragment.count); auto file=read<char>(path,source.count*sizeof(bf16));
            compare(ref.data(),file.data(),file.size(),path);
            if(p.rank==0) { bytes+=file.size(); ++count; }
            if(x) {
                Device<float> y(rows*ix);
                ck(cudaMemset(y.p,0xff,y.count*sizeof(float)));
                gemv_w16(W16{fragment.p,ix,hidden},x->p,hidden,y.p,ix,rows,nullptr);
                save_rows(golden/(label+"-index.f32"),y.get(y.count));
            }
        }
    }
    std::cout<<"PASS "<<layer<<" all four rank-local QKV/gate and output matrices plus replicated indexer\n";
}

// Each rank has its own query/gate columns, followed by the same K and V columns.
void check_replicas(const fs::path& dir, const std::string& layer, int rows) {
    require(rows>=1 && rows<=4, "Invalid rank comparison row count");
    constexpr int kv_start=2*local_heads*hd, kv_width=flash::NKV*hd;
    constexpr int index_width=(flash::IDX_NH+1)*flash::IDX_HD;
    const auto get=[&](int rank, const char* name, int width) {
        const auto file=dir/(layer+"-r"+std::to_string(rank)+name);
        auto values=read<float>(file,size_t(rows)*width);
        for (float v : values) if (!std::isfinite(v))
            throw std::runtime_error("Non-finite output in "+file.string());
        return values;
    };
    const auto qkv0=get(0,"-qkv.f32",qkv_rows), index0=get(0,"-index.f32",index_width);
    for (int rank=1; rank<4; ++rank) {
        const auto qkv=get(rank,"-qkv.f32",qkv_rows), index=get(rank,"-index.f32",index_width);
        for (int row=0; row<rows; ++row) {
            const auto same=[&](const float* a, const float* b, int n, const char* field) {
                if (std::memcmp(a,b,n*sizeof(float)))
                    throw std::runtime_error(std::string(field)+" differs from rank 0 at rank "+
                                             std::to_string(rank)+", row "+std::to_string(row));
            };
            const auto base=row*qkv_rows+kv_start;
            same(qkv0.data()+base,qkv.data()+base,kv_width,"K");
            same(qkv0.data()+base+kv_width,qkv.data()+base+kv_width,kv_width,"V");
            same(index0.data()+row*index_width,index.data()+row*index_width,index_width,"Index");
        }
    }
}

void score_outputs(const fs::path& model, const fs::path& packed, const fs::path& scores,
                   const fs::path& trunk_pack, const fs::path& trace, const char* bus, const fs::path& out) {
    require(!fs::exists(out),"Use a fresh output projection directory");
    const fs::path partial=out.string()+".partial-"+std::to_string(getpid());
    require(fs::create_directory(partial),"Could not create output projection capture");
    int device;
    ck(cudaDeviceGetByPCIBusId(&device,bus));
    ck(cudaSetDevice(device));
    SafeTensors trunk,mtp;
    trunk.open((model/"layer-47.safetensors").string());
    mtp.open((model/"mtp.safetensors").string());
    mtp.open((model/"mtp-int4.safetensors").string());
    constexpr int local=local_heads*hd;
    const auto* stock=weight(trunk,"model.language_model.layers.47.self_attn.o_proj.weight",hidden,flash::NQ*hd);
    const auto* draft=weight(mtp,"mtp.layers.0.self_attn.o_proj.weight",hidden,flash::NQ*hd);
    for (int m=1; m<=4; ++m) fs::create_directory(partial/("rows-"+std::to_string(m)));
    for (const auto& plan : flash::make_plan(4,{1,1,1,1})) {
        const auto rank="r"+std::to_string(plan.rank);
        const auto archived="L47-"+rank+"-qsa-";
        Device<bf16> input(4*local);
        input.put(read<bf16>(trace/(archived+"combined.bin"),4*local));
        const auto control=partial/(rank+"-trunk.f32");
        verify_w8(trunk_pack/("L47-"+rank+"-out.bin"),output_slice(stock,plan),hidden,local,input.p,control,4);
        const auto expected=read<float>(trace/(archived+"part.bin"),4*hidden);
        const auto actual=read<float>(control,4*hidden);
        require(std::memcmp(actual.data(),expected.data(),4*hidden*sizeof(float))==0,"Layer 47 output projection differs");
        const auto matrix=output_slice(draft,plan);
        for (int m=1; m<=4; ++m) {
            const auto rows="rows-"+std::to_string(m);
            Device<bf16> mixed(m*local);
            mixed.put(read<bf16>(scores/rows/(rank+"-combined.bf16"),m*local));
            verify_w8(packed/("MTP-"+rank+"-out.bin"),matrix,hidden,local,mixed.p,
                      partial/rows/(rank+"-output.f32"),m);
        }
    }
    fs::rename(partial,out);
    std::cout<<"PASS archived layer 47 projections and stock draft output capture on "<<bus<<"\n";
}

int main(int argc,char** argv) try {
    if (argc==9 && std::string(argv[1])=="--mtp-out-rows") {
        score_outputs(argv[2],argv[3],argv[4],argv[5],argv[6],argv[7],argv[8]);
        return 0;
    }
    if (argc==5 && std::string(argv[1])=="--check-replicas") {
        check_replicas(argv[2],argv[3],std::stoi(argv[4]));
        std::cout<<"PASS K, V and index replicated bit for bit across the four logical ranks\n";
        return 0;
    }
    if (argc == 7 && (std::string(argv[1]) == "--mtp-qsa-rows" || std::string(argv[1]) == "--mtp-qsa-rows-single")) {
        const int max_rows = std::string(argv[1]) == "--mtp-qsa-rows-single" ? 1 : 4;
        const fs::path model=argv[2], packed=argv[3], mixed=argv[4], out=argv[6];
        require(!fs::exists(out),"Use a new draft attention output directory");
        const fs::path partial=out.string()+".partial-"+std::to_string(getpid());
        require(fs::create_directory(partial),"Could not create draft attention capture directory");
        SafeTensors st;
        st.open((model/"mtp.safetensors").string());
        st.open((model/"mtp-int4.safetensors").string());
        for (int m=1; m<=max_rows; ++m) {
            const auto name="rows-"+std::to_string(m);
            const auto x=read<bf16>(mixed/name/"x.bf16",size_t(m)*hidden);
            const auto dir=partial/name;
            require(fs::create_directory(dir),"Could not create row output");
            size_t count=0,bytes=0;
            verify_attention_layer(st,"mtp.layers.0.self_attn.","MTP",packed,x,dir,argv[5],count,bytes);
            require(count==9,"Incomplete draft attention pack");
            check_replicas(dir,"MTP",m);
        }
        fs::rename(partial,out);
        std::cout<<"PASS stock draft QKV and index projections on "<<argv[5]
                 <<" for row counts 1 through "<<max_rows<<" and all four logical rank slices\n";
        return 0;
    }
    if (argc == 5 && std::string(argv[1]) == "--mtp-router") {
        const fs::path model = argv[2], packed = argv[3];
        int device;
        ck(cudaDeviceGetByPCIBusId(&device, argv[4]));
        ck(cudaSetDevice(device));
        SafeTensors st;
        st.open((model/"mtp.safetensors").string());
        st.open((model/"mtp-int4.safetensors").string());
        const auto* gate = weight(st, "mtp.layers.0.mlp.gate.weight", flash::NE, hidden);
        const auto* shared = weight(st, "mtp.layers.0.mlp.shared_expert_gate.weight", 1, hidden);
        std::vector<bf16> matrix(size_t(528) * hidden, __float2bfloat16(0.f));
        std::copy_n(gate, size_t(flash::NE) * hidden, matrix.begin());
        std::copy_n(shared, hidden, matrix.begin() + size_t(flash::NE) * hidden);
        verify_w8(packed/"MTP-router.bin", matrix, 528, hidden);
        std::cout << "PASS stock W8 draft router including shared gate and padding on " << argv[4] << '\n';
        return 0;
    }
    if (argc == 5 && std::string(argv[1]) == "--mtp-inputs") {
        verify_mtp_inputs(argv[2], argv[3], argv[4]);
        return 0;
    }
    size_t count=0,bytes=0;
    if (argc == 5 && std::string(argv[1]) == "--mtp-qsa") {
        const fs::path model = argv[2];
        SafeTensors st;
        st.open((model/"mtp.safetensors").string());
        st.open((model/"mtp-int4.safetensors").string());
        verify_attention_layer(st, "mtp.layers.0.self_attn.", "MTP", argv[3], {}, {}, argv[4], count, bytes);
        require(count == 9, "Incomplete draft attention pack");
        std::cout << "PASS all " << bytes << " draft attention bytes across four logical rank slices on " << argv[4] << '\n';
        return 0;
    }
    require(argc==5,"Usage: check MODEL PACKED EMBEDDINGS NEW_GOLDEN");
    const fs::path model=argv[1], packed=argv[2], golden=argv[4];
    require(fs::create_directory(golden),"Golden directory must be new");
    const auto embed=read<bf16>(argv[3],4*hidden);
    for(int l=3;l<flash::LAYERS;l+=4) {
        std::ostringstream number; number<<std::setw(2)<<std::setfill('0')<<l;
        const std::string layer="L"+number.str(), pre="model.language_model.layers."+std::to_string(l)+".self_attn.";
        SafeTensors st; st.open((model/("layer-"+number.str()+".safetensors")).string());
        verify_attention_layer(st, pre, layer, packed, l == 3 ? embed : std::vector<bf16>{}, golden, nullptr, count, bytes);
    }
    require(count==108,"Not all trunk matrices were checked");
    std::cout<<"PASS "<<count<<" independent packed files, "<<bytes<<" bytes. "
             <<"Layer 3 W8 QKV/gate and W16 indexer reference outputs saved for four embedding inputs per rank.\n";
} catch(const std::exception& e) { std::cerr<<e.what()<<"\n"; return 1; }

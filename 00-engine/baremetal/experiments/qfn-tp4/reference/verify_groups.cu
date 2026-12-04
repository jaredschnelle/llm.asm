#include "reference_io.cuh"

int main(int argc,char** argv) try {
    require(argc>=6,"Usage: verify_groups TENSOR_FILE LAYER_OR_mtp PACKED GPU INDEX...|--all");
    SafeTensors st; st.open(argv[1]);
    const std::string layer=argv[2];
    const auto pre=(layer=="mtp" ? std::string("mtp.layers.0.") : "model.language_model.layers."+layer+".")+"mlp.";
    constexpr int H=2560,I=640,G=128,GQ=2*G*H/2,GS=2*G*H/64,DQ=H*G/2,DS=H*G/64;
    int device; ck(cudaDeviceGetByPCIBusId(&device,argv[4])); ck(cudaSetDevice(device));
    constexpr size_t bytes_per_group=GQ+GS+DQ+DS;
    const bool flat=fs::is_regular_file(argv[3]), all=argc==6 && std::string(argv[5])=="--all";
    std::ifstream extent;
    if(flat) {
        require(fs::file_size(argv[3])==2565*bytes_per_group,"Unexpected extent length");
        extent.exceptions(std::ios::badbit|std::ios::failbit);
        extent.open(argv[3],std::ios::binary);
    }
    const int count=all?2565:argc-5;
    for(int index=0;index<count;++index) {
        const int id=all?index:std::stoi(argv[index+5]),e=id/5,g=id%5;
        require(id>=0 && id<2565,"Invalid expert group index");
        const bool shared=e==512;
        const auto prefix=pre+(shared?"shared_expert.":"experts.");
        const size_t expert=shared?0:e;
        const char* gu=st.get(prefix+"gate_up_proj.weight_packed").data+expert*2*I*(H/2);
        const char* gs=st.get(prefix+"gate_up_proj.weight_scale").data+expert*2*I*(H/64);
        const char* dw=st.get(prefix+"down_proj.weight_packed").data+expert*H*(I/2);
        const char* ds=st.get(prefix+"down_proj.weight_scale").data+expert*H*(I/64);
        std::vector<int32_t> qw(GQ/4),dd(DQ/4);
        std::vector<bf16> sw(GS/2),sd(DS/2);
        for(int side=0;side<2;++side) {
            const int start=side*I+g*G;
            std::memcpy(qw.data()+side*G*H/8,gu+start*(H/2),G*H/2);
            std::memcpy(sw.data()+side*G*H/128,gs+start*(H/64),G*H/64);
        }
        for(int row=0;row<H;++row) {
            std::memcpy(dd.data()+row*G/8,dw+row*(I/2)+g*(G/2),G/2);
            std::memcpy(sd.data()+row,ds+row*(I/64)+g*2,2);
        }
        Device<int32_t> q(qw.size()),dq(dd.size()),inter(qw.size());
        Device<bf16> scales(sw.size()),dscl(sd.size()),inter_scale(sw.size());
        Device<uint4> oq(GQ/16),odq(DQ/16);
        Device<bf16> os(GS/2),ods(DS/2);
        q.put(qw); dq.put(dd); scales.put(sw); dscl.put(sd);
        glu_interleave_rows(q.p,scales.p,2*G,H,inter.p,inter_scale.p,nullptr);
        repack_w4(inter.p,inter_scale.p,2*G,H,oq.p,os.p,nullptr);
        repack_w4(dq.p,dscl.p,H,G,odq.p,ods.p,nullptr);
        auto a=oq.get(oq.count); auto b=os.get(os.count); auto c=odq.get(odq.count); auto d=ods.get(ods.count);
        char name[32]; snprintf(name,sizeof(name),"e%03d-g%d.bin",e,g);
        std::vector<char> bytes(bytes_per_group);
        if(flat) {
            extent.seekg(id*bytes_per_group);
            extent.read(bytes.data(),bytes.size());
        } else {
            bytes=read<char>(fs::path(argv[3])/name,bytes_per_group);
        }
        require(!memcmp(bytes.data(),a.data(),GQ) && !memcmp(bytes.data()+GQ,b.data(),GS)
                && !memcmp(bytes.data()+GQ+GS,c.data(),DQ) && !memcmp(bytes.data()+GQ+GS+DQ,d.data(),DS),
                "Expert group differs from stock CUDA packing");
        if(!all) std::cout<<"PASS layer "<<layer<<", expert "<<e<<", group "<<g<<", "<<bytes.size()<<" bytes\n";
    }
    if(all) std::cout<<"PASS layer "<<layer<<", "<<count<<" groups and "<<count*bytes_per_group<<" bytes match Chevron GPU packing\n";
} catch(const std::exception& e) {std::cerr<<e.what()<<"\n"; return 1;}

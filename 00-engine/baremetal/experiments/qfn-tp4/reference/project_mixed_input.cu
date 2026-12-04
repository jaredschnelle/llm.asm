#include "reference_io.cuh"

int main(int argc,char** argv) try {
    require(argc==4,"Usage: project_mixed_input PACKED_W4 STOCK_MIXER_OUTPUT NEW_DIRECTORY");
    const fs::path pack=argv[1], mixed=argv[2], out=argv[3];
    require(fs::create_directory(out),"Use a fresh destination");
    constexpr int n=4096,k=2560,m=4,qbytes=n*k/2,sbytes=n*k/64;
    const char* devices[]={"0000:84:00.0","0000:81:00.0","0000:83:00.0","0000:82:00.0"};
    for(int rank=0;rank<4;++rank) {
        int gpu; ck(cudaDeviceGetByPCIBusId(&gpu,devices[rank])); ck(cudaSetDevice(gpu));
        auto packed=read<char>(pack/("L00-r"+std::to_string(rank)+"-dn_in.bin"),qbytes+sbytes);
        Device<uint4> q(qbytes/16); Device<bf16> scales(sbytes/2);
        ck(cudaMemcpy(q.p,packed.data(),qbytes,cudaMemcpyHostToDevice));
        ck(cudaMemcpy(scales.p,packed.data()+qbytes,sbytes,cudaMemcpyHostToDevice));
        W4 w{q.p,scales.p,n,k,false};
        Device<__half> xh(m*k); Device<float> y(m*n);
        for(int prompt=0;prompt<2;++prompt) {
            xh.put(read<__half>(mixed/("prompt-"+std::to_string(prompt)+"-pos-16-xh.f16"),m*k));
            ck(cudaMemset(y.p,0xff,y.count*sizeof(float)));
            gemv_w4h(w,xh.p,k,y.p,n,m,nullptr);
            auto values=y.get(y.count);
            for(float f:values) require(std::isfinite(f),"Non-finite DeltaNet projection");
            std::ofstream file(out/("prompt-"+std::to_string(prompt)+"-r"+std::to_string(rank)+".f32"),std::ios::binary);
            file.exceptions(std::ios::badbit|std::ios::failbit); append(file,values);
        }
        std::cout<<"Stock w4h rank "<<rank<<" "<<devices[rank]<<", "<<pick_warps(n/16,k/128,true)
                 <<" warps, two 4x4096 outputs\n";
    }
} catch(const std::exception& e) {std::cerr<<e.what()<<"\n"; return 1;}

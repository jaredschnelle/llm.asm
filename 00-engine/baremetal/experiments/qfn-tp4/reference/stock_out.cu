// Stock gated RMSNorm in the XH layout and the rank-local W4 output projection.
#include "reference_io.cuh"

int main(int argc,char** argv) try {
    require(argc==7,"Usage: output_ref MODEL PROJECTION RECURRENCE PACKED CUBIN NEW_DIR");
    const fs::path output=argv[6];
    require(fs::create_directory(output),"Use a new output directory");
    constexpr int k=heads*dim,n=hidden,qbytes=n*k/2,sbytes=n*k/64;
    const char* pci[]={"0000:84:00.0","0000:81:00.0","0000:83:00.0","0000:82:00.0"};
    SafeTensors st; st.open((fs::path(argv[1])/"layer-00.safetensors").string());
    auto norm=tensor(st,"norm.weight",{128});
    for(auto plan:flash::make_plan(4,{1,1,1,1})) {
        const std::string prefix="L00-r"+std::to_string(plan.rank);
        int device;
        ck(cudaDeviceGetByPCIBusId(&device,pci[plan.rank])); ck(cudaSetDevice(device)); ck(cudaFree(nullptr));
        require(pick_warps(n/16,k/128,true)==5,"Unexpected output GEMV warp count");
        CUmodule module; CUfunction kernel;
        ck(cuModuleLoad(&module,argv[5]));
        ck(cuModuleGetFunction(&kernel,module,"_ZN5flash8k_dn_outEPKfS1_iPK13__nv_bfloat16iP6__halfiPS2_"));
        Device<bf16> wnorm(128);
        wnorm.put(std::vector<bf16>(norm,norm+128));
        Device<float> proj(4*4096),rec(4*k),y(4*n);
        Device<__half> xh(4*k);
        auto packed=read<char>(fs::path(argv[4])/(prefix+"-dn_out.bin"),qbytes+sbytes);
        Device<uint4> q(qbytes/sizeof(uint4)); Device<bf16> scale(sbytes/2);
        ck(cudaMemcpy(q.p,packed.data(),qbytes,cudaMemcpyHostToDevice));
        ck(cudaMemcpy(scale.p,packed.data()+qbytes,sbytes,cudaMemcpyHostToDevice));
        proj.put(read<float>(fs::path(argv[2])/(prefix+"-golden.f32"),4*4096));
        auto source=read<float>(fs::path(argv[3])/(prefix+"-rec.bin"),3830304/4);
        size_t cursor=(padded*hidden*2+4*(4*padded+4*width+2*heads))/4;
        std::ofstream fixture(output/(prefix+"-out.bin"),std::ios::binary);
        fixture.exceptions(std::ios::badbit|std::ios::failbit);
        append(fixture,std::vector<bf16>(norm,norm+128)); append(fixture,packed);
        struct Window {int first, rows;};
        for(auto [first,rows] : {Window{0,4},Window{2,2},Window{0,1}}) {
            ck(cudaMemcpy(rec.p,source.data()+cursor,rows*k*4,cudaMemcpyHostToDevice));
            cursor+=rows*k+state_words+2*bank_words;
            int ld=4096,vl=heads,ldout=k;
            float* z=proj.p+first*ld+channels;
            bf16* outb=nullptr;
            void* args[]={&rec.p,&z,&ld,&wnorm.p,&vl,&xh.p,&ldout,&outb};
            ck(cudaMemset(xh.p,0xff,xh.count*2));
            ck(cuLaunchKernel(kernel,heads,rows,1,128,1,1,0,nullptr,args,nullptr));
            ck(cudaMemset(y.p,0xff,y.count*4));
            gemv_w4h(W4{q.p,scale.p,n,k,false},xh.p,k,y.p,n,rows,0);
            ck(cudaGetLastError()); ck(cudaDeviceSynchronize());
            auto activation=xh.get(rows*k); auto partial=y.get(rows*n);
            for(auto value:activation) require(std::isfinite(__half2float(value)),"Invalid XH gate output");
            for(auto value:partial) require(std::isfinite(value),"Invalid projection contribution");
            append(fixture,activation); append(fixture,partial);
        }
        require(cursor==source.size(),"Incomplete recurrent snapshots");
        fixture.close(); ck(cuModuleUnload(module));
        std::cout<<"PASS rank "<<plan.rank<<", 10752 packed FP16 activation elements and 17920 FP32 rank-local output words\n";
    }
} catch(const std::exception& e) {std::cerr<<e.what()<<"\n"; return 1;}

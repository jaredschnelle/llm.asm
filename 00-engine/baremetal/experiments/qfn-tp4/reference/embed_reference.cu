// Run the pinned stock k_embed on the real token table and archive one verified stream per row.
#include "reference_io.cuh"

int main(int argc,char** argv) try {
    require(argc==5,"Usage: embed_reference BASE_SAFETENSORS IDS STOCK_CUBIN NEW_OUTPUT");
    require(!fs::exists(argv[4]),"Use a new output file");
    constexpr size_t width=flash::H, streams=flash::HC;
    static_assert(width==2560 && streams==4);
    const auto tokens=read<int>(argv[2],3212);
    SafeTensors model; model.open(argv[1]);
    const auto& t=model.get("model.language_model.embed_tokens.weight");
    require(t.dtype=="BF16" && t.shape==std::vector<long long>{flash::VOCAB,flash::H},"Embedding table changed");
    const auto* raw=reinterpret_cast<const bf16*>(t.data);
    int gpu; ck(cudaDeviceGetByPCIBusId(&gpu,"0000:81:00.0")); ck(cudaSetDevice(gpu)); ck(cudaFree(nullptr));
    Device<bf16> emb(size_t(flash::VOCAB)*width);
    ck(cudaMemcpy(emb.p,raw,emb.count*sizeof(bf16),cudaMemcpyHostToDevice));
    constexpr int batch=64;
    Device<int> ids(batch); Device<float> out(batch*streams*width);
    CUmodule module; CUfunction kernel;
    ck(cuModuleLoad(&module,argv[3]));
    ck(cuModuleGetFunction(&kernel,module,"_ZN5flash7k_embedEPK13__nv_bfloat16PKiPf"));
    std::ofstream gold(argv[4],std::ios::binary); gold.exceptions(std::ios::failbit|std::ios::badbit);
    for(size_t first=0;first<tokens.size();first+=batch) {
        const size_t n=std::min<size_t>(batch,tokens.size()-first);
        for(size_t row=0;row<n;++row) require(tokens[first+row]>=0 && tokens[first+row]<flash::VOCAB,"Token outside text vocabulary");
        ck(cudaMemcpy(ids.p,tokens.data()+first,n*sizeof(int),cudaMemcpyHostToDevice));
        void* args[]={&emb.p,&ids.p,&out.p};
        ck(cuLaunchKernel(kernel,n,1,1,256,1,1,0,nullptr,args,nullptr));
        auto residual=out.get(n*streams*width);
        for(size_t row=0;row<n;++row) {
            const float* first_stream=residual.data()+row*streams*width;
            for(size_t s=0;s<streams;++s) {
                require(!std::memcmp(first_stream,first_stream+s*width,width*sizeof(float)),"Stock residual streams differ");
            }
            for(size_t j=0;j<width;++j) {
                uint16_t bits; std::memcpy(&bits,raw+size_t(tokens[first+row])*width+j,sizeof(bits));
                const uint32_t fp=uint32_t(bits)<<16;
                require(!std::memcmp(&fp,first_stream+j,sizeof(fp)),"Stock residual differs from checkpoint");
            }
            gold.write(reinterpret_cast<const char*>(first_stream),width*sizeof(float));
        }
    }
    gold.close(); ck(cuModuleUnload(module));
    std::cout<<"PASS stock k_embed, "<<tokens.size()<<" prompt and reference output rows, "
             <<tokens.size()*streams*width<<" FP32 residual words verified.\n";
} catch(const std::exception& e) { std::cerr<<e.what()<<"\n"; return 1; }

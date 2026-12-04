#define main stock_selector_reference_main
#include "selection_reference.cu"
#undef main
#include <fstream>

struct Stripe { int first,width,period; };
template<typename T> void store(std::ofstream& f,const std::vector<T>& v) {
    f.write(reinterpret_cast<const char*>(v.data()),v.size()*sizeof(T));
}
int main(int argc,char** argv) try {
    require(argc==3,"Usage: check_staged_selector CUBIN NEW_FIXTURE");
    std::ifstream exists(argv[2]); require(!exists,"Use a new fixture");
    std::ofstream file(argv[2],std::ios::binary); file.exceptions(std::ios::failbit|std::ios::badbit);
    auto plans=flash::make_plan(ranks,{1,1,1,1});
    auto ref=expected(plans);
    std::vector<int> pos; for(int n:visible) pos.push_back(n-1);
    store(file,pos);
    int ld=stride,m=rows; void* nil=nullptr;
    std::vector<unsigned> inbox(ranks*rows*budget);
    for(int phase=0;phase<2;++phase) for(int r=0;r<ranks;++r) {
        int device; check(cudaDeviceGetByPCIBusId(&device,buses[r])); check(cudaSetDevice(device)); check(cudaFree(nullptr));
        CUmodule module; CUfunction kernel;
        check(cuModuleLoad(&module,argv[1])); check(cuModuleGetFunction(&kernel,module,phase?"select_staged":"local_keys"));
        Stripe s{plans[r].own0,plans[r].own,plans[r].period};
        Buffer<int> positions(rows); positions.put(pos);
        Buffer<float> scores(rows*stride); scores.put(ref[r].scores);
        if(!phase) {
            Buffer<unsigned> keys(rows*budget);
            void* args[]={&scores.p,&nil,&s,&ld,&keys.p,&positions.p};
            check(cuLaunchKernel(kernel,rows,1,1,1024,1,1,stride*4,nullptr,args,nullptr));
            auto local=keys.get();
            std::copy(local.begin(),local.end(),inbox.begin()+r*rows*budget);
            for(int t=0;t<rows;++t) {
                auto first=local.begin()+t*budget;
                std::sort(first,first+budget,std::greater<unsigned>());
                require(std::equal(first,first+budget,ref[r].keys.begin()+t*budget),"Local key mismatch");
            }
        } else {
            Buffer<unsigned> staged(inbox.size()); staged.put(inbox);
            Buffer<int> selected(rows*stride),counts(rows);
            selected.put(std::vector<int>(rows*stride,-7));counts.put(std::vector<int>(rows,-9));
            void* args[]={&scores.p,&staged.p,&positions.p,&s,&ld,&m,&selected.p,&counts.p};
            check(cuLaunchKernel(kernel,rows,1,1,1024,1,1,0,nullptr,args,nullptr));
            require(counts.get()==ref[r].counts && selected.get()==ref[r].selected,"Selection or unused slot differs");
            std::vector<int> stripe={s.first,s.width,s.period,0};store(file,stripe);
            store(file,ref[r].scores);store(file,ref[r].selected);store(file,ref[r].counts);
            std::cout<<"PASS Linux rank "<<r<<", selected keys, counts and untouched slots on all eight rows\n";
        }
        check(cuModuleUnload(module));
    }
} catch(const std::exception& e) {std::cerr<<e.what()<<"\n"; return 1;}

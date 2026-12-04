"""Instrument one stock layer for the 2,051/2,052-visible-token transition."""
from pathlib import Path
import sys


src, output = (Path(arg) for arg in sys.argv[1:])
code = src.read_text()
anchor = "void Worker::qsa(Layer& L, int li, int pos, int m) {"
capture = '    opening_trace(p_.rank, li, m, "qsa-combined", ab_, size_t(m)*ql*HD*2, st_);'
if code.count(anchor) != 1 or code.count(capture) != 1:
    raise ValueError("unexpected stock source or missing opening readbacks")
helpers = r"""
// Export logical rows through the same RAM-backed block map as the stock
// attention reader. This read-only kernel runs after the real attention.
static __global__ void boundary_kv(KvMap km, const uint8_t* kc, const uint8_t* vc,
                                   const float* ks, const float* vs, size_t base,
                                   int rows, uint8_t* out) {
    const int row = blockIdx.x, head = blockIdx.y, d = threadIdx.x;
    const size_t index = size_t(row)*NKV + head;
    const size_t bytes = size_t(rows)*NKV*HD;
    const uint8_t *k, *v;
    const float *sk, *sv;
    if (!km.pt) {
        kc += base*NKV*HD; vc += base*NKV*HD;
        ks += base*NKV; vs += base*NKV;
    }
    kv_rowp(km,kc,vc,ks,vs,base,row,head,k,v,sk,sv);
    out[index*HD+d] = k[d];
    out[bytes+index*HD+d] = v[d];
    if (!d) {
        auto scales = reinterpret_cast<float*>(out+2*bytes);
        scales[index] = *sk;
        scales[size_t(rows)*NKV+index] = *sv;
    }
}
"""
trace = r"""
    if (const char* dir = getenv("QFN_BOUNDARY_TRACE"); dir && li==3 && m==1) {
        auto get = [&](const int* address) {
            int value;
            CUDA_CHECK(cudaMemcpyAsync(&value,address,sizeof(value),cudaMemcpyDeviceToHost,st_));
            CUDA_CHECK(cudaStreamSynchronize(st_));
            return value;
        };
        const int position = get(curpos_);
        if (position==2050 || position==2051) {
            const int visible=position+1, base=rbcur_ ? get(rbcur_) : 0;
            const int owned=(visible/p_.period)*p_.own +
                std::clamp(visible%p_.period-p_.own0,0,p_.own);
            CHECK(p_.ngpu==4 && p_.period==2048 && p_.own==512 && base>=0 &&
                  sel_on_==(visible==2052), "unexpected boundary geometry or selector mode");
            auto save = [&](const char* name, const void* ptr, size_t bytes) {
                char path[4096];
                const int n=snprintf(path,sizeof(path),"%s/v%d-r%d-%s.bin",dir,visible,p_.rank,name);
                CHECK(n>0 && size_t(n)<sizeof(path), "boundary trace path");
                std::vector<unsigned char> host(bytes);
                if (bytes) {
                    CUDA_CHECK(cudaMemcpyAsync(host.data(),ptr,bytes,cudaMemcpyDeviceToHost,st_));
                    CUDA_CHECK(cudaStreamSynchronize(st_));
                }
                FILE* file=fopen(path,"wbx");
                CHECK(file && (!bytes || fwrite(host.data(),1,bytes,file)==bytes) && !fclose(file), "boundary trace write");
            };
            const size_t kvbytes=size_t(owned)*NKV*(2*HD+2*sizeof(float));
            uint8_t* flat=nullptr;
            CUDA_CHECK(cudaMalloc(&flat,kvbytes));
            boundary_kv<<<dim3(owned,NKV),HD,0,st_>>>(kvmap(L),L.kc,L.vc,L.ks,L.vs,base,owned,flat);
            save("kv",flat,kvbytes);
            CUDA_CHECK(cudaFree(flat));
            save("x",x_,H*2);
            save("proj",proj_,size_t(ld)*4);
            save("index",proj2_,(IDX_NH+1)*IDX_HD*4);
            save("q",qbuf_+p_.q0*HD,size_t(ql)*HD*4);
            save("index-query",gates_,IDX_NH*IDX_HD*4);
            save("tail",L.ik_tail,IDX_TAIL*IDX_HD*4);
            save("pooled",L.ikb+size_t(base/IDX_R)*IDX_HD,size_t(owned/IDX_R)*IDX_HD*2);
            save("partial",attn_x_,NQ*(HD+2)*4);
            save("combined",ab_,size_t(ql)*HD*2);
            save("output",part_,H*4);
            if (sel_on_) {
                const int count=get(insel_);
                CHECK(count>=0 && count<=lbmax, "unexpected sparse count");
                save("selected",isel_,size_t(count)*4);
            }
            fprintf(stderr,"boundary visible=%d rank=%d owned=%d selection=%d\n",
                    visible,p_.rank,owned,int(sel_on_));
        }
    }
"""
code = code.replace(anchor, helpers + "\n" + anchor)
code = code.replace(capture, capture + "\n" + trace)
with output.open("x") as stream:
    stream.write(code)

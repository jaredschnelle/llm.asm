"""Specialize Chevron's selector for four completed copy-engine transfers and resident KV."""
from pathlib import Path
import hashlib
import subprocess

here=Path(__file__).resolve().parent
source=Path("/home/jafa/llm/chevron/engine/src/flash/flash_kernels.cuh").read_bytes()
if hashlib.sha256(source).hexdigest()!="1df3c6e67d29d19dd1a24a7c9b9b2b425bfa432d74640dc6eb9a07ccf4927843":
    raise ValueError("Inspect the new selector source before updating the specialization")
code=source.decode()
def function(signature):
    start=code.index(signature)
    return code[start:code.index("\n}",start)+2]
helpers=[function("__device__ __forceinline__ unsigned fkey("),
         function("__device__ __forceinline__ int owned_upto("),
         function("__device__ unsigned radix_kth(").replace("__device__ unsigned","__device__ __forceinline__ unsigned",1)]
# Keep the full-precision local-score path. The global-memory alternative handles
# very wide contexts; the present image uses a shared-memory row of up to 640 scores.
local=function("__global__ void k_idx_local(")
local=local.replace("__global__ void k_idx_local","extern \"C\" __global__ void local_keys")
local=local.replace("int* __restrict__ rpos = nullptr","int* __restrict__ rpos")
local=local.replace("GK ? reinterpret_cast<unsigned*>(scores + (size_t)t * lbmax) : keys_sm","keys_sm")
local=local.replace("    if (GK) __threadfence_block();","")
local=local.replace("(GK ? __ldcg(keys + i) : keys[i])","keys[i]")
first=local.index("    if (GK) {")
last=local.index("    const unsigned kth = radix_kth(keys",first)
local=local[:first]+local[last:]
if "GK" in local: raise ValueError("Unresolved local specialization")
global_fn=function("__global__ void k_idx_select(")
compact=global_fn[global_fn.index("        const unsigned thr"):global_fn.index("    __syncthreads();\n    if (kp.ctl)")]
compact=compact.replace("p.ngpu * IDX_TOPB","4 * IDX_TOPB").replace("(skeys ? __float_as_uint(sv) : fkey(sv))","fkey(sv)")
global_fn='''extern "C" __global__ void select_staged(const float* scores, const unsigned* inbox, const int* pos,
                                       Plan p, int lbmax, int rows, int* sel, int* nsel) {
    __shared__ unsigned keys[4*IDX_TOPB], hist[256];
    __shared__ int s_cnt;
    const int t=blockIdx.x, nbg=(pos[t]+1)/IDX_R;
    if (threadIdx.x==0) s_cnt=0;
    __syncthreads();
    if (nbg>IDX_TOPB) {
        for (int i=threadIdx.x; i<4*IDX_TOPB; i+=blockDim.x)
            keys[i]=inbox[((i/IDX_TOPB)*rows+t)*IDX_TOPB+i%IDX_TOPB];
        __syncthreads();
'''+compact+"\n}"
header="#include <cuda_runtime.h>\nstruct Plan { int own0, own, period; };\nconstexpr int IDX_TOPB=512, IDX_R=4;\n"
out=here/"staged_selector.cu"
out.write_text(header+"\n\n".join([*helpers,local,global_fn])+"\n")
subprocess.run(["/usr/local/cuda/bin/nvcc","-O3","-arch=sm_86","-cubin",out,"-o",here/"selector.cubin"],check=True)

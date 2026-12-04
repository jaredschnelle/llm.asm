"""Build four-row text attention from the stock Chevron CUDA arithmetic."""
import json
from pathlib import Path
import re
import struct
import subprocess
import sys

stock, model, output = (Path(v).resolve() for v in sys.argv[1:])
output.mkdir(exist_ok=True)
src = (stock/"src/flash/flash_kernels.cuh").read_text()


def definition(signature):
    start = src.index(signature)
    return src[start:src.index("\n}",start)+2]


def body(name):
    return definition("__global__ void "+name+"(").split("{",1)[1][:-1]


def change(code, old, new):
    if code.count(old) != 1:
        raise ValueError(old)
    return code.replace(old,new)


# Use a flat four-row cache for this first opening window. The stock split
# assigns positions 0..511 to rank 0, and the same six Q heads to each rank.
layout = """
    constexpr int ld=4096, nqp=6;
    const int qh0=rank*6;
    const Plan p{rank*6,rank*6+6,2048,rank*512,512};
"""
kv = """
    auto kc=kv, vc=kv+2048;
    auto ks=reinterpret_cast<float*>(kv+4096), vs=ks+8;
"""
prep = body("k_qsa_prep")
prep = prep[:prep.index("    const int pos =")]+"    const int pos=t;\n"+prep[prep.index("    const int kvo"): ]
prep = change(prep,"rope_freq(pos, i, rsl ? rsl[t] : -1)","rope_freq(pos, i)")
prep = prep[:prep.index("        if (km.pt)")] + prep[prep.index("        (isk ? kc : vc)[((size_t)row"):]
idx = body("k_idx_prep")
idx = re.sub(r"    if \(kvb0\) ikb[^\n]+\n","",idx,count=1)
idx = change(idx,"const int pos = *pos0 + t;","const int pos=t;")
# Chevron decode uses FP16 MMA tiles for both Q.K and P.V. Four causal
# opening rows fit one 16-key tile, hence exactly one contributing warp.
decode=definition("__global__ void __launch_bounds__(128) k_qsa_dec(")
q_frag=decode[decode.index("    uint32_t qa["):decode.index("    // the row's key list")]
start=q_frag.index("        auto qrow =")
end=q_frag.index("        const int h0 =",start)
q_frag=q_frag[:start]+"""
        auto qrow=[&](int h) {return qb+(size_t(t)*(NQ+4)+h)*HD;};
        auto qrow16=[](int) -> const __half* {return nullptr;};
"""+q_frag[end:]
tile=decode[decode.index("    float o[HD / 8]"):decode.index("    // merge the 4 warps")]
tile=change(tile,"int tile = tile0 + warp; tile < tile1; tile += 4","int tile=0; tile<(nit+15)/16; ++tile")
tile=change(tile,"ok ? key_row(it) : 0","ok ? it : 0")
start=tile.index("            if (psel)")
end=tile.index("            const uint4* kp",start)
tile=tile[:start]+"""
            kr8=kc+(r*NKV+kvh)*HD; vr8=vc+(r*NKV+kvh)*HD;
            ksr=ks+r*NKV+kvh; vsr=vs+r*NKV+kvh;
"""+tile[end:]
attn="""
    constexpr int HPG=12, QD_KEYS=16, QD_SROW=HD+8;
    const int kvh=blockIdx.x,t=blockIdx.y,lane=threadIdx.x,g=lane>>2,t4=lane&3;
    const int nit=rank==0?t+1:0;
    __shared__ __align__(16) __half Ks[QD_KEYS*QD_SROW], Vs[QD_KEYS*QD_SROW];
    __shared__ float kss[QD_KEYS],vss[QD_KEYS];
"""+q_frag+tile+"""
    for (int side=0;side<2;side++) {
        const int head=g+8*side;
        if (head>=HPG) continue;
        float* dest=out+((t*NQ+kvh*HPG+head)*(HD+2));
        for(int j=0;j<HD/8;j++) {
            dest[j*8+t4*2]=o[j][side*2]+0.f;
            dest[j*8+t4*2+1]=o[j][side*2+1]+0.f;
        }
        if(t4==0) {dest[HD]=side?m1:m0; dest[HD+1]=side?l1:l0;}
    }
"""
comb = body("k_qsa_comb")
comb = comb.replace("((size_t)t * ngpu + g)","((size_t)g * 4 + t)")
comb = change(comb,"NQ * HD + hl * HD + d","6 * HD + hl * HD + d")

code = """
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cmath>
#include <cstdint>
using bf16=__nv_bfloat16;
constexpr int HD=256, ROT=64, NQ=24, NKV=2, IDX_HD=128, IDX_NH=4, IDX_TAIL=32;
constexpr float EPS=1e-6f;
struct Plan {int q0,q1,period,own0,own;};
""" + definition("template <int NT>\n__device__ __forceinline__ float block_sum") + "\n" + definition(
    "template <int NT>\n__device__ __forceinline__ float block_max") + "\n" + definition(
    "__device__ __forceinline__ int own_row") + """
__device__ __forceinline__ float rope_freq(int pos,int i) {
    return float(pos)*powf(1e7f,-2.f*i/ROT);
}
__device__ __forceinline__ void rope_sc(float f,float* s,float* c) { sincosf(f,s,c); }
__device__ __forceinline__ float sigm(float x) { return 1.f/(1.f+__expf(-x)); }
extern "C" __global__ void qs_prep(const float* proj,const bf16* qn,float* qb,unsigned char* kv,int rank) {
    const bf16* kn=qn+256;
""" + layout + kv + prep + """
}
extern "C" __global__ void qs_index(const float* ip,const bf16* qn,float* iq,float* tail,bf16* ikb,int rank) {
    const int ld=640,m=4;
    const bf16* kn=qn+128;
    const Plan p{rank*6,rank*6+6,2048,rank*512,512};
""" + idx + """
}
extern "C" __global__ void qs_attention(const float* qb,unsigned char* kv,float* out,int rank) {
""" + kv + attn + """
}
extern "C" __global__ void qs_combine(const float* all,const float* proj,bf16* out,int rank) {
    const int ngpu=4,ldo=1536;
""" + layout + comb + "\n}\n"
helpers="\n".join(definition("__device__ __forceinline__ "+sig+"(") for sig in
                  ("void mma16","uint32_t f2h2","void ta_ldsm4","void ta_ldsm4t","void f8x4_h"))
code=code.replace('extern "C" __global__ void qs_attention',helpers+'\nextern "C" __global__ void qs_attention')
(output/"sparse.cu").write_text(code)
binfile = output/"sparse.cubin"
subprocess.run(["/usr/local/cuda/bin/nvcc","-arch=sm_86","--use_fast_math","-O3","-cubin",
                str(output/"sparse.cu"),"-o",str(binfile)],check=True)
binary = binfile.read_bytes()
off = struct.unpack_from("<Q",binary,40)[0]
stride,count,strings = struct.unpack_from("<HHH",binary,58)
sections = [struct.unpack_from("<IIQQQQIIQQ",binary,off+i*stride) for i in range(count)]
names = binary[sections[strings][4]:][:sections[strings][5]]
entries = {names[row[0]:].split(b"\0",1)[0].decode():row for row in sections}
ops = ("qs_prep","qs_index","qs_attention","qs_combine")
metadata = []
for op in ops:
    section = entries[".text."+op]
    data = binary[section[4]:section[4]+section[5]]
    if any(n in entries for n in (".rel.text."+op,".rela.text."+op)):
        raise ValueError(f"{op} needs additional kernel sections")
    bank = entries.get(".nv.constant2."+op)
    if bank:
        if op!="qs_index" or bank[5]!=8:
            raise ValueError(f"unexpected constant bank 2 for {op}")
        (output/"qs_index_cb2.bin").write_bytes(binary[bank[4]:bank[4]+bank[5]])
    (output/(op+".sass")).write_bytes(data)
    shared = entries.get(".nv.shared."+op)
    regs = section[7]>>24
    if not (0<regs<=255 and 0<len(data)<=49152):
        raise ValueError(f"invalid metadata for {op}")
    metadata += [f"%define {op.upper()}_REGS {regs}",
                 f"%define {op.upper()}_SHARED {shared[5] if shared else 0}"]
(output/"qs_launch.inc").write_text("\n".join(metadata)+"\n")
for layer in range(3,48,4):
    with (model/f"layer-{layer:02d}.safetensors").open("rb") as f:
        header_size = int.from_bytes(f.read(8),"little")
        header = json.loads(f.read(header_size))
        norms = bytearray()
        for name,width in (("q_norm",256),("k_norm",256),("indexer.q_layernorm",128),("indexer.k_layernorm",128)):
            field = header[f"model.language_model.layers.{layer}.self_attn.{name}.weight"]
            begin,end=field["data_offsets"]
            if field["shape"]!=[width] or field["dtype"]!="BF16" or end-begin!=width*2:
                raise ValueError(name)
            f.seek(8+header_size+begin)
            norms.extend(f.read(end-begin))
    (output/f"L{layer:02d}-norms.bin").write_bytes(norms)

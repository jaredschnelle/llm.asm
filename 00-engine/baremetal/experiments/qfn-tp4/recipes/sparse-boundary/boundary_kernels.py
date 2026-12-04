"""Specialize the verified opening kernels for one row of real long-context KV."""
from pathlib import Path
import struct
import subprocess
import sys


def change(code, old, new, count=1):
    if code.count(old) != count:
        raise ValueError(old)
    return code.replace(old, new)


def kernels(opening, stock, dest):
    dest.mkdir()
    code = opening.read_text()
    kv = "auto kc=kv, vc=kv+2048;\n    auto ks=reinterpret_cast<float*>(kv+4096), vs=ks+8;"
    code = change(code, kv, """auto kc=kv, vc=kv+516*512;
    auto ks=reinterpret_cast<float*>(kv+2*516*512), vs=ks+516*2;""", 2)
    code = change(code, "unsigned char* kv,int rank)", "unsigned char* kv,int rank,int pos0)")
    code = change(code, "bf16* ikb,int rank)", "bf16* ikb,int rank,int pos0)")
    code = change(code, "const int pos=t;", "const int pos=pos0+t;", 2)
    code = change(code, "const int ld=640,m=4;", "const int ld=640,m=1;")
    code = change(code, "float* out,int rank)", "float* out,int rank,int pos,const int* sel,const int* count)")
    code = change(code, "kvh=blockIdx.x,t=blockIdx.y,lane=", "kvh=blockIdx.x,t=0,lane=")
    code = change(code, "const int nit=rank==0?t+1:0;", """
    const int warp=blockIdx.y%4, split=blockIdx.y/4;
    const int ns=*count;
    const int rows=(pos+1)/2048*512 + min(512,max(0,(pos+1)%2048-rank*512));
    const int rc=rows-rows%4;
    const int nit=ns<0 ? rows : ns*4+rows-rc;
    auto key_row=[&](int i) {return ns<0 ? i : i<ns*4 ? sel[i/4]*4+i%4 : rc+i-ns*4;};
    const int tiles=(nit+15)/16, tile0=split*tiles/8, tile1=(split+1)*tiles/8;
    out+=size_t(blockIdx.y)*NQ*(HD+2);
""")
    code = change(code, "int tile=0; tile<(nit+15)/16; ++tile", "int tile=tile0+warp; tile<tile1; tile+=4")
    code = change(code, "const int r = ok ? it : 0;", "const int r = ok ? key_row(it) : 0;")
    code = change(code, "o[j][side*2]+0.f", "o[j][side*2]")
    code = change(code, "o[j][side*2+1]+0.f", "o[j][side*2+1]")
    code = change(code, "((size_t)g * 4 + t)", "((size_t)g + t)", 2)
    original = stock.read_text()
    def function(anchor):
        start = original.index(anchor)
        return original[start:original.index("\n}",start)+2]
    score = function("__global__ void k_idx_score(").split("{",1)[1][:-1]
    score = score[score.index("    __shared__ float"):].replace("rpos ? rpos[t] : *pos0 + t", "position")
    score = change(score, "    if (rbase) ikb += (size_t)(rbase[t] / IDX_R) * IDX_HD;","")
    code += "\n"+function("__device__ __forceinline__ int owned_upto(")
    code += """
extern "C" __global__ void bs_score(const bf16* ikb,const float* iq,float* scores,int rank,int position) {
    constexpr int IDX_R=4,IDX_TOPB=512,lbmax=640;
    const Plan p{rank*6,rank*6+6,2048,rank*512,512};
""" + score + "\n}\n"
    code += """
// The stock CTA stores its four scaled warp contributions in shared
// memory before adding them. The separate dispatch allows the same
// operations on the guest's smaller shared-memory carveout.
extern "C" __global__ void bs_merge_warps(const float* warps,float* splits) {
    const int head=blockIdx.x, split=blockIdx.y, d=threadIdx.x;
    constexpr int per=NQ*(HD+2);
    const float* p=warps+split*4*per+head*(HD+2);
    float M=-INFINITY;
    for(int w=0;w<4;w++) M=fmaxf(M,p[w*per+HD]);
    float v[4],L=0.f;
    for(int w=0;w<4;w++) {
        float m=p[w*per+HD];
        float c=m==-INFINITY ? 0.f : __expf(m-M);
        v[w]=__fmul_rn(p[w*per+d],c);
        if(m!=-INFINITY) L+=c*p[w*per+HD+1];
    }
    float* o=splits+split*per+head*(HD+2);
    o[d]=v[0]+v[1]+v[2]+v[3];
    if(d==0) {o[HD]=M;o[HD+1]=L;}
}
"""
    merge=function("__global__ void k_attn_merge(").split("{",1)[1][:-1]
    # A split occupies one complete one-token row of partials.
    merge=merge.replace("dst.o[z][","splits[z*NQ*(HD+2)+").replace("dst.o[0][","out[")
    code+='extern "C" __global__ void bs_merge_splits(const float* splits,float* out) {\n    const int S=8;\n'+merge+"\n}\n"
    for name in ("prep","index","attention","combine"):
        code=change(code, "void qs_"+name+"(", "void bs_"+name+"(")
    cu=dest/"boundary.cu"
    cu.write_text(code)
    cubin=dest/"boundary.cubin"
    subprocess.run(["/usr/local/cuda/bin/nvcc","-arch=sm_86","--use_fast_math","-O3","-cubin",cu,"-o",cubin],check=True)
    binary=cubin.read_bytes()
    pos=struct.unpack_from("<Q",binary,40)[0]
    stride,num,st=struct.unpack_from("<HHH",binary,58)
    entries=[struct.unpack_from("<IIQQQQIIQQ",binary,pos+i*stride) for i in range(num)]
    names=binary[entries[st][4]:][:entries[st][5]]
    sections={names[e[0]:].split(b"\0",1)[0].decode():e for e in entries}
    metadata=[]
    for name in ("bs_prep","bs_index","bs_score","bs_attention","bs_merge_warps","bs_merge_splits","bs_combine"):
        key=".text."+name
        entry=sections[key]
        if ".rel"+key in sections or ".rela"+key in sections or entry[5]>49152:
            raise ValueError(name)
        (dest/(name+".sass")).write_bytes(binary[entry[4]:entry[4]+entry[5]])
        shared=sections.get(".nv.shared."+name)
        metadata.extend((f"%define {name.upper()}_REGS {entry[7]>>24}",f"%define {name.upper()}_SHARED {shared[5] if shared else 0}"))
        literal=sections.get(".nv.constant2."+name)
        if literal:
            (dest/(name+"_cb2.bin")).write_bytes(binary[literal[4]:literal[4]+literal[5]])
            print(name,"constant bank 2",literal[5])
    (dest/"bs_launch.inc").write_text("\n".join(metadata)+"\n")


if __name__=="__main__":
    kernels(*(Path(arg).resolve() for arg in sys.argv[1:]))

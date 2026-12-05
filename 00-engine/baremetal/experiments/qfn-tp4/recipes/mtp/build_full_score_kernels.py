"""Build the dense, multi-row MTP decode variant of the verified SM86 boundary kernels."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from build_projection_kernels import function, section_data

BOUNDARY = "b88c90f97e7ea4120a2633423d4a7b473d307f30832efe68dcc8db76ff726bc0"
TOOLS = Path("/usr/local/cuda/bin")
# CB0 parameter order is also the native firmware launch ABI.
KERNELS = {
    "mtp_dense_warps": ([8,8,8,4,8], 32),
    "mtp_dense_merge_warps": ([8,8], 256),
    "mtp_dense_merge_splits": ([8,8,4], 256),
}


def checked_boundary(path):
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=BOUNDARY:
        raise ValueError("Unexpected generated boundary.cu from the sparse-boundary build")
    return raw.decode()


def source(path):
    text=checked_boundary(path)
    attn=function(text,'extern "C" __global__ void bs_attention(')
    # Keep the deployed per-warp MMA body. Supply packed four-rank Q and a flat
    # local KV allocation. One z-plane is one causal query in the batch.
    start=attn.index("    __shared__ __align__(16)")
    attn='''extern "C" __global__ void mtp_dense_warps(const float* qb, const unsigned char* kv,
        float* out, int slots, const int4* bounds) {
    const int kvh=blockIdx.x, t=0, lane=threadIdx.x, g=lane>>2, t4=lane&3;
    const int row=blockIdx.z, warp=blockIdx.y%4, split=blockIdx.y/4;
    const int4 range=bounds[row*8+split];
    const int nit=range.x, tile0=range.y, tile1=range.z;
    constexpr int HPG=12, QD_KEYS=16, QD_SROW=HD+8;
    const unsigned char* kc=kv;
    const unsigned char* vc=kc+size_t(slots)*512;
    const float* ks=reinterpret_cast<const float*>(vc+size_t(slots)*512);
    const float* vs=ks+size_t(slots)*2;
    qb+=size_t(row)*(NQ+4)*HD;
    out+=(size_t(row)*gridDim.y+blockIdx.y)*NQ*(HD+2);
'''+attn[start:]
    if attn.count("key_row(it)")!=1:raise ValueError("Expected one sparse index lookup")
    attn=attn.replace("key_row(it)","it")
    mw=function(text,'extern "C" __global__ void bs_merge_warps(').replace("bs_merge_warps","mtp_dense_merge_warps")
    mw=mw.replace("    const float* p=", """    warps+=size_t(blockIdx.z)*gridDim.y*4*per;
    splits+=size_t(blockIdx.z)*gridDim.y*per;
    const float* p=""")
    ms=function(text,'extern "C" __global__ void bs_merge_splits(')
    ms=ms.replace("bs_merge_splits(const float* splits,float* out)","mtp_dense_merge_splits(const float* splits,float* out,int S)")
    # The boundary input is [split][head], while this input is [row][split][head].
    ms=ms.replace("const int S=8;", """constexpr int per=NQ*(HD+2);
    splits+=size_t(blockIdx.y)*S*per;
    out+=size_t(blockIdx.y)*per;""").replace("t = blockIdx.y","t = 0")
    helpers=text[text.index("__device__ __forceinline__ void mma16("):text.index('extern "C" __global__ void bs_attention(')]
    return text[:text.index("constexpr int HD=")]+"constexpr int HD=256, NQ=24, NKV=2;\n"+helpers+attn+"\n"+mw+"\n"+ms+"\n"


def cache_source(path, prepared_heads=False):
    text=checked_boundary(path)
    signature='extern "C" __global__ void bs_prep('
    prep=function(text,signature)
    # Retain the matched normalization, rotary and FP8 operations. The dense
    # score kernel accepts four planes with a common rank-local slot capacity.
    name="mtp_prefill_prepare" if prepared_heads else "mtp_cache_update"
    changes={
        "void bs_prep(":f"void {name}(",
        "int rank,int pos0)":"int rank,int pos0,int period,int first,int width,int slots)",
        "2048,rank*512,512};":"period,first,width};",
        "516*512":"slots*512",
        "ks+516*2":"ks+slots*2",
        "if (row < 0) return;":"if (row < 0 || row >= slots) return;",
    }
    if not prepared_heads:
        changes["    qb["]="    if (h < NQ) qb["
    for old,new in changes.items():
        if prep.count(old)!=(2 if old=="516*512" else 1):
            raise ValueError("Unexpected cache preparation source: "+old)
        prep=prep.replace(old,new)
    return text[:text.index(signature)]+prep+"\n"


def build(boundary, output, cache_update=False, prepared_heads=False, pack_query=False):
    if pack_query:
        stem="query_pack"
        kernel_source=boundary.read_text()
        kernels={"mtp_prefill_query_pack":([8,8,4],256)}
    elif cache_update or prepared_heads:
        stem,name=("prefill_prepare","mtp_prefill_prepare") if prepared_heads else ("cache","mtp_cache_update")
        kernels={name:([8,8,8,8,4,4,4,4,4,4],256)}
        kernel_source=cache_source(boundary,prepared_heads)
    else:
        stem,kernels="dense",KERNELS
        kernel_source=source(boundary)
    with TemporaryDirectory(dir=output.parent) as tmp:
        work=Path(tmp)/"kernels";work.mkdir()
        cu=work/(stem+".cu")
        cu.write_text(kernel_source)
        cubin=work/(stem+".sm_86.cubin")
        subprocess.run([TOOLS/"nvcc","-arch=sm_86","--use_fast_math","-O3","--cubin",cu.name,"-o",cubin],cwd=work,check=True)
        elf=subprocess.check_output([TOOLS/"cuobjdump","-elf",cubin],text=True)
        sections=subprocess.check_output(["objdump","-h",cubin],text=True)
        metadata={}
        launch=[]
        for name,(sizes,threads) in kernels.items():
            asm=subprocess.check_output([TOOLS/"cuobjdump","-sass","-fun",name,cubin],text=True)
            code=section_data(cubin,name)
            calls=[line for line in asm.splitlines() if re.search(r"\b(?:CALL|JCAL)\b",line)]
            for line in calls:
                target=re.search(r"\bCALL\.REL\.(?:NOINC|INC)\s+0x([a-fA-F0-9]+)\s*;",line)
                if not target or int(target[1],16) not in range(0,len(code),16):
                    raise ValueError(f"{name} calls beyond its own text section")
            if set(re.findall(r"c\[0x([0-9a-f]+)\]",asm))!={"0"} or re.search(r"\.rela?\.text\."+name+r"\s",sections):
                raise ValueError(f"{name} requires another constant bank or relocation")
            usage=subprocess.check_output([TOOLS/"cuobjdump","-res-usage","-fun",name,cubin],text=True)
            match=re.search(r"REG:(\d+) STACK:0 SHARED:(\d+) LOCAL:0 CONSTANT\[0\]:(\d+)",usage)
            if not match:raise ValueError(f"Unexpected launch resources for {name}")
            regs,shared,bank=map(int,match.groups())
            info=elf.split("\n.nv.info."+name+"\n",1)[1].split("\n.",1)[0]
            params=sorted(tuple(int(x,16) for x in row) for row in re.findall(
                r"Ordinal\s*:\s*0x(\w+)\s+Offset\s*:\s*0x(\w+)\s+Size\s*:\s*0x(\w+)",info))
            offsets=[];at=0
            for size in sizes:
                at=(at+size-1)//size*size
                offsets.append(at);at+=size
            if params!=list(zip(range(len(sizes)),offsets,sizes)) or bank!=0x160+at:
                raise ValueError(f"Unexpected constant bank ABI for {name}")
            if len(code)>49152 or shared>48*1024 or regs*threads>65536:
                raise ValueError(f"{name} exceeds the existing guest launch limits")
            launch.extend([f"%define {name.upper()}_REGS {regs}",
                           f"%define {name.upper()}_SHARED {shared}",
                           f"%define {name.upper()}_BYTES {len(code)}"])
            (work/(name+".sass")).write_bytes(code)
            metadata[name]=dict(sha256=hashlib.sha256(code).hexdigest(),code_bytes=len(code),
                                registers=regs,shared_bytes=shared,threads=threads,
                                cb0_offsets=[0x160+x for x in offsets],argument_bytes=sizes)
        (work/("mtp_"+stem+"_launch.inc")).write_text("\n".join(launch)+"\n")
        report=dict(generated_source_sha256=hashlib.sha256(cu.read_bytes()).hexdigest(),
                    **({} if pack_query else {"boundary_source_sha256":BOUNDARY}),cubin_sha256=hashlib.sha256(cubin.read_bytes()).hexdigest(),
                    kernels=metadata)
        (work/"manifest.json").write_text(json.dumps(report,indent=2)+"\n")
        if output.exists():raise FileExistsError(output)
        work.rename(output)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("boundary_source",type=Path)
    p.add_argument("output",type=Path)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--pack-query",action="store_true",help="Build the query exchange packer from prefill_query_pack.cu")
    mode.add_argument("--prefill-prepare",action="store_true",help="Build the prefill kernel that retains prepared Q/K/V and updates owner KV slots")
    mode.add_argument("--cache-update",action="store_true",help="Build the rank-local Q and persistent KV update kernel")
    a=p.parse_args()
    print(json.dumps(build(a.boundary_source,a.output.resolve(),a.cache_update,a.prefill_prepare,a.pack_query),indent=2))

"""Run the generated score merge bodies on the CPU and independently verify their row and split layout."""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from verify_mtp_cache import RECIPES
from verify_mtp_dense_scores import MAX_ROWS, MAX_SPLITS, tile_bounds
from build_projection_kernels import function

HOST = """
#include <cmath>
#include <cstddef>
using std::size_t;
constexpr int NQ=24,HD=256;
struct Index {int x,y,z;};
static Index blockIdx,threadIdx,gridDim;
#define __global__
#define __syncthreads() ((void)0)
#define __fmul_rn(a,b) ((a)*(b))
#define __expf(x) std::exp(x)
"""
WRAPPER = """
extern "C" void check_merge(int m,int s,const float* input,float* splits,float* output) {
    gridDim={24,s,m};
    for(int row=0;row<m;row++) for(int z=0;z<s;z++) for(int h=0;h<24;h++) {
        blockIdx={h,z,row};
        for(int d=0;d<256;d++){threadIdx={d,0,0};mtp_dense_merge_warps(input,s==1?output:splits);}
    }
    if(s==1) return;
    gridDim={24,m,1};
    for(int t=0;t<m;t++) for(int h=0;h<24;h++) {
        blockIdx={h,t,0};
        for(int d=0;d<256;d++){threadIdx={d,0,0};mtp_dense_merge_splits(splits,output,s);}
    }
}
"""


def coverage():
    checked = 0
    # Count ownership by absolute position, independently of the quotient/remainder in the packer.
    for period,start,width in ((2048,0,512),(2048,1024,512),(2048,1536,512),(12,3,4),(8,0,8)):
        owns=lambda i: start<=i%period<start+width
        for pos in (0,15,16,511,512,1023,1094,2047,2048):
            positions=[p for p in range(pos+MAX_ROWS) if owns(p)]
            for splits in range(1,MAX_SPLITS+1):
                for rows in range(1,MAX_ROWS+1):
                    raw=tile_bounds((period,start,width),pos,rows,splits,max(1,len(positions)))
                    for t in range(MAX_ROWS):
                        keys=sum(p<=pos+t for p in positions)
                        seen=[]
                        for split in range(MAX_SPLITS):
                            count,first,end,reserved=struct.unpack_from("<4i",raw,16*(8*t+split))
                            if split>=splits or t>=rows:
                                assert (count,first,end,reserved)==(-1,)*4
                                continue
                            assert count==keys and reserved==0
                            ntile=(keys+15)//16
                            assert first==split*ntile//splits and end==(split+1)*ntile//splits
                            for warp in range(4):
                                seen.extend(range(first+warp,end,4))
                        if t<rows:
                            assert sorted(seen)==list(range((keys+15)//16))
                    checked+=1
    for bad in (((4,3,2),0,1,1,1),((8,0,8),15,1,8,15),((4,0,1),0,1,9,1)):
        try:tile_bounds(*bad)
        except ValueError:pass
        else:raise AssertionError("Accepted invalid ownership or launch bounds")
    return checked


def check(kernels):
    raw=(kernels/"dense.cu").read_bytes()
    pin=json.loads((RECIPES/"mtp/full-score-kernels.json").read_bytes())
    if hashlib.sha256(raw).hexdigest()!=pin["generated_source_sha256"]:
        raise ValueError("Source differs from the validated dense kernel build")
    text=raw.decode()
    bodies=[function(text,'extern "C" __global__ void mtp_dense_merge_'+kind+"(") for kind in ("warps","splits")]
    max_error=0.;trials=0
    with TemporaryDirectory() as temp:
        root=Path(temp);(root/"merge.cpp").write_text(HOST+"\n".join(bodies)+WRAPPER)
        subprocess.run(["c++","-O2","-shared","-fPIC","-ffp-contract=off","merge.cpp","-o","merge.so"],cwd=root,check=True)
        fn=ct.CDLL(str(root/"merge.so")).check_merge
        fn.argtypes=[ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_void_p];fn.restype=None
        rng=np.random.default_rng(24086)
        for m in range(1,MAX_ROWS+1):
            for splits in range(1,MAX_SPLITS+1):
                src=rng.integers(-3,4,size=(m,splits,4,24,258),dtype=np.int16).astype(np.float32)
                maximum=src[...,256].copy()
                empty=rng.random(maximum.shape)<0.3
                empty[:,:,:,0]=True
                src[...,256]=np.where(empty,-np.inf,maximum)
                src[...,257]=np.where(empty,0,1+np.abs(src[...,257]))
                src[...,:256]*=(~empty)[...,None]
                # Compare to a direct FP64 reduction across all warp and split contributions.
                mx=np.max(src[...,256],axis=(1,2))
                delta=maximum.astype(np.float64)-np.where(np.isfinite(mx),mx,0)[:,None,None,:]
                scales=np.where(empty,0.,np.exp(delta))
                numerator=np.einsum("mswh,mswhd->mhd",scales,src[...,:256])
                mass=np.sum(scales*src[...,257],axis=(1,2))
                used=m*24*258
                tempbuf=np.full(used*splits+16,-12345,dtype=np.float32)
                result=np.full(used+16,-12345,dtype=np.float32)
                fn(m,splits,src.ctypes.data,tempbuf.ctypes.data,result.ctypes.data)
                out=result[:used].reshape(m,24,258)
                assert np.array_equal(out[...,256],mx)
                for actual,expected in ((out[...,:256],numerator),(out[...,257],mass)):
                    np.testing.assert_allclose(actual,expected,rtol=3e-6,atol=6e-6)
                    max_error=max(max_error,float(np.max(np.abs(actual-expected))))
                assert (result[used:]==-12345).all() and (tempbuf[used*splits:]==-12345).all()
                if splits==1:assert (tempbuf==-12345).all()
                trials+=1
    return dict(execution="CPU execution of the two generated merge bodies",
                bounds_cases=coverage(),merge_cases=trials,largest_absolute_error_vs_direct_fp64=max_error,
                sm86_numerical_replay="pending")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("kernels",type=Path)
    print(json.dumps(check(p.parse_args().kernels),indent=2))

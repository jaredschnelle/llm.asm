#include <cuda_fp8.h>
#include <cmath>
#include <cstdint>
#include <cstring>
// Host implementation of the published NVIDIA E4M3 conversion routine.
extern "C" void row(const float* prepared,unsigned char* out,int pos,int capacity) {
    for(int head=0;head<4;head++){
        const float* src=prepared+(24+head)*256;
        float peak=0;
        for(int j=0;j<256;j++) peak=std::fmax(peak,std::fabs(src[j]));
        float scale=peak==0?1.f:peak*(1.f/448.f);
        int kind=head/2,h=head%2;
        unsigned char* dst=out+kind*capacity*512+pos*512+256*h;
        std::memcpy(out+(2*512+kind*8)*capacity+8*pos+4*h,&scale,4);
        for(int j=0;j<256;j++) dst[j]=__nv_cvt_float_to_fp8(src[j]/scale,__NV_SATFINITE,__NV_E4M3);
    }
}

// Replay each stock projection row in sequence, including ring wraparound.
extern "C" void index_rows(const float* projected, int count, int start, float* ring) {
    for (int t = 0; t < count; ++t) {
        const float* key = projected + t * 640 + 512;
        float* slot = ring + ((start + t) % 32) * 128;
        for (int d = 0; d < 128; ++d)
            slot[d] = __bfloat162float(__float2bfloat16_rn(key[d]));
    }
}

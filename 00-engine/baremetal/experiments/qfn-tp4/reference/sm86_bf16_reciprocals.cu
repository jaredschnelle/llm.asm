// One-time SM86 calibration for the MUFU.RCP instruction used by Chevron's W8 loader.
#include <cuda_runtime.h>
#include <cstdio>
#include <stdexcept>
#include <vector>
#include <fstream>

__global__ void reciprocal_table(float* dst) {
    const int bits=blockIdx.x*blockDim.x+threadIdx.x;
    const float x=__uint_as_float(static_cast<unsigned>(bits)<<16);
    float inverse=0.f;
    if(bits>=0x0080 && bits<0x7f80) asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inverse) : "f"(x));
    dst[bits]=inverse;
}
void check(cudaError_t code) {
    if(code!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}
int main(int argc,char** argv) try {
    if(argc!=2) throw std::runtime_error("Usage: reciprocal_table OUTPUT");
    int dev; check(cudaDeviceGetByPCIBusId(&dev,"0000:81:00.0")); check(cudaSetDevice(dev));
    cudaDeviceProp info; check(cudaGetDeviceProperties(&info,dev));
    if(info.major!=8 || info.minor!=6) throw std::runtime_error("SM86 required");
    float* d; check(cudaMalloc(&d,32768*sizeof(float)));
    reciprocal_table<<<128,256>>>(d); check(cudaGetLastError());
    std::vector<float> table(32768); check(cudaMemcpy(table.data(),d,table.size()*sizeof(float),cudaMemcpyDeviceToHost));
    check(cudaFree(d));
    std::ofstream out(argv[1],std::ios::binary); out.exceptions(std::ios::badbit|std::ios::failbit);
    out.write(reinterpret_cast<const char*>(table.data()),table.size()*sizeof(float));
    out.close();
} catch(const std::exception& e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }

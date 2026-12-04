#include <vector_types.h>

// Six owner heads per GPU. Keep four fixed-stride slots so every peer can
// receive the same compact range at the same GPU virtual address.
extern "C" __global__ void pack_query_heads(const uint4* prepared, uint4* slots, int rank) {
    const int row = blockIdx.y;
    const int head = blockIdx.x;
    const int lane = threadIdx.x;
    slots[((rank*512 + row)*6 + head)*64 + lane] =
        prepared[(row*28 + rank*6 + head)*64 + lane];
}

extern "C" __global__ void gather_query_heads(const uint4* slots, uint4* prepared) {
    const int row = blockIdx.y;
    const int head = blockIdx.x;
    const int lane = threadIdx.x;
    prepared[(row*28 + head)*64 + lane] =
        slots[(((head/6)*512 + row)*6 + head%6)*64 + lane];
}

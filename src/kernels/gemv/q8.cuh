// The one definition of how 32 activations become a BlockQ8 (gemv.h), shared by quantize_q8 and every kernel that
// writes Q8 blocks as it produces its output, so they all give bitwise the same blocks.
#pragma once

#include <cuda_fp16.h>

#include "kernels/common.cuh"
#include "kernels/gemv/gemv.h"

namespace torch::kernels {

// Each lane supplies its value and the shared scale and sum to the selected output layout.
template <int kBlocks, int kFirst, int kN, class Store>
__device__ __forceinline__ void quantize_q8_values(const float (&v)[kN], int count, Store store) {
    static_assert(kFirst + kBlocks <= kN, "blocks past the values");
    const int lane = threadIdx.x % kWarp;
    float amax[kBlocks];
#pragma unroll
    for (int k = 0; k < kBlocks; ++k)
        amax[k] = fabsf(v[kFirst + k]);
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)  // warp_max
#pragma unroll
        for (int k = 0; k < kBlocks; ++k)
            amax[k] = fmaxf(amax[k], __shfl_xor_sync(0xffffffffu, amax[k], offset));
#pragma unroll
    for (int k = 0; k < kBlocks; ++k) {
        const float d = amax[k] / 127.0f;
        const int q = amax[k] == 0.0f ? 0 : static_cast<int>(roundf(v[kFirst + k] / d));
        const int sum = __reduce_add_sync(0xffffffffu, q);
        if (k < count)
            store(k, lane, static_cast<int8_t>(q), __half_as_ushort(__float2half_rn(d)), static_cast<int16_t>(sum));
    }
}

// Blocks out[k * stride] for k < count, called by all 32 lanes of a warp; lane l holds value l of block k in
// v[kFirst + k], k < kBlocks. The blocks' warp reductions are interleaved, so their latencies overlap.
template <int kBlocks, int kFirst = 0, int kN>
__device__ __forceinline__ void quantize_q8_blocks(const float (&v)[kN], BlockQ8* out, int stride,
                                                   int count = kBlocks) {
    quantize_q8_values<kBlocks, kFirst>(v, count, [&](int k, int lane, int8_t q, uint16_t d, int16_t sum) {
        out[k * stride].q[lane] = q;
        if (lane == 0) {
            out[k * stride].d = d;
            out[k * stride].sum = sum;
        }
    });
}

// Called by all 32 lanes of a warp; lane l holds value l of the block.
__device__ __forceinline__ void quantize_q8_block(float v, BlockQ8* out) {
    const float one[1] = {v};
    quantize_q8_blocks<1>(one, out, 0);
}

}  // namespace torch::kernels

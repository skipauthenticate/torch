#include <algorithm>

#include "kernels/common.cuh"
#include "kernels/sampling/argmax.h"

namespace torch::kernels {
namespace {

constexpr int kThreads = 256;

// True when (v, i) beats (best_v, best_i): a larger value, or the same value at a lower index. NaN never wins.
__device__ __forceinline__ bool better(float v, int i, float best_v, int best_i) {
    return v > best_v || (v == best_v && i < best_i);
}

__device__ void block_best(float& v, int& i) {
    __shared__ float values[kWarp];
    __shared__ int indices[kWarp];
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, offset);
        const int oi = __shfl_xor_sync(0xffffffffu, i, offset);
        if (better(ov, oi, v, i))
            v = ov, i = oi;
    }
    const int warp = threadIdx.x / kWarp, lane = threadIdx.x % kWarp;
    if (lane == 0)
        values[warp] = v, indices[warp] = i;
    __syncthreads();
    if (warp == 0) {
        v = lane < kThreads / kWarp ? values[lane] : -INFINITY;
        i = lane < kThreads / kWarp ? indices[lane] : INT32_MAX;
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, offset);
            const int oi = __shfl_xor_sync(0xffffffffu, i, offset);
            if (better(ov, oi, v, i))
                v = ov, i = oi;
        }
    }
}

__global__ void __launch_bounds__(kThreads) stripes(const float* x, int n, int stride, ArgmaxResult* scratch) {
    x += int64_t{blockIdx.y} * stride, scratch += blockIdx.y * kArgmaxBlocks;  // the window column
    float v = -INFINITY;
    int i = INT32_MAX;
    for (int j = blockIdx.x * kThreads + threadIdx.x; j < n; j += gridDim.x * kThreads) {
        if (better(x[j], j, v, i))
            v = x[j], i = j;
    }
    block_best(v, i);
    if (threadIdx.x == 0)
        scratch[blockIdx.x] = {i, v};
}

__global__ void __launch_bounds__(kThreads) final_pass(const ArgmaxResult* scratch, ArgmaxResult* out) {
    scratch += blockIdx.x * kArgmaxBlocks, out += blockIdx.x;  // the window column
    float v = -INFINITY;
    int i = INT32_MAX;
    if (threadIdx.x < kArgmaxBlocks)
        v = scratch[threadIdx.x].value, i = scratch[threadIdx.x].index;
    block_best(v, i);
    if (threadIdx.x == 0)
        *out = {i, v};
}

__global__ void __launch_bounds__(kThreads) prob_kernel(const float* x, int n, const ArgmaxResult* best, float* prob) {
    const float peak = best->value;
    float sum = 0;
    for (int j = threadIdx.x; j < n; j += kThreads)
        sum += expf(x[j] - peak);
    sum = block_sum(sum);
    if (threadIdx.x == 0)
        *prob = 1.0f / (best->index >= n ? sum + 1.0f : sum);
}

__global__ void __launch_bounds__(kThreads) disallow_kernel(float* x, int n, const uint32_t* allowed) {
    const int i = blockIdx.x * kThreads + threadIdx.x;
    if (i < n && !(allowed[i / 32] >> (i % 32) & 1u))
        x[i] = -INFINITY;
}

// logits[i] = tanhf((logits[i] * scale) * inv_cap) * cap, the reference's order of roundings.
__global__ void softcap_kernel(float* logits, int64_t n, float scale, float inv_cap, float cap) {
    for (int64_t i = int64_t{blockIdx.x} * kThreads + threadIdx.x; i < n; i += int64_t{gridDim.x} * kThreads)
        logits[i] = tanhf(logits[i] * scale * inv_cap) * cap;
}

}  // namespace

void disallow(float* x, int n, const uint32_t* allowed, cudaStream_t stream) {
    disallow_kernel<<<(n + kThreads - 1) / kThreads, kThreads, 0, stream>>>(x, n, allowed);
}

void logit_softcap(float* logits, int64_t n, float scale, float cap, cudaStream_t stream) {
    const int64_t blocks = std::min<int64_t>((n + kThreads - 1) / kThreads, 1024);
    softcap_kernel<<<static_cast<int>(blocks), kThreads, 0, stream>>>(logits, n, scale, 1.0f / cap, cap);
}

void argmax_prob(const float* x, int n, const ArgmaxResult* best, float* prob, cudaStream_t stream) {
    prob_kernel<<<1, kThreads, 0, stream>>>(x, n, best, prob);
}

void argmax(const float* x, int n, ArgmaxResult* scratch, ArgmaxResult* out, cudaStream_t stream, int columns,
            int stride) {
    stripes<<<dim3(kArgmaxBlocks, columns), kThreads, 0, stream>>>(x, n, stride > 0 ? stride : n, scratch);
    final_pass<<<columns, kThreads, 0, stream>>>(scratch, out);
}

}  // namespace torch::kernels

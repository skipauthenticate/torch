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

__global__ void __launch_bounds__(kThreads) add_bias_kernel(float* x, const int32_t* ids, const float* values, int n) {
    const int j = blockIdx.x * kThreads + threadIdx.x;
    if (j < n)
        x[ids[j]] += values[j];
}

// logits[i] = tanhf((logits[i] * scale) * inv_cap) * cap, the reference's order of roundings.
__global__ void softcap_kernel(float* logits, int64_t n, float scale, float inv_cap, float cap) {
    for (int64_t i = int64_t{blockIdx.x} * kThreads + threadIdx.x; i < n; i += int64_t{gridDim.x} * kThreads)
        logits[i] = tanhf(logits[i] * scale * inv_cap) * cap;
}

// One column's log-softmax: its max, the sum of exp(x - max), then each thread's k best of its stripe, merged.
__global__ void __launch_bounds__(kThreads)
    logprob_kernel(const float* x, int n, int stride, const int32_t* tokens, int k, LogprobResult* out) {
    __shared__ float best_v[kMaxLogprobTop][kThreads];
    __shared__ int best_i[kMaxLogprobTop][kThreads];
    __shared__ ArgmaxResult winner;
    x += int64_t{blockIdx.x} * stride, out += blockIdx.x;
    float peak = -INFINITY;
    for (int j = threadIdx.x; j < n; j += kThreads)
        peak = fmaxf(peak, x[j]);
    peak = block_max(peak);
    float sum = 0;
    for (int j = threadIdx.x; j < n; j += kThreads)
        sum += expf(x[j] - peak);
    const float lse = peak + logf(block_sum(sum));
    if (threadIdx.x == 0) {
        const int t = tokens ? tokens[blockIdx.x] : -1;
        out->lse = lse;
        out->token = t >= 0 && t < n ? x[t] - lse : NAN;
    }
    if (k <= 0)
        return;
    float v[kMaxLogprobTop];
    int ix[kMaxLogprobTop];
    for (int r = 0; r < k; ++r)
        v[r] = -INFINITY, ix[r] = INT32_MAX;
    for (int j = threadIdx.x; j < n; j += kThreads) {  // j ascends: a tie never displaces the earlier index
        if (!(x[j] > v[k - 1]))
            continue;
        int r = k - 1;
        for (; r > 0 && x[j] > v[r - 1]; --r)
            v[r] = v[r - 1], ix[r] = ix[r - 1];
        v[r] = x[j], ix[r] = j;
    }
    for (int r = 0; r < k; ++r)
        best_v[r][threadIdx.x] = v[r], best_i[r][threadIdx.x] = ix[r];
    int head = 0;
    for (int r = 0; r < k; ++r) {
        float cv = head < k ? best_v[head][threadIdx.x] : -INFINITY;
        int ci = head < k ? best_i[head][threadIdx.x] : INT32_MAX;
        const int mine = ci;
        __syncthreads();  // block_best's shared values from the round before
        block_best(cv, ci);
        if (threadIdx.x == 0)
            winner = {ci, cv};
        __syncthreads();
        head += mine == winner.index;
        if (threadIdx.x == 0)
            out->top[r] = {winner.index, winner.value - lse};
    }
}

}  // namespace

void logprobs(const float* x, int n, int stride, int columns, const int32_t* tokens, int k, LogprobResult* out,
              cudaStream_t stream) {
    logprob_kernel<<<columns, kThreads, 0, stream>>>(x, n, stride, tokens, std::min(k, kMaxLogprobTop), out);
}

void disallow(float* x, int n, const uint32_t* allowed, cudaStream_t stream) {
    disallow_kernel<<<(n + kThreads - 1) / kThreads, kThreads, 0, stream>>>(x, n, allowed);
}

void add_bias(float* x, const int32_t* ids, const float* values, int n, cudaStream_t stream) {
    if (n > 0)
        add_bias_kernel<<<(n + kThreads - 1) / kThreads, kThreads, 0, stream>>>(x, ids, values, n);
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

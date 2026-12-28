#include "kernels/common.cuh"
#include "kernels/gemv/q8.cuh"
#include "kernels/norm/norm.h"

namespace torch::kernels {
namespace {

constexpr int kThreads = 256;

// One block per group. kL2 selects the L2 variant, which has no weight or gate. With q8 (n <= kThreads, n % 32 == 0)
// thread t holds element t, and each warp also writes its 32 outputs as a Q8 block.
template <bool kL2>
__global__ void __launch_bounds__(kThreads)
    norm_kernel(const float* x, int64_t x_stride, const float* w, int64_t w_stride, const float* gate,
                int64_t gate_stride, float* out, int64_t out_stride, int n, float eps, BlockQ8* q8 = nullptr) {
    const int g = blockIdx.x;
    // Window column blockIdx.y: its groups follow the previous column's (each column's tensor is groups x stride).
    const int64_t column_groups = int64_t{blockIdx.y} * gridDim.x;
    x += (column_groups + g) * x_stride;
    out += (column_groups + g) * out_stride;
    if (gate != nullptr)
        gate += column_groups * gate_stride;
    if (q8 != nullptr)
        q8 += column_groups * (n / 32);
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += kThreads)
        sum += x[i] * x[i];
    sum = block_sum(sum);
    const float scale = kL2 ? rsqrtf(sum / static_cast<float>(n) + eps / static_cast<float>(n))
                            : rsqrtf(sum / static_cast<float>(n) + eps);
    if constexpr (kL2) {
        const float unit = 1.0f / sqrtf(static_cast<float>(n));
        for (int i = threadIdx.x; i < n; i += kThreads)
            out[i] = (x[i] * scale) * unit;
    } else {
        if (w != nullptr)
            w += g * w_stride;
        if (gate != nullptr)
            gate += g * gate_stride;
        // each thread reads and writes only its own elements, so out == x is safe
        float last = 0.0f;
        for (int i = threadIdx.x; i < n; i += kThreads) {
            float v = x[i] * scale;
            if (w != nullptr)
                v = v * w[i];
            if (gate != nullptr)
                v = v * sigmoid(gate[i]);
            out[i] = v;
            last = v;
        }
        if (q8 != nullptr && static_cast<int>(threadIdx.x) < n)  // whole warps
            quantize_q8_block(last, q8 + int64_t{g} * (n / 32) + threadIdx.x / kWarp);
    }
}

// One block per vector: res += (x * scale) * w, then next = (res * scale') * next_w, with norm_kernel's sums and
// roundings, so each is bitwise rms_norm (and the add) run on its own.
__global__ void __launch_bounds__(kThreads) add_norm_kernel(float* res, const float* x, const float* w, float eps,
                                                            const float* next_w, float next_eps, float* next, int n) {
    const int64_t at = int64_t{blockIdx.x} * n;
    res += at, x += at, next += at;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += kThreads)
        sum += x[i] * x[i];
    sum = block_sum(sum);
    const float scale = rsqrtf(sum / static_cast<float>(n) + eps);
    float total = 0.0f;
    for (int i = threadIdx.x; i < n; i += kThreads) {  // each thread reads back only its own elements
        float v = x[i] * scale;
        v = v * w[i];
        const float r = __fadd_rn(res[i], v);  // not fused with the product above: a plain add after the norm
        res[i] = r;
        total += r * r;
    }
    total = block_sum(total);
    const float next_scale = rsqrtf(total / static_cast<float>(n) + next_eps);
    for (int i = threadIdx.x; i < n; i += kThreads) {
        float v = res[i] * next_scale;
        v = v * next_w[i];
        next[i] = v;
    }
}

// rms_norm_q8 for groups of 128 (DeltaNet's heads): a warp a group, 8 a block, lane l holding elements l, 32 + l, 64 +
// l and 96 + l. norm_kernel's block of 256 threads sums each warp's squares with warp_sum, then the 8 warps' sums (the
// last 4 zero) with warp_sum again, which is (p0 + p2) + (p1 + p3): the same sums here, in that order, so the outputs
// are bitwise norm_kernel's. A block a group left half its threads idle (measured 2026-12-28, Qwen4's 32 heads at 4,096
// columns: 3.77 -> 1.34 ms).
__global__ void __launch_bounds__(256)
    norm128_q8_kernel(const float* x, int64_t x_stride, const float* w, int64_t w_stride, const float* gate,
                      int64_t gate_stride, float* out, int64_t out_stride, BlockQ8* q8, int groups, int total,
                      float eps) {
    const int gi = static_cast<int>(blockIdx.x) * 8 + static_cast<int>(threadIdx.x) / kWarp;
    if (gi >= total)
        return;
    const int lane = static_cast<int>(threadIdx.x) % kWarp, g = gi % groups;
    x += int64_t{gi} * x_stride;
    out += int64_t{gi} * out_stride;
    float v[4], p[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        v[k] = x[32 * k + lane];
        float sum = 0.0f;
        sum += v[k] * v[k];
        p[k] = warp_sum(sum);
    }
    const float scale = rsqrtf(((p[0] + p[2]) + (p[1] + p[3])) / 128.0f + eps);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = 32 * k + lane;
        float o = v[k] * scale;
        if (w != nullptr)
            o = o * w[g * w_stride + i];
        if (gate != nullptr)
            o = o * sigmoid(gate[gi * gate_stride + i]);
        out[i] = o;
        v[k] = o;
    }
    quantize_q8_blocks<4>(v, q8 + int64_t{gi} * 4, 1);
}

}  // namespace

void add_rms_norm(float* res, const float* x, const float* w, float eps, const float* next_w, float next_eps,
                  float* next, int n, int columns, cudaStream_t stream) {
    add_norm_kernel<<<columns, kThreads, 0, stream>>>(res, x, w, eps, next_w, next_eps, next, n);
}

void rms_norm(const float* x, int64_t x_stride, const float* w, int64_t w_stride, const float* gate,
              int64_t gate_stride, float* out, int64_t out_stride, int n, int groups, float eps, cudaStream_t stream,
              int columns) {
    norm_kernel<false><<<dim3(groups, columns), kThreads, 0, stream>>>(x, x_stride, w, w_stride, gate, gate_stride, out,
                                                                       out_stride, n, eps);
}

void rms_norm_q8(const float* x, int64_t x_stride, const float* w, int64_t w_stride, const float* gate,
                 int64_t gate_stride, float* out, int64_t out_stride, BlockQ8* q8, int n, int groups, float eps,
                 cudaStream_t stream, int columns) {
    if (n == 128) {
        const int total = groups * columns;
        norm128_q8_kernel<<<(total + 7) / 8, kThreads, 0, stream>>>(x, x_stride, w, w_stride, gate, gate_stride, out,
                                                                    out_stride, q8, groups, total, eps);
        return;
    }
    norm_kernel<false><<<dim3(groups, columns), kThreads, 0, stream>>>(x, x_stride, w, w_stride, gate, gate_stride, out,
                                                                       out_stride, n, eps, q8);
}

void l2_norm(const float* x, int64_t x_stride, float* out, int64_t out_stride, int n, int groups, float eps,
             cudaStream_t stream, int columns) {
    norm_kernel<true>
        <<<dim3(groups, columns), kThreads, 0, stream>>>(x, x_stride, nullptr, 0, nullptr, 0, out, out_stride, n, eps);
}

}  // namespace torch::kernels

#include "kernels/common.cuh"
#include "kernels/gemv/q8.cuh"
#include "kernels/hc/hc.h"

namespace torch::kernels {
namespace {

constexpr int kThreads = 256;

// Every kernel here takes a window's columns in blockIdx.y; a column's pointers are offset by its column-major size
// (common layout of kernels/hc/hc.h), and its threads do exactly what a one-column launch does.

__global__ void silu_scale_kernel(float* x, int n, float scale) {
    x += int64_t{blockIdx.y} * n;
    const int i = blockIdx.x * kThreads + threadIdx.x;
    if (i < n)
        x[i] = silu(x[i] * scale);
}

// A warp covers 32 consecutive values (n % 32 == 0), which it quantizes as one Q8 block.
__global__ void hc_collapse_kernel(const float* xn, const float* gate, float* mixed, BlockQ8* q8, int n, int hc) {
    const int64_t t = blockIdx.y;
    xn += t * hc * n, gate += t * hc * n, mixed += t * n, q8 += t * (n / 32);
    const int e = blockIdx.x * kThreads + threadIdx.x;
    if (e >= n)
        return;  // whole warps
    float acc = 0.0f;
    for (int s = 0; s < hc; ++s)
        acc += xn[int64_t{s} * n + e] * sigmoid(gate[int64_t{s} * n + e]);
    const float m = acc * (1.0f / static_cast<float>(hc));
    mixed[e] = m;
    quantize_q8_block(m, q8 + e / 32);
}

__global__ void hc_combine_kernel(float* res, const float* out, const float* inject, int n, int hc) {
    const int64_t t = blockIdx.y;
    res += t * hc * n, out += t * n, inject += t * hc;
    const int e = blockIdx.x * kThreads + threadIdx.x;
    if (e >= n)
        return;
    const float o = out[e];
    for (int s = 0; s < hc; ++s)
        res[int64_t{s} * n + e] += o * (2.0f * sigmoid(inject[s] * (1.0f / static_cast<float>(hc))));
}

// rms_norm's block size (norm.cu): the same thread owns the same elements and the sum of squares is reduced in the
// same order, so the results are bitwise those of hc_combine followed by rms_norm.
constexpr int kNormThreads = 256;

constexpr int kMaxPerThread = 16;  // n <= 4,096

// One block per stream (blockIdx.x) and column (blockIdx.y), kPer values a thread (8 up to n = 2,048, else 16). A
// thread loads all its elements and their weights before it sums them, in the same order, so its loads are in flight
// together instead of one after another (behind the xn stores each weight load would wait a round trip: 7.7 against
// 3.4 us at one column). With q8, warp w's values j are xn's block (base + 256 j) / 32 + w, quantized 8 at a time.
template <int kPer>
__global__ void __launch_bounds__(kNormThreads)
    hc_combine_norm_kernel(float* res, const float* out, const float* inject, const float* w, float* xn, int n, int hc,
                           float eps, BlockQ8* q8, float* scales) {
    const int64_t t = blockIdx.y;
    res += t * hc * n, xn += t * hc * n, out += t * n, inject += t * hc;
    const int64_t base = int64_t{blockIdx.x} * n;  // the stream, in the column and in the weight
    const float g = 2.0f * sigmoid(inject[blockIdx.x] * (1.0f / static_cast<float>(hc)));
    float v[kPer], wv[kPer];
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        const int i = threadIdx.x + j * kNormThreads;
        if (i < n) {
            v[j] = res[base + i] + out[i] * g;
            wv[j] = w[base + i];
        }
    }
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        const int i = threadIdx.x + j * kNormThreads;
        if (i < n) {
            res[base + i] = v[j];
            sum += v[j] * v[j];
        }
    }
    sum = block_sum(sum);
    const float scale = rsqrtf(sum / static_cast<float>(n) + eps);
    float y[kPer] = {};
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        const int i = threadIdx.x + j * kNormThreads;
        if (i < n) {
            y[j] = v[j] * scale * wv[j];
            if (scales == nullptr)
                xn[base + i] = y[j];
        }
    }
    if (scales != nullptr && threadIdx.x == 0)
        scales[t * hc + blockIdx.x] = scale;
    if (q8 != nullptr) {  // whole warps (n % 32 == 0): this warp's values j < its count
        const int first = static_cast<int>(threadIdx.x) / kWarp * kWarp;
        const int count = (n - first + kNormThreads - 1) / kNormThreads;
        BlockQ8* const out = q8 + (t * hc * n + base + first) / 32;
        constexpr int kStride = kNormThreads / kWarp;
        quantize_q8_blocks<8>(y, out, kStride, count);
        if constexpr (kPer > 8)
            if (count > 8)
                quantize_q8_blocks<8, 8>(y, out + 8 * kStride, kStride, count - 8);
    }
}

__global__ void hc_broadcast_kernel(const float* x, float* res, int n, int hc) {
    const int64_t t = blockIdx.y;
    x += t * n, res += t * hc * n;
    const int e = blockIdx.x * kThreads + threadIdx.x;
    if (e >= n)
        return;
    for (int s = 0; s < hc; ++s)
        res[int64_t{s} * n + e] = x[e];
}

}  // namespace

void silu_scale(float* x, int n, float scale, cudaStream_t stream, int columns) {
    silu_scale_kernel<<<dim3(blocks_for(n, kThreads), columns), kThreads, 0, stream>>>(x, n, scale);
}

void hc_collapse(const float* xn, const float* gate, float* mixed, BlockQ8* q8, int n, int hc, cudaStream_t stream,
                 int columns) {
    hc_collapse_kernel<<<dim3(blocks_for(n, kThreads), columns), kThreads, 0, stream>>>(xn, gate, mixed, q8, n, hc);
}

void hc_combine_norm(float* res, const float* out, const float* inject, const float* w, float* xn, int n, int hc,
                     float eps, cudaStream_t stream, int columns, BlockQ8* q8, float* scales) {
    const auto kernel = n <= 8 * kNormThreads ? hc_combine_norm_kernel<8> : hc_combine_norm_kernel<kMaxPerThread>;
    kernel<<<dim3(hc, columns), kNormThreads, 0, stream>>>(res, out, inject, w, xn, n, hc, eps, q8, scales);
}

void hc_combine(float* res, const float* out, const float* inject, int n, int hc, cudaStream_t stream, int columns) {
    hc_combine_kernel<<<dim3(blocks_for(n, kThreads), columns), kThreads, 0, stream>>>(res, out, inject, n, hc);
}

void hc_broadcast(const float* x, float* res, int n, int hc, cudaStream_t stream, int columns) {
    hc_broadcast_kernel<<<dim3(blocks_for(n, kThreads), columns), kThreads, 0, stream>>>(x, res, n, hc);
}

}  // namespace torch::kernels

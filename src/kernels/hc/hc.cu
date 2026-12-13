#include <type_traits>

#include "kernels/common.cuh"
#include "kernels/gemm/gemm.h"
#include "kernels/gemv/q8.cuh"
#include "kernels/hc/hc.h"

namespace torch::kernels {
namespace {

constexpr int kThreads = 256;

__global__ void expand_initial_kernel(const float* embedding, const int32_t* index, const float* packed, int distinct,
                                      float* full, float* residual, float* qkv, float* z, float* beta, float* alpha,
                                      float* inject) {
    const int64_t t = blockIdx.y, u = index[t];
    const int j = blockIdx.x * kThreads + threadIdx.x;
    if (j < 8192) {
        const float x = embedding[u * 2048 + j % 2048];
        residual[t * 8192 + j] = x;
        if (j < 2048)
            full[t * 2048 + j] = x;
        qkv[t * 8192 + j] = packed[u * 8192 + j];
        if (j < 4096)
            z[t * 4096 + j] = packed[int64_t{distinct} * 8192 + u * 4096 + j];
        if (j < 32) {
            beta[t * 32 + j] = packed[int64_t{distinct} * 12288 + u * 32 + j];
            alpha[t * 32 + j] = packed[int64_t{distinct} * 12320 + u * 32 + j];
        }
        if (j < 4)
            inject[t * 4 + j] = packed[int64_t{distinct} * 12352 + u * 4 + j];
    }
}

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
template <int kPer, class Output>
__global__ void __launch_bounds__(kNormThreads)
    hc_combine_norm_kernel(float* res, const float* out, const float* inject, const float* w, float* xn, int n, int hc,
                           float eps, Output q8, float* scales) {
    constexpr bool packed = std::is_same_v<Output, Q8Columns>;
    if constexpr (packed) {
        n = 2048;
        hc = 4;
    }
    const int64_t t = blockIdx.y;
    res += t * hc * n, out += t * n, inject += t * hc;
    if constexpr (!packed)
        xn += t * hc * n;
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
            if (!packed && scales == nullptr)
                xn[base + i] = y[j];
        }
    }
    if (scales != nullptr && threadIdx.x == 0)
        scales[t * hc + blockIdx.x] = scale;
    if constexpr (packed) {
        // q8_to_columns interleaves the low and high four words of each quantized block.
        const int warp = threadIdx.x / kWarp;
        quantize_q8_values<8, 0>(y, 8, [&](int j, int lane, int8_t q, uint16_t d, int16_t sum) {
            const int64_t unit = base / kWarp + warp + j * (kNormThreads / kWarp);
            const int64_t at = unit * q8.stride + t;
            const int word = lane / 4;
            q8.q[at * 32 + 4 * (word < 4 ? 2 * word : 2 * word - 7) + lane % 4] = static_cast<uint8_t>(q);
            if (lane == 0) {
                q8.d[at] = f16_to_f32(d);
                q8.sum[at] = sum;
            }
        });
    } else if (q8 != nullptr) {  // whole warps (n % 32 == 0): this warp's values j < its count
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

void hc_combine_norm_columns(float* res, const float* out, const float* inject, const float* w, float eps,
                             const Q8Columns& columns, float* scales, cudaStream_t stream) {
    hc_combine_norm_kernel<8, Q8Columns><<<dim3(4, columns.columns), kNormThreads, 0, stream>>>(
        res, out, inject, w, nullptr, 2048, 4, eps, columns, scales);
}

void hc_combine_norm(float* res, const float* out, const float* inject, const float* w, float* xn, int n, int hc,
                     float eps, cudaStream_t stream, int columns, BlockQ8* q8, float* scales) {
    const auto kernel =
        n <= 8 * kNormThreads ? hc_combine_norm_kernel<8, BlockQ8*> : hc_combine_norm_kernel<kMaxPerThread, BlockQ8*>;
    kernel<<<dim3(hc, columns), kNormThreads, 0, stream>>>(res, out, inject, w, xn, n, hc, eps, q8, scales);
}

void hc_combine(float* res, const float* out, const float* inject, int n, int hc, cudaStream_t stream, int columns) {
    hc_combine_kernel<<<dim3(blocks_for(n, kThreads), columns), kThreads, 0, stream>>>(res, out, inject, n, hc);
}

void hc_broadcast(const float* x, float* res, int n, int hc, cudaStream_t stream, int columns) {
    hc_broadcast_kernel<<<dim3(blocks_for(n, kThreads), columns), kThreads, 0, stream>>>(x, res, n, hc);
}

void expand_initial(const float* embedding, const int32_t* index, const float* packed, int distinct, int columns,
                    float* full, float* residual, float* qkv, float* z, float* beta, float* alpha, float* inject,
                    cudaStream_t stream) {
    expand_initial_kernel<<<dim3(8192 / kThreads, columns), kThreads, 0, stream>>>(
        embedding, index, packed, distinct, full, residual, qkv, z, beta, alpha, inject);
}

}  // namespace torch::kernels

#include <cuda_fp16.h>

#include <cmath>

#include "kernels/common.cuh"
#include "kernels/vision/vision.h"

namespace torch::kernels {
namespace {

constexpr int kThreads = 256;

__global__ void __launch_bounds__(kThreads) patches_kernel(const uint8_t* rgb, int width, int cols, float* out) {
    const int p = static_cast<int>(blockIdx.x), t = static_cast<int>(threadIdx.x);
    const int y = patch_row(p, cols) * kVisionPatch + t / kVisionPatch;
    const int x = patch_col(p, cols) * kVisionPatch + t % kVisionPatch;
    const uint8_t* pixel = rgb + (int64_t{y} * width + x) * 3;
    for (int c = 0; c < 3; ++c) {
        const float v = static_cast<float>(pixel[c]) * (1.0f / 255.0f);
        out[int64_t{p} * kVisionPatchValues + c * kVisionPatch * kVisionPatch + t] = (v - 0.5f) / 0.5f;
    }
}

// 64 x 64 outputs a block, 4 x 4 a thread, K 16 at a time through shared memory.
constexpr int kTile = 64, kTileK = 16;

__global__ void __launch_bounds__(kThreads)
    linear_f32_kernel(const float* a, int rows_a, const float* b, int m, int k_len, const float* bias, float* y) {
    __shared__ float as[kTileK][kTile + 4], bs[kTileK][kTile + 4];
    const int n0 = static_cast<int>(blockIdx.y) * kTile, j0 = static_cast<int>(blockIdx.x) * kTile;
    const int t = static_cast<int>(threadIdx.x), ty = t / 16, tx = t % 16;
    float acc[4][4] = {};
    for (int k0 = 0; k0 < k_len; k0 += kTileK) {
        for (int i = t; i < kTile * kTileK; i += kThreads) {
            const int r = i / kTileK, k = i % kTileK;
            const bool in_k = k0 + k < k_len;
            as[k][r] = n0 + r < rows_a && in_k ? a[int64_t{n0 + r} * k_len + k0 + k] : 0.0f;
            bs[k][r] = j0 + r < m && in_k ? b[int64_t{j0 + r} * k_len + k0 + k] : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < kTileK; ++k) {
            float av[4], bv[4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
                av[i] = as[k][ty * 4 + i], bv[i] = bs[k][tx * 4 + i];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] = fmaf(av[i], bv[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + ty * 4 + i, col = j0 + tx * 4 + j;
            if (n < rows_a && col < m)
                y[int64_t{n} * m + col] = acc[i][j] + bias[col];
        }
}

// The taps and weights of one axis: vision_utils' bilinear interpolation with aligned corners and border padding.
__device__ __forceinline__ void axis_taps(int index, int size, int side, int& t0, int& t1, float& w0, float& w1) {
    const float src = static_cast<float>(index) * static_cast<float>(side - 1) / static_cast<float>(max(size - 1, 1));
    const float f = floorf(src);
    t0 = min(max(static_cast<int>(f), 0), side - 1);
    t1 = min(max(static_cast<int>(f) + 1, 0), side - 1);
    w0 = fmaxf(1.0f - fabsf(src - f), 0.0f);
    w1 = fmaxf(1.0f - fabsf(src - f - 1.0f), 0.0f);
}

__global__ void __launch_bounds__(kThreads)
    positions_kernel(float* x, const float* table, int side, int rows, int cols, int dim) {
    const int p = static_cast<int>(blockIdx.x);
    int h0, h1, w0, w1;
    float a0, a1, b0, b1;
    axis_taps(patch_row(p, cols), rows, side, h0, h1, a0, a1);
    axis_taps(patch_col(p, cols), cols, side, w0, w1, b0, b1);
    const float* r00 = table + int64_t{h0 * side + w0} * dim;
    const float* r01 = table + int64_t{h0 * side + w1} * dim;
    const float* r10 = table + int64_t{h1 * side + w0} * dim;
    const float* r11 = table + int64_t{h1 * side + w1} * dim;
    const float c00 = a0 * b0, c01 = a0 * b1, c10 = a1 * b0, c11 = a1 * b1;
    for (int d = static_cast<int>(threadIdx.x); d < dim; d += kThreads) {
        float v = r00[d] * c00;
        v += r01[d] * c01;
        v += r10[d] * c10;
        v += r11[d] * c11;
        x[int64_t{p} * dim + d] += v;
    }
}

__global__ void __launch_bounds__(kThreads)
    layer_norm_kernel(const float* x, const float* w, const float* b, float* y, int n, float eps) {
    const float* xr = x + int64_t{blockIdx.x} * n;
    float* yr = y + int64_t{blockIdx.x} * n;
    float s = 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < n; i += kThreads)
        s += xr[i];
    const float mean = block_sum(s) / static_cast<float>(n);
    float v = 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < n; i += kThreads) {
        const float d = xr[i] - mean;
        v += d * d;
    }
    const float scale = rsqrtf(block_sum(v) / static_cast<float>(n) + eps);
    for (int i = static_cast<int>(threadIdx.x); i < n; i += kThreads)
        yr[i] = (xr[i] - mean) * scale * w[i] + b[i];
}

__global__ void __launch_bounds__(kThreads)
    bias_act_kernel(float* y, const float* bias, int rows, int64_t n, VisionAct act, const float* residual) {
    const int64_t i = int64_t{blockIdx.x} * kThreads + threadIdx.x;
    if (i >= n)
        return;
    float v = y[i] + bias[i % rows];
    if (act == VisionAct::gelu_tanh)  // PyTorch's gelu(approximate="tanh")
        v = 0.5f * v * (1.0f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
    else if (act == VisionAct::gelu_erf)
        v = 0.5f * v * (1.0f + erff(v * 0.7071067811865476f));
    if (residual)
        v += residual[i];
    y[i] = v;
}

// Block (patch, head), thread d < 72.
__global__ void rope_split_kernel(const float* qkv, uint16_t* q16, uint16_t* k16, uint16_t* v16, int rows_pad, int cols,
                                  int heads, float base) {
    const int p = static_cast<int>(blockIdx.x), h = static_cast<int>(blockIdx.y), d = static_cast<int>(threadIdx.x);
    constexpr int kHalf = kVisionHeadDim / 2, kAxis = kHalf / 2;  // 36 pairs: 18 by row, then 18 by column
    const float* q = qkv + int64_t{p} * 3 * heads * kVisionHeadDim + h * kVisionHeadDim;
    const float* k = q + heads * kVisionHeadDim;
    const float* v = k + heads * kVisionHeadDim;
    const int i = d % kHalf;
    const int position = i < kAxis ? patch_row(p, cols) : patch_col(p, cols);
    const float inv_freq = 1.0f / powf(base, static_cast<float>(2 * (i % kAxis)) / static_cast<float>(kHalf));
    const float theta = static_cast<float>(position) * inv_freq;
    const float c = cosf(theta), s = sinf(theta);
    float qo, ko;
    if (d < kHalf) {
        qo = q[d] * c - q[d + kHalf] * s;
        ko = k[d] * c - k[d + kHalf] * s;
    } else {
        qo = q[d] * c + q[d - kHalf] * s;
        ko = k[d] * c + k[d - kHalf] * s;
    }
    const int64_t row = int64_t{h} * rows_pad + p;
    q16[row * kVisionHeadPad + d] = __half_as_ushort(__float2half_rn(qo));
    k16[row * kVisionHeadPad + d] = __half_as_ushort(__float2half_rn(ko));
    v16[row * kVisionHeadDim + d] = __half_as_ushort(__float2half_rn(v[d]));
}

__device__ __forceinline__ void mma_f16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ unsigned smem(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem(p)));
}

__device__ __forceinline__ void ldsm_x4_trans(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem(p)));
}

__device__ __forceinline__ void ldsm_x2_trans(uint32_t (&r)[2], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(smem(p)));
}

__device__ __forceinline__ uint32_t pack_f16(float a, float b) {
    const __half2 v = __floats2half2_rn(a, b);  // a in the low half
    return *reinterpret_cast<const uint32_t*>(&v);
}

// 64 query rows a block (16 a warp), keys 64 at a time. Shared rows of 88 halves (Q, K) and 72 (V) keep ldmatrix's
// eight row addresses in distinct banks.
constexpr int kKeys = 64, kQkStride = 88, kVStride = kVisionHeadDim;
constexpr int kQkChunks = kVisionHeadPad / 8, kVChunks = kVisionHeadDim / 8;  // 16-byte pieces of a row

__global__ void __launch_bounds__(128)
    attention_vision_kernel(const uint16_t* q16, const uint16_t* k16, const uint16_t* v16, float* out, int patches,
                            int rows_pad, int heads, float scale) {
    __shared__ __align__(16) uint16_t qs[kVisionRows][kQkStride];
    __shared__ __align__(16) uint16_t ks[kKeys][kQkStride];
    __shared__ __align__(16) uint16_t vs[kKeys][kVStride];
    const int h = static_cast<int>(blockIdx.y), q0 = static_cast<int>(blockIdx.x) * kVisionRows;
    const int t = static_cast<int>(threadIdx.x), warp = t / 32, lane = t % 32;
    const uint16_t* qh = q16 + (int64_t{h} * rows_pad + q0) * kVisionHeadPad;
    const uint16_t* kh = k16 + int64_t{h} * rows_pad * kVisionHeadPad;
    const uint16_t* vh = v16 + int64_t{h} * rows_pad * kVisionHeadDim;
    for (int i = t; i < kVisionRows * kQkChunks; i += 128) {
        const int r = i / kQkChunks, c = i % kQkChunks;
        *reinterpret_cast<uint4*>(&qs[r][c * 8]) =
            *reinterpret_cast<const uint4*>(qh + int64_t{r} * kVisionHeadPad + c * 8);
    }
    __syncthreads();
    uint32_t qa[kVisionHeadPad / 16][4];
#pragma unroll
    for (int kk = 0; kk < kVisionHeadPad / 16; ++kk)
        ldsm_x4(qa[kk], &qs[warp * 16 + lane % 16][kk * 16 + lane / 16 * 8]);
    float o[kVChunks][4] = {};
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
    for (int k0 = 0; k0 < patches; k0 += kKeys) {
        __syncthreads();  // every warp is done with the previous tile
        for (int i = t; i < kKeys * kQkChunks; i += 128) {
            const int r = i / kQkChunks, c = i % kQkChunks;
            *reinterpret_cast<uint4*>(&ks[r][c * 8]) =
                *reinterpret_cast<const uint4*>(kh + int64_t{k0 + r} * kVisionHeadPad + c * 8);
        }
        for (int i = t; i < kKeys * kVChunks; i += 128) {
            const int r = i / kVChunks, c = i % kVChunks;
            *reinterpret_cast<uint4*>(&vs[r][c * 8]) =
                *reinterpret_cast<const uint4*>(vh + int64_t{k0 + r} * kVisionHeadDim + c * 8);
        }
        __syncthreads();
        float s[kKeys / 8][4] = {};
#pragma unroll
        for (int kk = 0; kk < kVisionHeadPad / 16; ++kk)
#pragma unroll
            for (int ni = 0; ni < kKeys / 8; ni += 2) {
                uint32_t r[4];
                ldsm_x4(r, &ks[8 * ni + lane % 8 + lane / 16 * 8][kk * 16 + lane / 8 % 2 * 8]);
                mma_f16(s[ni], qa[kk], r[0], r[1]);
                mma_f16(s[ni + 1], qa[kk], r[2], r[3]);
            }
        float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int ni = 0; ni < kKeys / 8; ++ni)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int key = k0 + 8 * ni + lane % 4 * 2 + e % 2;
                s[ni][e] = key < patches ? s[ni][e] * scale : -INFINITY;
                mx[e / 2] = fmaxf(mx[e / 2], s[ni][e]);
            }
        float corr[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 1));
            mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 2));
            const float next = fmaxf(m[r], mx[r]);  // finite: key k0 < patches is in every row's tile
            corr[r] = expf(m[r] - next);
            m[r] = next;
            l[r] *= corr[r];
        }
#pragma unroll
        for (int n = 0; n < kVChunks; ++n)
#pragma unroll
            for (int e = 0; e < 4; ++e)
                o[n][e] *= corr[e / 2];
        uint32_t pa[kKeys / 16][4];  // the probabilities as the A operand, 16 keys a step
#pragma unroll
        for (int ni = 0; ni < kKeys / 8; ++ni) {
            const float p0 = expf(s[ni][0] - m[0]), p1 = expf(s[ni][1] - m[0]);
            const float p2 = expf(s[ni][2] - m[1]), p3 = expf(s[ni][3] - m[1]);
            l[0] += p0 + p1;
            l[1] += p2 + p3;
            pa[ni / 2][ni % 2 * 2] = pack_f16(p0, p1);
            pa[ni / 2][ni % 2 * 2 + 1] = pack_f16(p2, p3);
        }
#pragma unroll
        for (int kk = 0; kk < kKeys / 16; ++kk) {
            const int key = kk * 16 + lane % 8 + lane / 8 % 2 * 8;
#pragma unroll
            for (int n = 0; n + 1 < kVChunks; n += 2) {
                uint32_t r[4];
                ldsm_x4_trans(r, &vs[key][n * 8 + lane / 16 * 8]);
                mma_f16(o[n], pa[kk], r[0], r[1]);
                mma_f16(o[n + 1], pa[kk], r[2], r[3]);
            }
            uint32_t r[2];
            ldsm_x2_trans(r, &vs[key][(kVChunks - 1) * 8]);
            mma_f16(o[kVChunks - 1], pa[kk], r[0], r[1]);
        }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        l[r] += __shfl_xor_sync(0xffffffffu, l[r], 1);
        l[r] += __shfl_xor_sync(0xffffffffu, l[r], 2);
    }
    const int width = heads * kVisionHeadDim;
#pragma unroll
    for (int n = 0; n < kVChunks; ++n)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int row = q0 + warp * 16 + lane / 4 + e / 2 * 8;
            if (row < patches)
                out[int64_t{row} * width + h * kVisionHeadDim + n * 8 + lane % 4 * 2 + e % 2] = o[n][e] / l[e / 2];
        }
}

unsigned blocks(int64_t n, int per) {
    return static_cast<unsigned>((n + per - 1) / per);
}

}  // namespace

void vision_patches(const uint8_t* rgb, int width, int height, float* out, cudaStream_t stream) {
    const int cols = width / kVisionPatch, rows = height / kVisionPatch;
    patches_kernel<<<rows * cols, kThreads, 0, stream>>>(rgb, width, cols, out);
}

void vision_linear_f32(const float* a, int rows_a, const float* b, int m, int k_len, const float* bias, float* y,
                       cudaStream_t stream) {
    linear_f32_kernel<<<dim3(blocks(m, kTile), blocks(rows_a, kTile)), kThreads, 0, stream>>>(a, rows_a, b, m, k_len,
                                                                                              bias, y);
}

void vision_add_positions(float* x, const float* table, int side, int rows, int cols, int dim, cudaStream_t stream) {
    positions_kernel<<<rows * cols, kThreads, 0, stream>>>(x, table, side, rows, cols, dim);
}

void vision_layer_norm(const float* x, const float* w, const float* b, float* y, int rows, int n, float eps,
                       cudaStream_t stream) {
    layer_norm_kernel<<<rows, kThreads, 0, stream>>>(x, w, b, y, n, eps);
}

void vision_bias_act(float* y, const float* bias, int rows, int columns, VisionAct act, const float* residual,
                     cudaStream_t stream) {
    const int64_t n = int64_t{rows} * columns;
    bias_act_kernel<<<blocks(n, kThreads), kThreads, 0, stream>>>(y, bias, rows, n, act, residual);
}

void vision_rope_split(const float* qkv, uint16_t* q16, uint16_t* k16, uint16_t* v16, int patches, int rows_pad,
                       int cols, int heads, float base, cudaStream_t stream) {
    rope_split_kernel<<<dim3(patches, heads), kVisionHeadDim, 0, stream>>>(qkv, q16, k16, v16, rows_pad, cols, heads,
                                                                           base);
}

void attention_vision(const uint16_t* q16, const uint16_t* k16, const uint16_t* v16, float* out, int patches,
                      int rows_pad, int heads, float scale, cudaStream_t stream) {
    attention_vision_kernel<<<dim3(blocks(patches, kVisionRows), heads), 128, 0, stream>>>(q16, k16, v16, out, patches,
                                                                                           rows_pad, heads, scale);
}

}  // namespace torch::kernels

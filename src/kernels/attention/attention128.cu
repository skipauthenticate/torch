// Attention for heads of 128 dimensions with 16 query heads per KV head, over the whole context or a sliding window
// (Muse Glimmer). attention.h describes the functions; tests/parity/attention_test.cpp checks them.
//
// Every value has one order of operations, whatever the window: a score is a chain of FMAs over the 128 dimensions in
// order, times the scale; a 128-row chunk of the cache gives its maximum score m, l = the sum of exp(score - m) over
// its rows in order and o = the chain of exp(score - m) * v over its rows in order; a query merges its chunks in
// ascending order into (m, l, o) with merge(); the output is o / l * sigmoid(gate). The rounding intrinsics fix each
// step, so another kernel that keeps the same order (one streaming a prompt's chunks) gives the same bits.
#include <algorithm>
#include <string>

#include "core/cuda_check.h"
#include "core/error.h"
#include "kernels/attention/attention.h"
#include "kernels/common.cuh"

namespace torch::kernels {
namespace {

constexpr int kDim = 128;   // head dimensions
constexpr int kGroup = 16;  // query heads per KV head
constexpr int kThreads = 256;
constexpr int kChunk = 128;  // cache rows a pass-1 block
constexpr int kNormHeads = kThreads / kWarp;
constexpr int kKPitch = kDim + 2;    // halves a K row takes in shared memory: 65 words, so 32 rows meet 32 banks
constexpr int kSPitch = kChunk + 1;  // floats a head's scores take

int chunk_count(int max_ctx) {
    return (max_ctx + kChunk - 1) / kChunk;
}

// The cache row of position p: its page's row with a page table, else p.
__device__ __forceinline__ int kv_row(const int32_t* pages, int p) {
    return pages ? pages[p / kKvPageRows] * kKvPageRows + p % kKvPageRows : p;
}

// The first position a query at position p sees: 0, or with a sliding window the window's first.
__device__ __forceinline__ int first_row(int p, int window) {
    return window > 0 ? max(0, p - window + 1) : 0;
}

// Folds a chunk's (mc, lc, oc) into a query's running (m, l, o).
__device__ __forceinline__ void merge(float& m, float& l, float& o, float mc, float lc, float oc) {
    const float mn = fmaxf(m, mc), a = expf(__fsub_rn(m, mn)), b = expf(__fsub_rn(mc, mn));
    l = __fmaf_rn(l, a, __fmul_rn(lc, b));
    o = __fmaf_rn(o, a, __fmul_rn(oc, b));
    m = mn;
}

__device__ __forceinline__ float finish(float o, float l, float gate) {
    return __fmul_rn(__fdiv_rn(o, l), sigmoid(gate));
}

// A warp per head, 8 heads a block, lane l holding elements l + 32 j: each column's query heads, then its key heads.
// The RMS norm with weight (each run of 32 summed as block_sum sums a warp, then the 4 run sums), the rotation of the
// pairs (2i, 2i + 1) through the warp's row in shared memory, then the key and value rows into the caches as F16.
__global__ void __launch_bounds__(kThreads)
    norm_rope_store_kernel(float* q, const float* q_weight, float* k, const float* k_weight, const float* v,
                           uint16_t* k_cache, uint16_t* v_cache, int heads, int kv_heads, bool rope, const int32_t* pos,
                           float base, float eps, int columns, const int32_t* pages) {
    constexpr int kRuns = kDim / kWarp;
    __shared__ float rows[kNormHeads][kDim];
    const int lane = threadIdx.x % kWarp, warp = threadIdx.x / kWarp;
    const int index = blockIdx.x * kNormHeads + warp, column = index / (heads + kv_heads),
              b = index % (heads + kv_heads);
    if (column >= columns)
        return;
    const bool is_q = b < heads;
    float* x = is_q ? q + (int64_t{column} * heads + b) * kDim : k + (int64_t{column} * kv_heads + b - heads) * kDim;
    const float* w = is_q ? q_weight : k_weight;
    float value[kRuns], sum = 0.0f;
#pragma unroll
    for (int j = 0; j < kRuns; ++j) {
        value[j] = x[j * kWarp + lane];
        const float run = warp_sum(value[j] * value[j]);
        sum = lane == j ? run : sum;
    }
    sum = warp_sum(sum);
    const float scale = rsqrtf(sum / static_cast<float>(kDim) + eps);
    float* const head = rows[warp];
#pragma unroll
    for (int j = 0; j < kRuns; ++j) {
        value[j] = value[j] * scale;
        value[j] = value[j] * w[j * kWarp + lane];
        head[j * kWarp + lane] = value[j];
    }
    __syncwarp();
    const int p = *pos + column;
    if (rope) {
        const float theta_scale = powf(base, -2.0f / static_cast<float>(kDim));
        for (int i = lane; i < kDim / 2; i += kWarp) {
            const float theta = static_cast<float>(p) * powf(theta_scale, static_cast<float>(i));
            const float c = cosf(theta), s = sinf(theta);
            const float x0 = head[2 * i], x1 = head[2 * i + 1];
            head[2 * i] = x0 * c - x1 * s;
            head[2 * i + 1] = x0 * s + x1 * c;
        }
        __syncwarp();
    }
    const int kv = b - heads;
    const int64_t at = int64_t{kv_row(pages, p)} * kv_heads * kDim + kv * kDim;
#pragma unroll
    for (int j = 0; j < kRuns; ++j) {
        const int i = j * kWarp + lane;
        x[i] = head[i];
        if (!is_q) {
            k_cache[at + i] = __half_as_ushort(__float2half_rn(head[i]));
            v_cache[at + i] = __half_as_ushort(__float2half_rn(v[(int64_t{column} * kv_heads + kv) * kDim + i]));
        }
    }
}

// Pass 1. Block (KV head, y) takes chunk c (y, or with a window the y-th from the first column's first row) and
// copies its rows that the window's columns can see, K and V, into shared memory once. Then, column after column
// (column t at position *pos + t), for its 16 query heads: the scores of its visible rows (thread r % 128 scores row r
// for 8 heads), each head's maximum and weights (a warp per two heads), and the weighted sum of V (thread h * 16 + d
// takes 8 dimensions of head h), written to scratch as the chunk's (m, l, o) of that column and head.
__global__ void __launch_bounds__(kThreads, 2)
    chunk_kernel(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, float* scratch, const int32_t* pos,
                 int kv_heads, float scale, int window, int chunks, int columns, const int32_t* pages) {
    const int kv = blockIdx.x, p0 = *pos, end = p0 + columns;
    const int chunk = first_row(p0, window) / kChunk + static_cast<int>(blockIdx.y);
    const int first = chunk * kChunk;
    if (first >= end)
        return;
    const int heads = kv_heads * kGroup, rows = min(kChunk, end - first);
    extern __shared__ __align__(16) unsigned char dynamic[];
    __half* const ks = reinterpret_cast<__half*>(dynamic);           // [kChunk][kKPitch]
    __half* const vs = ks + kChunk * kKPitch;                        // [kChunk][kDim]
    float* const qs = reinterpret_cast<float*>(vs + kChunk * kDim);  // [kGroup][kDim]
    float* const ss = qs + kGroup * kDim;                            // [kGroup][kSPitch]
    float* const peaks = ss + kGroup * kSPitch;                      // [kGroup]
    const int64_t row_len = int64_t{kv_heads} * kDim;
    const int64_t base = int64_t{kv_row(pages, first)} * row_len + int64_t{kv} * kDim;  // chunks lie inside a page
    for (int i = threadIdx.x; i < rows * (kDim / 8); i += kThreads) {
        const int r = i / (kDim / 8), piece = i % (kDim / 8);
        const int64_t at = base + r * row_len + piece * 8;
        const uint4 kw = *reinterpret_cast<const uint4*>(k_cache + at);
        uint32_t* const kd = reinterpret_cast<uint32_t*>(ks + r * kKPitch + piece * 8);
        kd[0] = kw.x, kd[1] = kw.y, kd[2] = kw.z, kd[3] = kw.w;
        *reinterpret_cast<uint4*>(vs + r * kDim + piece * 8) = *reinterpret_cast<const uint4*>(v_cache + at);
    }
    float* const stats = scratch + int64_t{heads} * columns * chunks * kDim;
    const int lane = threadIdx.x % kWarp, warp = threadIdx.x / kWarp;
    for (int t = 0; t < columns; ++t) {
        const int hi = p0 + t;
        const int r0 = max(first_row(hi, window), first) - first, r1 = min(hi, first + kChunk - 1) - first;
        if (r1 < r0)
            continue;  // the whole block agrees
        const float* const query = q + (int64_t{t} * heads + kv * kGroup) * kDim;
        __syncthreads();  // the last column is done with qs and ss (and the copies above are in)
        for (int i = threadIdx.x; i < kGroup * kDim; i += kThreads)
            qs[i] = query[i];
        __syncthreads();
        {
            const int r = threadIdx.x % kChunk, h0 = threadIdx.x / kChunk * 8;
            if (r >= r0 && r <= r1) {
                float acc[8] = {};
                const __half2* const key = reinterpret_cast<const __half2*>(ks + r * kKPitch);
                for (int d = 0; d < kDim / 2; ++d) {
                    const float2 kf = __half22float2(key[d]);
#pragma unroll
                    for (int h = 0; h < 8; ++h) {
                        const float2 qf = *reinterpret_cast<const float2*>(qs + (h0 + h) * kDim + 2 * d);
                        acc[h] = __fmaf_rn(qf.x, kf.x, acc[h]);
                        acc[h] = __fmaf_rn(qf.y, kf.y, acc[h]);
                    }
                }
#pragma unroll
                for (int h = 0; h < 8; ++h)
                    ss[(h0 + h) * kSPitch + r] = __fmul_rn(acc[h], scale);
            }
        }
        __syncthreads();
        for (int h = warp; h < kGroup; h += kThreads / kWarp) {
            float peak = -INFINITY;
            for (int r = r0 + lane; r <= r1; r += kWarp)
                peak = fmaxf(peak, ss[h * kSPitch + r]);
            peak = warp_max(peak);
            for (int r = r0 + lane; r <= r1; r += kWarp)
                ss[h * kSPitch + r] = expf(__fsub_rn(ss[h * kSPitch + r], peak));
            if (lane == 0)
                peaks[h] = peak;
        }
        __syncthreads();
        {
            const int h = threadIdx.x / 16, d0 = threadIdx.x % 16 * 8;
            float o[8] = {}, l = 0.0f;
            for (int r = r0; r <= r1; ++r) {
                const float w = ss[h * kSPitch + r];
                const uint4 raw = *reinterpret_cast<const uint4*>(vs + r * kDim + d0);
                const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 vf = __half22float2(*reinterpret_cast<const __half2*>(&words[i]));
                    o[2 * i] = __fmaf_rn(w, vf.x, o[2 * i]);
                    o[2 * i + 1] = __fmaf_rn(w, vf.y, o[2 * i + 1]);
                }
                l = __fadd_rn(l, w);
            }
            const int64_t slot = (int64_t{t} * heads + kv * kGroup + h) * chunks + chunk;
            float4* const out = reinterpret_cast<float4*>(scratch + slot * kDim + d0);
            out[0] = make_float4(o[0], o[1], o[2], o[3]);
            out[1] = make_float4(o[4], o[5], o[6], o[7]);
            if (d0 == 0) {
                stats[2 * slot] = peaks[h];
                stats[2 * slot + 1] = l;
            }
        }
    }
}

// Pass 2: block (h, t) merges query head h of column t over its chunks in ascending order and applies the gate.
__global__ void __launch_bounds__(kDim)
    combine_kernel(const float* gate, const float* scratch, float* out, const int32_t* pos, int heads, int window,
                   int chunks, int columns) {
    const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const int hi = *pos + t, c0 = first_row(hi, window) / kChunk, c1 = hi / kChunk;
    const int64_t head = int64_t{t} * heads + h;
    const float* const stats = scratch + int64_t{heads} * columns * chunks * kDim;
    float m = stats[2 * (head * chunks + c0)], l = stats[2 * (head * chunks + c0) + 1];
    float o = scratch[(head * chunks + c0) * kDim + d];
    for (int c = c0 + 1; c <= c1; ++c)
        merge(m, l, o, stats[2 * (head * chunks + c)], stats[2 * (head * chunks + c) + 1],
              scratch[(head * chunks + c) * kDim + d]);
    out[head * kDim + d] = finish(o, l, gate[head * kDim + d]);
}

constexpr int kChunkShared = (kChunk * kKPitch + kChunk * kDim) * static_cast<int>(sizeof(__half)) +
                             (kGroup * kDim + kGroup * kSPitch + kGroup) * static_cast<int>(sizeof(float));

}  // namespace

void qk_norm_rope_store_128(float* q, const float* q_weight, float* k, const float* k_weight, const float* v,
                            uint16_t* k_cache, uint16_t* v_cache, int heads, int kv_heads, bool rope,
                            const int32_t* pos, float base, float eps, int columns, cudaStream_t stream,
                            const int32_t* pages) {
    const int blocks = static_cast<int>((int64_t{columns} * (heads + kv_heads) + kNormHeads - 1) / kNormHeads);
    norm_rope_store_kernel<<<blocks, kThreads, 0, stream>>>(q, q_weight, k, k_weight, v, k_cache, v_cache, heads,
                                                            kv_heads, rope, pos, base, eps, columns, pages);
}

int64_t attention_128_scratch_floats(int heads, int max_ctx, int columns) {
    return int64_t{heads} * columns * chunk_count(max_ctx) * (kDim + 2);
}

void attention_128(const float* q, const float* gate, const uint16_t* k_cache, const uint16_t* v_cache, float* out,
                   float* scratch, const int32_t* pos, int heads, int kv_heads, float scale, int window, int max_ctx,
                   int columns, cudaStream_t stream, const int32_t* pages) {
    if (columns < 1 || columns > kMaxColumns || heads != kv_heads * kGroup || window < 0)
        throw Error("attention_128 takes 1 to 8 columns and 16 query heads per KV head.");
    const int chunks = chunk_count(max_ctx);
    // With a window the columns' rows span at most window + kMaxColumns - 1 positions: that many chunks' worth, plus
    // one where they start mid-chunk.
    const int grid = window > 0 ? std::min(chunks, (window + kMaxColumns - 2) / kChunk + 2) : chunks;
    TORCH_CUDA_CHECK(cudaFuncSetAttribute(chunk_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kChunkShared));
    chunk_kernel<<<dim3(kv_heads, grid), kThreads, kChunkShared, stream>>>(q, k_cache, v_cache, scratch, pos, kv_heads,
                                                                           scale, window, chunks, columns, pages);
    combine_kernel<<<dim3(heads, columns), kDim, 0, stream>>>(gate, scratch, out, pos, heads, window, chunks, columns);
}

}  // namespace torch::kernels

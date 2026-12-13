#include <string>

#include "core/cuda_check.h"
#include "core/error.h"
#include "kernels/attention/attention.h"
#include "kernels/common.cuh"
#include "kernels/indexer/indexer.h"

namespace torch::kernels {
namespace {

constexpr int kHeadDim = 256;  // one thread per dimension in attention_decode
constexpr int kThreads = 256;
constexpr int kChunk = 128;  // positions per pass-1 block
constexpr int kChunkThreads = 256;
constexpr int kQuadRows = kChunk * 4 / kChunkThreads;  // rows per quad of threads

static_assert(kQuadRows == 2, "pass 1 gives each quad of threads two rows of a chunk");

constexpr int kCellChunks = (kIndexMaxCells + kChunk - 1) / kChunk;  // 128-cell chunks of the longest cell list

int chunk_count(int max_ctx) {
    return (max_ctx + kChunk - 1) / kChunk;
}

// Scratch layout: the chunk outputs [heads][chunks][256], then the (maximum, sum) pairs [heads][chunks][2].
__host__ __device__ constexpr int64_t heads_scratch_offset(int heads, int chunks) {
    return int64_t{heads} * chunks * kHeadDim;
}

// The cache row of position p: its page's row with a page table, else p.
__device__ __forceinline__ int kv_row(const int32_t* pages, int p) {
    return pages ? pages[p / kKvPageRows] * kKvPageRows + p % kKvPageRows : p;
}

// Block h, thread i < n_rot / 2.
// kMrope: positions from the sequence's M-RoPE struct; without it the kernel is the plain rotation's, unchanged.
template <bool kMrope>
__global__ void rope_kernel(float* x, int64_t head_stride, int n_rot, const int32_t* pos, float base,
                            const Mrope* mrope) {
    const int i = threadIdx.x;
    float* xh = x + blockIdx.x * head_stride;
    const float theta_scale = powf(base, -2.0f / static_cast<float>(n_rot));
    const int p = kMrope ? mrope_position(mrope, *pos, i) : *pos;
    const float theta = static_cast<float>(p) * powf(theta_scale, static_cast<float>(i));
    const float c = cosf(theta), s = sinf(theta);
    const int half_rot = n_rot / 2;
    const float x0 = xh[i], x1 = xh[i + half_rot];
    xh[i] = x0 * c - x1 * s;
    xh[i + half_rot] = x0 * s + x1 * c;
}

__global__ void store_kv_kernel(const float* k, const float* v, uint16_t* k_cache, uint16_t* v_cache, int n,
                                const int32_t* pos) {
    const int i = blockIdx.x * kThreads + threadIdx.x;
    if (i >= n)
        return;
    const int64_t at = int64_t{*pos} * n + i;
    k_cache[at] = __half_as_ushort(__float2half_rn(k[i]));
    v_cache[at] = __half_as_ushort(__float2half_rn(v[i]));
}

// A warp per head, 8 heads per block, lane l owning elements l + 32 j: each column's q heads, then its k heads. The
// steps and expressions are those of norm_kernel (RMS norm with weight; block_sum's butterfly over each 32-element run,
// then over the 8 run sums), rope_kernel and store_kv_kernel, so the results are bitwise those of the five launches.
constexpr int kNormHeads = kThreads / kWarp;

template <bool kMrope>
__global__ void __launch_bounds__(kThreads)
    qk_norm_rope_store_kernel(float* q, int64_t q_stride, const float* q_weight, float* k, const float* k_weight,
                              const float* v, uint16_t* k_cache, uint16_t* v_cache, int heads, int kv_heads, int n_rot,
                              const int32_t* pos, float base, float eps, int columns, const int32_t* cache_row,
                              const Mrope* mrope, const int32_t* pages) {
    constexpr int kRuns = kHeadDim / kWarp;
    __shared__ float rotated[kNormHeads][kHeadDim];
    const int lane = threadIdx.x % kWarp, warp = threadIdx.x / kWarp;
    const int index = blockIdx.x * kNormHeads + warp, column = index / (heads + kv_heads),
              b = index % (heads + kv_heads);
    if (column >= columns)
        return;
    const bool is_q = b < heads;
    float* x = is_q ? q + (int64_t{column} * heads + b) * q_stride : k + (column * kv_heads + b - heads) * kHeadDim;
    const float* w = is_q ? q_weight : k_weight;
    float value[kRuns], sum = 0.0f;
#pragma unroll
    for (int j = 0; j < kRuns; ++j) {
        value[j] = x[j * kWarp + lane];
        float run = 0.0f;
        run += value[j] * value[j];
        run = warp_sum(run);
        sum = lane == j ? run : sum;
    }
    sum = warp_sum(sum);
    const float scale = rsqrtf(sum / static_cast<float>(kHeadDim) + eps);
    float* const head = rotated[warp];
#pragma unroll
    for (int j = 0; j < kRuns; ++j) {
        value[j] = value[j] * scale;
        value[j] = value[j] * w[j * kWarp + lane];
        head[j * kWarp + lane] = value[j];
    }
    __syncwarp();
    const int half_rot = n_rot / 2;
    const int row = *pos + column;
    for (int i = lane; i < half_rot; i += kWarp) {
        const float theta_scale = powf(base, -2.0f / static_cast<float>(n_rot));
        const int p = kMrope ? mrope_position(mrope, row, i) : row;
        const float theta = static_cast<float>(p) * powf(theta_scale, static_cast<float>(i));
        const float c = cosf(theta), s = sinf(theta);
        const float x0 = head[i], x1 = head[i + half_rot];
        head[i] = x0 * c - x1 * s;
        head[i + half_rot] = x0 * s + x1 * c;
    }
    __syncwarp();
    const int kv = b - heads;
    const int64_t at =
        int64_t{cache_row ? *cache_row + column : kv_row(pages, row)} * kv_heads * kHeadDim + kv * kHeadDim;
#pragma unroll
    for (int j = 0; j < kRuns; ++j) {
        const int i = j * kWarp + lane;
        x[i] = head[i];
        if (!is_q) {
            k_cache[at + i] = __half_as_ushort(__float2half_rn(head[i]));
            v_cache[at + i] = __half_as_ushort(__float2half_rn(v[(column * kv_heads + kv) * kHeadDim + i]));
        }
    }
}

// Pass 1. Block (KV head, chunk) reads its chunk of K once and V once per column and serves the kG query heads of
// that KV head for each of the window's columns; column t attends to rows 0..pos + t. It writes, per (column, query
// head, chunk), the chunk maximum, the sum of exp(score - maximum) and the unnormalized weighted sum of V into scratch.
// Columns whose last row lies before the chunk write nothing; attention_combine never reads them. Each column's
// arithmetic is that of a one-token decode at its position, so its result is bitwise the same. kT is the most
// columns the instantiation serves (1, 2, 4 or 8).
template <int kT, int kG>
__global__ void __launch_bounds__(kChunkThreads, 2)
    attention_chunk_kernel(const float* q, int64_t q_stride, const uint16_t* k_cache, const uint16_t* v_cache,
                           float* scratch, const int32_t* pos, int kv_heads, float scale, int chunks, int columns) {
    const int kv = blockIdx.x, chunk = blockIdx.y;
    const int heads = kv_heads * kG;
    const int first = chunk * kChunk, rows = *pos + columns;  // rows the last column attends to
    if (first >= rows)
        return;
    const int n_all = min(kChunk, rows - first);
    // Dynamic shared memory: the query of one column (later the sums of row groups 2 and 3), then every column's
    // scores, which become exp(score - chunk maximum).
    extern __shared__ __align__(16) unsigned char dynamic[];
    float* const shared = reinterpret_cast<float*>(dynamic);
    float(*const weight)[kG][kChunk] =
        reinterpret_cast<float(*)[kG][kChunk]>(dynamic + 2 * kG * kHeadDim * sizeof(float));
    const int d = threadIdx.x, lane = d % kWarp, warp = d / kWarp;
    const int64_t row_len = int64_t{kv_heads} * kHeadDim;
    const int64_t kv_offset = int64_t{kv} * kHeadDim;
    float* const stats = scratch + heads_scratch_offset(heads * columns, chunks);

    // Four threads (a quad) share kQuadRows rows, so each query read serves both rows. Thread j of a quad reads the
    // 16-byte pieces j, j + 4, ... of its key rows; every read is issued before the query is staged so their latency
    // overlaps, and the keys stay in registers for all columns.
    const int quad = d / 4, piece = d % 4;
    uint4 raw[kQuadRows][kHeadDim / 32];
#pragma unroll
    for (int r = 0; r < kQuadRows; ++r) {
        const int row = quad + r * (kChunkThreads / 4);
        const uint4* key_row =
            reinterpret_cast<const uint4*>(k_cache + (first + (row < n_all ? row : 0)) * row_len + kv_offset);
#pragma unroll
        for (int i = 0; i < kHeadDim / 32; ++i)
            raw[r][i] = key_row[i * 4 + piece];
    }

    // Scores of every column.
    for (int t = 0; t < columns; ++t) {
        const float* const query = q + int64_t{t} * heads * q_stride;
        for (int i = d; i < kG * kHeadDim; i += kChunkThreads)
            shared[i] = query[(kv * kG + i / kHeadDim) * q_stride + i % kHeadDim];
        __syncthreads();

        // The quad combines in a fixed order, ((j0 + j1) + (j2 + j3)).
        float dot[kQuadRows][kG] = {};
#pragma unroll
        for (int i = 0; i < kHeadDim / 32; ++i) {
            float key[kQuadRows][8];
#pragma unroll
            for (int r = 0; r < kQuadRows; ++r) {
                const uint32_t words[4] = {raw[r][i].x, raw[r][i].y, raw[r][i].z, raw[r][i].w};
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float2 pair = __half22float2(
                        __halves2half2(__ushort_as_half(words[e] & 0xffff), __ushort_as_half(words[e] >> 16)));
                    key[r][2 * e] = pair.x, key[r][2 * e + 1] = pair.y;
                }
            }
#pragma unroll
            for (int g = 0; g < kG; ++g) {
                const float4* qv = reinterpret_cast<const float4*>(&shared[g * kHeadDim + (i * 4 + piece) * 8]);
                const float4 q0 = qv[0], q1 = qv[1];
#pragma unroll
                for (int r = 0; r < kQuadRows; ++r) {
                    dot[r][g] += q0.x * key[r][0] + q0.y * key[r][1] + q0.z * key[r][2] + q0.w * key[r][3];
                    dot[r][g] += q1.x * key[r][4] + q1.y * key[r][5] + q1.z * key[r][6] + q1.w * key[r][7];
                }
            }
        }
#pragma unroll
        for (int r = 0; r < kQuadRows; ++r) {
            const int row = quad + r * (kChunkThreads / 4);
#pragma unroll
            for (int g = 0; g < kG; ++g) {
                dot[r][g] += __shfl_xor_sync(0xffffffffu, dot[r][g], 1);
                dot[r][g] += __shfl_xor_sync(0xffffffffu, dot[r][g], 2);
                if (row < n_all && piece == 0)
                    weight[t][g][row] = dot[r][g] * scale;
            }
        }
        __syncthreads();  // the next column restages the query; the softmax reads the scores
    }

    // Softmax statistics: warp w takes the (column, head) pairs w, w + 8, ...; lane l covers positions l, l + 32, ...
    for (int pair = warp; pair < columns * kG; pair += kChunkThreads / kWarp) {
        const int t = pair / kG, g = pair % kG;
        const int n = min(kChunk, *pos + t + 1 - first);
        if (n <= 0)
            continue;
        float peak = -INFINITY;
        for (int p = lane; p < n; p += kWarp)
            peak = fmaxf(peak, weight[t][g][p]);
        peak = warp_max(peak);
        float sum = 0.0f;
        for (int p = lane; p < n; p += kWarp) {
            weight[t][g][p] = expf(weight[t][g][p] - peak);
            sum += weight[t][g][p];
        }
        sum = warp_sum(sum);
        if (lane == 0) {
            const int slot = (t * heads + kv * kG + g) * chunks + chunk;
            stats[2 * slot] = peak;
            stats[2 * slot + 1] = sum;
        }
    }
    __syncthreads();

    // Weighted sum of V, column by column. Row group k = d / 64 takes rows 32k..32k+31 and column c = d % 64 takes
    // dimensions 4c..4c+3 (an 8-byte read); eight rows at a time are read before any is used, and share two 16-byte
    // weight reads.
    constexpr int kRowsPerGroup = kChunk / 4;
    const int group = d / 64, col = d % 64;
    const uint16_t* value = v_cache + first * row_len + kv_offset + col * 4;
    auto load_value = [&](int r) {
        const uint2 raw = *reinterpret_cast<const uint2*>(value + r * row_len);
        const float2 lo =
            __half22float2(__halves2half2(__ushort_as_half(raw.x & 0xffff), __ushort_as_half(raw.x >> 16)));
        const float2 hi =
            __half22float2(__halves2half2(__ushort_as_half(raw.y & 0xffff), __ushort_as_half(raw.y >> 16)));
        return make_float4(lo.x, lo.y, hi.x, hi.y);
    };
    for (int t = 0; t < columns; ++t) {
        const int n = min(kChunk, *pos + t + 1 - first);
        if (n <= 0)
            continue;  // the same for every thread of the block
        const int row_begin = group * kRowsPerGroup, row_end = min(n, row_begin + kRowsPerGroup);
        float acc[kG][4] = {};
        int r = row_begin;
        for (; r + 8 <= row_end; r += 8) {
            float4 v[8];
#pragma unroll
            for (int i = 0; i < 8; ++i)
                v[i] = load_value(r + i);
#pragma unroll
            for (int g = 0; g < kG; ++g) {
                const float4 w0 = *reinterpret_cast<const float4*>(&weight[t][g][r]);
                const float4 w1 = *reinterpret_cast<const float4*>(&weight[t][g][r + 4]);
                const float ws[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[g][0] += ws[i] * v[i].x, acc[g][1] += ws[i] * v[i].y;
                    acc[g][2] += ws[i] * v[i].z, acc[g][3] += ws[i] * v[i].w;
                }
            }
        }
        for (; r < row_end; ++r) {
            const float4 v = load_value(r);
            for (int g = 0; g < kG; ++g) {
                acc[g][0] += weight[t][g][r] * v.x, acc[g][1] += weight[t][g][r] * v.y;
                acc[g][2] += weight[t][g][r] * v.z, acc[g][3] += weight[t][g][r] * v.w;
            }
        }

        // Add the four row groups in a fixed order, ((0 + 2) + (1 + 3)), through shared memory.
        auto slot = [&](int buffer, int g) {
            return reinterpret_cast<float4*>(&shared[(buffer * kG + g) * kHeadDim]) + col;
        };
        auto store = [&](int buffer) {
            for (int g = 0; g < kG; ++g)
                *slot(buffer, g) = make_float4(acc[g][0], acc[g][1], acc[g][2], acc[g][3]);
        };
        auto add = [&](int buffer) {
            for (int g = 0; g < kG; ++g) {
                const float4 o = *slot(buffer, g);
                acc[g][0] += o.x, acc[g][1] += o.y, acc[g][2] += o.z, acc[g][3] += o.w;
            }
        };
        if (group >= 2)
            store(group - 2);
        __syncthreads();
        if (group < 2)
            add(group);
        __syncthreads();
        if (group == 1)
            store(0);
        __syncthreads();
        if (group == 0) {
            add(0);
            for (int g = 0; g < kG; ++g)
                *reinterpret_cast<float4*>(
                    &scratch[(int64_t{t * heads + kv * kG + g} * chunks + chunk) * kHeadDim + col * 4]) =
                    make_float4(acc[g][0], acc[g][1], acc[g][2], acc[g][3]);
        }
        if (kT > 1)
            __syncthreads();  // the next column's row groups reuse the shared buffers
    }
}

// Pass 1 over a cell list: block (KV head, column t, chunk) is attention_chunk_kernel's block for one column whose
// cells are the list's (IndexCells): cell i of the column is the cache row cell_row(i). The arithmetic is the same,
// chunk by chunk of 128 cells, so a list that is every position in order (a column that sees at most 2,051 tokens)
// gives the dense kernel's bits.
template <int kG>
__global__ void __launch_bounds__(kChunkThreads, 2)
    attention_cells_kernel(const float* q, int64_t q_stride, const uint16_t* k_cache, const uint16_t* v_cache,
                           float* scratch, const int32_t* pos, int kv_heads, float scale, int chunks, int columns,
                           IndexCells cells, const int32_t* pages) {
    // Columns are blockIdx.y so the blocks of one chunk index run together: neighbouring columns mostly select the
    // same cells, which they then read from the L2.
    const int kv = blockIdx.x, chunk = blockIdx.z;
    const int heads = kv_heads * kG;
    const int t0 = blockIdx.y;
    const int first = chunk * kChunk, rows = cells.info[4 * t0 + 2];  // cells the column attends to
    if (first >= rows)
        return;
    const int n_all = min(kChunk, rows - first);
    const int nsel = cells.info[4 * t0], tail = cells.info[4 * t0 + 1];
    __shared__ int cell_row[kChunk];  // the cache row of each cell of the chunk
    for (int i = threadIdx.x; i < n_all; i += kChunkThreads) {
        const int cell = first + i;
        cell_row[i] =
            kv_row(pages, cell < kIndexPool * nsel
                              ? cells.blocks[t0 * kIndexTopBlocks + cell / kIndexPool] * kIndexPool + cell % kIndexPool
                              : tail + (cell - kIndexPool * nsel));
    }
    __syncthreads();
    // Dynamic shared memory: the query of one column (later the sums of row groups 2 and 3), then every column's
    // scores, which become exp(score - chunk maximum).
    extern __shared__ __align__(16) unsigned char dynamic[];
    float* const shared = reinterpret_cast<float*>(dynamic);
    float(*const weight)[kG][kChunk] =
        reinterpret_cast<float(*)[kG][kChunk]>(dynamic + 2 * kG * kHeadDim * sizeof(float));  // one column
    const int d = threadIdx.x, lane = d % kWarp, warp = d / kWarp;
    const int64_t row_len = int64_t{kv_heads} * kHeadDim;
    const int64_t kv_offset = int64_t{kv} * kHeadDim;
    float* const stats = scratch + heads_scratch_offset(heads * columns, chunks);

    // Four threads (a quad) share kQuadRows rows, so each query read serves both rows. Thread j of a quad reads the
    // 16-byte pieces j, j + 4, ... of its key rows; every read is issued before the query is staged so their latency
    // overlaps, and the keys stay in registers for all columns.
    const int quad = d / 4, piece = d % 4;
    uint4 raw[kQuadRows][kHeadDim / 32];
#pragma unroll
    for (int r = 0; r < kQuadRows; ++r) {
        const int row = quad + r * (kChunkThreads / 4);
        const uint4* key_row =
            reinterpret_cast<const uint4*>(k_cache + int64_t{cell_row[row < n_all ? row : 0]} * row_len + kv_offset);
#pragma unroll
        for (int i = 0; i < kHeadDim / 32; ++i)
            raw[r][i] = key_row[i * 4 + piece];
    }

    // Scores of the column.
    for (int tt = 0; tt < 1; ++tt) {
        const int t = t0;
        const float* const query = q + int64_t{t} * heads * q_stride;
        for (int i = d; i < kG * kHeadDim; i += kChunkThreads)
            shared[i] = query[(kv * kG + i / kHeadDim) * q_stride + i % kHeadDim];
        __syncthreads();

        // The quad combines in a fixed order, ((j0 + j1) + (j2 + j3)).
        float dot[kQuadRows][kG] = {};
#pragma unroll
        for (int i = 0; i < kHeadDim / 32; ++i) {
            float key[kQuadRows][8];
#pragma unroll
            for (int r = 0; r < kQuadRows; ++r) {
                const uint32_t words[4] = {raw[r][i].x, raw[r][i].y, raw[r][i].z, raw[r][i].w};
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float2 pair = __half22float2(
                        __halves2half2(__ushort_as_half(words[e] & 0xffff), __ushort_as_half(words[e] >> 16)));
                    key[r][2 * e] = pair.x, key[r][2 * e + 1] = pair.y;
                }
            }
#pragma unroll
            for (int g = 0; g < kG; ++g) {
                const float4* qv = reinterpret_cast<const float4*>(&shared[g * kHeadDim + (i * 4 + piece) * 8]);
                const float4 q0 = qv[0], q1 = qv[1];
#pragma unroll
                for (int r = 0; r < kQuadRows; ++r) {
                    dot[r][g] += q0.x * key[r][0] + q0.y * key[r][1] + q0.z * key[r][2] + q0.w * key[r][3];
                    dot[r][g] += q1.x * key[r][4] + q1.y * key[r][5] + q1.z * key[r][6] + q1.w * key[r][7];
                }
            }
        }
#pragma unroll
        for (int r = 0; r < kQuadRows; ++r) {
            const int row = quad + r * (kChunkThreads / 4);
#pragma unroll
            for (int g = 0; g < kG; ++g) {
                dot[r][g] += __shfl_xor_sync(0xffffffffu, dot[r][g], 1);
                dot[r][g] += __shfl_xor_sync(0xffffffffu, dot[r][g], 2);
                if (row < n_all && piece == 0)
                    weight[0][g][row] = dot[r][g] * scale;
            }
        }
        __syncthreads();  // the next column restages the query; the softmax reads the scores
    }

    // Softmax statistics: warp w takes the (column, head) pairs w, w + 8, ...; lane l covers positions l, l + 32, ...
    for (int g = warp; g < kG; g += kChunkThreads / kWarp) {
        const int t = t0;
        const int n = n_all;
        float peak = -INFINITY;
        for (int p = lane; p < n; p += kWarp)
            peak = fmaxf(peak, weight[0][g][p]);
        peak = warp_max(peak);
        float sum = 0.0f;
        for (int p = lane; p < n; p += kWarp) {
            weight[0][g][p] = expf(weight[0][g][p] - peak);
            sum += weight[0][g][p];
        }
        sum = warp_sum(sum);
        if (lane == 0) {
            const int slot = (t * heads + kv * kG + g) * chunks + chunk;
            stats[2 * slot] = peak;
            stats[2 * slot + 1] = sum;
        }
    }
    __syncthreads();

    // Weighted sum of V, column by column. Row group k = d / 64 takes rows 32k..32k+31 and column c = d % 64 takes
    // dimensions 4c..4c+3 (an 8-byte read); eight rows at a time are read before any is used, and share two 16-byte
    // weight reads.
    constexpr int kRowsPerGroup = kChunk / 4;
    const int group = d / 64, col = d % 64;
    const uint16_t* value = v_cache + kv_offset + col * 4;
    auto load_value = [&](int r) {
        const uint2 raw = *reinterpret_cast<const uint2*>(value + int64_t{cell_row[r]} * row_len);
        const float2 lo =
            __half22float2(__halves2half2(__ushort_as_half(raw.x & 0xffff), __ushort_as_half(raw.x >> 16)));
        const float2 hi =
            __half22float2(__halves2half2(__ushort_as_half(raw.y & 0xffff), __ushort_as_half(raw.y >> 16)));
        return make_float4(lo.x, lo.y, hi.x, hi.y);
    };
    {
        const int t = t0;
        const int n = n_all;
        const int row_begin = group * kRowsPerGroup, row_end = min(n, row_begin + kRowsPerGroup);
        float acc[kG][4] = {};
        int r = row_begin;
        for (; r + 8 <= row_end; r += 8) {
            float4 v[8];
#pragma unroll
            for (int i = 0; i < 8; ++i)
                v[i] = load_value(r + i);
#pragma unroll
            for (int g = 0; g < kG; ++g) {
                const float4 w0 = *reinterpret_cast<const float4*>(&weight[0][g][r]);
                const float4 w1 = *reinterpret_cast<const float4*>(&weight[0][g][r + 4]);
                const float ws[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[g][0] += ws[i] * v[i].x, acc[g][1] += ws[i] * v[i].y;
                    acc[g][2] += ws[i] * v[i].z, acc[g][3] += ws[i] * v[i].w;
                }
            }
        }
        for (; r < row_end; ++r) {
            const float4 v = load_value(r);
            for (int g = 0; g < kG; ++g) {
                acc[g][0] += weight[0][g][r] * v.x, acc[g][1] += weight[0][g][r] * v.y;
                acc[g][2] += weight[0][g][r] * v.z, acc[g][3] += weight[0][g][r] * v.w;
            }
        }

        // Add the four row groups in a fixed order, ((0 + 2) + (1 + 3)), through shared memory.
        auto slot = [&](int buffer, int g) {
            return reinterpret_cast<float4*>(&shared[(buffer * kG + g) * kHeadDim]) + col;
        };
        auto store = [&](int buffer) {
            for (int g = 0; g < kG; ++g)
                *slot(buffer, g) = make_float4(acc[g][0], acc[g][1], acc[g][2], acc[g][3]);
        };
        auto add = [&](int buffer) {
            for (int g = 0; g < kG; ++g) {
                const float4 o = *slot(buffer, g);
                acc[g][0] += o.x, acc[g][1] += o.y, acc[g][2] += o.z, acc[g][3] += o.w;
            }
        };
        if (group >= 2)
            store(group - 2);
        __syncthreads();
        if (group < 2)
            add(group);
        __syncthreads();
        if (group == 1)
            store(0);
        __syncthreads();
        if (group == 0) {
            add(0);
            for (int g = 0; g < kG; ++g)
                *reinterpret_cast<float4*>(
                    &scratch[(int64_t{t * heads + kv * kG + g} * chunks + chunk) * kHeadDim + col * 4]) =
                    make_float4(acc[g][0], acc[g][1], acc[g][2], acc[g][3]);
        }
    }
}

// Attention over cell lists for wider launches than a window with 8 query heads per KV head: block (KV head, column t)
// takes every 128-cell chunk of column t's list and merges them itself, so nothing goes through device memory and the
// query is read once. The arithmetic is attention_cells_kernel's chunk by chunk, then attention_cells_combine_kernel's
// merge, so the bits are those of the two passes: per query head, the 256-term dot in four pieces added
// ((p0 + p1) + (p2 + p3)) times scale; the chunk maximum; exp(score - maximum) summed by 32 lanes, then a butterfly;
// the weighted sum of V in four groups of 32 cells added ((g0 + g2) + (g1 + g3)); and the chunks merged in ascending
// order. Only which threads do each step differs.
//
// Quad u (threads 4u .. 4u + 3) scores cells 4u .. 4u + 3 of a chunk for every query head, thread j of the quad the
// piece j of attention_cells_kernel (dimensions (4i + j) * 8 .. + 7, i = 0..7), so each query read serves four cells;
// its K reads run kColumnAhead segments ahead, across chunks. Lane l of warp w sums V over cells 32 (l / 8) .. + 31 of
// a chunk for dimensions 64 w + 8 (l % 8) .. + 7 of every query head, its V reads kColumnAhead steps of four cells
// ahead. Every chunk's weights stay in shared memory until the maximum over the chunks is known (80 KB: two blocks per
// SM).
constexpr int kColumnThreads = 128;
constexpr int kColumnSegments = kHeadDim / 32;  // 8-dimension segments of a piece; also 4-cell steps of a V group
constexpr int kColumnRing = 4;                  // K or V reads held in registers: one in use, the rest in flight
constexpr int kColumnAhead = kColumnRing - 1;
template <int kG>                 // query heads a block
constexpr size_t kColumnShared =  // query, weights, maxima, sums, merge scales, merged sums, blocks
    sizeof(float) * (kG * kHeadDim + kCellChunks * kG * (kChunk + 3) + kG) + sizeof(int) * kIndexTopBlocks;

// A 16-byte load issued where it stands: the compiler would otherwise move the K and V reads next to their use.
__device__ __forceinline__ uint4 load_ahead(const void* p) {
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ void halves_to_floats(const uint4& raw, float* f) {
    const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const float2 pair =
            __half22float2(__halves2half2(__ushort_as_half(words[e] & 0xffff), __ushort_as_half(words[e] >> 16)));
        f[2 * e] = pair.x, f[2 * e + 1] = pair.y;
    }
}

template <int kG, bool kPart = false, bool kFlat = false,
          bool kDense = false>  // kPart: heads h0 .. h0 + kG - 1 of each KV head's, not all of them
__global__ void __launch_bounds__(kColumnThreads, 2)
    attention_columns_kernel(const float* q, const float* gate, int64_t q_stride, const uint16_t* k_cache,
                             const uint16_t* v_cache, float* out, int heads, int kv_heads, int h0, float scale,
                             IndexCells cells, const int32_t* pages) {
    if constexpr (kFlat) {
        kv_heads = 2;
        q_stride = 512;
        pages = nullptr;
    }
    constexpr int kHalf = kG / 2, kQuarter = kG / 4, kRing = kColumnRing, kAhead = kColumnAhead;
    // query heads hb .. hb + kG - 1 of column t
    const int kv = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, lane = tid % kWarp, warp = tid / kWarp;
    if constexpr (!kPart)
        heads = kv_heads * kG, h0 = 0;
    const int hb = kPart ? kv * (heads / kv_heads) + h0 : kv * kG;
    // The query's reads go out first; nothing they wait for depends on them.
    float staged[kG * kHeadDim / kColumnThreads];
#pragma unroll
    for (int k = 0; k < kG * kHeadDim / kColumnThreads; ++k) {
        const int i = tid + k * kColumnThreads;
        staged[k] = q[(int64_t{t} * heads + hb + i / kHeadDim) * q_stride + i % kHeadDim];
    }
    const int nsel = cells.info[4 * t], tail = cells.info[4 * t + 1], ncells = cells.info[4 * t + 2];
    const int chunks = (ncells - 1) / kChunk + 1;
    extern __shared__ __align__(16) unsigned char dynamic[];
    float* const query = reinterpret_cast<float*>(dynamic);  // [kG][256]
    float* const weight = query + kG * kHeadDim;             // [chunks][kG][128]: scores, then exp(score - maximum)
    float* const peak = weight + chunks * kG * kChunk;       // [chunks][kG]: the chunk maximum
    float* const total = peak + chunks * kG;                 // [chunks][kG]: the sum of its weights
    float* const merge = total + chunks * kG;                // [chunks][kG]: exp(chunk maximum - maximum)
    float* const sum = merge + chunks * kG;                  // [kG]: the merged sum
    int* const blocks = reinterpret_cast<int*>(sum + kG);    // the column's selected blocks
    const int* list = cells.blocks + t * kIndexTopBlocks;    // where they are read from (shared memory once staged)
    const uint32_t row_len = kv_heads * kHeadDim;            // halves; a cache is under 2^31 bytes
    // Cells 4g .. 4g + 3 of the list are block g's four rows or four consecutive tail rows: cache rows first + 0..3,
    // where a cell past the list reads the column's last row, or with no tail cells the last complete block's (it is
    // never used). The block is read whether or not g is selected, so the read need not wait for the cell counts.
    const int last_row = kDense ? ncells - 1 : tail - 1 + max(ncells - kIndexPool * nsel, 0);
    const auto group_rows = [&](const uint16_t* cache, int g, const uint16_t** rows) {
        const int block = kDense ? g : list[min(g, kIndexTopBlocks - 1)];
        const int first = kDense || g < nsel ? block * kIndexPool : tail + kIndexPool * (g - nsel);
#pragma unroll
        for (int r = 0; r < kIndexPool; ++r)
            rows[r] = cache + static_cast<uint32_t>(kv_row(pages, min(first + r, last_row))) * row_len;
    };

    // Scores and softmax of every chunk. The quad reads each of its cells' K rows together (64 contiguous bytes per
    // segment); its pieces then add up in thread j for cell 4u + j.
    const int quad = tid / 4, piece = tid % 4;
    // The quad's K rows of chunk c and of the next chunk (the same rows when there is none), read kAhead segments
    // ahead; the segment loop is unrolled only kRing deep to keep the kernel's code small.
    const uint4* key[2][4];
    const auto key_rows = [&](int slot, int c) {
        const uint16_t* rows[kIndexPool];
        group_rows(k_cache + kv * kHeadDim + piece * 8, c * (kChunk / kIndexPool) + quad, rows);
#pragma unroll
        for (int s = 0; s < 4; ++s)
            key[slot][s] = reinterpret_cast<const uint4*>(rows[s]);
    };
    uint4 keys[kRing][4];
    const auto fetch_keys = [&](int slot, int segment) {  // piece j of segment i is uint4 4i + j; 8.. the next chunk's
#pragma unroll
        for (int s = 0; s < 4; ++s)
            keys[slot][s] = load_ahead(segment < kColumnSegments ? key[0][s] + 4 * segment
                                                                 : key[1][s] + 4 * (segment - kColumnSegments));
    };
    // Chunk c's softmax (its scores written and synced): warp w takes heads w, w + 4, ... side by side; lane l cells
    // l, l + 32, ...
    const auto softmax = [&](int c, int n) {
        float* const w = weight + c * kG * kChunk;
        float m[kQuarter], e[kQuarter];
#pragma unroll
        for (int h = 0; h < kQuarter; ++h)
            m[h] = -INFINITY, e[h] = 0.0f;
        for (int p = lane; p < n; p += kWarp)
#pragma unroll
            for (int h = 0; h < kQuarter; ++h)
                m[h] = fmaxf(m[h], w[(warp + 4 * h) * kChunk + p]);
#pragma unroll
        for (int h = 0; h < kQuarter; ++h)
            m[h] = warp_max(m[h]);
        for (int p = lane; p < n; p += kWarp)
#pragma unroll
            for (int h = 0; h < kQuarter; ++h) {
                float* const x = &w[(warp + 4 * h) * kChunk + p];
                *x = expf(*x - m[h]);
                e[h] += *x;
            }
#pragma unroll
        for (int h = 0; h < kQuarter; ++h) {
            e[h] = warp_sum(e[h]);
            if (lane == 0)
                peak[c * kG + warp + 4 * h] = m[h], total[c * kG + warp + 4 * h] = e[h];
        }
    };
    // The quads score the chunks; a last chunk of at most 32 cells is scored cell by cell instead (below).
    const int n_last = ncells - (chunks - 1) * kChunk;
    const int scored = n_last <= kChunk / 4 ? chunks - 1 : chunks;
    // The first K reads go out before the query and the list are stored.
    key_rows(0, 0);
    key_rows(1, min(1, chunks - 1));
#pragma unroll
    for (int i = 0; i < kAhead; ++i)
        fetch_keys(i, i);
#pragma unroll
    for (int k = 0; k < kG * kHeadDim / kColumnThreads; ++k)
        query[tid + k * kColumnThreads] = staged[k];
    if constexpr (!kDense)
        for (int i = tid; i < nsel; i += kColumnThreads)
            blocks[i] = list[i];
    __syncthreads();
    list = blocks;
    for (int c = 0; c < scored; ++c) {
        const int n = min(kChunk, ncells - c * kChunk);
        float dot[4][kG];
#pragma unroll
        for (int s = 0; s < 4; ++s)
#pragma unroll
            for (int g = 0; g < kG; ++g)
                dot[s][g] = 0.0f;
#pragma unroll 1
        for (int i0 = 0; i0 < kColumnSegments; i0 += kRing) {
            {  // among the scores, head warp + 4 (i0 / kRing) of the softmax of the chunk before (a whole one)
                const int g = warp + kColumnThreads / kWarp * (i0 / kRing);
                const bool valid = c > 0 && (kG == 8 || g < kG);  // kG == 4: the first segments' run has them all
                float* const wg = weight + ((c - 1) * kG + g) * kChunk + lane;
                float x[kChunk / kWarp], m = -INFINITY, e = 0.0f;
#pragma unroll
                for (int p = 0; p < kChunk / kWarp; ++p)
                    x[p] = valid ? wg[kWarp * p] : 0.0f, m = fmaxf(m, x[p]);
                m = warp_max(m);
#pragma unroll
                for (int p = 0; p < kChunk / kWarp; ++p) {
                    x[p] = expf(x[p] - m);
                    if (valid)
                        wg[kWarp * p] = x[p];
                    e += x[p];
                }
                e = warp_sum(e);
                if (valid && lane == 0)
                    peak[(c - 1) * kG + g] = m, total[(c - 1) * kG + g] = e;
            }
#pragma unroll
            for (int j = 0; j < kRing; ++j) {
                const int i = i0 + j;
                fetch_keys((j + kAhead) % kRing, i + kAhead);
                float k[4][8];
#pragma unroll
                for (int s = 0; s < 4; ++s)
                    halves_to_floats(keys[j][s], k[s]);
#pragma unroll
                for (int g = 0; g < kG; ++g) {
                    const float4* qv = reinterpret_cast<const float4*>(&query[g * kHeadDim + (i * 4 + piece) * 8]);
                    const float4 q0 = qv[0], q1 = qv[1];
#pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        dot[s][g] = __fadd_rn(
                            dot[s][g],
                            __fmaf_rn(q0.w, k[s][3],
                                      __fmaf_rn(q0.z, k[s][2], __fmaf_rn(q0.x, k[s][0], __fmul_rn(q0.y, k[s][1])))));
                        dot[s][g] = __fadd_rn(
                            dot[s][g],
                            __fmaf_rn(q1.w, k[s][7],
                                      __fmaf_rn(q1.z, k[s][6], __fmaf_rn(q1.x, k[s][4], __fmul_rn(q1.y, k[s][5])))));
                    }
                }
            }
        }
#pragma unroll
        for (int s = 0; s < 4; ++s)
            key[0][s] = key[1][s];
        key_rows(1, min(c + 2, chunks - 1));
        float* const w = weight + c * kG * kChunk;
        // pieces j and j ^ 1 add for cells j & 1 and (j & 1) + 2, then the two pairs for cell j
        const bool odd = piece & 1, upper = piece & 2;
#pragma unroll
        for (int g = 0; g < kG; ++g) {
            const float lo =
                __fadd_rn(odd ? dot[1][g] : dot[0][g], __shfl_xor_sync(0xffffffffu, odd ? dot[0][g] : dot[1][g], 1));
            const float hi =
                __fadd_rn(odd ? dot[3][g] : dot[2][g], __shfl_xor_sync(0xffffffffu, odd ? dot[2][g] : dot[3][g], 1));
            const float d = __fadd_rn(upper ? hi : lo, __shfl_xor_sync(0xffffffffu, upper ? lo : hi, 2));
            if (4 * quad + piece < n)
                w[g * kChunk + 4 * quad + piece] = __fmul_rn(d, scale);
        }
        __syncthreads();  // the softmax reads every quad's scores
    }
    // Weighted sums of V. Lane l sums cell group l / 8 of a chunk; the four groups of a lane's dimensions then add up
    // through two shuffles that halve the heads each lane keeps, so slot h of group k holds query head head_of(h, k)
    // and slots 0 .. kG / 4 - 1 end with the lane's merged heads.
    const int group = lane / 8, dim = kHeadDim / 4 * warp + 8 * (lane % 8);
    int head_of[kG];
#pragma unroll
    for (int h = 0; h < kG; ++h)
        head_of[h] =
            ((h < kHalf) == (group < 2) ? 0 : kHalf) + (group & 1 ? (h % kHalf + kQuarter) % kHalf : h % kHalf);
    uint4 values[kRing][4];
    const auto fetch_values = [&](int slot, int c, int step) {
        const uint16_t* rows[kIndexPool];
        group_rows(v_cache + kv * kHeadDim + dim, c * (kChunk / kIndexPool) + kChunk / 16 * group + step, rows);
#pragma unroll
        for (int r = 0; r < 4; ++r)
            values[slot][r] = load_ahead(rows[r]);
    };
    // The first V reads and the gates' sigmoids go before the last scores, softmax and merge statistics.
#pragma unroll
    for (int i = 0; i < kAhead; ++i)
        fetch_values(i, 0, i);
    float gates[kQuarter][8];
#pragma unroll
    for (int h = 0; h < kQuarter; ++h)
#pragma unroll
        for (int i = 0; i < 8; ++i)
            gates[h][i] = sigmoid(gate[(int64_t{t} * heads + hb + head_of[h]) * q_stride + dim + i]);
    if (scored < chunks) {
        if (scored > 0)
            softmax(scored - 1, kChunk);  // the chunk before's, which runs among the next chunk's scores otherwise
        // Warp w scores cells w, w + 4, ... of the last chunk; thread 4g + j of a warp takes head g and piece j, with
        // the quad's expressions.
        const int c = scored, j = tid % 4, g = tid / 4 % kG;
        for (int r = warp; r < n_last; r += kColumnThreads / kWarp) {
            const uint16_t* rows[kIndexPool];
            group_rows(k_cache + kv * kHeadDim + j * 8, c * (kChunk / kIndexPool) + r / kIndexPool, rows);
            const uint4* const row = reinterpret_cast<const uint4*>(rows[r % kIndexPool]);
            float d = 0.0f;
#pragma unroll
            for (int i = 0; i < kColumnSegments; ++i) {
                float k[8];
                halves_to_floats(row[4 * i], k);
                const float4* qv = reinterpret_cast<const float4*>(&query[g * kHeadDim + (i * 4 + j) * 8]);
                const float4 q0 = qv[0], q1 = qv[1];
                d = __fadd_rn(
                    d, __fmaf_rn(q0.w, k[3], __fmaf_rn(q0.z, k[2], __fmaf_rn(q0.x, k[0], __fmul_rn(q0.y, k[1])))));
                d = __fadd_rn(
                    d, __fmaf_rn(q1.w, k[7], __fmaf_rn(q1.z, k[6], __fmaf_rn(q1.x, k[4], __fmul_rn(q1.y, k[5])))));
            }
            d = __fadd_rn(d, __shfl_xor_sync(0xffffffffu, d, 1));
            d = __fadd_rn(d, __shfl_xor_sync(0xffffffffu, d, 2));
            if (j == 0)
                weight[(c * kG + g) * kChunk + r] = __fmul_rn(d, scale);
        }
        __syncthreads();
    }
    softmax(chunks - 1, n_last);
    __syncthreads();
    if (tid < kG) {  // attention_cells_combine_kernel's merge of the chunk statistics
        float m = -INFINITY;
        for (int c = 0; c < chunks; ++c)
            m = fmaxf(m, peak[c * kG + tid]);
        float s = 0.0f;
        for (int c = 0; c < chunks; ++c) {
            const float e = expf(peak[c * kG + tid] - m);
            merge[c * kG + tid] = e;
            s = __fmaf_rn(total[c * kG + tid], e, s);
        }
        sum[tid] = s;
    }
    __syncthreads();

    float merged[kQuarter][8] = {};
    for (int c = 0; c < chunks; ++c) {
        const int n = min(kChunk, ncells - c * kChunk);
        const int count = min(max(n - kChunk / 4 * group, 0), kChunk / 4), busy = min(n, kChunk / 4);
        const int c_next = min(c + 1, chunks - 1);  // the steps read ahead past the last chunk reread it
        const float* const w = weight + c * kG * kChunk + kChunk / 4 * group;
        float acc[kG][8] = {};
#pragma unroll 1
        for (int m0 = 0; m0 < kColumnSegments; m0 += kRing) {
            const float* wh[kG];  // this iteration's weights of each slot's head
#pragma unroll
            for (int h = 0; h < kG; ++h)
                wh[h] = w + head_of[h] * kChunk + 4 * m0;
#pragma unroll
            for (int j = 0; j < kRing; ++j) {
                const int m = m0 + j, ahead = m + kAhead;
                fetch_values((j + kAhead) % kRing, ahead < kColumnSegments ? c : c_next, ahead % kColumnSegments);
                if (4 * m >= busy)
                    continue;  // the whole warp is past its cells
                float v[4][8];
#pragma unroll
                for (int r = 0; r < 4; ++r)
                    halves_to_floats(values[j][r], v[r]);
#pragma unroll
                for (int h = 0; h < kG; ++h) {
                    const float4 w4 = *reinterpret_cast<const float4*>(wh[h] + 4 * j);
                    const float ws[4] = {w4.x, w4.y, w4.z, w4.w};
#pragma unroll
                    for (int r = 0; r < 4; ++r)
                        if (4 * m + r < count)
#pragma unroll
                            for (int e = 0; e < 8; ++e)
                                acc[h][e] = __fmaf_rn(ws[r], v[r][e], acc[h][e]);
                }
            }
        }
#pragma unroll
        for (int h = 0; h < kHalf; ++h)
#pragma unroll
            for (int e = 0; e < 8; ++e)
                acc[h][e] = __fadd_rn(acc[h][e], __shfl_xor_sync(0xffffffffu, acc[h + kHalf][e], 16));
#pragma unroll
        for (int h = 0; h < kQuarter; ++h)
#pragma unroll
            for (int e = 0; e < 8; ++e)
                acc[h][e] = __fadd_rn(acc[h][e], __shfl_xor_sync(0xffffffffu, acc[h + kQuarter][e], 8));
#pragma unroll
        for (int h = 0; h < kQuarter; ++h) {
            const float e = merge[c * kG + head_of[h]];
#pragma unroll
            for (int i = 0; i < 8; ++i)
                merged[h][i] = __fmaf_rn(acc[h][i], e, merged[h][i]);
        }
    }
#pragma unroll
    for (int h = 0; h < kQuarter; ++h) {
        const int64_t head = int64_t{t} * heads + hb + head_of[h];
        float r[8];
#pragma unroll
        for (int i = 0; i < 8; ++i)
            r[i] = __fmul_rn(__fdiv_rn(merged[h][i], sum[head_of[h]]), gates[h][i]);
        *reinterpret_cast<float4*>(out + head * kHeadDim + dim) = make_float4(r[0], r[1], r[2], r[3]);
        *reinterpret_cast<float4*>(out + head * kHeadDim + dim + 4) = make_float4(r[4], r[5], r[6], r[7]);
    }
}

// Pass 2 over cell lists: block (h, t) merges the chunks of query head h of column t, as attention_combine_kernel.
__global__ void __launch_bounds__(kThreads)
    attention_cells_combine_kernel(const float* gate, int64_t q_stride, const float* scratch, float* out, int heads,
                                   int chunks, int columns, IndexCells cells) {
    const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const int used = (cells.info[4 * t + 2] - 1) / kChunk + 1;
    const int head = t * heads + h;
    const float* stats = scratch + heads_scratch_offset(heads * columns, chunks);
    float peak = -INFINITY;
    for (int c = 0; c < used; ++c)
        peak = fmaxf(peak, stats[2 * (head * chunks + c)]);
    float sum = 0.0f, acc = 0.0f;
    for (int c = 0; c < used; ++c) {
        const float scale = expf(stats[2 * (head * chunks + c)] - peak);
        sum += stats[2 * (head * chunks + c) + 1] * scale;
        acc += scratch[(int64_t{head} * chunks + c) * kHeadDim + d] * scale;
    }
    out[head * kHeadDim + d] = acc / sum * sigmoid(gate[head * q_stride + d]);
}

// Pass 2. Block (h, t) merges the chunks of query head h of column t in ascending order and applies the gate.
__global__ void __launch_bounds__(kThreads)
    attention_combine_kernel(const float* gate, int64_t q_stride, const float* scratch, float* out, const int32_t* pos,
                             int heads, int chunks, int columns) {
    const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const int used = (*pos + t) / kChunk + 1;
    const int head = t * heads + h;
    const float* stats = scratch + heads_scratch_offset(heads * columns, chunks);
    float peak = -INFINITY;
    for (int c = 0; c < used; ++c)
        peak = fmaxf(peak, stats[2 * (head * chunks + c)]);
    float sum = 0.0f, acc = 0.0f;
    for (int c = 0; c < used; ++c) {
        const float scale = expf(stats[2 * (head * chunks + c)] - peak);
        sum += stats[2 * (head * chunks + c) + 1] * scale;
        acc += scratch[(int64_t{head} * chunks + c) * kHeadDim + d] * scale;
    }
    out[head * kHeadDim + d] = acc / sum * sigmoid(gate[head * q_stride + d]);
}

template <int kT, int kG>
void launch_chunks(const float* q, int64_t q_stride, const uint16_t* k_cache, const uint16_t* v_cache, float* scratch,
                   const int32_t* pos, int kv_heads, float scale, int chunks, int columns, cudaStream_t stream) {
    constexpr int kSharedBytes = (2 * kG * kHeadDim + kT * kG * kChunk) * sizeof(float);
    TORCH_CUDA_CHECK(cudaFuncSetAttribute(attention_chunk_kernel<kT, kG>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                          kSharedBytes));
    attention_chunk_kernel<kT, kG><<<dim3(kv_heads, chunks), kChunkThreads, kSharedBytes, stream>>>(
        q, q_stride, k_cache, v_cache, scratch, pos, kv_heads, scale, chunks, columns);
}

// Calls f.template operator()<kG>() with the query heads per KV head as a compile-time constant: 12
// (Qwen3.8-Flash-Next) or 8 (Qwen4-35B-A3B).
template <class F>
void with_group(int heads, int kv_heads, const char* name, F&& f) {
    if (heads == kv_heads * 12)
        f.template operator()<12>();
    else if (heads == kv_heads * 8)
        f.template operator()<8>();
    else
        throw Error(std::string(name) + " needs 8 or 12 query heads per KV head.");
}

}  // namespace

void rope_neox(float* x, int64_t head_stride, int heads, int n_rot, const int32_t* pos, float base, cudaStream_t stream,
               const Mrope* mrope) {
    if (mrope)
        rope_kernel<true><<<heads, n_rot / 2, 0, stream>>>(x, head_stride, n_rot, pos, base, mrope);
    else
        rope_kernel<false><<<heads, n_rot / 2, 0, stream>>>(x, head_stride, n_rot, pos, base, mrope);
}

void store_kv(const float* k, const float* v, uint16_t* k_cache, uint16_t* v_cache, int n, const int32_t* pos,
              cudaStream_t stream) {
    store_kv_kernel<<<blocks_for(n, kThreads), kThreads, 0, stream>>>(k, v, k_cache, v_cache, n, pos);
}

void qk_norm_rope_store(float* q, int64_t q_stride, const float* q_weight, float* k, const float* k_weight,
                        const float* v, uint16_t* k_cache, uint16_t* v_cache, int heads, int kv_heads, int n_rot,
                        const int32_t* pos, float base, float eps, int columns, cudaStream_t stream,
                        const int32_t* cache_row, const Mrope* mrope, const int32_t* pages) {
    const auto kernel = mrope ? qk_norm_rope_store_kernel<true> : qk_norm_rope_store_kernel<false>;
    const int blocks = static_cast<int>((int64_t{columns} * (heads + kv_heads) + kNormHeads - 1) / kNormHeads);
    kernel<<<blocks, kThreads, 0, stream>>>(q, q_stride, q_weight, k, k_weight, v, k_cache, v_cache, heads, kv_heads,
                                            n_rot, pos, base, eps, columns, cache_row, mrope, pages);
}

int64_t attention_scratch_floats(int heads, int max_ctx, int columns) {
    return int64_t{heads} * columns * chunk_count(max_ctx) * (kHeadDim + 2);
}

int64_t attention_cells_scratch_floats(int heads, int kv_heads, int columns) {
    if (columns > kMaxColumns && (heads == kv_heads * 8 || heads == kv_heads * 12))
        columns = kMaxColumns;  // attention_columns_kernel's launches need none; a window of the same buffers does
    return int64_t{heads} * columns * kCellChunks * (kHeadDim + 2);
}

void attention_decode_cells(const float* q, const float* gate, int64_t q_stride, const uint16_t* k_cache,
                            const uint16_t* v_cache, float* out, float* scratch, const int32_t* pos, int heads,
                            int kv_heads, float scale, const IndexCells& cells, int columns, cudaStream_t stream,
                            const int32_t* pages, int visible) {
    if (columns < 1 || columns > 65535)
        throw Error("attention_decode_cells takes 1 to 65,535 columns.");
    // A whole column per block (prefill batches): the 8 query heads of a KV head; of 12, the first 8 and the last 4 in
    // a second launch (a block of 12 would hold 120 KB of weights: one block of 4 warps an SM; blocks of 4 read each
    // K and V row three times).
    const auto columns_kernel = [&]<int kG, bool kPart, bool kFlat = false, bool kDense = false>(int h0) {
        const auto kernel = attention_columns_kernel<kG, kPart, kFlat, kDense>;
        TORCH_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                              static_cast<int>(kColumnShared<kG>)));
        kernel<<<dim3(kv_heads, columns), kColumnThreads, kColumnShared<kG>, stream>>>(
            q, gate, q_stride, k_cache, v_cache, out, heads, kv_heads, h0, scale, cells, pages);
    };
    // A short Qwen4 prompt in a contiguous cache. Before the index drops any
    // block, the cell number is the cache row. Longer lists use the selected blocks.
    // Smaller batches and longer contexts did not consistently benefit on Orin.
    if (columns >= 32 && !pages && heads == 16 && kv_heads == 2 && q_stride == 512 && visible >= columns &&
        visible <= 6144) {
        if (visible <= kIndexPool * kIndexTopBlocks)
            return columns_kernel.template operator()<8, false, true, true>(0);
        return columns_kernel.template operator()<8, false, true>(0);
    }
    if (columns > kMaxColumns && heads == kv_heads * 8)
        return columns_kernel.template operator()<8, false>(0);
    if (columns > kMaxColumns && heads == kv_heads * 12) {
        columns_kernel.template operator()<8, true>(0);
        columns_kernel.template operator()<4, true>(8);
        return;
    }
    with_group(heads, kv_heads, "attention_decode_cells", [&]<int kG>() {
        constexpr size_t kShared = (2 * kG * kHeadDim + kG * kChunk) * sizeof(float);
        attention_cells_kernel<kG><<<dim3(kv_heads, columns, kCellChunks), kChunkThreads, kShared, stream>>>(
            q, q_stride, k_cache, v_cache, scratch, pos, kv_heads, scale, kCellChunks, columns, cells, pages);
    });
    attention_cells_combine_kernel<<<dim3(heads, columns), kThreads, 0, stream>>>(gate, q_stride, scratch, out, heads,
                                                                                  kCellChunks, columns, cells);
}

void attention_decode(const float* q, const float* gate, int64_t q_stride, const uint16_t* k_cache,
                      const uint16_t* v_cache, float* out, float* scratch, const int32_t* pos, int heads, int kv_heads,
                      float scale, int max_ctx, int columns, cudaStream_t stream) {
    if (columns < 1 || columns > kMaxColumns)
        throw Error("attention_decode takes 1 to 8 columns.");
    const int chunks = chunk_count(max_ctx);
    with_group(heads, kv_heads, "attention_decode", [&]<int kG>() {
        if (columns == 1)
            launch_chunks<1, kG>(q, q_stride, k_cache, v_cache, scratch, pos, kv_heads, scale, chunks, columns, stream);
        else if (columns == 2)
            launch_chunks<2, kG>(q, q_stride, k_cache, v_cache, scratch, pos, kv_heads, scale, chunks, columns, stream);
        else if (columns <= 4)
            launch_chunks<4, kG>(q, q_stride, k_cache, v_cache, scratch, pos, kv_heads, scale, chunks, columns, stream);
        else
            launch_chunks<8, kG>(q, q_stride, k_cache, v_cache, scratch, pos, kv_heads, scale, chunks, columns, stream);
    });
    attention_combine_kernel<<<dim3(heads, columns), kThreads, 0, stream>>>(gate, q_stride, scratch, out, pos, heads,
                                                                            chunks, columns);
}

}  // namespace torch::kernels

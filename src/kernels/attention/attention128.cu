// The query and key norms, the rotation and the F16 K/V store of Muse Glimmer's attention blocks (heads of 128
// dimensions), in one launch. attention.h describes the function; tests/parity/attention128_test.cpp checks it. The
// attention itself is kernels/window's.
#include <algorithm>

#include "core/cuda_check.h"
#include "core/error.h"
#include "kernels/attention/attention.h"
#include "kernels/common.cuh"

namespace torch::kernels {
namespace {

constexpr int kDim = 128;  // head dimensions
constexpr int kThreads = 256;
constexpr int kNormHeads = kThreads / kWarp;

// The cache row of position p: its page's row with a page table, else p.
__device__ __forceinline__ int kv_row(const int32_t* pages, int p) {
    return pages ? pages[p / kKvPageRows] * kKvPageRows + p % kKvPageRows : p;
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
    const int p = pos[column];  // its rows go to cache row pos[0] + column: a tree's columns share positions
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
    const int64_t at = int64_t{kv_row(pages, *pos + column)} * kv_heads * kDim + kv * kDim;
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

constexpr int kPathColumns = 64;

struct KeepPath {
    uint16_t* caches[kKeepCaches];
    int32_t path[kPathColumns];
};

// A block per cache, the path's rows in order. Each thread moves the same 16-byte pieces of every row, so it reads a
// row before it overwrites it when a later destination is an earlier source.
__global__ void keep_path_kernel(KeepPath a, const int32_t* pages, int p, int n, int row_pieces) {
    auto* const cache = reinterpret_cast<uint4*>(a.caches[blockIdx.x]);
    for (int i = 1; i < n; ++i) {
        if (a.path[i] == i)
            continue;
        const int64_t from = int64_t{kv_row(pages, p + a.path[i])} * row_pieces,
                      to = int64_t{kv_row(pages, p + i)} * row_pieces;
        for (int j = static_cast<int>(threadIdx.x); j < row_pieces; j += static_cast<int>(blockDim.x))
            cache[to + j] = cache[from + j];
    }
}

}  // namespace

void kv_keep_path(uint16_t* const* caches, int count, const int32_t* pages, int p, const int32_t* path, int n,
                  int kv_heads, cudaStream_t stream) {
    if (count < 1 || count > kKeepCaches || n < 1 || n > kPathColumns || path[0] != 0)
        throw Error(
            "kv_keep_path takes 1 to 256 caches and a path of 1 to 64 columns from column 0; this is a bug in "
            "the engine.");
    KeepPath a{};
    std::copy_n(caches, count, a.caches);
    std::copy_n(path, n, a.path);
    keep_path_kernel<<<count, kThreads, 0, stream>>>(a, pages, p, n, kv_heads * kDim * 2 / 16);
    TORCH_CUDA_CHECK(cudaGetLastError());
}

void qk_norm_rope_store_128(float* q, const float* q_weight, float* k, const float* k_weight, const float* v,
                            uint16_t* k_cache, uint16_t* v_cache, int heads, int kv_heads, bool rope,
                            const int32_t* pos, float base, float eps, int columns, cudaStream_t stream,
                            const int32_t* pages) {
    const int blocks = static_cast<int>((int64_t{columns} * (heads + kv_heads) + kNormHeads - 1) / kNormHeads);
    norm_rope_store_kernel<<<blocks, kThreads, 0, stream>>>(q, q_weight, k, k_weight, v, k_cache, v_cache, heads,
                                                            kv_heads, rope, pos, base, eps, columns, pages);
}

}  // namespace torch::kernels

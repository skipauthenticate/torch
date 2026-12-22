// A decode window's matrix products on Q8_0 weights in tensor-core tiles (window.h).
//
// A warp takes kMT tiles and every column of the window in n-tiles of 8, keeping kD groups of 4 units in flight in
// registers: the weights stream once, around L1. Up to 16 columns each warp reads its activations from L2; wider
// windows stage them in shared memory 16 units at a time for a block of 4 warps, so a block fetches each activation
// byte once instead of each warp.
#include <cuda_fp16.h>

#include <algorithm>

#include "core/cuda_check.h"
#include "core/error.h"
#include "kernels/common.cuh"
#include "kernels/window/window.h"

namespace torch::kernels {
namespace {

constexpr int kGroupBytes = 2176;           // 4 units of a tile: 2,048 bytes of A fragments, then 128 of scales
constexpr int kMagic = 0x4B400000;          // 1.5 * 2^23 as F32 bits (window.h)
constexpr float kMagicValue = 12582912.0f;  // 1.5 * 2^23
constexpr int kStageUnits = 16;             // units of activations a staged block holds at a time
constexpr int kDirectWarps = 2, kStagedWarps = 4;

// Weights are read once: no L1 allocation, read-only path.
__device__ __forceinline__ uint4 load_streamed(const uint8_t* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

// d = 1.5 * 2^23 + (the exact int32 dot product of a's 16 x 32 and b's 32 x 8 int8), as F32 bits.
__device__ __forceinline__ void mma_s8(int (&d)[4], const uint4& a, uint2 b) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%10,%10,%10,%10};"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y), "r"(kMagic));
}

struct Args {
    const uint8_t* w[kWindowMaxParts];
    float* y[kWindowMaxParts];
    int rows[kWindowMaxParts];
    int first[kWindowMaxParts + 1];  // each part's first work item, then the total (window_swiglu_q8: one part)
    int units;
    Q8Columns x;
    Q8Columns h;  // window_swiglu_q8's output
};

// kSwiglu: item i is tile i of the gate (m = 0) and of the up matrix (m = 1); two warps of a block make one 32-row
// unit of h. Otherwise item i of part p is tiles kMT (i - first[p]) .. of it; a tile past the part's end reads its
// first tile and is not stored.
template <int kNT, int kMT, int kD, bool kStaged, bool kSwiglu>
__global__ void __launch_bounds__((kStaged ? kStagedWarps : kDirectWarps) * kWarp) window_kernel(Args a) {
    constexpr int kWarps = kStaged ? kStagedWarps : kDirectWarps;
    static_assert(!kSwiglu || kMT == 2, "SwiGLU items are a gate tile and an up tile");
    extern __shared__ __align__(16) uint8_t stage[];
    const int warp = threadIdx.x / kWarp, lane = threadIdx.x % kWarp, g = lane / 4, t = lane % 4;
    const int item = blockIdx.x * kWarps + warp;
    const bool active = item < a.first[kWindowMaxParts];  // an idle warp still stages and meets the barriers
    if constexpr (!kStaged && !kSwiglu) {
        if (!active)
            return;
    }
    const int groups = a.units / 4;
    const size_t tile_bytes = size_t{544} * static_cast<size_t>(a.units);

    int part = 0, tile = 0;
    const uint8_t* src[kMT];
    bool stored[kMT];
    if constexpr (kSwiglu) {
        tile = active ? item : 0;
#pragma unroll
        for (int m = 0; m < kMT; ++m)
            src[m] = a.w[m] + static_cast<size_t>(tile) * tile_bytes, stored[m] = active;
    } else {
        while (part + 1 < kWindowMaxParts && item >= a.first[part + 1])
            ++part;
        tile = active ? (item - a.first[part]) * kMT : 0;
#pragma unroll
        for (int m = 0; m < kMT; ++m) {
            stored[m] = active && (tile + m) * 16 < a.rows[part];
            src[m] = a.w[part] + static_cast<size_t>(stored[m] ? tile + m : tile) * tile_bytes;
        }
    }

    float acc[kMT][kNT][4];
#pragma unroll
    for (int m = 0; m < kMT; ++m)
#pragma unroll
        for (int n = 0; n < kNT; ++n)
#pragma unroll
            for (int q = 0; q < 4; ++q)
                acc[m][n][q] = 0.0f;
    uint4 wb[kD][kMT][5];  // groups in flight: 4 units of A fragments, then the scales of rows g and g + 8
    const auto load = [&](uint4(&b)[kMT][5], int j) {
#pragma unroll
        for (int m = 0; m < kMT; ++m) {
            const uint8_t* p = src[m] + static_cast<size_t>(j) * kGroupBytes;
#pragma unroll
            for (int i = 0; i < 4; ++i)
                b[m][i] = load_streamed(p + 512 * i + 16 * lane);
            b[m][4] = load_streamed(p + 2048 + 16 * g);
        }
    };
    // One unit's products with every column: its B fragments and scales at q and d (global or staged memory).
    const auto unit = [&](const uint4(&b)[kMT][5], int i, const uint8_t* q, const float* d) {
        float dw[kMT][2], dm[kMT][2];  // rows g and g + 8: the scale, and -(scale * 1.5 * 2^23), exact
#pragma unroll
        for (int m = 0; m < kMT; ++m) {
            const uint32_t s = i == 0 ? b[m][4].x : i == 1 ? b[m][4].y : i == 2 ? b[m][4].z : b[m][4].w;
            dw[m][0] = f16_to_f32(static_cast<uint16_t>(s & 0xffff));
            dw[m][1] = f16_to_f32(static_cast<uint16_t>(s >> 16));
            dm[m][0] = -__fmul_rn(dw[m][0], kMagicValue), dm[m][1] = -__fmul_rn(dw[m][1], kMagicValue);
        }
#pragma unroll
        for (int n = 0; n < kNT; ++n) {
            const auto* qp = reinterpret_cast<const uint2*>(q + (8 * n + g) * 32 + 8 * t);
            const auto* dp = reinterpret_cast<const float2*>(d + 8 * n + 2 * t);
            uint2 bq;
            float2 dx;
            if constexpr (kStaged)
                bq = *qp, dx = *dp;
            else
                bq = __ldg(qp), dx = __ldg(dp);
#pragma unroll
            for (int m = 0; m < kMT; ++m) {
                int s[4];
                mma_s8(s, b[m][i], bq);
#pragma unroll
                for (int k = 0; k < 4; ++k) {  // t = RN(dw * isum), then acc += dx * t rounded once
                    const float tk = __fmaf_rn(dw[m][k / 2], __int_as_float(s[k]), dm[m][k / 2]);
                    acc[m][n][k] = __fmaf_rn(k % 2 == 0 ? dx.x : dx.y, tk, acc[m][n][k]);
                }
            }
        }
    };

    if (active) {
#pragma unroll
        for (int k = 0; k < kD; ++k)
            if (k < groups)
                load(wb[k], k);
    }
    if constexpr (!kStaged) {
        for (int j0 = 0; j0 < groups; j0 += kD) {
#pragma unroll
            for (int k = 0; k < kD; ++k) {
                const int j = j0 + k;
                if (j < groups) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const size_t cell = static_cast<size_t>(4 * j + i) * static_cast<size_t>(a.x.stride);
                        unit(wb[k], i, a.x.q + cell * 32, a.x.d + cell);
                    }
                    if (j + kD < groups)
                        load(wb[k], j + kD);
                }
            }
        }
    } else {
        static_assert(4 % kD == 0, "the ring of groups in flight wraps within a stage");
        constexpr int kCols = 8 * kNT;
        uint8_t* const sq = stage;                                                     // [16 units][kCols][32 bytes]
        float* const sd = reinterpret_cast<float*>(stage + kStageUnits * kCols * 32);  // [16 units][kCols]
        for (int j0 = 0; j0 < groups; j0 += kStageUnits / 4) {
            const int units = min(kStageUnits, a.units - 4 * j0);
            __syncthreads();  // every warp is done with the last stage
            for (int c = threadIdx.x; c < units * kCols * 2; c += kWarps * kWarp) {
                const int u = c / (2 * kCols), r = c % (2 * kCols);
                reinterpret_cast<uint4*>(sq)[c] = __ldg(reinterpret_cast<const uint4*>(
                    a.x.q + (static_cast<size_t>(4 * j0 + u) * static_cast<size_t>(a.x.stride)) * 32 + 16 * r));
            }
            for (int c = threadIdx.x; c < units * kCols / 4; c += kWarps * kWarp) {
                const int u = c / (kCols / 4), r = c % (kCols / 4);
                reinterpret_cast<float4*>(sd)[c] = __ldg(reinterpret_cast<const float4*>(
                    a.x.d + static_cast<size_t>(4 * j0 + u) * static_cast<size_t>(a.x.stride) + 4 * r));
            }
            __syncthreads();
            if (!active)
                continue;
#pragma unroll
            for (int jj = 0; jj < kStageUnits / 4; ++jj) {
                const int k = jj % kD, j = j0 + jj;
                if (j < groups) {
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                        unit(wb[k], i, sq + (4 * jj + i) * kCols * 32, sd + (4 * jj + i) * kCols);
                    if (j + kD < groups)
                        load(wb[k], j + kD);
                }
            }
        }
    }

    const int columns = a.x.columns;
    if constexpr (!kSwiglu) {
        if (!active)
            return;
        const int rows = a.rows[part];
#pragma unroll
        for (int m = 0; m < kMT; ++m)
#pragma unroll
            for (int n = 0; n < kNT; ++n)
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int row = (tile + m) * 16 + g + 8 * (k / 2), col = 8 * n + 2 * t + k % 2;
                    if (stored[m] && col < columns)
                        a.y[part][static_cast<size_t>(col) * static_cast<size_t>(rows) + static_cast<size_t>(row)] =
                            acc[m][n][k];
                }
    } else {
        // h = silu(g) * u, then each column's 32-row Q8 block of h as quantize_q8 makes it: the largest magnitude
        // over this warp's 16 rows (lanes g = 0 .. 7), then over the pair of warps through shared memory.
        __shared__ float amax_of[kWarps][8 * kNT];
        float hv[kNT][4], amax[kNT][2];
#pragma unroll
        for (int n = 0; n < kNT; ++n) {
#pragma unroll
            for (int k = 0; k < 4; ++k)
                hv[n][k] = silu(acc[0][n][k]) * acc[1][n][k];
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                float v = fmaxf(fabsf(hv[n][e]), fabsf(hv[n][2 + e]));
#pragma unroll
                for (int offset = 4; offset < kWarp; offset <<= 1)
                    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
                amax[n][e] = v;
            }
        }
        if (g == 0) {
#pragma unroll
            for (int n = 0; n < kNT; ++n)
#pragma unroll
                for (int e = 0; e < 2; ++e)
                    amax_of[warp][8 * n + 2 * t + e] = amax[n][e];
        }
        __syncthreads();
        if (!active)
            return;
        const int unit_h = tile / 2, half = tile % 2;
#pragma unroll
        for (int n = 0; n < kNT; ++n)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int col = 8 * n + 2 * t + e;
                if (col >= columns)
                    continue;
                const float m = fmaxf(amax[n][e], amax_of[warp ^ 1][col]);
                const float d = m / 127.0f;  // as quantize_q8_values (gemv/q8.cuh)
                const size_t cell = static_cast<size_t>(unit_h) * static_cast<size_t>(a.h.stride) + col;
#pragma unroll
                for (int k = e; k < 4; k += 2) {
                    const int r = 16 * half + g + 8 * (k / 2), word = r / 4;
                    const int q = m == 0.0f ? 0 : static_cast<int>(roundf(hv[n][k] / d));
                    a.h.q[cell * 32 + 4 * (word < 4 ? 2 * word : 2 * word - 7) + r % 4] =
                        static_cast<uint8_t>(static_cast<int8_t>(q));
                }
                if (half == 0 && g == 0)
                    a.h.d[cell] = __half2float(__float2half_rn(d));
            }
    }
}

template <int kNT, int kMT, int kD, bool kStaged, bool kSwiglu>
void launch(Args a, int parts, cudaStream_t stream) {
    constexpr int kWarps = kStaged ? kStagedWarps : kDirectWarps, kTiles = kSwiglu ? 1 : kMT;  // tiles an item
    int items = 0;
    for (int p = 0; p < kWindowMaxParts; ++p) {
        a.first[p] = items;
        if (p < parts)
            items += (a.rows[p] / 16 + kTiles - 1) / kTiles;
    }
    a.first[kWindowMaxParts] = items;
    const size_t smem = kStaged ? size_t{kStageUnits} * 8 * kNT * (32 + sizeof(float)) : 0;
    window_kernel<kNT, kMT, kD, kStaged, kSwiglu><<<blocks_for(items, kWarps), kWarps * kWarp, smem, stream>>>(a);
}

// The width rule (measured, lab gd_window 2026-12-20): direct up to 16 columns, staged above, tile pairs at 64.
template <bool kSwiglu>
void launch_width(const Args& a, int parts, cudaStream_t stream) {
    const int columns = a.x.columns;
    constexpr int kNarrowMT = kSwiglu ? 2 : 1, kNarrowD = kSwiglu ? 2 : 4;
    if (columns <= 8)
        launch<1, kNarrowMT, kNarrowD, false, kSwiglu>(a, parts, stream);
    else if (columns <= 16)
        launch<2, kNarrowMT, kNarrowD, false, kSwiglu>(a, parts, stream);
    else if (columns <= 32)
        launch<4, kNarrowMT, 2, true, kSwiglu>(a, parts, stream);
    else
        launch<8, 2, 2, true, kSwiglu>(a, parts, stream);
}

// The tiles of `count` 16-row tiles copied raw into `raw`, written back to `w` in tile order: one thread a 16-byte
// chunk of the tiled layout.
__global__ void tile_q8_0_kernel(const uint8_t* raw, uint8_t* w, int units, int64_t chunks) {
    const int64_t i = blockIdx.x * int64_t{blockDim.x} + threadIdx.x;
    if (i >= chunks)
        return;
    const int64_t per_tile = int64_t{units} / 4 * 136;
    const int64_t tile = i / per_tile;
    const int j = static_cast<int>(i % per_tile / 136), c = static_cast<int>(i % per_tile % 136);
    const size_t row_bytes = size_t{34} * static_cast<size_t>(units);
    const uint8_t* rows = raw + static_cast<size_t>(tile) * 16 * row_bytes;
    uint8_t v[16];
    if (c < 128) {  // unit 4j + i's A fragment for lane l = 4g + t
        const int u = 4 * j + c / 32, g = c % 32 / 4, t = c % 4;
        const uint8_t* lo = rows + static_cast<size_t>(g) * row_bytes + 34 * u + 2;
        const uint8_t* hi = lo + 8 * row_bytes;
        for (int k = 0; k < 4; ++k) {
            v[k] = lo[4 * t + k], v[4 + k] = hi[4 * t + k];
            v[8 + k] = lo[16 + 4 * t + k], v[12 + k] = hi[16 + 4 * t + k];
        }
    } else {  // the scales of rows g and g + 8 for the group's four units
        const int g = c - 128;
        for (int k = 0; k < 4; ++k) {
            const uint8_t* lo = rows + static_cast<size_t>(g) * row_bytes + 34 * (4 * j + k);
            const uint8_t* hi = lo + 8 * row_bytes;
            v[4 * k] = lo[0], v[4 * k + 1] = lo[1], v[4 * k + 2] = hi[0], v[4 * k + 3] = hi[1];
        }
    }
    uint4 out;
    memcpy(&out, v, 16);
    reinterpret_cast<uint4*>(w + static_cast<size_t>(tile) * 544 * static_cast<size_t>(units))[i % per_tile] = out;
}

}  // namespace

void tile_q8_0(uint8_t* w, int rows, int cols, uint8_t* scratch, size_t scratch_bytes, cudaStream_t stream) {
    const size_t tile_bytes = size_t{17} * static_cast<size_t>(cols);  // 16 rows of cols / 32 blocks of 34 bytes
    if (!window_q8_fits(rows, cols) || scratch_bytes < tile_bytes)
        throw Error("tile_q8_0 takes rows a multiple of 16, cols a multiple of 128 and a tile of scratch.");
    const int tiles = rows / 16, per_pass = static_cast<int>(std::min<size_t>(scratch_bytes / tile_bytes, tiles));
    for (int first = 0; first < tiles; first += per_pass) {
        const int n = std::min(per_pass, tiles - first);
        uint8_t* at = w + static_cast<size_t>(first) * tile_bytes;
        TORCH_CUDA_CHECK(cudaMemcpyAsync(scratch, at, static_cast<size_t>(n) * tile_bytes, cudaMemcpyDefault, stream));
        const int64_t chunks = int64_t{n} * (cols / 128) * 136;
        tile_q8_0_kernel<<<blocks_for(chunks, 256), 256, 0, stream>>>(scratch, at, cols / 32, chunks);
    }
    TORCH_CUDA_CHECK(cudaGetLastError());
}

void window_q8(const WindowPart* parts, int count, int cols, const Q8Columns& x, cudaStream_t stream) {
    if (count < 1 || count > kWindowMaxParts || x.columns < 1 || x.columns > kWindowMaxColumns || x.units != cols / 32)
        throw Error(
            "window_q8 takes 1 to 4 parts and 1 to 64 columns of cols / 32 units; this is a bug in the engine.");
    Args a{};
    for (int p = 0; p < count; ++p) {
        if (!window_q8_fits(parts[p].rows, cols))
            throw Error("window_q8 takes the shapes window_q8_fits names; this is a bug in the engine.");
        a.w[p] = parts[p].w, a.y[p] = parts[p].y, a.rows[p] = parts[p].rows;
    }
    a.units = cols / 32, a.x = x;
    launch_width<false>(a, count, stream);
}

void window_swiglu_q8(const uint8_t* gate, const uint8_t* up, int rows, int cols, const Q8Columns& x,
                      const Q8Columns& h, cudaStream_t stream) {
    if (!window_q8_fits(rows, cols) || rows % 32 != 0 || x.columns < 1 || x.columns > kWindowMaxColumns ||
        x.units != cols / 32 || h.units != rows / 32 || h.columns != x.columns)
        throw Error(
            "window_swiglu_q8 takes rows a multiple of 32 and h of rows / 32 units; this is a bug in the "
            "engine.");
    Args a{};
    a.w[0] = gate, a.w[1] = up, a.rows[0] = rows;
    a.units = cols / 32, a.x = x, a.h = h;
    launch_width<true>(a, 1, stream);
}

}  // namespace torch::kernels

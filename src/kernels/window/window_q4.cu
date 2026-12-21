// A decode window's matrix products on 4-bit weights on the model's own INT4 grid (window.h): Q4_K matrices whose
// super-blocks carry one scale and one min for all 8 sub-blocks, re-laid in place into tensor-core tiles.
//
// A warp takes kMT tiles and every column of the window in n-tiles of 8, kD groups of 256 in flight in registers.
// Up to 16 columns each warp reads its activations from L2; wider windows stage a group's activations in shared
// memory for a block of 4 warps, double-buffered with cp.async (one barrier a group).
#include <cuda_fp16.h>

#include <algorithm>

#include "core/cuda_check.h"
#include "core/error.h"
#include "formats/dequant.h"
#include "kernels/common.cuh"
#include "kernels/window/window.h"

namespace torch::kernels {
namespace {

constexpr int kQ4BlockBytes = 144;          // GGUF Q4_K: d, dmin (F16), 12 bytes of 6-bit scales and mins, 128 of codes
constexpr int kGroupBytes = 2144;           // a tile's 256 columns: 2,048 bytes of codes, 64 of d and dmin, 32 of sc, m
constexpr int kMagic = 0x4B400000;          // 1.5 * 2^23 as F32 bits (window.h)
constexpr float kMagicValue = 12582912.0f;  // 1.5 * 2^23
constexpr int kDirectWarps = 2, kStagedWarps = 4;

// Weights are read once: no L1 allocation, read-only path.
__device__ __forceinline__ uint4 load_streamed16(const uint8_t* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}
__device__ __forceinline__ uint2 load_streamed8(const uint8_t* p) {
    uint2 v;
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}
__device__ __forceinline__ uint32_t load_streamed4(const uint8_t* p) {
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

// d += a (16 x 32 codes 0-15 as u8) times b (32 x 8 int8): the exact int32 dot products on top of d.
__device__ __forceinline__ void mma_u8s8(int (&d)[4], const uint4& a, uint2 b) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}

__device__ __forceinline__ void cp16(void* dst, const void* src) {
    const auto d = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(d), "l"(src));
}

struct Args {
    const uint8_t* w[kWindowMaxParts];
    float* y[kWindowMaxParts];
    int rows[kWindowMaxParts];
    int first[kWindowMaxParts + 1];  // each part's first work item, then the total
    int groups;                      // cols / 256
    Q8Blocks x;
};

// A tile's share of a group in a lane's registers: units 2p and 2p + 1's codes in q[p], then rows g and g + 8's d and
// dmin (F16 pairs), and their sc and m.
struct Group {
    uint4 q[4];
    uint2 dd;
    uint32_t sm;
};

// Item i of part p is tiles kMT (i - first[p]) ..; a tile past the part's end reads its first tile and is not stored.
template <int kNT, int kMT, int kD, bool kStaged>
__global__ void __launch_bounds__((kStaged ? kStagedWarps : kDirectWarps) * kWarp) window_q4_kernel(Args a) {
    constexpr int kWarps = kStaged ? kStagedWarps : kDirectWarps, kCols = 8 * kNT;
    constexpr int kCodeBytes = 8 * kCols * 32, kStageBytes = kCodeBytes + 2 * kCols * sizeof(float);
    extern __shared__ __align__(16) uint8_t stage[];  // two buffers: [8 units][kCols][32 bytes], [kCols] s, [kCols] e
    const int warp = threadIdx.x / kWarp, lane = threadIdx.x % kWarp, g = lane / 4, t = lane % 4;
    const int item = blockIdx.x * kWarps + warp;
    const bool active = item < a.first[kWindowMaxParts];  // an idle warp still stages and meets the barriers
    if constexpr (!kStaged) {
        if (!active)
            return;
    }
    const int groups = a.groups;
    const size_t tile_bytes = size_t{kGroupBytes} * static_cast<size_t>(groups);
    int part = 0;
    while (part + 1 < kWindowMaxParts && item >= a.first[part + 1])
        ++part;
    const int tile = active ? (item - a.first[part]) * kMT : 0;
    const uint8_t* src[kMT];
    bool stored[kMT];
#pragma unroll
    for (int m = 0; m < kMT; ++m) {
        stored[m] = active && (tile + m) * 16 < a.rows[part];
        src[m] = a.w[part] + static_cast<size_t>(stored[m] ? tile + m : tile) * tile_bytes;
    }

    float acc[kMT][kNT][4];
#pragma unroll
    for (int m = 0; m < kMT; ++m)
#pragma unroll
        for (int n = 0; n < kNT; ++n)
#pragma unroll
            for (int k = 0; k < 4; ++k)
                acc[m][n][k] = 0.0f;
    Group wb[kD][kMT];
    const auto load = [&](Group(&b)[kMT], int j) {
#pragma unroll
        for (int m = 0; m < kMT; ++m) {
            const uint8_t* p = src[m] + static_cast<size_t>(j) * kGroupBytes;
#pragma unroll
            for (int i = 0; i < 4; ++i)
                b[m].q[i] = load_streamed16(p + 512 * i + 16 * lane);
            b[m].dd = load_streamed8(p + 2048 + 8 * g);
            b[m].sm = load_streamed4(p + 2112 + 4 * g);
        }
    };
    // A group's products: unit i's activations at q + i * qs * 32, the columns' scales at s and sums at e.
    const auto group = [&](const Group(&b)[kMT], const uint8_t* q, int qs, const float* s, const float* e) {
        float ds[kMT][2], nds[kMT][2], ndm[kMT][2];  // rows g and g + 8: d * sc, -(that * 1.5 * 2^23), -(dmin * m)
#pragma unroll
        for (int m = 0; m < kMT; ++m)
#pragma unroll
            for (int h = 0; h < 2; ++h) {  // all exact: an F16 times a 6-bit integer, then times 3 * 2^22
                const uint32_t sm = b[m].sm >> 8 * h;
                ds[m][h] =
                    __fmul_rn(f16_to_f32(static_cast<uint16_t>(b[m].dd.x >> 16 * h)), static_cast<float>(sm & 0xff));
                nds[m][h] = -__fmul_rn(ds[m][h], kMagicValue);
                ndm[m][h] = -__fmul_rn(f16_to_f32(static_cast<uint16_t>(b[m].dd.y >> 16 * h)),
                                       static_cast<float>(sm >> 16 & 0xff));
            }
        int d[kMT][kNT][4];
#pragma unroll
        for (int m = 0; m < kMT; ++m)
#pragma unroll
            for (int n = 0; n < kNT; ++n)
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    d[m][n][k] = kMagic;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint4 fa[kMT];  // the unit's A fragments: rows g and g + 8 from the low and high nibbles
#pragma unroll
            for (int m = 0; m < kMT; ++m) {
                const uint4 v = b[m].q[i / 2];
                const uint32_t w0 = i % 2 ? v.z : v.x, w1 = i % 2 ? v.w : v.y;
                fa[m] = make_uint4(w0 & 0x0f0f0f0fu, w0 >> 4 & 0x0f0f0f0fu, w1 & 0x0f0f0f0fu, w1 >> 4 & 0x0f0f0f0fu);
            }
#pragma unroll
            for (int n = 0; n < kNT; ++n) {
                const auto* qp =
                    reinterpret_cast<const uint2*>(q + (static_cast<size_t>(i) * qs + 8 * n + g) * 32 + 8 * t);
                const uint2 bq = kStaged ? *qp : __ldg(qp);
#pragma unroll
                for (int m = 0; m < kMT; ++m)
                    mma_u8s8(d[m][n], fa[m], bq);
            }
        }
#pragma unroll
        for (int n = 0; n < kNT; ++n) {
            const auto* sp = reinterpret_cast<const float2*>(s + 8 * n + 2 * t);
            const auto* ep = reinterpret_cast<const float2*>(e + 8 * n + 2 * t);
            const float2 sx = kStaged ? *sp : __ldg(sp), ex = kStaged ? *ep : __ldg(ep);
#pragma unroll
            for (int m = 0; m < kMT; ++m)
#pragma unroll
                for (int k = 0; k < 4; ++k) {  // U = RN(ds * I1), t = RN(ndm * I2 + U), acc = RN(s * t + acc)
                    const float u = __fmaf_rn(ds[m][k / 2], __int_as_float(d[m][n][k]), nds[m][k / 2]);
                    const float tk = __fmaf_rn(ndm[m][k / 2], k % 2 ? ex.y : ex.x, u);
                    acc[m][n][k] = __fmaf_rn(k % 2 ? sx.y : sx.x, tk, acc[m][n][k]);
                }
        }
    };

    if (active) {
#pragma unroll
        for (int k = 0; k < kD; ++k)
            if (k < groups)
                load(wb[k], k);
    }
    const size_t stride = static_cast<size_t>(a.x.stride);
    if constexpr (!kStaged) {
        for (int j0 = 0; j0 < groups; j0 += kD) {
#pragma unroll
            for (int k = 0; k < kD; ++k) {
                const int j = j0 + k;
                if (j < groups) {
                    group(wb[k], a.x.q + static_cast<size_t>(8 * j) * stride * 32, a.x.stride, a.x.s + j * stride,
                          a.x.e + j * stride);
                    if (j + kD < groups)
                        load(wb[k], j + kD);
                }
            }
        }
    } else {
        const auto fetch = [&](int j, uint8_t* buf) {
            for (int c = threadIdx.x; c < kCodeBytes / 16; c += kWarps * kWarp) {
                const int u = c / (2 * kCols), r = c % (2 * kCols);
                cp16(buf + 16 * c, a.x.q + (static_cast<size_t>(8 * j + u) * stride) * 32 + 16 * r);
            }
            float* side = reinterpret_cast<float*>(buf + kCodeBytes);
            for (int c = threadIdx.x; c < kCols / 2; c += kWarps * kWarp) {  // s, then e, 4 columns a copy
                const float* from = c < kCols / 4 ? a.x.s : a.x.e;
                cp16(side + 4 * c, from + j * stride + 4 * (c % (kCols / 4)));
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        };
        fetch(0, stage);
        for (int j0 = 0; j0 < groups; j0 += kD) {
#pragma unroll
            for (int k = 0; k < kD; ++k) {
                const int j = j0 + k;
                if (j < groups) {
                    asm volatile("cp.async.wait_group 0;" ::: "memory");
                    __syncthreads();  // group j's activations landed; every warp is done with group j - 1's buffer
                    if (j + 1 < groups)
                        fetch(j + 1, stage + (j + 1) % 2 * kStageBytes);
                    if (active) {
                        const uint8_t* buf = stage + j % 2 * kStageBytes;
                        const float* side = reinterpret_cast<const float*>(buf + kCodeBytes);
                        group(wb[k], buf, kCols, side, side + kCols);
                        if (j + kD < groups)
                            load(wb[k], j + kD);
                    }
                }
            }
        }
    }
    if (!active)
        return;
    const int rows = a.rows[part], columns = a.x.columns;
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
}

template <int kNT, int kMT, int kD, bool kStaged>
void launch(Args a, int parts, cudaStream_t stream) {
    constexpr int kWarps = kStaged ? kStagedWarps : kDirectWarps;
    constexpr size_t kSmem = kStaged ? 2 * (size_t{8} * 8 * kNT * 32 + 2 * 8 * kNT * sizeof(float)) : 0;
    static const bool sized = [] {
        TORCH_CUDA_CHECK(cudaFuncSetAttribute(window_q4_kernel<kNT, kMT, kD, kStaged>,
                                              cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmem)));
        return true;
    }();
    (void)sized;
    int items = 0;
    for (int p = 0; p < kWindowMaxParts; ++p) {
        a.first[p] = items;
        if (p < parts)
            items += (a.rows[p] / 16 + kMT - 1) / kMT;
    }
    a.first[kWindowMaxParts] = items;
    window_q4_kernel<kNT, kMT, kD, kStaged><<<blocks_for(items, kWarps), kWarps * kWarp, kSmem, stream>>>(a);
}

// One warp a (column, 256-block): s = F16(max(amax / 127, 2^-24)), q = rint(x / s) within +-127, e = the sum of q.
// With `up`, x = silu(x) * up first (the FFN's h, as kernels::swiglu).
__global__ void quantize_q8_blocks_kernel(const float* x, const float* up, int n, int64_t warps, Q8Blocks out) {
    const int64_t w = (int64_t{blockIdx.x} * blockDim.x + threadIdx.x) / kWarp;
    if (w >= warps)
        return;
    const int lane = static_cast<int>(threadIdx.x % kWarp), groups = n / 256;
    const int col = static_cast<int>(w / groups), j = static_cast<int>(w % groups);
    const size_t at = static_cast<size_t>(col) * static_cast<size_t>(n) + 256 * static_cast<size_t>(j) + 8 * lane;
    float v[8];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = up == nullptr ? x[at + i] : silu(x[at + i]) * up[at + i];
        amax = fmaxf(amax, fabsf(v[i]));
    }
#pragma unroll
    for (int offset = 1; offset < kWarp; offset <<= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
    const float s = __half2float(__float2half_rn(fmaxf(__fdiv_rn(amax, 127.0f), 0x1p-24f)));
    int sum = 0;
    uint32_t word[2] = {0, 0};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int q = static_cast<int>(fminf(fmaxf(rintf(__fdiv_rn(v[i], s)), -127.0f), 127.0f));
        sum += q;
        word[i / 4] |= static_cast<uint32_t>(q & 0xff) << 8 * (i % 4);
    }
#pragma unroll
    for (int offset = 1; offset < kWarp; offset <<= 1)
        sum += __shfl_xor_sync(0xffffffffu, sum, offset);
    const size_t stride = static_cast<size_t>(out.stride);
    const size_t cell = static_cast<size_t>(8 * j + lane / 4) * stride + static_cast<size_t>(col);
    auto* const unit = reinterpret_cast<uint32_t*>(out.q + cell * 32);  // words in the order 0, 4, 1, 5, 2, 6, 3, 7
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int logical = 2 * (lane % 4) + h;
        unit[logical < 4 ? 2 * logical : 2 * logical - 7] = word[h];
    }
    if (lane == 0) {
        out.s[static_cast<size_t>(j) * stride + static_cast<size_t>(col)] = s;
        out.e[static_cast<size_t>(j) * stride + static_cast<size_t>(col)] = static_cast<float>(sum);
    }
}

// Sets *bad when a Q4_K super-block's 8 scales or 8 mins differ.
__global__ void q4_k_uniform_kernel(const uint8_t* w, int64_t blocks, int* bad) {
    const int64_t b = int64_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (b >= blocks)
        return;
    const uint8_t* scales = w + b * kQ4BlockBytes + 4;
    int sc0 = 0, m0 = 0;
    k_scale_min(scales, 0, sc0, m0);
    for (int j = 1; j < 8; ++j) {
        int sc = 0, m = 0;
        k_scale_min(scales, j, sc, m);
        if (sc != sc0 || m != m0)
            *bad = 1;
    }
}

// The tiles of `count` 16-row tiles copied raw into `raw`, written to `w` compactly: one thread an 8-byte piece, 268 a
// tile's group (256 of codes, 8 of d and dmin, 4 of sc and m).
__global__ void tile_q4_k_kernel(const uint8_t* raw, uint8_t* w, int groups, int64_t pieces) {
    const int64_t i = int64_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (i >= pieces)
        return;
    const int64_t tile = i / (int64_t{groups} * 268);
    const int j = static_cast<int>(i / 268 % groups), c = static_cast<int>(i % 268);
    const size_t row_bytes = size_t{kQ4BlockBytes} * static_cast<size_t>(groups);
    const uint8_t* block0 = raw + static_cast<size_t>(tile) * 16 * row_bytes + size_t{kQ4BlockBytes} * j;  // row 0
    uint8_t v[8] = {};
    if (c < 256) {  // unit u's codes for lane l = 4g + t: rows g and g + 8 at k 4t.. and 16 + 4t.. of the unit
        const int u = 2 * (c / 64) + c % 2, l = c / 2 % 32, g = l / 4, t = l % 4;
        for (int b = 0; b < 8; ++b) {
            const int k = 32 * u + 16 * (b / 4) + 4 * t + b % 4, chunk = k / 64, at = k % 64;
            const uint8_t* lo = block0 + static_cast<size_t>(g) * row_bytes + 16 + 32 * chunk + at % 32;
            const uint8_t* hi = lo + 8 * row_bytes;
            const int shift = at < 32 ? 0 : 4;
            v[b] = static_cast<uint8_t>((*lo >> shift & 15) | (*hi >> shift & 15) << 4);
        }
    } else if (c < 264) {  // [g][d(g), d(g + 8), dmin(g), dmin(g + 8)]
        const int g = c - 256;
        const uint8_t* lo = block0 + static_cast<size_t>(g) * row_bytes;
        const uint8_t* hi = lo + 8 * row_bytes;
        const uint8_t bytes[8] = {lo[0], lo[1], hi[0], hi[1], lo[2], lo[3], hi[2], hi[3]};
        memcpy(v, bytes, 8);
    } else {  // [g][sc(g), sc(g + 8), m(g), m(g + 8)], two g a piece
        for (int h = 0; h < 2; ++h) {
            const int g = 2 * (c - 264) + h;
            const uint8_t* lo = block0 + static_cast<size_t>(g) * row_bytes;
            int sc_lo = 0, m_lo = 0, sc_hi = 0, m_hi = 0;
            k_scale_min(lo + 4, 0, sc_lo, m_lo);
            k_scale_min(lo + 8 * row_bytes + 4, 0, sc_hi, m_hi);
            v[4 * h] = static_cast<uint8_t>(sc_lo), v[4 * h + 1] = static_cast<uint8_t>(sc_hi);
            v[4 * h + 2] = static_cast<uint8_t>(m_lo), v[4 * h + 3] = static_cast<uint8_t>(m_hi);
        }
    }
    uint2 out;
    memcpy(&out, v, 8);
    reinterpret_cast<uint2*>(w + static_cast<size_t>(tile) * kGroupBytes *
                                     static_cast<size_t>(groups))[i % (int64_t{groups} * 268)] = out;
}

}  // namespace

size_t q8_blocks_bytes(int units, int columns) {
    const size_t stride = static_cast<size_t>(gemm_padded_columns(columns));
    return static_cast<size_t>(units) * stride * 32 + 2 * static_cast<size_t>(units / 8) * stride * sizeof(float);
}

Q8Blocks q8_blocks_at(void* memory, int units, int columns) {
    const int stride = gemm_padded_columns(columns);
    auto* q = static_cast<uint8_t*>(memory);
    auto* s = reinterpret_cast<float*>(q + static_cast<size_t>(units) * static_cast<size_t>(stride) * 32);
    return {q, s, s + static_cast<size_t>(units / 8) * static_cast<size_t>(stride), units, columns, stride};
}

bool tile_q4_k(uint8_t* w, int rows, int cols, uint8_t* scratch, size_t scratch_bytes, cudaStream_t stream) {
    const size_t tile_bytes = size_t{16} * kQ4BlockBytes * static_cast<size_t>(cols / 256);
    if (!window_q4_fits(rows, cols) || scratch_bytes < tile_bytes)
        throw Error("tile_q4_k takes rows a multiple of 16, cols a multiple of 256 and a tile of scratch.");
    const int64_t blocks = int64_t{rows} * (cols / 256);
    int* bad = reinterpret_cast<int*>(scratch);
    TORCH_CUDA_CHECK(cudaMemsetAsync(bad, 0, sizeof(int), stream));
    q4_k_uniform_kernel<<<blocks_for(blocks, 256), 256, 0, stream>>>(w, blocks, bad);
    int found = 0;
    TORCH_CUDA_CHECK(cudaMemcpyAsync(&found, bad, sizeof(int), cudaMemcpyDeviceToHost, stream));
    TORCH_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (found)
        return false;
    // Each pass copies its tiles out before writing them back smaller, so no pass overwrites bytes a later one reads.
    const int tiles = rows / 16, per_pass = static_cast<int>(std::min<size_t>(scratch_bytes / tile_bytes, tiles));
    const size_t out_tile = size_t{kGroupBytes} * static_cast<size_t>(cols / 256);
    for (int first = 0; first < tiles; first += per_pass) {
        const int n = std::min(per_pass, tiles - first);
        TORCH_CUDA_CHECK(cudaMemcpyAsync(scratch, w + static_cast<size_t>(first) * tile_bytes,
                                         static_cast<size_t>(n) * tile_bytes, cudaMemcpyDefault, stream));
        const int64_t pieces = int64_t{n} * (cols / 256) * 268;
        tile_q4_k_kernel<<<blocks_for(pieces, 256), 256, 0, stream>>>(
            scratch, w + static_cast<size_t>(first) * out_tile, cols / 256, pieces);
    }
    TORCH_CUDA_CHECK(cudaGetLastError());
    return true;
}

void quantize_q8_blocks(const float* x, const float* up, int n, int columns, const Q8Blocks& out, cudaStream_t stream) {
    if (n % 256 != 0 || columns < 1 || columns > out.columns || out.units != n / 32)
        throw Error(
            "quantize_q8_blocks takes rows of a multiple of 256 values into blocks of them; this is a bug in "
            "the engine.");
    const int64_t warps = int64_t{columns} * (n / 256);
    quantize_q8_blocks_kernel<<<blocks_for(warps * kWarp, 256), 256, 0, stream>>>(x, up, n, warps, out);
    TORCH_CUDA_CHECK(cudaGetLastError());
}

void window_q4(const WindowPart* parts, int count, int cols, const Q8Blocks& x, cudaStream_t stream) {
    if (count < 1 || count > kWindowMaxParts || x.columns < 1 || x.columns > kWindowMaxColumns || x.units != cols / 32)
        throw Error(
            "window_q4 takes 1 to 4 parts and 1 to 64 columns of cols / 32 units; this is a bug in the engine.");
    Args a{};
    for (int p = 0; p < count; ++p) {
        if (!window_q4_fits(parts[p].rows, cols))
            throw Error("window_q4 takes the shapes window_q4_fits names; this is a bug in the engine.");
        a.w[p] = parts[p].w, a.y[p] = parts[p].y, a.rows[p] = parts[p].rows;
    }
    a.groups = cols / 256, a.x = x;
    // The width rule (lab gd_q4, 2026-12-20): one tile a warp and 4 groups in flight up to 16 columns, staged above,
    // tile pairs above 32 (as window_q8's).
    if (x.columns <= 8)
        launch<1, 1, 4, false>(a, count, stream);
    else if (x.columns <= 16)
        launch<2, 1, 4, false>(a, count, stream);
    else if (x.columns <= 32)
        launch<4, 1, 2, true>(a, count, stream);
    else
        launch<8, 2, 2, true>(a, count, stream);
    TORCH_CUDA_CHECK(cudaGetLastError());
}

}  // namespace torch::kernels

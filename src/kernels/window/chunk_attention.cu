// Muse Glimmer's attention for a prompt chunk on the F16 tensor cores (window.h): any number of consecutive columns in
// one launch, each column's bits those window_attention gives it.
//
// Blocks of (kW columns, KV head), the last columns' first (they see the most chunks): a warp per column, whose 16
// query heads are one m16 tile, as in window_attention. The block stages each 128-row chunk of the cache its columns
// see once (cp.async, ldmatrix): a chunk's V arrives while its scores are worked out, the next chunk's K while its
// values are summed. A warp folds its chunks in ascending order within each aligned super-chunk of 2,048 positions,
// then the super-chunk into its running result, whose o waits in `out` between super-chunks (m and l stay in
// registers); the column's last fold applies the gate.
#include <cuda_fp16.h>

#include "core/cuda_check.h"
#include "core/error.h"
#include "kernels/common.cuh"
#include "kernels/window/window.h"

namespace torch::kernels {
namespace {

constexpr int kDim = 128, kHeads = 32, kKvHeads = 2, kGroup = 16;  // GQA: 16 query heads on each of 2 KV heads
constexpr int kChunk = 128, kChunksPerSuper = 2048 / kChunk;
constexpr int kPitch = 136;     // halves a staged K or V row takes: rows 8 apart meet all 32 banks
constexpr int kPageRows = 256;  // positions per page of a paged cache (attention.h's kKvPageRows)
constexpr float kScaleLog2 = static_cast<float>(1.4426950408889634 / 11.313708498984761);  // log2(e) / sqrt(128)
constexpr unsigned kOnes = 0x3C003C00u;                                                    // two F16 ones
constexpr size_t kSmemBytes = size_t{2 * kChunk + 1} * kPitch * sizeof(__half);  // a chunk of K and V, the zero row

struct Args {
    const float* q;
    const float* gate;
    const uint16_t* k;
    const uint16_t* v;
    const int32_t* pages;
    const int32_t* pos;
    int columns, window, tiles;
    float* out;
    Q8Columns out_q8;
};

__device__ __forceinline__ void cp16(void* dst, const void* src, bool valid) {
    const auto d = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(d), "l"(src), "r"(valid ? 16 : 0));
}

__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

// Waits until at most kPending of the latest committed groups are still in flight.
template <int kPending>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(kPending) : "memory");
}

__device__ __forceinline__ void ldmatrix4(unsigned (&r)[4], const __half* p, bool trans) {
    const auto a = static_cast<unsigned>(__cvta_generic_to_shared(p));
    if (trans)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                     : "r"(a));
    else
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                     : "r"(a));
}

// d += a b on the F16 tensor cores, F32 accumulation.
__device__ __forceinline__ void hmma(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ unsigned pack_half2(float x, float y) {
    const __half2 h = __floats2half2_rn(x, y);
    return *reinterpret_cast<const unsigned*>(&h);
}

// Folds a chunk's or super-chunk's (mc, lc, oc) into the running (m, l, o); scores are in log2 units.
__device__ __forceinline__ void merge_scales(float m, float mc, float& a, float& b, float& mn) {
    mn = fmaxf(m, mc), a = ex2(__fsub_rn(m, mn)), b = ex2(__fsub_rn(mc, mn));
}

__device__ __forceinline__ float merged(float x, float a, float xc, float b) {
    return __fmaf_rn(x, a, __fmul_rn(xc, b));
}

__device__ __forceinline__ int cache_row(const int32_t* pages, int x) {
    return pages ? pages[x / kPageRows] * kPageRows + x % kPageRows : x;
}

template <int kW>
__global__ void __launch_bounds__(kW* kWarp) chunk_kernel(Args a) {
    extern __shared__ __align__(16) unsigned char smem[];
    __half* const ks = reinterpret_cast<__half*>(smem);  // [kChunk][kPitch]
    __half* const vs = ks + kChunk * kPitch;
    __half* const zero = vs + kChunk * kPitch;  // the row every masked key reads: p * v is always +0
    const int lane = threadIdx.x % kWarp, warp = threadIdx.x / kWarp, g = lane / 4, t4 = lane % 4;
    const int first = (a.tiles - 1 - static_cast<int>(blockIdx.x)) * kW, kvh = static_cast<int>(blockIdx.y);
    const int last = min(a.columns, first + kW) - 1, p0 = a.pos[0];
    const bool active = first + warp <= last;
    const int col = active ? first + warp : last;  // an idle warp reads its block's last column, writes nothing
    const int P = p0 + col, lo = a.window ? max(0, P - a.window + 1) : 0;
    const int blo = a.window ? max(0, p0 + first - a.window + 1) : 0, bhi = p0 + last;  // what the block sees
    for (int i = threadIdx.x; i < kDim / 8; i += kW * kWarp)
        cp16(zero + 8 * i, a.k, false);
    // this column's 16 query heads as F16 A fragments, 8 steps of 16 dimensions
    unsigned qa[8][4];
    {
        const float* q = a.q + (static_cast<size_t>(col) * kHeads + kvh * kGroup) * kDim;
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const int d0 = 16 * kk + 2 * t4;
            const float2 x0 = *reinterpret_cast<const float2*>(q + g * kDim + d0);
            const float2 x1 = *reinterpret_cast<const float2*>(q + (g + 8) * kDim + d0);
            const float2 x2 = *reinterpret_cast<const float2*>(q + g * kDim + d0 + 8);
            const float2 x3 = *reinterpret_cast<const float2*>(q + (g + 8) * kDim + d0 + 8);
            qa[kk][0] = pack_half2(x0.x, x0.y), qa[kk][1] = pack_half2(x1.x, x1.y);
            qa[kk][2] = pack_half2(x2.x, x2.y), qa[kk][3] = pack_half2(x3.x, x3.y);
        }
    }
    float o[16][4] = {};
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};    // the super-chunk's, rows g and g + 8
    float mt[2] = {-INFINITY, -INFINITY}, lt[2] = {0.0f, 0.0f};  // the running result's, whose o waits in out
    bool held = false;                                           // out holds the running result's o
    const size_t row_g = (static_cast<size_t>(col) * kHeads + kvh * kGroup + g) * kDim + 2 * t4;
    const size_t row_g8 = row_g + 8 * kDim;
    // A chunk's K and V rows as two cp.async groups; rows nobody in the block sees are zeros.
    const auto stage = [&](__half* dst, const uint16_t* src, int c) {
        const int x0 = c * kChunk, row0 = cache_row(a.pages, x0);  // a chunk lies in one page
        for (int i = threadIdx.x; i < kChunk * (kDim / 8); i += kW * kWarp) {
            const int r = i / (kDim / 8), piece = i % (kDim / 8), x = x0 + r;
            const bool valid = x >= blo && x <= bhi;
            const size_t at = (static_cast<size_t>(valid ? row0 + r : 0) * kKvHeads + kvh) * kDim + 8 * piece;
            cp16(dst + r * kPitch + 8 * piece, src + at, valid);
        }
        cp_commit();
    };
    const int c_first = blo / kChunk, c_last = bhi / kChunk;
    stage(ks, a.k, c_first);
    stage(vs, a.v, c_first);
    for (int c = c_first; c <= c_last; ++c) {
        const int x0 = c * kChunk;
        const bool sees = active && P >= x0 && lo <= x0 + kChunk - 1;
        // the staged row of chunk slot `key` as this column sees it: zeros where masked
        const auto row = [&](const __half* chunk, int key) -> const __half* {
            const int x = x0 + key;
            return x < lo || x > P ? zero : chunk + key * kPitch;
        };
        cp_wait<1>();  // K
        __syncthreads();
        unsigned pa[8][4];
        float sa[2], sb[2];
        if (sees) {
            // scores: the m16n8k16 chain over the 128 dimensions in 8 steps from 0, then times log2(e) / sqrt(128)
            const __half* kr[16];
#pragma unroll
            for (int j = 0; j < 16; ++j)
                kr[j] = row(ks, 8 * j + lane % 8) + 8 * (lane / 8);
            float sc[16][4] = {};
#pragma unroll
            for (int kk = 0; kk < 8; kk += 2)
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    unsigned b[4];
                    ldmatrix4(b, kr[j] + 16 * kk, false);
                    hmma(sc[j], qa[kk], b[0], b[1]);
                    hmma(sc[j], qa[kk + 1], b[2], b[3]);
                }
            float mc[2] = {-INFINITY, -INFINITY};
            if (lo <= x0 && x0 + kChunk - 1 <= P) {  // the column sees every key of the chunk
#pragma unroll
                for (int j = 0; j < 16; ++j)
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        sc[j][e] = __fmul_rn(sc[j][e], kScaleLog2);
                        mc[e / 2] = fmaxf(mc[e / 2], sc[j][e]);
                    }
            } else {
#pragma unroll
                for (int j = 0; j < 16; ++j)
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int x = x0 + 8 * j + 2 * t4 + e % 2;
                        const float v = x >= lo && x <= P ? __fmul_rn(sc[j][e], kScaleLog2) : -INFINITY;
                        sc[j][e] = v;
                        mc[e / 2] = fmaxf(mc[e / 2], v);
                    }
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                mc[h] = fmaxf(mc[h], __shfl_xor_sync(0xffffffffu, mc[h], 1));
                mc[h] = fmaxf(mc[h], __shfl_xor_sync(0xffffffffu, mc[h], 2));
            }
            // p = 2^(s - mc) as F16: the PV products' A fragments, straight from the scores' C fragments
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                const float(&s0)[4] = sc[2 * kk];
                const float(&s1)[4] = sc[2 * kk + 1];
                pa[kk][0] = pack_half2(ex2(__fsub_rn(s0[0], mc[0])), ex2(__fsub_rn(s0[1], mc[0])));
                pa[kk][1] = pack_half2(ex2(__fsub_rn(s0[2], mc[1])), ex2(__fsub_rn(s0[3], mc[1])));
                pa[kk][2] = pack_half2(ex2(__fsub_rn(s1[0], mc[0])), ex2(__fsub_rn(s1[1], mc[0])));
                pa[kk][3] = pack_half2(ex2(__fsub_rn(s1[2], mc[1])), ex2(__fsub_rn(s1[3], mc[1])));
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                float mn;
                merge_scales(m[h], mc[h], sa[h], sb[h], mn);
                m[h] = mn;
            }
        }
        __syncthreads();  // every warp is done with ks
        if (c < c_last)
            stage(ks, a.k, c + 1);
        else
            cp_commit();  // an empty group: the waits count the same either way
        cp_wait<1>();     // V
        __syncthreads();
        if (sees) {
            // o: per pair of 8-dimension tiles, the chain over the chunk's keys in 8 steps from 0, then folded in
            const __half* vr[8];
#pragma unroll
            for (int kk = 0; kk < 8; ++kk)
                vr[kk] = row(vs, 16 * kk + 8 * (lane / 8 % 2) + lane % 8) + 8 * (lane / 16);
            // l = p times a column of ones on the tensor cores, so l sums the same F16 p as o; lanes t4 = 0 hold it
            float lc[4] = {};
            const unsigned ones = g == 0 ? kOnes : 0u;
#pragma unroll
            for (int kk = 0; kk < 8; ++kk)
                hmma(lc, pa[kk], ones, ones);
#pragma unroll
            for (int n = 0; n < 16; n += 2) {
                float oc0[4] = {}, oc1[4] = {};
#pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    unsigned b[4];
                    ldmatrix4(b, vr[kk] + 8 * n, true);
                    hmma(oc0, pa[kk], b[0], b[1]);
                    hmma(oc1, pa[kk], b[2], b[3]);
                }
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    o[n][e] = merged(o[n][e], sa[e / 2], oc0[e], sb[e / 2]);
                    o[n + 1][e] = merged(o[n + 1][e], sa[e / 2], oc1[e], sb[e / 2]);
                }
            }
#pragma unroll
            for (int h = 0; h < 2; ++h)
                l[h] = merged(l[h], sa[h], __shfl_sync(0xffffffffu, lc[2 * h], lane & ~3), sb[h]);
        }
        __syncthreads();  // every warp is done with vs
        if (c < c_last)
            stage(vs, a.v, c + 1);
        else
            cp_commit();
        if (!sees || (c % kChunksPerSuper != kChunksPerSuper - 1 && c != P / kChunk))
            continue;
        // The super-chunk's end for this column: it folds into the running result (window_attention's merge).
        float ta[2], tb[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float mn;
            merge_scales(mt[h], m[h], ta[h], tb[h], mn);
            lt[h] = merged(lt[h], ta[h], l[h], tb[h]), mt[h] = mn;
            m[h] = -INFINITY, l[h] = 0.0f;
        }
#pragma unroll
        for (int n = 0; n < 16; ++n) {
            const float2 r0 = held ? *reinterpret_cast<const float2*>(a.out + row_g + 8 * n) : make_float2(0.0f, 0.0f);
            const float2 r1 = held ? *reinterpret_cast<const float2*>(a.out + row_g8 + 8 * n) : make_float2(0.0f, 0.0f);
            o[n][0] = merged(r0.x, ta[0], o[n][0], tb[0]), o[n][1] = merged(r0.y, ta[0], o[n][1], tb[0]);
            o[n][2] = merged(r1.x, ta[1], o[n][2], tb[1]), o[n][3] = merged(r1.y, ta[1], o[n][3], tb[1]);
        }
        const bool done = c == P / kChunk;
        if (done) {  // out = o / l times the gate's sigmoid
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                const float2 g0 = *reinterpret_cast<const float2*>(a.gate + row_g + 8 * n);
                const float2 g1 = *reinterpret_cast<const float2*>(a.gate + row_g8 + 8 * n);
                o[n][0] = __fmul_rn(__fdiv_rn(o[n][0], lt[0]), sigmoid(g0.x));
                o[n][1] = __fmul_rn(__fdiv_rn(o[n][1], lt[0]), sigmoid(g0.y));
                o[n][2] = __fmul_rn(__fdiv_rn(o[n][2], lt[1]), sigmoid(g1.x));
                o[n][3] = __fmul_rn(__fdiv_rn(o[n][3], lt[1]), sigmoid(g1.y));
            }
        }
#pragma unroll
        for (int n = 0; n < 16; ++n) {
            *reinterpret_cast<float2*>(a.out + row_g + 8 * n) = make_float2(o[n][0], o[n][1]);
            *reinterpret_cast<float2*>(a.out + row_g8 + 8 * n) = make_float2(o[n][2], o[n][3]);
        }
        held = true;
        if (done && a.out_q8.q != nullptr) {
            // quantize_q8 of each head's 32-dimension units: a unit's 32 values are its row's 4 lanes' 8
            const Q8Columns& x = a.out_q8;
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int u = 0; u < kDim / 32; ++u) {
                    float amax = fabsf(o[4 * u][2 * h]);
#pragma unroll
                    for (int n = 4 * u; n < 4 * u + 4; ++n)
                        amax = fmaxf(amax, fmaxf(fabsf(o[n][2 * h]), fabsf(o[n][2 * h + 1])));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                    const float d = amax / 127.0f;
                    const size_t cell =
                        static_cast<size_t>((kvh * kGroup + g + 8 * h) * (kDim / 32) + u) * x.stride + col;
#pragma unroll
                    for (int n = 4 * u; n < 4 * u + 4; ++n) {
                        const int q0 = amax == 0.0f ? 0 : static_cast<int>(roundf(o[n][2 * h] / d));
                        const int q1 = amax == 0.0f ? 0 : static_cast<int>(roundf(o[n][2 * h + 1] / d));
                        // Q8Columns keeps a unit's words in the order 0, 4, 1, 5, 2, 6, 3, 7
                        const int word = 2 * (n % 4) + t4 / 2;
                        const int at = 4 * (word < 4 ? 2 * word : 2 * word - 7) + 2 * (t4 % 2);
                        *reinterpret_cast<uint16_t*>(x.q + cell * 32 + at) =
                            static_cast<uint16_t>(static_cast<uint8_t>(q0) | static_cast<uint8_t>(q1) << 8);
                    }
                    if (t4 == 0)
                        x.d[cell] = f16_to_f32(__half_as_ushort(__float2half_rn(d)));
                }
        }
#pragma unroll
        for (int n = 0; n < 16; ++n)
#pragma unroll
            for (int e = 0; e < 4; ++e)
                o[n][e] = 0.0f;
    }
    cp_wait<0>();
}

}  // namespace

void chunk_attention(const float* q, const float* gate, const uint16_t* k_cache, const uint16_t* v_cache,
                     const int32_t* pages, const int32_t* pos, int columns, int window, float* out,
                     const Q8Columns& out_q8, cudaStream_t stream) {
    if (columns < 1 || window < 0 ||
        (out_q8.q != nullptr && (out_q8.columns != columns || out_q8.units != kHeads * kDim / 32)))
        throw Error(
            "chunk_attention takes columns and a Q8Columns of 128 units for them, or none; this is a bug in the "
            "engine.");
    constexpr int kW = 8;
    static const bool sized = [] {
        TORCH_CUDA_CHECK(cudaFuncSetAttribute(chunk_kernel<kW>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                              static_cast<int>(kSmemBytes)));
        return true;
    }();
    (void)sized;
    const Args a{q, gate, k_cache, v_cache, pages, pos, columns, window, (columns + kW - 1) / kW, out, out_q8};
    chunk_kernel<kW><<<dim3(a.tiles, kKvHeads), kW * kWarp, kSmemBytes, stream>>>(a);
    TORCH_CUDA_CHECK(cudaGetLastError());
}

}  // namespace torch::kernels

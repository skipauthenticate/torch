// Muse Glimmer's attention for a decode window on the F16 tensor cores (window.h).
//
// Kernel 1, blocks of (column group, KV head) taking spans in turn: a warp per column, whose 16 query heads are one m16
// tile; the block stages each 128-row chunk of the cache once for its columns (cp.async, ldmatrix), and the window's
// own rows once, which the columns gather by ancestry. A span is a super-chunk, whose chunks each column folds in
// ascending order before writing its partial (o, m, l) per head to scratch, or for narrow windows a single chunk,
// whose raw partial it writes (more blocks at work: 17 a KV head on a sliding block instead of 2 or 3 working through
// 16 chunks each). Kernel 2, a block per (head, column), folds the partials in the same order either way and applies
// the gate.
#include <cuda_fp16.h>

#include <algorithm>
#include <climits>

#include "core/cuda_check.h"
#include "core/error.h"
#include "kernels/common.cuh"
#include "kernels/gemv/q8.cuh"
#include "kernels/window/window.h"

namespace torch::kernels {
namespace {

constexpr int kDim = 128, kHeads = 32, kKvHeads = 2, kGroup = 16;  // GQA: 16 query heads on each of 2 KV heads
constexpr int kChunk = 128, kSuper = 2048;
constexpr int kPitch = 136;      // halves a staged K or V row takes: rows 8 apart meet all 32 banks
constexpr int kPart = kDim + 2;  // floats of a partial: o, then m and l
constexpr int kPageRows = 256;   // positions per page of a paged cache (attention.h's kKvPageRows)
constexpr float kScaleLog2 = static_cast<float>(1.4426950408889634 / 11.313708498984761);  // log2(e) / sqrt(128)
constexpr unsigned kOnes = 0x3C003C00u;                                                    // two F16 ones

struct Args {
    const float* q;
    const float* gate;
    const uint16_t* k;
    const uint16_t* v;
    const int32_t* pages;
    const int32_t* pos;
    const uint64_t* anc;
    int columns, window, slots;
    float* part;  // [column][head][slot][kPart]: a super-chunk's partial, or a chunk's counted from the root's first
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

// Staged rows of the window a launch can take: 64 columns, or 8 for the chunk-by-chunk kernel; then the zero row.
template <bool kChunks>
constexpr int kWindowRows = (kChunks ? 8 : kWindowMaxColumns) + 1;

template <int kW, bool kChunks>
constexpr size_t span_smem_bytes() {
    return size_t{2 * kChunk + 2 * kWindowRows<kChunks>} * kPitch * sizeof(__half) + size_t{kW} * 64 + 8 * kW;
}

template <int kW, bool kChunks>
__global__ void __launch_bounds__(kW* kWarp) span_kernel(Args a) {
    constexpr int kSpan = kChunks ? kChunk : kSuper;
    constexpr int kZeroRow = kWindowRows<kChunks> - 1;  // the staged row every masked key reads: p * v is always +0
    extern __shared__ __align__(16) unsigned char smem[];
    __half* const ks = reinterpret_cast<__half*>(smem);  // [kChunk][kPitch]
    __half* const vs = ks + kChunk * kPitch;
    __half* const kw = vs + kChunk * kPitch;  // [kWindowRows][kPitch]: the window's rows, then zeros
    __half* const vw = kw + kWindowRows<kChunks> * kPitch;
    auto* const at_depth = reinterpret_cast<uint8_t*>(vw + kWindowRows<kChunks> * kPitch);  // [kW][64]
    auto* const range = reinterpret_cast<int*>(at_depth + kW * 64);                         // [kW][2]
    const int lane = threadIdx.x % kWarp, warp = threadIdx.x / kWarp, g = lane / 4, t4 = lane % 4;
    const int col = blockIdx.x * kW + warp, kvh = blockIdx.z, p = a.pos[0];
    const bool active = col < a.columns;
    const int P = active ? a.pos[col] : -1, lo = active ? (a.window ? max(0, P - a.window + 1) : 0) : INT_MAX;
    if (lane == 0) {
        range[2 * warp] = lo, range[2 * warp + 1] = P;
        if (active) {  // the column at each depth: the set bits of anc in increasing order
            uint64_t bits = a.anc[col];
            for (int d = 0; bits != 0; ++d, bits &= bits - 1)
                at_depth[warp * 64 + d] = static_cast<uint8_t>(__ffsll(static_cast<long long>(bits)) - 1);
        }
    }
    for (int i = threadIdx.x; i < kDim / 8; i += kW * kWarp) {
        cp16(kw + kZeroRow * kPitch + 8 * i, a.k, false);
        cp16(vw + kZeroRow * kPitch + 8 * i, a.v, false);
    }
    for (int i = threadIdx.x; i < a.columns * (kDim / 8); i += kW * kWarp) {  // the window's rows, from p on
        const int r = i / (kDim / 8), piece = i % (kDim / 8);
        const size_t at = (static_cast<size_t>(cache_row(a.pages, p + r)) * kKvHeads + kvh) * kDim + 8 * piece;
        cp16(kw + r * kPitch + 8 * piece, a.k + at, true);
        cp16(vw + r * kPitch + 8 * piece, a.v + at, true);
    }
    cp_commit();
    // this column's 16 query heads as F16 A fragments, 8 steps of 16 dimensions
    unsigned qa[8][4];
    {
        const float* q = a.q + (static_cast<size_t>(active ? col : 0) * kHeads + kvh * kGroup) * kDim;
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
    __syncthreads();
    int ulo = INT_MAX, uhi = -1;  // the positions the block's columns see
    for (int i = 0; i < kW; ++i)
        ulo = min(ulo, range[2 * i]), uhi = max(uhi, range[2 * i + 1]);
    const uint8_t* const depth_col = at_depth + warp * 64;
    // Spans from the root's first visible one (full attention: from 0), blockIdx.y, then every gridDim.y-th: the grid
    // need not follow the context, which only the device knows when a graph replays.
    const int first = a.window ? max(0, p - a.window + 1) / kSpan : 0;
    for (int slot = static_cast<int>(blockIdx.y); slot < a.slots; slot += static_cast<int>(gridDim.y)) {
        const int s_lo = (first + slot) * kSpan, s_hi = s_lo + kSpan - 1;
        if (s_lo > uhi)
            break;  // the same for every thread, as below: no barrier is skipped
        const int blo = max(ulo, s_lo), bhi = min(uhi, s_hi);
        if (blo > bhi)
            continue;
        const bool mine = active && lo <= s_hi && P >= s_lo;
        float o[16][4] = {};
        float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};  // rows g and g + 8
        // A chunk's K and V rows as two cp.async groups: V arrives while the scores are worked out, the next chunk's
        // K while the values are summed. Committed rows only; the window's come from kw and vw.
        const auto stage = [&](__half* dst, const uint16_t* src, int c) {
            const int x0 = c * kChunk, row0 = cache_row(a.pages, x0);  // a chunk lies in one page
            for (int i = threadIdx.x; i < kChunk * (kDim / 8); i += kW * kWarp) {
                const int r = i / (kDim / 8), piece = i % (kDim / 8), x = x0 + r;
                const bool valid = x >= blo && x < p;
                const size_t at = (static_cast<size_t>(valid ? row0 + r : 0) * kKvHeads + kvh) * kDim + 8 * piece;
                cp16(dst + r * kPitch + 8 * piece, src + at, valid);
            }
            cp_commit();
        };
        const int c_last = bhi / kChunk;
        stage(ks, a.k, blo / kChunk);
        stage(vs, a.v, blo / kChunk);
        for (int c = blo / kChunk; c <= c_last; ++c) {
            const int x0 = c * kChunk;
            const bool sees = mine && P >= x0 && lo <= x0 + kChunk - 1;
            // the staged row of chunk slot `key` as this column sees it: its ancestor's from p on, zeros where masked
            const auto row = [&](const __half* chunk, const __half* win, int key) -> const __half* {
                const int x = x0 + key;
                if (x < lo || x > P)
                    return win + kZeroRow * kPitch;
                return x >= p ? win + depth_col[x - p] * kPitch : chunk + key * kPitch;
            };
            cp_wait<1>();  // K
            __syncthreads();
            unsigned pa[8][4];
            float sa[2], sb[2];
            if (sees) {
                // scores: the m16n8k16 chain over the 128 dimensions in 8 steps from 0, then times log2(e) / sqrt(128).
                // The 16 key tiles' rows are picked first: no branch splits the products, so their chains interleave.
                const __half* kr[16];
#pragma unroll
                for (int j = 0; j < 16; ++j)
                    kr[j] = row(ks, kw, 8 * j + lane % 8) + 8 * (lane / 8);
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
#pragma unroll
                for (int j = 0; j < 16; ++j)
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int x = x0 + 8 * j + 2 * t4 + e % 2;
                        const float v = x >= lo && x <= P ? __fmul_rn(sc[j][e], kScaleLog2) : -INFINITY;
                        sc[j][e] = v;
                        mc[e / 2] = fmaxf(mc[e / 2], v);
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
                    if constexpr (kChunks) {  // the chunk's own partial, which kernel 2 folds
                        m[h] = mc[h];
                    } else {
                        float mn;
                        merge_scales(m[h], mc[h], sa[h], sb[h], mn);
                        m[h] = mn;
                    }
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
                    vr[kk] = row(vs, vw, 16 * kk + 8 * (lane / 8 % 2) + lane % 8) + 8 * (lane / 16);
                // l = p times a column of ones on the tensor cores, so l sums the same F16 p as o; lanes t4 = 0 hold
                // it. Its chain runs beside o's.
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
                        if constexpr (kChunks) {
                            o[n][e] = oc0[e], o[n + 1][e] = oc1[e];
                        } else {
                            o[n][e] = merged(o[n][e], sa[e / 2], oc0[e], sb[e / 2]);
                            o[n + 1][e] = merged(o[n + 1][e], sa[e / 2], oc1[e], sb[e / 2]);
                        }
                    }
                }
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const float lch = __shfl_sync(0xffffffffu, lc[2 * h], lane & ~3);
                    if constexpr (kChunks)
                        l[h] = lch;
                    else
                        l[h] = merged(l[h], sa[h], lch, sb[h]);
                }
            }
            __syncthreads();  // every warp is done with vs
            if (c < c_last)
                stage(vs, a.v, c + 1);
            else
                cp_commit();
        }
        if (!mine)
            continue;
        const size_t head_floats = static_cast<size_t>(a.slots) * kPart;
        float* const base = a.part + ((static_cast<size_t>(col) * kHeads + kvh * kGroup) * a.slots + slot) * kPart;
#pragma unroll
        for (int n = 0; n < 16; ++n) {
            float* const r0 = base + g * head_floats + 8 * n + 2 * t4;
            float* const r1 = base + (g + 8) * head_floats + 8 * n + 2 * t4;
            r0[0] = o[n][0], r0[1] = o[n][1], r1[0] = o[n][2], r1[1] = o[n][3];
        }
        if (t4 == 0) {
            base[g * head_floats + kDim] = m[0], base[g * head_floats + kDim + 1] = l[0];
            base[(g + 8) * head_floats + kDim] = m[1], base[(g + 8) * head_floats + kDim + 1] = l[1];
        }
    }
    cp_wait<0>();  // a block that took no span still has the window's rows in flight
}

__device__ __forceinline__ void fold(float& m, float& l, float& o, float mc, float lc, float oc) {
    float sa, sb, mn;
    merge_scales(m, mc, sa, sb, mn);
    l = merged(l, sa, lc, sb), o = merged(o, sa, oc, sb), m = mn;
}

// Block (head, column): its super-chunks folded in ascending order (from their chunks' partials with kChunks), then
// o / l times the gate's sigmoid, and each warp's 32 dimensions as a Q8 block (quantize_q8's) for the output product.
template <bool kChunks>
__global__ void __launch_bounds__(kDim) merge_kernel(Args a) {
    const int h = blockIdx.x, col = blockIdx.y, d = threadIdx.x;
    const int P = a.pos[col], lo = a.window ? max(0, P - a.window + 1) : 0;
    const float* part = a.part + (static_cast<size_t>(col) * kHeads + h) * a.slots * kPart;
    const int first = a.window ? max(0, a.pos[0] - a.window + 1) / (kChunks ? kChunk : kSuper) : 0;  // slot 0
    float m = -INFINITY, l = 0.0f, o = 0.0f;
    for (int s = lo / kSuper; s <= P / kSuper; ++s) {
        if constexpr (kChunks) {
            float ms = -INFINITY, ls = 0.0f, os = 0.0f;
            const int c1 = min(P / kChunk, (s + 1) * (kSuper / kChunk) - 1);
            for (int c = max(lo / kChunk, s * (kSuper / kChunk)); c <= c1; ++c) {
                const float* pc = part + (c - first) * kPart;
                fold(ms, ls, os, pc[kDim], pc[kDim + 1], pc[d]);
            }
            fold(m, l, o, ms, ls, os);
        } else {
            const float* ps = part + (s - first) * kPart;
            fold(m, l, o, ps[kDim], ps[kDim + 1], ps[d]);
        }
    }
    const size_t at = (static_cast<size_t>(col) * kHeads + h) * kDim + d;
    const float v[1] = {__fmul_rn(__fdiv_rn(o, l), sigmoid(a.gate[at]))};
    a.out[at] = v[0];
    const Q8Columns& x = a.out_q8;
    if (x.q == nullptr)
        return;
    const size_t cell = static_cast<size_t>(h * (kDim / 32) + d / 32) * static_cast<size_t>(x.stride) + col;
    quantize_q8_values<1, 0>(v, 1, [&](int, int lane, int8_t q, uint16_t scale, int16_t) {
        const int word = lane / 4;  // Q8Columns keeps words in the order 0, 4, 1, 5, 2, 6, 3, 7
        x.q[cell * 32 + 4 * (word < 4 ? 2 * word : 2 * word - 7) + lane % 4] = static_cast<uint8_t>(q);
        if (lane == 0)
            x.d[cell] = f16_to_f32(scale);
    });
}

template <int kW, bool kChunks>
void launch_spans(const Args& a, cudaStream_t stream) {
    static const bool sized = [] {
        TORCH_CUDA_CHECK(cudaFuncSetAttribute(span_kernel<kW, kChunks>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                              static_cast<int>(span_smem_bytes<kW, kChunks>())));
        return true;
    }();
    (void)sized;
    // about two waves of blocks (one or two fit an SM), whatever the context: each block takes every gridDim.y-th span
    const int groups = (a.columns + kW - 1) / kW;
    const int per_group = std::min(a.slots, std::max(1, 32 / (groups * kKvHeads)));
    span_kernel<kW, kChunks>
        <<<dim3(groups, per_group, kKvHeads), kW * kWarp, span_smem_bytes<kW, kChunks>(), stream>>>(a);
    merge_kernel<kChunks><<<dim3(kHeads, a.columns), kDim, 0, stream>>>(a);
}

// Spans a window's columns may see: all of the context's, or for a sliding window (and the window's 64 positions)
// those from the root's first visible position on.
int span_slots(int max_ctx, int window, int span) {
    const int all = (max_ctx + kWindowMaxColumns + span - 1) / span;
    return window > 0 ? std::min(all, (window + kWindowMaxColumns - 1) / span + 2) : all;
}

// Narrow windows work chunk by chunk (more blocks, whose partials the merge folds); the rest super-chunk by
// super-chunk. Full attention keeps chunks to 2 columns, whose partials take no more scratch than 64 columns' of
// super-chunks.
constexpr int kChunkColumnsSliding = 8, kChunkColumnsFull = 2;
bool by_chunks(int columns, int window) {
    return columns <= (window > 0 ? kChunkColumnsSliding : kChunkColumnsFull);
}

}  // namespace

int64_t window_attention_scratch_floats(int max_ctx, int window, int columns) {
    const int64_t super = int64_t{columns} * span_slots(max_ctx, 0, kSuper),
                  full = int64_t{std::min(columns, kChunkColumnsFull)} * span_slots(max_ctx, 0, kChunk),
                  sliding = int64_t{std::min(columns, kChunkColumnsSliding)} * span_slots(max_ctx, window, kChunk);
    return std::max({super, full, sliding}) * kHeads * kPart;
}

void window_attention(const float* q, const float* gate, const uint16_t* k_cache, const uint16_t* v_cache,
                      const int32_t* pages, const int32_t* pos, const uint64_t* anc, int columns, int window,
                      int max_ctx, float* scratch, float* out, const Q8Columns& out_q8, cudaStream_t stream) {
    if (columns < 1 || columns > kWindowMaxColumns || window < 0 ||
        (out_q8.q != nullptr && (out_q8.columns != columns || out_q8.units != kHeads * kDim / 32)))
        throw Error(
            "window_attention takes 1 to 64 columns and a Q8Columns of 128 units for them, or none; this is a bug "
            "in the engine.");
    const bool chunks = by_chunks(columns, window);
    const Args a{q,       gate, k_cache, v_cache, pages,
                 pos,     anc,  columns, window,  span_slots(max_ctx, window, chunks ? kChunk : kSuper),
                 scratch, out,  out_q8};
    if (chunks)
        columns <= 2 ? launch_spans<2, true>(a, stream) : launch_spans<8, true>(a, stream);
    else
        columns <= 16 ? launch_spans<4, false>(a, stream) : launch_spans<8, false>(a, stream);
    TORCH_CUDA_CHECK(cudaGetLastError());
}

void window_tree(const int32_t* parent, int columns, int p, int32_t* pos, uint64_t* anc) {
    if (columns < 1 || columns > kWindowMaxColumns || parent[0] != -1)
        throw Error("A window's tree takes 1 to 64 columns, column 0 its root (parent -1).");
    for (int c = 0; c < columns; ++c) {
        const int up = parent[c];
        if (c > 0 && (up < 0 || up >= c))
            throw Error("A window's tree lists each column after its parent.");
        pos[c] = c == 0 ? p : pos[up] + 1;
        anc[c] = (c == 0 ? 0 : anc[up]) | uint64_t{1} << c;
    }
}

}  // namespace torch::kernels

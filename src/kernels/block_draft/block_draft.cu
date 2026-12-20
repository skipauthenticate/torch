#include <cuda_fp16.h>

#include <algorithm>
#include <climits>
#include <cmath>

#include "core/cuda_check.h"
#include "core/error.h"
#include "kernels/block_draft/block_draft.h"
#include "kernels/common.cuh"

namespace torch::kernels {
namespace {

constexpr int kThreads = 256;
constexpr int kD = kBdHeadDim;

__global__ void bd_conv_kernel(const float* x, const float* coef, const float* base, int side, float* out, bool add,
                               int n) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * kThreads + threadIdx.x;
    if (i >= n)
        return;
    const int groups = n / kBdGroupSize, g = i / kBdGroupSize;
    const float* c = coef + static_cast<int64_t>(t) * 4 * groups + side * 2 * groups;  // [side][tap][group]
    const float* b = base + static_cast<int64_t>(side) * 2 * n;                        // [side][tap][channel]
    float y = (b[i] + c[g]) * x[static_cast<int64_t>(t) * n + i];
    if (t > 0)
        y += (b[n + i] + c[groups + g]) * x[static_cast<int64_t>(t - 1) * n + i];
    float* o = out + static_cast<int64_t>(t) * n + i;
    *o = add ? *o + y : y;
}

// The rotary frequencies theta^(-2j / kD), j < kD / 2, from the host in double: positions reach 262,144, so a pair's
// angle is taken in double and reduced to one turn before the float sine and cosine.
struct Freqs {
    double f[kD / 2];
};

Freqs freqs_of(float theta) {
    Freqs fr;
    for (int j = 0; j < kD / 2; ++j)
        fr.f[j] = std::pow(static_cast<double>(theta), -2.0 * j / kD);
    return fr;
}

// One block of kD threads per (head, row): the head's RMS norm, then the rotary pairs (i, i + 64).
__device__ float norm_rope(const float* v, const float* w, int position, float eps, const Freqs& fr) {
    __shared__ float s[kD];
    const int i = threadIdx.x;
    const float a = v[i];
    const float ss = block_sum(a * a);
    s[i] = a * rsqrtf(ss / static_cast<float>(kD) + eps) * w[i];
    __syncthreads();
    constexpr double kTurn = 6.283185307179586;
    const double angle = static_cast<double>(position) * fr.f[i % (kD / 2)];
    float sn, c;
    sincosf(static_cast<float>(fma(-rint(angle * (1.0 / kTurn)), kTurn, angle)), &sn, &c);  // the turn's rest
    const float r = i < kD / 2 ? s[i] * c - s[i + kD / 2] * sn : s[i] * c + s[i - kD / 2] * sn;
    __syncthreads();  // s is read before the next call writes it
    return r;
}

__global__ void bd_norm_rope_kernel(float* x, const float* w, int heads, int pos0, float eps, Freqs fr) {
    float* v = x + (static_cast<int64_t>(blockIdx.y) * heads + blockIdx.x) * kD;
    const float r = norm_rope(v, w, pos0 + static_cast<int>(blockIdx.y), eps, fr);
    v[threadIdx.x] = r;
}

__global__ void bd_store_context_kernel(const float* k, const float* v, const float* kw, uint16_t* k_ring,
                                        uint16_t* v_ring, int kv_heads, int pos0, int ring_rows, float eps, Freqs fr) {
    const int t = blockIdx.y, h = blockIdx.x, i = threadIdx.x;
    const int position = pos0 + t;
    const int64_t at = (static_cast<int64_t>(t) * kv_heads + h) * kD;
    const float r = norm_rope(k + at, kw, position, eps, fr);
    const int64_t to = (static_cast<int64_t>(position % ring_rows) * kv_heads + h) * kD + i;
    k_ring[to] = __half_as_ushort(__float2half_rn(r));
    v_ring[to] = __half_as_ushort(__float2half_rn(v[at + i]));
}

__device__ __forceinline__ float4 half4(const uint16_t* p) {
    const uint2 raw = *reinterpret_cast<const uint2*>(p);
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    return make_float4(a.x, a.y, b.x, b.y);
}

constexpr int kAttnSplits = 8;                   // key ranges of a KV head, each a block
constexpr int kAttnWarps = 8, kAttnQueries = 8;  // a warp's queries (row, query head): 64 a KV head
constexpr int kAttnTile = 32;                    // keys a tile: lane j scores key j
constexpr int kAttnPitch = kD + 4;  // a key's floats in shared memory: 8 lanes' float4 loads hit all 32 banks
constexpr int kAttnShared =
    (kAttnWarps * kAttnQueries * kD + kAttnTile * (kAttnPitch + kD) + kAttnWarps * kAttnQueries * kAttnTile) *
    sizeof(float);

// Keys 0 .. keys - 1 of KV head g are the ring's positions lo .. pos0 - 1 (lo = max(0, pos0 - window + 1)), then the
// block's rows. Block (s, g) takes keys s * per .. s * per + per - 1 for all 64 queries of g (query i: row i / 4, head
// 4g + i % 4), a tile of 32 keys at a time in shared memory: lane j scores key j for its warp's 8 queries, then lane l
// adds dimensions 4l .. 4l + 3 of the tile's values. Writes each query's (o[128], m, l) at part + ((g * splits + s) *
// 64 + i) * kAttnPitch.
__global__ void __launch_bounds__(kAttnWarps* kWarp)
    bd_attention_part_kernel(const float* q, const float* kb, const float* vb, const uint16_t* k_ring,
                             const uint16_t* v_ring, float* part, int kv_heads, int rows, int pos0, int ring_rows,
                             int window, int per) {
    extern __shared__ float4 shared4[];
    float* const qs = reinterpret_cast<float*>(shared4);    // [query][kD]
    float* const ks = qs + kAttnWarps * kAttnQueries * kD;  // [key][kAttnPitch]
    float* const vs = ks + kAttnTile * kAttnPitch;          // [key][kD]
    const int s = blockIdx.x, g = blockIdx.y, warp = threadIdx.x / kWarp, lane = threadIdx.x % kWarp;
    float* const ps = vs + kAttnTile * kD + warp * kAttnQueries * kAttnTile;  // the warp's [query][key]
    const int lo = max(0, pos0 - window + 1), ring_keys = pos0 - lo, queries = rows * 4, q0 = warp * kAttnQueries;
    const int first = s * per, last = min(ring_keys + rows, first + per);
    for (int e = threadIdx.x; e < queries * (kD / 4); e += blockDim.x) {
        const int i = e / (kD / 4), d = e % (kD / 4) * 4;
        *reinterpret_cast<float4*>(qs + i * kD + d) =
            *reinterpret_cast<const float4*>(q + (static_cast<int64_t>(i / 4) * kv_heads * 4 + g * 4 + i % 4) * kD + d);
    }
    const float scale = rsqrtf(static_cast<float>(kD));
    float m[kAttnQueries], l[kAttnQueries], acc[kAttnQueries][4];
#pragma unroll
    for (int i = 0; i < kAttnQueries; ++i)
        m[i] = -INFINITY, l[i] = 0.0f, acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;
    for (int k0 = first; k0 < last; k0 += kAttnTile) {
        __syncthreads();  // the queries are in, and the last tile's keys and values are read
        for (int e = threadIdx.x; e < kAttnTile * (kD / 4); e += blockDim.x) {
            const int j = e / (kD / 4), d = e % (kD / 4) * 4, k = k0 + j;
            float4 kk = make_float4(0.0f, 0.0f, 0.0f, 0.0f), vv = kk;
            if (k < last && k < ring_keys) {
                const int64_t at = (static_cast<int64_t>((lo + k) % ring_rows) * kv_heads + g) * kD + d;
                kk = half4(k_ring + at), vv = half4(v_ring + at);
            } else if (k < last) {
                const int64_t at = (static_cast<int64_t>(k - ring_keys) * kv_heads + g) * kD + d;
                kk = *reinterpret_cast<const float4*>(kb + at), vv = *reinterpret_cast<const float4*>(vb + at);
            }
            *reinterpret_cast<float4*>(ks + j * kAttnPitch + d) = kk;
            *reinterpret_cast<float4*>(vs + j * kD + d) = vv;
        }
        __syncthreads();
        float sc[kAttnQueries] = {};
        for (int d = 0; d < kD; d += 4) {
            const float4 kk = *reinterpret_cast<const float4*>(ks + lane * kAttnPitch + d);
#pragma unroll
            for (int i = 0; i < kAttnQueries; ++i) {
                const float4 qq = *reinterpret_cast<const float4*>(qs + (q0 + i) * kD + d);
                sc[i] = fmaf(qq.w, kk.w, fmaf(qq.z, kk.z, fmaf(qq.y, kk.y, fmaf(qq.x, kk.x, sc[i]))));
            }
        }
        const int k = k0 + lane;
#pragma unroll
        for (int i = 0; i < kAttnQueries; ++i) {  // a query past the rows sees no key
            const int t = (q0 + i) / 4;
            const bool seen = q0 + i < queries && k < last && (k >= ring_keys || lo + k >= pos0 + t - window + 1);
            const float sv = seen ? sc[i] * scale : -INFINITY, mx = fmaxf(m[i], warp_max(sv));
            const float c = mx == -INFINITY ? 1.0f : expf(m[i] - mx), p = seen ? expf(sv - mx) : 0.0f;
            l[i] = fmaf(l[i], c, warp_sum(p)), m[i] = mx;
            acc[i][0] *= c, acc[i][1] *= c, acc[i][2] *= c, acc[i][3] *= c;
            ps[i * kAttnTile + lane] = p;
        }
        __syncwarp();
        for (int j = 0; j < kAttnTile; ++j) {
            const float4 vv = *reinterpret_cast<const float4*>(vs + j * kD + lane * 4);
#pragma unroll
            for (int i = 0; i < kAttnQueries; ++i) {
                const float p = ps[i * kAttnTile + j];
                acc[i][0] = fmaf(p, vv.x, acc[i][0]), acc[i][1] = fmaf(p, vv.y, acc[i][1]);
                acc[i][2] = fmaf(p, vv.z, acc[i][2]), acc[i][3] = fmaf(p, vv.w, acc[i][3]);
            }
        }
        __syncwarp();  // ps is read before the next tile writes it
    }
#pragma unroll
    for (int i = 0; i < kAttnQueries; ++i) {
        float* const o =
            part + ((static_cast<int64_t>(g) * kAttnSplits + s) * kAttnWarps * kAttnQueries + q0 + i) * kAttnPitch;
        reinterpret_cast<float4*>(o)[lane] = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
        if (lane == 0)
            o[kD] = m[i], o[kD + 1] = l[i];
    }
}

// One block of kD threads per (row, head): the splits' parts in order, each scaled to the largest m.
__global__ void bd_attention_join_kernel(const float* part, float* out, int kv_heads) {
    const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const float* const p =
        part + (static_cast<int64_t>(h / 4) * kAttnSplits * kAttnWarps * kAttnQueries + t * 4 + h % 4) * kAttnPitch;
    constexpr int64_t kSplit = int64_t{kAttnWarps} * kAttnQueries * kAttnPitch;
    float mx = -INFINITY;
    for (int s = 0; s < kAttnSplits; ++s)
        mx = fmaxf(mx, p[s * kSplit + kD]);
    float l = 0.0f, o = 0.0f;
    for (int s = 0; s < kAttnSplits; ++s) {  // a split without keys has m = -infinity, l = 0 and o = 0
        const float c = expf(p[s * kSplit + kD] - mx);
        l = fmaf(p[s * kSplit + kD + 1], c, l), o = fmaf(p[s * kSplit + d], c, o);
    }
    out[(static_cast<int64_t>(t) * kv_heads * 4 + h) * kD + d] = o / l;
}

constexpr int kTopThreads = 256, kTopSlices = 128;  // a column's slices, each a block's top 16
constexpr int kTopSlice = 262144 / kTopSlices;      // the most values a slice holds

// kBdTopK rounds over n (value, index) pairs in shared memory, each taking the largest not yet taken (ties: the lower
// index; a taken pair's index becomes -1), written by thread 0 to vals[r] and ids[r].
__device__ void top16_rounds(float* v, int32_t* id, int n, float* vals, int32_t* ids) {
    __shared__ float wv[kTopThreads / kWarp];
    __shared__ int wi[kTopThreads / kWarp], ws[kTopThreads / kWarp];
    for (int r = 0; r < kBdTopK; ++r) {
        float bv = -INFINITY;
        int bi = INT_MAX, bs = -1;  // the value, its index and its slot
        for (int e = threadIdx.x; e < n; e += kTopThreads)
            if (id[e] >= 0 && (v[e] > bv || (v[e] == bv && id[e] < bi)))
                bv = v[e], bi = id[e], bs = e;
        const auto meet = [&] {
            for (int offset = 16; offset > 0; offset >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, offset);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, offset), os = __shfl_xor_sync(0xffffffffu, bs, offset);
                if (ov > bv || (ov == bv && oi < bi))
                    bv = ov, bi = oi, bs = os;
            }
        };
        meet();
        if (threadIdx.x % kWarp == 0)
            wv[threadIdx.x / kWarp] = bv, wi[threadIdx.x / kWarp] = bi, ws[threadIdx.x / kWarp] = bs;
        __syncthreads();
        if (threadIdx.x < kWarp) {
            const bool have = threadIdx.x < kTopThreads / kWarp;
            bv = have ? wv[threadIdx.x] : -INFINITY, bi = have ? wi[threadIdx.x] : INT_MAX;
            bs = have ? ws[threadIdx.x] : -1;
            meet();
            if (threadIdx.x == 0) {
                vals[r] = bv, ids[r] = bi;
                if (bs >= 0)
                    id[bs] = -1;
            }
        }
        __syncthreads();
    }
}

// Block (b, t): the top 16 of column t's slice b (values b * len ..), as (value, index) pairs into cand.
__global__ void __launch_bounds__(kTopThreads)
    bd_top16_slice_kernel(const float* x, int n, int len, float* cv, int32_t* ci) {
    __shared__ float v[kTopSlice];
    __shared__ int32_t id[kTopSlice];
    const int b = blockIdx.x, t = blockIdx.y, from = b * len, count = max(0, min(n, from + len) - from);
    for (int e = threadIdx.x; e < count; e += kTopThreads)
        v[e] = x[static_cast<int64_t>(t) * n + from + e], id[e] = from + e;
    __syncthreads();
    const int64_t at = (static_cast<int64_t>(t) * kTopSlices + b) * kBdTopK;
    top16_rounds(v, id, count, cv + at, ci + at);
}

// One block per column: the top 16 of its slices' candidates.
__global__ void __launch_bounds__(kTopThreads)
    bd_top16_join_kernel(const float* cv, const int32_t* ci, int32_t* ids, float* vals) {
    constexpr int kCands = kTopSlices * kBdTopK;
    __shared__ float v[kCands];
    __shared__ int32_t id[kCands];
    const int t = blockIdx.x;
    for (int e = threadIdx.x; e < kCands; e += kTopThreads)
        v[e] = cv[t * kCands + e], id[e] = ci[t * kCands + e];
    __syncthreads();
    top16_rounds(v, id, kCands, vals + t * kBdTopK, ids + t * kBdTopK);
}

// Value r of Q8_0 row `id` of 256 values (8 blocks of a F16 scale and 32 int8, 272 bytes a row).
__device__ __forceinline__ float q8_0_value(const uint8_t* rows, int32_t id, int r) {
    const uint8_t* b = rows + static_cast<int64_t>(id) * (kBdRank / 32 * 34) + r / 32 * 34;
    return __half2float(*reinterpret_cast<const __half*>(b)) * static_cast<float>(static_cast<int8_t>(b[2 + r % 32]));
}

// One block per draft row, thread r loads value r of the 16 predecessor rows (times the gate) and the 16 candidate
// rows, then thread (a, c) sums its pair over r in order.
__global__ void __launch_bounds__(kBdRank)
    bd_lattice_kernel(const int32_t* ids, const float* vals, const float* gate, int32_t anchor, const uint8_t* P,
                      const uint8_t* S, float* out) {
    const int i = blockIdx.x, t = threadIdx.x;
    __shared__ float p[kBdTopK][kBdRank + 1], s[kBdTopK][kBdRank + 1];  // +1: (c + r) % 32 banks for 16 c
    const float g = gate[i * kBdRank + t];
    for (int k = 0; k < kBdTopK; ++k) {
        p[k][t] = q8_0_value(P, i == 0 ? anchor : ids[(i - 1) * kBdTopK + k], t) * g;
        s[k][t] = q8_0_value(S, ids[i * kBdTopK + k], t);
    }
    __syncthreads();
    const int a = t / kBdTopK, c = t % kBdTopK;
    float acc = 0.0f;
    for (int r = 0; r < kBdRank; ++r)
        acc += p[a][r] * s[c][r];
    out[(i * kBdTopK + a) * kBdTopK + c] = vals[i * kBdTopK + c] + acc;
}

}  // namespace

void bd_conv(const float* x, const float* coef, const float* base, int side, float* out, bool add, int n, int rows,
             cudaStream_t stream) {
    if (n % kBdGroupSize != 0 || rows < 1)
        throw Error("bd_conv needs a width divisible by 16 and at least one row.");
    bd_conv_kernel<<<dim3((n + kThreads - 1) / kThreads, rows), kThreads, 0, stream>>>(x, coef, base, side, out, add,
                                                                                       n);
}

void bd_norm_rope(float* x, const float* w, int heads, int rows, int pos0, float eps, float theta,
                  cudaStream_t stream) {
    bd_norm_rope_kernel<<<dim3(heads, rows), kD, 0, stream>>>(x, w, heads, pos0, eps, freqs_of(theta));
}

void bd_store_context(const float* k, const float* v, const float* k_weight, uint16_t* k_ring, uint16_t* v_ring,
                      int kv_heads, int rows, int pos0, int ring_rows, float eps, float theta, cudaStream_t stream) {
    bd_store_context_kernel<<<dim3(kv_heads, rows), kD, 0, stream>>>(k, v, k_weight, k_ring, v_ring, kv_heads, pos0,
                                                                     ring_rows, eps, freqs_of(theta));
}

int64_t bd_attention_scratch_floats(int kv_heads) {
    return int64_t{kv_heads} * kAttnSplits * kAttnWarps * kAttnQueries * kAttnPitch;
}

void bd_attention(const float* q, const float* kb, const float* vb, const uint16_t* k_ring, const uint16_t* v_ring,
                  float* out, int heads, int kv_heads, int rows, int pos0, int ring_rows, int window, float* scratch,
                  cudaStream_t stream) {
    if (heads != 4 * kv_heads || rows < 1 || 4 * rows > kAttnWarps * kAttnQueries || window < 1 ||
        ring_rows < window - 1)
        throw Error("bd_attention supports 4 query heads per KV head, 1 to 16 rows and a ring that holds the window.");
    const int keys = std::min(pos0, window - 1) + rows, span = kAttnSplits * kAttnTile;
    const int per = (keys + span - 1) / span * kAttnTile;
    TORCH_CUDA_CHECK(
        cudaFuncSetAttribute(bd_attention_part_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kAttnShared));
    bd_attention_part_kernel<<<dim3(kAttnSplits, kv_heads), kAttnWarps * kWarp, kAttnShared, stream>>>(
        q, kb, vb, k_ring, v_ring, scratch, kv_heads, rows, pos0, ring_rows, window, per);
    bd_attention_join_kernel<<<dim3(rows, heads), kD, 0, stream>>>(scratch, out, kv_heads);
}

int64_t bd_top16_scratch_floats(int columns) {
    return int64_t{2} * columns * kTopSlices * kBdTopK;
}

void bd_top16(const float* x, int n, int columns, int32_t* ids, float* vals, float* scratch, cudaStream_t stream) {
    if (n < 1 || n > kTopSlices * kTopSlice || columns < 1)
        throw Error("bd_top16 takes 1 to 262,144 values a column.");
    float* const cv = scratch;
    int32_t* const ci = reinterpret_cast<int32_t*>(scratch + int64_t{columns} * kTopSlices * kBdTopK);
    bd_top16_slice_kernel<<<dim3(kTopSlices, columns), kTopThreads, 0, stream>>>(
        x, n, (n + kTopSlices - 1) / kTopSlices, cv, ci);
    bd_top16_join_kernel<<<columns, kTopThreads, 0, stream>>>(cv, ci, ids, vals);
}

void bd_lattice(const int32_t* ids, const float* vals, const float* gate, int32_t anchor, const uint8_t* P,
                const uint8_t* S, float* out, int rows, cudaStream_t stream) {
    static_assert(kBdTopK * kBdTopK == kBdRank, "one thread per (predecessor, candidate) pair and per rank value");
    bd_lattice_kernel<<<rows, kBdRank, 0, stream>>>(ids, vals, gate, anchor, P, S, out);
}

}  // namespace torch::kernels

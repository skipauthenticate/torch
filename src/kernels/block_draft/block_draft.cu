#include <cuda_fp16.h>

#include <climits>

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

// One block of kD threads per (head, row): the head's RMS norm, then the rotary pairs (i, i + 64), whose angles are
// computed in double (positions reach 262,144).
__device__ float norm_rope(const float* v, const float* w, int position, float eps, float theta) {
    __shared__ float s[kD];
    const int i = threadIdx.x;
    const float a = v[i];
    const float ss = block_sum(a * a);
    s[i] = a * rsqrtf(ss / static_cast<float>(kD) + eps) * w[i];
    __syncthreads();
    const int j = i % (kD / 2);
    const double angle = static_cast<double>(position) * pow(static_cast<double>(theta), -2.0 * j / kD);
    const float c = static_cast<float>(cos(angle)), sn = static_cast<float>(sin(angle));
    const float r = i < kD / 2 ? s[i] * c - s[i + kD / 2] * sn : s[i] * c + s[i - kD / 2] * sn;
    __syncthreads();  // s is read before the next call writes it
    return r;
}

__global__ void bd_norm_rope_kernel(float* x, const float* w, int heads, int pos0, float eps, float theta) {
    float* v = x + (static_cast<int64_t>(blockIdx.y) * heads + blockIdx.x) * kD;
    const float r = norm_rope(v, w, pos0 + static_cast<int>(blockIdx.y), eps, theta);
    v[threadIdx.x] = r;
}

__global__ void bd_store_context_kernel(const float* k, const float* v, const float* kw, uint16_t* k_ring,
                                        uint16_t* v_ring, int kv_heads, int pos0, int ring_rows, float eps,
                                        float theta) {
    const int t = blockIdx.y, h = blockIdx.x, i = threadIdx.x;
    const int position = pos0 + t;
    const int64_t at = (static_cast<int64_t>(t) * kv_heads + h) * kD;
    const float r = norm_rope(k + at, kw, position, eps, theta);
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

__device__ __forceinline__ float dot4(float4 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

// The online softmax over N more scores s (already reduced and scaled) and their values vv (this lane's 4 dimensions).
template <int N>
__device__ __forceinline__ void online(const float (&s)[N], const float4 (&vv)[N], float& m, float& l,
                                       float (&acc)[4]) {
    float mx = m;
#pragma unroll
    for (int j = 0; j < N; ++j)
        mx = fmaxf(mx, s[j]);
    const float c = expf(m - mx);  // 0 before the first key (m = -infinity)
    l *= c;
#pragma unroll
    for (int d = 0; d < 4; ++d)
        acc[d] *= c;
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const float e = expf(s[j] - mx);
        l += e;
        acc[0] += e * vv[j].x, acc[1] += e * vv[j].y, acc[2] += e * vv[j].z, acc[3] += e * vv[j].w;
    }
    m = mx;
}

// One block per (row, KV head); warp w is query head kv * G + w, lane l holds dimensions 4l .. 4l + 3. The ring's
// keys go eight at a time, then one at a time, then all the block's rows.
template <int G>
__global__ void __launch_bounds__(G* kWarp)
    bd_attention_kernel(const float* q, const float* kb, const float* vb, const uint16_t* k_ring,
                        const uint16_t* v_ring, float* out, int kv_heads, int pos0, int ring_rows, int window) {
    const int rows = static_cast<int>(gridDim.x);
    const int t = blockIdx.x, g = blockIdx.y, warp = threadIdx.x / kWarp, lane = threadIdx.x % kWarp;
    const int heads = kv_heads * G, h = g * G + warp;
    const float4 qq = reinterpret_cast<const float4*>(q + (static_cast<int64_t>(t) * heads + h) * kD)[lane];
    const float scale = rsqrtf(static_cast<float>(kD));
    float m = -INFINITY, l = 0.0f, acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const auto ring_at = [&](int position) {
        return (static_cast<int64_t>(position % ring_rows) * kv_heads + g) * kD + lane * 4;
    };
    constexpr int kStep = 8;
    int p = max(0, pos0 + t - window + 1);
    for (; p + kStep <= pos0; p += kStep) {
        float s[kStep];
        float4 vv[kStep];
#pragma unroll
        for (int j = 0; j < kStep; ++j) {
            const int64_t at = ring_at(p + j);
            s[j] = dot4(qq, half4(k_ring + at));
            vv[j] = half4(v_ring + at);
        }
#pragma unroll
        for (int j = 0; j < kStep; ++j)
            s[j] = warp_sum(s[j]) * scale;
        online<kStep>(s, vv, m, l, acc);
    }
    for (; p < pos0; ++p) {
        const int64_t at = ring_at(p);
        const float s[1] = {warp_sum(dot4(qq, half4(k_ring + at))) * scale};
        const float4 vv[1] = {half4(v_ring + at)};
        online<1>(s, vv, m, l, acc);
    }
    for (int j = 0; j < rows; ++j) {  // the block's rows, the later ones too
        const int64_t at = (static_cast<int64_t>(j) * kv_heads + g) * kD;
        const float s[1] = {warp_sum(dot4(qq, reinterpret_cast<const float4*>(kb + at)[lane])) * scale};
        const float4 vv[1] = {reinterpret_cast<const float4*>(vb + at)[lane]};
        online<1>(s, vv, m, l, acc);
    }
    reinterpret_cast<float4*>(out + (static_cast<int64_t>(t) * heads + h) * kD)[lane] =
        make_float4(acc[0] / l, acc[1] / l, acc[2] / l, acc[3] / l);
}

constexpr int kTopThreads = 1024;

// One block per column: kBdTopK rounds, each the largest value not yet chosen (ties: the lower index).
__global__ void __launch_bounds__(kTopThreads) bd_top16_kernel(const float* x, int n, int32_t* ids, float* vals) {
    const int t = blockIdx.x;
    x += static_cast<int64_t>(t) * n;
    __shared__ int chosen[kBdTopK];
    __shared__ float wv[kTopThreads / kWarp];
    __shared__ int wi[kTopThreads / kWarp];
    for (int r = 0; r < kBdTopK; ++r) {
        float bv = -INFINITY;
        int bi = INT_MAX;
        for (int i = threadIdx.x; i < n; i += kTopThreads) {
            bool taken = false;
            for (int c = 0; c < r; ++c)
                taken |= chosen[c] == i;
            const float v = x[i];
            if (!taken && (v > bv || (v == bv && i < bi)))
                bv = v, bi = i;
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, offset);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, offset);
            if (ov > bv || (ov == bv && oi < bi))
                bv = ov, bi = oi;
        }
        if (threadIdx.x % kWarp == 0)
            wv[threadIdx.x / kWarp] = bv, wi[threadIdx.x / kWarp] = bi;
        __syncthreads();
        if (threadIdx.x < kWarp) {
            bv = wv[threadIdx.x], bi = wi[threadIdx.x];
            for (int offset = 16; offset > 0; offset >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, offset);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, offset);
                if (ov > bv || (ov == bv && oi < bi))
                    bv = ov, bi = oi;
            }
            if (threadIdx.x == 0) {
                chosen[r] = bi;
                ids[t * kBdTopK + r] = bi;
                vals[t * kBdTopK + r] = bv;
            }
        }
        __syncthreads();
    }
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
    bd_norm_rope_kernel<<<dim3(heads, rows), kD, 0, stream>>>(x, w, heads, pos0, eps, theta);
}

void bd_store_context(const float* k, const float* v, const float* k_weight, uint16_t* k_ring, uint16_t* v_ring,
                      int kv_heads, int rows, int pos0, int ring_rows, float eps, float theta, cudaStream_t stream) {
    bd_store_context_kernel<<<dim3(kv_heads, rows), kD, 0, stream>>>(k, v, k_weight, k_ring, v_ring, kv_heads, pos0,
                                                                     ring_rows, eps, theta);
}

void bd_attention(const float* q, const float* kb, const float* vb, const uint16_t* k_ring, const uint16_t* v_ring,
                  float* out, int heads, int kv_heads, int rows, int pos0, int ring_rows, int window,
                  cudaStream_t stream) {
    if (heads != 4 * kv_heads)
        throw Error("bd_attention supports 4 query heads per KV head.");
    bd_attention_kernel<4><<<dim3(rows, kv_heads), 4 * kWarp, 0, stream>>>(q, kb, vb, k_ring, v_ring, out, kv_heads,
                                                                           pos0, ring_rows, window);
}

void bd_top16(const float* x, int n, int columns, int32_t* ids, float* vals, cudaStream_t stream) {
    bd_top16_kernel<<<columns, kTopThreads, 0, stream>>>(x, n, ids, vals);
}

void bd_lattice(const int32_t* ids, const float* vals, const float* gate, int32_t anchor, const uint8_t* P,
                const uint8_t* S, float* out, int rows, cudaStream_t stream) {
    static_assert(kBdTopK * kBdTopK == kBdRank, "one thread per (predecessor, candidate) pair and per rank value");
    bd_lattice_kernel<<<rows, kBdRank, 0, stream>>>(ids, vals, gate, anchor, P, S, out);
}

}  // namespace torch::kernels

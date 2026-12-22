// A prompt chunk's Q8_0 products on tile_q8_0's tiles (window.h), bit for bit window_q8's and window_swiglu_q8's
// numbers at any number of columns.
//
// chunk_q4.cu's structure: one block of 8 warps an SM takes output tiles of 128 rows (8 tiles of 16) by 128 columns in
// turn, row tiles fastest, so the blocks at work share a column tile of activations in L2. A stage is one group of 4
// units: the 8 tiles' 2,176 bytes, the column tile's 4 units of Q8Columns and their scales, copied with cp.async 4
// stages deep. Each warp holds 32 x 64 outputs and folds every unit as window_q8 does: mma.sync s8 from C = 1.5 * 2^23,
// t = fmaf(dw, D, -(dw * 1.5 * 2^23)), acc = fmaf(dx, t, acc). With SwiGLU a block's 8 tiles are 4 gate tiles, each
// beside the up tile of the same rows, so a warp holds the gate and up sums of 16 rows: it forms h = silu(g) * u in
// registers and writes h as the down product's Q8 columns, each 32-row block's scale from the pair of warps holding it.
#include <cuda_fp16.h>

#include <algorithm>

#include "core/cuda_check.h"
#include "core/error.h"
#include "kernels/common.cuh"
#include "kernels/window/window.h"

namespace torch::kernels {
namespace {

constexpr int kThreads = 256, kGroupBytes = 2176, kStages = 4, kMagic = 0x4B400000;
constexpr float kMagicValue = 12582912.0f;    // 1.5 * 2^23
constexpr int kMF = 2, kNF = 8, kWarpsN = 2;  // a warp's 32 x 64 outputs: 2 row tiles, 8 n-tiles
constexpr int kA = 8 * kGroupBytes, kB = 4 * 128 * 32, kStage = kA + kB + 4 * 128 * 4;  // + the columns' scales
constexpr int kShared = kStages * kStage + 8 * 64 * 4 + 16;  // + each warp's column maxima of h (SwiGLU), the magic

struct Args {
    const uint8_t* w[kWindowMaxParts];  // SwiGLU: gate, up
    float* y[kWindowMaxParts];
    int rows[kWindowMaxParts];
    int first[kWindowMaxParts + 1];  // each part's first row tile of 128 (SwiGLU: 64 rows of h), then the total
    int groups;                      // cols / 128
    Q8Columns x, h;                  // h: SwiGLU's output
};

__device__ __forceinline__ void cp16(unsigned dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ uint4 lds128(unsigned at) {
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(at));
    return v;
}
__device__ __forceinline__ uint2 lds64(unsigned at) {
    uint2 v;
    asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(at));
    return v;
}

// d = c + (the exact int32 dot product of a's 16 x 32 and b's 32 x 8 int8): with c = 1.5 * 2^23 as F32 bits, d's bits
// are the F32 1.5 * 2^23 + isum.
__device__ __forceinline__ void mma_s8(int (&d)[4], const uint4& a, uint2 b, const int (&c)[4]) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y), "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
}

template <bool kSwiglu>
__global__ void __launch_bounds__(kThreads, 1) chunk_q8_kernel(Args a) {
    extern __shared__ __align__(16) uint8_t smem[];
    const int tid = static_cast<int>(threadIdx.x), warp = tid / kWarp, lane = tid % kWarp, g = lane / 4, t = lane % 4;
    const int wm = warp / kWarpsN, wn = warp % kWarpsN, groups = a.groups, columns = a.x.columns;
    const int mtiles = a.first[kWindowMaxParts], tiles = mtiles * ((columns + 127) / 128);
    const size_t stride = static_cast<size_t>(a.x.stride), tile_bytes = size_t{kGroupBytes} * groups;
    const auto s0 = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    float* const amax_of = reinterpret_cast<float*>(smem + kStages * kStage);  // [warp][its 64 columns]
    // The mma's C: 1.5 * 2^23 in four registers kept for the whole kernel (opaque to the compiler, so it neither
    // rebuilds them with moves nor lets an mma overwrite them)
    const unsigned mq = s0 + kStages * kStage + 8 * 64 * 4;
    if (tid == 0)
        asm volatile("st.shared.u32 [%0], %1;" ::"r"(mq), "r"(kMagic) : "memory");
    __syncthreads();
    int magic[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        asm volatile("ld.shared.u32 %0, [%1];" : "=r"(magic[i]) : "r"(mq) : "memory");
    for (int tile = static_cast<int>(blockIdx.x); tile < tiles; tile += static_cast<int>(gridDim.x)) {
        const int mt = tile % mtiles, n0 = tile / mtiles * 128;
        int part = 0;
        while (part + 1 < kWindowMaxParts && mt >= a.first[part + 1])
            ++part;
        // The block's 8 row tiles, one a warp to copy: tiles T0 .. T0 + 7 of the part, or (SwiGLU) gate tile T0 + i
        // and up tile T0 + i in turn. A tile past the part's end reads its last one and is not stored.
        const int rows = a.rows[part], last = rows / 16 - 1, T0 = kSwiglu ? 4 * mt : 8 * (mt - a.first[part]);
        const int mine = min(T0 + (kSwiglu ? warp / 2 : warp), last);
        // This thread's copy sources once a tile; a group adds one offset, a copy an immediate or a unit's step: its
        // warp's tile's 2,048 bytes of A fragments, 512 a copy, and (lanes 0-7) its 128 bytes of scales; in each unit,
        // half tid % 2 of column tid / 2; threads 0-127 four columns' scales of unit tid / 32.
        const uint8_t* wa = a.w[kSwiglu ? warp % 2 : part] + static_cast<size_t>(mine) * tile_bytes + 16 * lane;
        const uint8_t* xa = a.x.q + static_cast<size_t>(min(n0 + tid / 2, columns - 1)) * 32 + 16 * (tid % 2);
        const size_t xstep = stride * 32;  // a unit
        const uint8_t* da = reinterpret_cast<const uint8_t*>(a.x.d + static_cast<size_t>(tid / 32 % 4) * stride +
                                                             min(n0 + 4 * (tid % 32), static_cast<int>(stride) - 4));
        const unsigned sa = warp * kGroupBytes + 16 * lane, sx = kA + 16 * tid, sd = kA + kB + 16 * tid;
        struct Stage {
            unsigned st;
            const uint8_t *w, *x, *d;
        };
        const auto stage = [&](int slot, int j) {
            return Stage{s0 + slot * kStage, wa + static_cast<size_t>(j) * kGroupBytes,
                         xa + static_cast<size_t>(j) * 4 * xstep, da + static_cast<size_t>(j) * 4 * stride * 4};
        };
        const auto copy = [&](const Stage& sg, int i) {  // this thread's copy i (0-9) of a group
            if (i < 4)
                cp16(sg.st + sa + 512 * i, sg.w + 512 * i);
            else if (i == 4) {
                if (lane < 8)
                    cp16(sg.st + sa + 2048, sg.w + 2048);
            } else if (i < 9)
                cp16(sg.st + sx + 4096 * (i - 5), sg.x + (i - 5) * xstep);
            else if (tid < 128)
                cp16(sg.st + sd, sg.d);
        };
        float acc[kMF][kNF][4];
#pragma unroll
        for (int m = 0; m < kMF; ++m)
#pragma unroll
            for (int n = 0; n < kNF; ++n)
#pragma unroll
                for (int q = 0; q < 4; ++q)
                    acc[m][n][q] = 0.0f;

#pragma unroll
        for (int s = 0; s < kStages - 1; ++s) {
            if (s < groups) {
                const Stage sg = stage(s, s);
#pragma unroll
                for (int i = 0; i < 10; ++i)
                    copy(sg, i);
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
        int slot = 0, nslot = kStages - 1;  // ring slots of the group that arrived and of the one copied
#pragma unroll 1
        for (int j = 0; j < groups; ++j) {
            asm volatile("cp.async.wait_group %0;" ::"n"(kStages - 2) : "memory");
            __syncthreads();  // group j landed; every warp is done with group j - 1's slot
            const unsigned st = s0 + slot * kStage;
            const bool more = j + kStages - 1 < groups;
            const Stage sn = stage(nslot, j + kStages - 1);
            const unsigned ab = st + 2 * wm * kGroupBytes + 16 * lane, bb = st + kA + (wn * 64 + g) * 32 + 8 * t;
            const unsigned db = st + kA + kB + (wn * 64 + 2 * t) * 4;
            uint4 sc[kMF];  // unit i's scales of rows g and g + 8 (F16 pair) in component i
#pragma unroll
            for (int m = 0; m < kMF; ++m)
                sc[m] = lds128(st + (2 * wm + m) * kGroupBytes + 2048 + 16 * g);
#pragma unroll
            for (int i = 0; i < 4; ++i) {  // unit i: the next group's copies go out at units 0 and 2
                if (more && i % 2 == 0)
#pragma unroll
                    for (int c = 5 * (i / 2); c < 5 * (i / 2 + 1); ++c)
                        copy(sn, c);
                uint4 af[kMF];
                float dw[kMF][2], dm[kMF][2];  // rows g and g + 8: the scale, and -(scale * 1.5 * 2^23), exact
#pragma unroll
                for (int m = 0; m < kMF; ++m) {
                    af[m] = lds128(ab + m * kGroupBytes + 512 * i);
                    const uint32_t s = i == 0 ? sc[m].x : i == 1 ? sc[m].y : i == 2 ? sc[m].z : sc[m].w;
                    dw[m][0] = f16_to_f32(static_cast<uint16_t>(s & 0xffff));
                    dw[m][1] = f16_to_f32(static_cast<uint16_t>(s >> 16));
                    dm[m][0] = -__fmul_rn(dw[m][0], kMagicValue), dm[m][1] = -__fmul_rn(dw[m][1], kMagicValue);
                }
#pragma unroll
                for (int n = 0; n < kNF; ++n) {
                    const uint2 bq = lds64(bb + 4096 * i + 256 * n), dv = lds64(db + 512 * i + 32 * n);
                    const float dx[2] = {__uint_as_float(dv.x), __uint_as_float(dv.y)};
#pragma unroll
                    for (int m = 0; m < kMF; ++m) {
                        int s[4];
                        mma_s8(s, af[m], bq, magic);
#pragma unroll
                        for (int k = 0; k < 4; ++k) {  // t = RN(dw * isum), then acc += dx * t rounded once
                            const float tk = __fmaf_rn(dw[m][k / 2], __int_as_float(s[k]), dm[m][k / 2]);
                            acc[m][n][k] = __fmaf_rn(dx[k % 2], tk, acc[m][n][k]);
                        }
                    }
                }
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
            slot = slot + 1 == kStages ? 0 : slot + 1;
            nslot = nslot + 1 == kStages ? 0 : nslot + 1;
        }
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();  // the next tile's copies reuse the ring
        if constexpr (!kSwiglu) {
            float* y = a.y[part];
#pragma unroll
            for (int m = 0; m < kMF; ++m)
#pragma unroll
                for (int n = 0; n < kNF; ++n)
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int row = (T0 + 2 * wm + m) * 16 + g + 8 * (q / 2),
                                  c = n0 + wn * 64 + 8 * n + 2 * t + q % 2;
                        if (row < rows && c < columns)
                            y[static_cast<size_t>(c) * static_cast<size_t>(rows) + static_cast<size_t>(row)] =
                                acc[m][n][q];
                    }
        } else {
            // h = silu(g) * u, then each column's 32-row Q8 block of h as quantize_q8 makes it (window_swiglu_q8's
            // epilogue): the largest magnitude over this warp's 16 rows (lanes g = 0 .. 7), then over the warp pair.
            float hv[kNF][4], amax[kNF][2];
#pragma unroll
            for (int n = 0; n < kNF; ++n) {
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
            if (g == 0)
#pragma unroll
                for (int n = 0; n < kNF; ++n)
#pragma unroll
                    for (int e = 0; e < 2; ++e)
                        amax_of[warp * 64 + 8 * n + 2 * t + e] = amax[n][e];
            __syncthreads();
            const int ht = T0 + wm, unit_h = ht / 2, half = ht % 2;  // this warp's 16 rows of h: half of a block
            if (ht <= last)
#pragma unroll
                for (int n = 0; n < kNF; ++n)
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const int col = n0 + wn * 64 + 8 * n + 2 * t + e;
                        if (col >= columns)
                            continue;
                        const float m = fmaxf(amax[n][e], amax_of[(warp ^ kWarpsN) * 64 + 8 * n + 2 * t + e]);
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
    asm volatile("" ::"r"(magic[0]), "r"(magic[1]), "r"(magic[2]), "r"(magic[3]));
}

template <bool kSwiglu>
void launch(const Args& a, cudaStream_t stream) {
    static const int sms = [] {
        int n = 0;
        TORCH_CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, 0));
        TORCH_CUDA_CHECK(
            cudaFuncSetAttribute(chunk_q8_kernel<kSwiglu>, cudaFuncAttributeMaxDynamicSharedMemorySize, kShared));
        return n;
    }();
    const int tiles = a.first[kWindowMaxParts] * ((a.x.columns + 127) / 128);
    chunk_q8_kernel<kSwiglu><<<std::min(sms, tiles), kThreads, kShared, stream>>>(a);
    TORCH_CUDA_CHECK(cudaGetLastError());
}

bool whole(const Q8Columns& x) {  // q8_columns_at's layout, not a column slice: 16-byte copies of the scales
    return reinterpret_cast<uintptr_t>(x.q) % 16 == 0 && reinterpret_cast<uintptr_t>(x.d) % 16 == 0;
}

}  // namespace

void chunk_q8(const WindowPart* parts, int count, int cols, const Q8Columns& x, cudaStream_t stream) {
    if (count < 1 || count > kWindowMaxParts || x.columns < 1 || x.units != cols / 32 || !whole(x))
        throw Error(
            "chunk_q8 takes 1 to 4 parts and whole Q8Columns of cols / 32 units (not a column slice); this is a bug in "
            "the engine.");
    Args a{};
    int mtiles = 0;
    for (int p = 0; p < kWindowMaxParts; ++p) {
        a.first[p] = mtiles;
        if (p >= count)
            continue;
        if (!window_q8_fits(parts[p].rows, cols))
            throw Error("chunk_q8 takes the shapes window_q8_fits names; this is a bug in the engine.");
        a.w[p] = parts[p].w, a.y[p] = parts[p].y, a.rows[p] = parts[p].rows;
        mtiles += (parts[p].rows + 127) / 128;
    }
    a.first[kWindowMaxParts] = mtiles;
    a.groups = cols / 128, a.x = x;
    launch<false>(a, stream);
}

void chunk_swiglu_q8(const uint8_t* gate, const uint8_t* up, int rows, int cols, const Q8Columns& x, const Q8Columns& h,
                     cudaStream_t stream) {
    if (!window_q8_fits(rows, cols) || rows % 32 != 0 || x.columns < 1 || x.units != cols / 32 ||
        h.units != rows / 32 || h.columns != x.columns || !whole(x))
        throw Error(
            "chunk_swiglu_q8 takes rows a multiple of 32, whole Q8Columns x and h of rows / 32 units; this is a bug in "
            "the engine.");
    Args a{};
    a.w[0] = gate, a.w[1] = up, a.rows[0] = rows;
    for (int p = 1; p <= kWindowMaxParts; ++p)
        a.first[p] = (rows + 63) / 64;
    a.groups = cols / 128, a.x = x, a.h = h;
    launch<true>(a, stream);
}

}  // namespace torch::kernels

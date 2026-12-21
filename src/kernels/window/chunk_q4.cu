// A prompt chunk's products on tile_q4_k's tiles (window.h), bit for bit window_q4's numbers at any number of columns.
//
// One block of 8 warps an SM takes output tiles of 128 rows (8 tiles) by 128 columns in turn, row tiles fastest, so the
// 16 blocks at work share one column tile of activations in L2. A stage is one group of 256: the 8 tiles' 2,144 bytes
// as tile_q4_k lays them out, the column tile's 8 units of activations (Q8Blocks) and their s and e, copied with
// cp.async 3 stages deep, in two runs a group (fewer runs measured faster). Right after a stage's barrier the block
// turns its metadata, s and e into a fold buffer (ds, or ds / 16 for rows g + 8, and ndm a row; s and e a column).
// Each warp holds 32 x 64 outputs: mma.sync u8 x s8 sums from 0 over a group, codes from the low nibbles for rows g and
// left in the high nibbles for rows g + 8 (16 x code, one LOP3 a register), so U = RN(ds * float(I1)) and
// RN((ds / 16) * float(16 I1)), the same bits (|16 I1| < 2^24). A warp folds group j - 1 right after group j's
// barrier; group j's first k-step then starts the sums from 0.
#include <cuda_fp16.h>

#include <algorithm>

#include "core/cuda_check.h"
#include "core/error.h"
#include "kernels/common.cuh"
#include "kernels/window/window.h"

namespace torch::kernels {
namespace {

constexpr int kThreads = 256, kGroupBytes = 2144, kStages = 3;
constexpr int kTM = 32, kTN = 64, kMF = kTM / 16, kNF = kTN / 8, kWarpsN = 128 / kTN;   // a warp's outputs
constexpr int kA = 8 * kGroupBytes, kB = 8 * 128 * 32, kStage = kA + kB + 2 * 128 * 4;  // + s and e
constexpr int kFoldRows = 8 * 8 * 16, kFold = kFoldRows + 64 * 16;  // [tile][g] 4 floats, then [column pair] 4
constexpr int kShared = kStages * kStage + 2 * kFold;

struct Args {
    const uint8_t* w[kWindowMaxParts];
    float* y[kWindowMaxParts];
    int rows[kWindowMaxParts];
    int first[kWindowMaxParts + 1];  // each part's first row tile of 128, then the total
    int groups;                      // cols / 256
    Q8Blocks x;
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

// d += a (16 x 32 codes as u8) times b (32 x 8 int8); d = a b for a group's first k-step.
__device__ __forceinline__ void mma_u8s8(int (&d)[4], const uint4& a, uint2 b) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}
__device__ __forceinline__ void mma_u8s8_first(int (&d)[4], const uint4& a, uint2 b) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y), "r"(0));
}

__global__ void __launch_bounds__(kThreads, 1) chunk_q4_kernel(Args a) {
    extern __shared__ __align__(16) uint8_t smem[];
    const int tid = static_cast<int>(threadIdx.x), warp = tid / kWarp, lane = tid % kWarp, g = lane / 4, t = lane % 4;
    const int wm = warp / kWarpsN, wn = warp % kWarpsN, groups = a.groups, columns = a.x.columns;
    const int mtiles = a.first[kWindowMaxParts], tiles = mtiles * ((columns + 127) / 128);
    const size_t stride = static_cast<size_t>(a.x.stride), tile_bytes = size_t{kGroupBytes} * groups;
    const auto s0 = static_cast<unsigned>(__cvta_generic_to_shared(smem)), f0 = s0 + kStages * kStage;
    for (int tile = static_cast<int>(blockIdx.x); tile < tiles; tile += static_cast<int>(gridDim.x)) {
        const int mt = tile % mtiles, n0 = tile / mtiles * 128;
        int part = 0;
        while (part + 1 < kWindowMaxParts && mt >= a.first[part + 1])
            ++part;
        const int rows = a.rows[part], r0 = (mt - a.first[part]) * 128, last = rows / 16 - 1 - r0 / 16;
        const uint8_t* w = a.w[part] + static_cast<size_t>(r0 / 16) * tile_bytes;
        // This thread's copy sources once a tile (a tile past the part's end or a column past the chunk's reads one
        // that exists); a group adds one offset, a copy an immediate or a unit's step: warp w's tile's 2,048 bytes of
        // codes, 512 a copy; column tid / 2's half tid % 2 of each unit; threads 0-47 a tile's metadata (16 of its 96
        // bytes), threads 48-111 four columns of s or of e.
        const uint8_t* wa = w + static_cast<size_t>(min(warp, last)) * tile_bytes + 16 * lane;
        const uint8_t* xa = a.x.q + static_cast<size_t>(min(n0 + tid / 2, columns - 1)) * 32 + 16 * (tid % 2);
        const size_t xstep = stride * 32;  // a unit
        const bool extra = tid < 112;
        const uint8_t* ea = wa;
        unsigned se = 0;
        size_t estep = 0;
        if (tid < 48) {
            ea = w + static_cast<size_t>(min(tid / 6, last)) * tile_bytes + 2048 + 16 * (tid % 6);
            se = tid / 6 * kGroupBytes + 2048 + 16 * (tid % 6);
            estep = kGroupBytes;
        } else if (extra) {
            const int c = tid - 48, which = c / 32, at = min(n0 + 4 * (c % 32), static_cast<int>(stride) - 4);
            ea = reinterpret_cast<const uint8_t*>((which ? a.x.e : a.x.s) + at);
            se = kA + kB + which * 512 + 16 * (c % 32);
            estep = stride * sizeof(float);
        }
        const unsigned sa = warp * kGroupBytes + 16 * lane, sx = kA + 16 * tid;
        struct Stage {
            unsigned st;
            const uint8_t *w, *x, *e;
        };
        const auto stage = [&](int slot, int j) {
            return Stage{s0 + slot * kStage, wa + static_cast<size_t>(j) * kGroupBytes,
                         xa + static_cast<size_t>(j) * 8 * xstep, ea + static_cast<size_t>(j) * estep};
        };
        const auto copy = [&](const Stage& sg, int i) {  // this thread's copy i (0-12) of a group
            if (i < 4)
                cp16(sg.st + sa + 512 * i, sg.w + 512 * i);
            else if (i < 12)
                cp16(sg.st + sx + 4096 * (i - 4), sg.x + (i - 4) * xstep);
            else if (extra)
                cp16(sg.st + se, sg.e);
        };
        // one value of the fold buffer a thread: rows 0-127 their ds (/ 16 for rows g + 8) and ndm, columns their s, e
        const auto convert = [&](unsigned st, unsigned fb) {
            if (tid < 128) {
                const int T = tid / 16, gg = tid % 8, h = tid / 8 % 2;
                const uint8_t* meta = smem + (st - s0) + T * kGroupBytes + 2048;
                const float d = __half2float(*reinterpret_cast<const __half*>(meta + 8 * gg + 2 * h));
                const float dmin = __half2float(*reinterpret_cast<const __half*>(meta + 8 * gg + 4 + 2 * h));
                const float ds = __fmul_rn(d, static_cast<float>(meta[64 + 4 * gg + h]));
                const float ndm = -__fmul_rn(dmin, static_cast<float>(meta[64 + 4 * gg + 2 + h]));
                float* o = reinterpret_cast<float*>(smem + (fb - s0) + (T * 8 + gg) * 16 + 4 * h);
                o[0] = h ? __fmul_rn(ds, 0.0625f) : ds;
                o[2] = ndm;
            } else {
                const int c = tid - 128;
                const float* side = reinterpret_cast<const float*>(smem + (st - s0) + kA + kB);
                float* o = reinterpret_cast<float*>(smem + (fb - s0) + kFoldRows + c / 2 * 16 + 4 * (c % 2));
                o[0] = side[c];
                o[2] = side[128 + c];
            }
        };
        float acc[kMF][kNF][4];
        int d[kMF][kNF][4];  // a group's sums
#pragma unroll
        for (int m = 0; m < kMF; ++m)
#pragma unroll
            for (int n = 0; n < kNF; ++n)
#pragma unroll
                for (int q = 0; q < 4; ++q)
                    acc[m][n][q] = 0.0f;
        // U = RN(ds * I1), t = fmaf(ndm, e, U), acc = fmaf(s, t, acc): w = (ds, ds / 16 of row g + 8, ndm, ndm of
        // row g + 8), x = (s, s, e, e) of the lane's two columns.
        const auto fold = [&](unsigned fb) {
            float4 w[kMF];
#pragma unroll
            for (int m = 0; m < kMF; ++m) {
                const uint4 v = lds128(fb + ((wm * kMF + m) * 8 + g) * 16);
                w[m] =
                    make_float4(__uint_as_float(v.x), __uint_as_float(v.y), __uint_as_float(v.z), __uint_as_float(v.w));
            }
#pragma unroll
            for (int n = 0; n < kNF; ++n) {
                const uint4 v = lds128(fb + kFoldRows + (wn * kTN / 2 + 4 * n + t) * 16);
                const float s0c = __uint_as_float(v.x), s1c = __uint_as_float(v.y);
                const float e0c = __uint_as_float(v.z), e1c = __uint_as_float(v.w);
#pragma unroll
                for (int m = 0; m < kMF; ++m) {
                    float* o = acc[m][n];
                    const int* i1 = d[m][n];
                    o[0] = fmaf(s0c, fmaf(w[m].z, e0c, __fmul_rn(w[m].x, static_cast<float>(i1[0]))), o[0]);
                    o[1] = fmaf(s1c, fmaf(w[m].z, e1c, __fmul_rn(w[m].x, static_cast<float>(i1[1]))), o[1]);
                    o[2] = fmaf(s0c, fmaf(w[m].w, e0c, __fmul_rn(w[m].y, static_cast<float>(i1[2]))), o[2]);
                    o[3] = fmaf(s1c, fmaf(w[m].w, e1c, __fmul_rn(w[m].y, static_cast<float>(i1[3]))), o[3]);
                }
            }
        };

#pragma unroll
        for (int s = 0; s < kStages - 1; ++s) {
            if (s < groups) {
                const Stage sg = stage(s, s);
#pragma unroll
                for (int i = 0; i < 13; ++i)
                    copy(sg, i);
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
        int slot = 0, nslot = kStages - 1;  // ring slots of the group that arrived and of the one copied
#pragma unroll 1
        for (int j = 0; j < groups; ++j) {
            asm volatile("cp.async.wait_group %0;" ::"n"(kStages - 2) : "memory");
            __syncthreads();  // group j landed; every warp is done with group j - 1's slot and fold values
            const unsigned st = s0 + slot * kStage;
            const bool more = j + kStages - 1 < groups;
            const Stage sn = stage(nslot, j + kStages - 1);
            convert(st, f0 + j % 2 * kFold);
            if (j > 0)
                fold(f0 + (j + 1) % 2 * kFold);
            const unsigned ab = st + wm * kMF * kGroupBytes + 16 * lane, bb = st + kA + (wn * kTN + g) * 32 + 8 * t;
            uint4 pa[kMF];  // a unit pair's codes, loaded a k-step before its first unit
            uint2 bq[2][kNF];
#pragma unroll
            for (int m = 0; m < kMF; ++m)
                pa[m] = lds128(ab + m * kGroupBytes);
#pragma unroll
            for (int n = 0; n < kNF; ++n)
                bq[0][n] = lds64(bb + 256 * n);
#pragma unroll
            for (int i = 0; i < 8; ++i) {  // unit i: the next group's copies go out at units 0 and 4
                if (more && i % 4 == 0)
#pragma unroll
                    for (int c = 13 * (i / 4) / 2; c < 13 * (i / 4 + 1) / 2; ++c)
                        copy(sn, c);
                uint4 af[kMF];
#pragma unroll
                for (int m = 0; m < kMF; ++m) {
                    const uint32_t lo = i % 2 ? pa[m].z : pa[m].x, hi = i % 2 ? pa[m].w : pa[m].y;
                    af[m] = make_uint4(lo & 0x0f0f0f0fu, lo & 0xf0f0f0f0u, hi & 0x0f0f0f0fu, hi & 0xf0f0f0f0u);
                }
                if (i % 2 == 1 && i < 7)
#pragma unroll
                    for (int m = 0; m < kMF; ++m)
                        pa[m] = lds128(ab + m * kGroupBytes + 512 * (i + 1) / 2);
                if (i < 7)
#pragma unroll
                    for (int n = 0; n < kNF; ++n)
                        bq[(i + 1) % 2][n] = lds64(bb + 4096 * (i + 1) + 256 * n);
#pragma unroll
                for (int m = 0; m < kMF; ++m)
#pragma unroll
                    for (int n = 0; n < kNF; ++n)
                        if (i == 0)
                            mma_u8s8_first(d[m][n], af[m], bq[0][n]);
                        else
                            mma_u8s8(d[m][n], af[m], bq[i % 2][n]);
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
            slot = slot + 1 == kStages ? 0 : slot + 1;
            nslot = nslot + 1 == kStages ? 0 : nslot + 1;
        }
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();  // the next tile's copies reuse the ring
        fold(f0 + (groups - 1) % 2 * kFold);
        float* y = a.y[part];
#pragma unroll
        for (int m = 0; m < kMF; ++m)
#pragma unroll
            for (int n = 0; n < kNF; ++n)
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int row = r0 + wm * kTM + 16 * m + g + 8 * (q / 2), c = n0 + wn * kTN + 8 * n + 2 * t + q % 2;
                    if (row < rows && c < columns)
                        y[static_cast<size_t>(c) * static_cast<size_t>(rows) + static_cast<size_t>(row)] = acc[m][n][q];
                }
    }
}

}  // namespace

void chunk_q4(const WindowPart* parts, int count, int cols, const Q8Blocks& x, cudaStream_t stream) {
    if (count < 1 || count > kWindowMaxParts || x.columns < 1 || x.units != cols / 32 ||
        reinterpret_cast<uintptr_t>(x.s) % 16 != 0 || reinterpret_cast<uintptr_t>(x.e) % 16 != 0)
        throw Error(
            "chunk_q4 takes 1 to 4 parts and whole Q8Blocks of cols / 32 units (not a column slice); this is a bug in "
            "the engine.");
    Args a{};
    int mtiles = 0;
    for (int p = 0; p < kWindowMaxParts; ++p) {
        a.first[p] = mtiles;
        if (p >= count)
            continue;
        if (!window_q4_fits(parts[p].rows, cols))
            throw Error("chunk_q4 takes the shapes window_q4_fits names; this is a bug in the engine.");
        a.w[p] = parts[p].w, a.y[p] = parts[p].y, a.rows[p] = parts[p].rows;
        mtiles += (parts[p].rows + 127) / 128;
    }
    a.first[kWindowMaxParts] = mtiles;
    a.groups = cols / 256, a.x = x;
    static const int sms = [] {
        int n = 0;
        TORCH_CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, 0));
        TORCH_CUDA_CHECK(cudaFuncSetAttribute(chunk_q4_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kShared));
        return n;
    }();
    const int tiles = mtiles * ((x.columns + 127) / 128);
    chunk_q4_kernel<<<std::min(sms, tiles), kThreads, kShared, stream>>>(a);
    TORCH_CUDA_CHECK(cudaGetLastError());
}

}  // namespace torch::kernels

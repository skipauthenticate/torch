#include <cstring>
#include <string>

#include "core/error.h"
#include "kernels/common.cuh"
#include "kernels/sampling/bounded_argmax.h"

namespace torch::kernels {
namespace {
constexpr int kUnits = kOutputWidth / 32;
constexpr int kBlocks = kUnits * kOutputRows;
constexpr int kThreads = 256;
constexpr unsigned kHigh = 0xf0f0f0f0u;
static_assert(kUnits == 2 * kWarp && kOutputRows % kThreads == 0);

struct Input {
    int q[8];
    float scale;
    int positive, negative;
};
static_assert(sizeof(Input) == 11 * sizeof(int));
}  // namespace

struct OutputIndex {
    uint4 high[kBlocks];
    uint16_t scale[kBlocks];
    Input input[kOutputColumns * kUnits];
    BlockQ8 saved[kOutputColumns * kUnits];
};

namespace {
// A Q6_K matrix's unit (32 values, two halves of 16 with an int8 scale each, value d * scale * (q - 32)) keeps the top
// four of each value's six bits. The two it drops add 0 to 3, so a half's sum of (q - 32) * x is four times the top
// bits' sum plus the (q - 32) offset, -32 sum x, plus at most 3 times the half's positive values or at least 3 times
// its negative ones; the bound takes whichever end raises d * scale times it.
struct Q6Input {
    int q[8];
    float scale;
    int offset[2];    // -32 times each half's sum, as gemv_q8 starts its sums
    int positive[2];  // offset + 3 times the half's positive values
    int negative[2];  // offset + 3 times its negative values
};
static_assert(sizeof(Q6Input) == 15 * sizeof(int));

struct Q6Index {
    uint4 high[kBlocks];  // nibble 4h of byte b of word j: the top bits of value 16h + 4j + b
    uint16_t scale[kBlocks];
    uint16_t d[kBlocks / 8];  // one a super-block of eight units
    Q6Input input[kOutputColumns * kUnits];
    BlockQ8 saved[kOutputColumns * kUnits];
};

// Pack the leading four bits from each signed byte. Keep the full weights for the exact check.
__global__ void pack_output(OutputIndex* index, const uint8_t* weights) {
    const int u = blockIdx.x * blockDim.x + threadIdx.x;
    const auto* b = weights + u * 34;
    index->scale[u] = static_cast<uint16_t>(load_u16(b));
    unsigned p[4];
#pragma unroll
    for (int j = 0; j < 4; j++)
        p[j] = (load_u32_a2(b + 2 + j * 4) & kHigh) | ((load_u32_a2(b + 18 + j * 4) >> 4) & ~kHigh);
    index->high[u] = make_uint4(p[0], p[1], p[2], p[3]);
}

// `saved` (when given) keeps the blocks for output_logits.
__global__ void prepare_input(Input* input, BlockQ8* saved, const BlockQ8* x, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    Input& a = input[i];
    const auto& b = x[i];
    if (saved)
        saved[i] = b;
    a.scale = f16_to_f32(b.d);
    int pos = 0, neg = 0;
#pragma unroll
    for (int k = 0; k < 8; k++)
        a.q[k] = reinterpret_cast<const int*>(b.q)[k];
#pragma unroll
    for (int k = 0; k < 32; k++) {
        const int v = b.q[k];
        pos += max(0, v);
        neg += min(0, v);
    }
    a.positive = 15 * pos;
    a.negative = 15 * neg;
}

// For a signed weight with its low four bits cleared, the missing part is in [0,15].
// Choose each missing part to maximize its contribution. The input scale is nonnegative.
// A negative weight scale reverses the choice. These integer products fit exactly. Use the
// same scales, lane order and butterfly as the full product, preserving the upper bound.
template <int C, int R>
__global__ void upper_scores(const OutputIndex* index, float* scores) {
    const int lane = threadIdx.x % kWarp, row = (blockIdx.x * (kThreads / kWarp) + threadIdx.x / kWarp) * R;
    __shared__ Input input[C * kUnits];
    for (int i = threadIdx.x; i < C * kUnits * 11; i += kThreads)
        reinterpret_cast<int*>(input)[i] = reinterpret_cast<const int*>(index->input)[i];
    __syncthreads();
    float acc[R][C]{};
#pragma unroll
    for (int u = lane; u < kUnits; u += kWarp) {
        unsigned q[R][8];
        float scale[R];
#pragma unroll
        for (int i = 0; i < R; i++) {
            const int off = (row + i) * kUnits + u;
            const auto h = index->high[off];
            scale[i] = f16_to_f32(index->scale[off]);
            const unsigned p[4] = {h.x, h.y, h.z, h.w};
#pragma unroll
            for (int j = 0; j < 4; j++) {
                q[i][j] = p[j] & kHigh;
                q[i][j + 4] = (p[j] << 4) & kHigh;
            }
        }
#pragma unroll
        for (int c = 0; c < C; c++) {
            const auto& x = input[c * kUnits + u];
#pragma unroll
            for (int i = 0; i < R; i++) {
                int dot = scale[i] < 0 ? x.negative : x.positive;
#pragma unroll
                for (int j = 0; j < 8; j++)
                    dot = __dp4a(static_cast<int>(q[i][j]), x.q[j], dot);
                acc[i][c] += scale[i] * x.scale * static_cast<float>(dot);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < C; c++)
#pragma unroll
        for (int i = 0; i < R; i++) {
            const float v = warp_sum(acc[i][c]);
            if (lane == 0)
                scores[c * kOutputRows + row + i] = v;
        }
}

__device__ __forceinline__ float exact_score(const OutputIndex* index, const uint8_t* weights, int c, int row) {
    float result = 0;
#pragma unroll
    for (int u = threadIdx.x % kWarp; u < kUnits; u += kWarp) {
        const Input& x = index->input[c * kUnits + u];
        const auto* b = weights + (row * kUnits + u) * 34;
        int dot = 0;
#pragma unroll
        for (int t = 0; t < 8; t++)
            dot = __dp4a(static_cast<int>(load_u32_a2(b + 2 + t * 4)), x.q[t], dot);
        result += f16_to_f32(static_cast<uint16_t>(load_u16(b))) * x.scale * static_cast<float>(dot);
    }
    return warp_sum(result);
}

// The row with the largest bound supplies a real score. It need not be the winner.
__global__ void first_score(const OutputIndex* index, const uint8_t* weights, ArgmaxResult* top) {
    const int c = blockIdx.x, row = top[c].index;
    if (row < 0 || row >= kOutputRows)
        return;
    const float v = exact_score(index, weights, c, row);
    if (!threadIdx.x)
        top[c].value = isnan(v) ? -INFINITY : v;
}

// A warp scans 32 bounds, then checks every row that can still win, including ties.
// The remaining bounds are strictly smaller than a known score and cannot win the final argmax.
__global__ void refine(const OutputIndex* index, const uint8_t* weights, const ArgmaxResult* top, float* scores) {
    const int c = blockIdx.y, lane = threadIdx.x % kWarp;
    const int start = blockIdx.x * kThreads + threadIdx.x - lane;
    float* y = scores + kOutputRows * c + start;
    unsigned keep = __ballot_sync(0xffffffffu, !(y[lane] < top[c].value));
    while (keep) {
        const int k = __ffs(keep) - 1;
        const float v = exact_score(index, weights, c, start + k);
        if (!lane)
            y[k] = v;
        keep &= keep - 1;
    }
}

// ---- Q6_K output matrices: the same search on Q6Index ----

// One thread a unit: value l of sub-block s = 4n + k is ql[64n + 32(k % 2) + l] (nibble k / 2) and bits 2k of
// qh[32n + l] (gemv_q8's dot_unit<Q6_K>).
__global__ void q6_pack_output(Q6Index* index, const uint8_t* weights) {
    const int u = blockIdx.x * blockDim.x + threadIdx.x;
    const uint8_t* b = weights + int64_t{u / 8} * 210;
    const int s = u % 8, n = s / 4, k = s % 4;
    const uint8_t *ql = b + 64 * n + 32 * (k % 2), *qh = b + 128 + 32 * n;
    unsigned p[4] = {};
#pragma unroll
    for (int l = 0; l < 32; l++) {
        const unsigned q = (ql[l] >> 4 * (k / 2) & 15u) | (qh[l] >> 2 * k & 3u) << 4;
        p[l % 16 / 4] |= (q >> 2) << (8 * (l % 4) + 4 * (l / 16));
    }
    index->high[u] = make_uint4(p[0], p[1], p[2], p[3]);
    index->scale[u] = static_cast<uint16_t>(load_u16(b + 192 + 8 * n + 2 * k));
    if (s == 0)
        index->d[u / 8] = static_cast<uint16_t>(load_u16(b + 208));
}

__global__ void q6_prepare_input(Q6Input* input, BlockQ8* saved, const BlockQ8* x, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    Q6Input& a = input[i];
    const auto& b = x[i];
    saved[i] = b;
    a.scale = f16_to_f32(b.d);
#pragma unroll
    for (int k = 0; k < 8; k++)
        a.q[k] = reinterpret_cast<const int*>(b.q)[k];
#pragma unroll
    for (int h = 0; h < 2; h++) {
        int sum = 0, pos = 0, neg = 0;
#pragma unroll
        for (int k = 0; k < 16; k++) {
            const int v = b.q[16 * h + k];
            sum += v;
            pos += max(0, v);
            neg += min(0, v);
        }
        a.offset[h] = -32 * sum;
        a.positive[h] = a.offset[h] + 3 * pos;
        a.negative[h] = a.offset[h] + 3 * neg;
    }
}

// upper_scores for Q6Index: a half's term is d * x.scale * scale * (its integer sum), so its sum takes the top end
// when d and the half's scale have the same sign. Four times the top bits are the nibbles shifted to bits 2-5.
template <int C, int R>
__global__ void q6_upper_scores(const Q6Index* index, float* scores) {
    const int lane = threadIdx.x % kWarp, row = (blockIdx.x * (kThreads / kWarp) + threadIdx.x / kWarp) * R;
    __shared__ Q6Input input[C * kUnits];
    for (int i = threadIdx.x; i < C * kUnits * 15; i += kThreads)
        reinterpret_cast<int*>(input)[i] = reinterpret_cast<const int*>(index->input)[i];
    __syncthreads();
    float acc[R][C]{};
#pragma unroll
    for (int u = lane; u < kUnits; u += kWarp) {
        unsigned q[R][8];
        float d[R];
        int scale[R][2];
        bool top[R][2];
#pragma unroll
        for (int i = 0; i < R; i++) {
            const int off = (row + i) * kUnits + u;
            const auto h = index->high[off];
            const unsigned sc = index->scale[off];
            d[i] = f16_to_f32(index->d[off / 8]);
            scale[i][0] = static_cast<int8_t>(sc & 0xff), scale[i][1] = static_cast<int8_t>(sc >> 8);
            top[i][0] = (d[i] < 0) == (scale[i][0] < 0), top[i][1] = (d[i] < 0) == (scale[i][1] < 0);
            const unsigned p[4] = {h.x, h.y, h.z, h.w};
#pragma unroll
            for (int j = 0; j < 4; j++) {
                q[i][j] = p[j] << 2 & 0x3c3c3c3cu;
                q[i][j + 4] = p[j] >> 2 & 0x3c3c3c3cu;
            }
        }
#pragma unroll
        for (int c = 0; c < C; c++) {
            const auto& x = input[c * kUnits + u];
#pragma unroll
            for (int i = 0; i < R; i++) {
                int sum[2];
#pragma unroll
                for (int k = 0; k < 2; k++) {
                    sum[k] = top[i][k] ? x.positive[k] : x.negative[k];
#pragma unroll
                    for (int j = 0; j < 4; j++)
                        sum[k] = __dp4a(static_cast<int>(q[i][4 * k + j]), x.q[4 * k + j], sum[k]);
                }
                acc[i][c] += d[i] * x.scale * static_cast<float>(scale[i][0] * sum[0] + scale[i][1] * sum[1]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < C; c++)
#pragma unroll
        for (int i = 0; i < R; i++) {
            const float v = warp_sum(acc[i][c]);
            if (lane == 0)
                scores[c * kOutputRows + row + i] = v;
        }
}

// gemv_q8's score of a Q6_K row: dot_unit<Q6_K>'s arithmetic, lanes and butterfly.
__device__ __forceinline__ float q6_exact_score(const Q6Index* index, const uint8_t* weights, int c, int row) {
    float result = 0;
#pragma unroll
    for (int u = threadIdx.x % kWarp; u < kUnits; u += kWarp) {
        const Q6Input& x = index->input[c * kUnits + u];
        const uint8_t* b = weights + (int64_t{row} * kUnits + u) / 8 * 210;
        const int s = u % 8, n = s / 4, k = s % 4;
        const uint8_t *ql = b + 64 * n + 32 * (k % 2), *qh = b + 128 + 32 * n;
        int sum[2] = {x.offset[0], x.offset[1]};
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const unsigned low = load_u32_a2(ql + 4 * j) >> 4 * (k / 2) & 0x0f0f0f0fu;
            const unsigned high = (load_u32_a2(qh + 4 * j) >> 2 * k & 0x03030303u) << 4;
            sum[j / 4] = __dp4a(static_cast<int>(low | high), x.q[j], sum[j / 4]);
        }
        const unsigned scales = load_u16(b + 192 + 8 * n + 2 * k);
        const int total = static_cast<int8_t>(scales & 0xff) * sum[0] + static_cast<int8_t>(scales >> 8) * sum[1];
        result += f16_to_f32(static_cast<uint16_t>(load_u16(b + 208))) * x.scale * static_cast<float>(total);
    }
    return warp_sum(result);
}

__global__ void q6_first_score(const Q6Index* index, const uint8_t* weights, ArgmaxResult* top) {
    const int c = blockIdx.x, row = top[c].index;
    if (row < 0 || row >= kOutputRows)
        return;
    const float v = q6_exact_score(index, weights, c, row);
    if (!threadIdx.x)
        top[c].value = isnan(v) ? -INFINITY : v;
}

__global__ void q6_refine(const Q6Index* index, const uint8_t* weights, const ArgmaxResult* top, float* scores) {
    const int c = blockIdx.y, lane = threadIdx.x % kWarp;
    const int start = blockIdx.x * kThreads + threadIdx.x - lane;
    float* y = scores + kOutputRows * c + start;
    unsigned keep = __ballot_sync(0xffffffffu, !(y[lane] < top[c].value));
    while (keep) {
        const int k = __ffs(keep) - 1;
        const float v = q6_exact_score(index, weights, c, start + k);
        if (!lane)
            y[k] = v;
        keep &= keep - 1;
    }
}
}  // namespace

size_t output_index_bytes(Type type) {
    return type == Type::Q6_K ? sizeof(Q6Index) : sizeof(OutputIndex);
}

void index_output(OutputIndex* index, Type type, const uint8_t* weights, cudaStream_t stream) {
    if (type == Type::Q6_K)
        q6_pack_output<<<kBlocks / kThreads, kThreads, 0, stream>>>(reinterpret_cast<Q6Index*>(index), weights);
    else
        pack_output<<<kBlocks / kThreads, kThreads, 0, stream>>>(index, weights);
}

void bounded_argmax(OutputIndex* index, Type type, const uint8_t* weights, const BlockQ8* x, float* work,
                    ArgmaxResult* scratch, ArgmaxResult* out, int columns, cudaStream_t stream) {
    if (type == Type::Q6_K) {
        auto* q6 = reinterpret_cast<Q6Index*>(index);
        q6_prepare_input<<<(columns + 1) / 2, 128, 0, stream>>>(q6->input, q6->saved, x, columns * kUnits);
        static void (*const kernels[])(const Q6Index*, float*) = {
            q6_upper_scores<1, 1>, q6_upper_scores<2, 1>, q6_upper_scores<3, 1>, q6_upper_scores<4, 2>,
            q6_upper_scores<5, 2>, q6_upper_scores<6, 2>, q6_upper_scores<7, 2>, q6_upper_scores<8, 2>};
        const int rows_per_block = (kThreads / kWarp) * (columns <= 3 ? 1 : 2);
        kernels[columns - 1]<<<kOutputRows / rows_per_block, kThreads, 0, stream>>>(q6, work);
        argmax(work, kOutputRows, scratch, out, stream, columns);
        q6_first_score<<<columns, kWarp, 0, stream>>>(q6, weights, out);
        q6_refine<<<dim3(kOutputRows / kThreads, columns), kThreads, 0, stream>>>(q6, weights, out, work);
        argmax(work, kOutputRows, scratch, out, stream, columns);
        return;
    }
    prepare_input<<<(columns + 1) / 2, 128, 0, stream>>>(index->input, index->saved, x, columns * kUnits);
    // Two rows per warp amortize activation reads in the wider windows.
    static void (*const kernels[])(const OutputIndex*, float*) = {
        upper_scores<1, 1>, upper_scores<2, 1>, upper_scores<3, 1>, upper_scores<4, 2>,
        upper_scores<5, 2>, upper_scores<6, 2>, upper_scores<7, 2>, upper_scores<8, 2>};
    const int rows_per_block = (kThreads / kWarp) * (columns <= 3 ? 1 : 2);
    kernels[columns - 1]<<<kOutputRows / rows_per_block, kThreads, 0, stream>>>(index, work);
    argmax(work, kOutputRows, scratch, out, stream, columns);
    first_score<<<columns, kWarp, 0, stream>>>(index, weights, out);
    refine<<<dim3(kOutputRows / kThreads, columns), kThreads, 0, stream>>>(index, weights, out, work);
    argmax(work, kOutputRows, scratch, out, stream, columns);
}

void output_logits(const OutputIndex* index, Type type, const uint8_t* weights, float* logits, int first, int columns,
                   cudaStream_t stream) {
    const BlockQ8* saved =
        type == Type::Q6_K ? reinterpret_cast<const Q6Index*>(index)->saved : index->saved;  // the window's inputs
    gemv_q8(type, weights, kOutputRows, kOutputWidth, saved + first * kUnits, logits, stream, columns);
}

// ---- The draft's head ----

namespace {
// split_head's planes for `rows` rows: block u of row r at r * kUnits + u in each.
struct Planes {
    const uint4* high;  // the high four bits of each weight, packed as pack_output packs them
    const uint4* low;   // the low four bits, in the same places
    const uint16_t* scale;
};

Planes planes(const uint8_t* head, int rows) {
    const auto* high = reinterpret_cast<const uint4*>(head);
    const size_t blocks = size_t{static_cast<unsigned>(rows)} * kUnits;
    return {high, high + blocks, reinterpret_cast<const uint16_t*>(high + 2 * blocks)};
}

// upper_scores on the high plane, for `rows` rows, and also each row's estimate: the low bits at their mean, 7.5.
template <int C, int R>
__global__ void head_bounds(Planes p, const Input* in, int rows, float* scores, float* estimates) {
    const int lane = threadIdx.x % kWarp, row = (blockIdx.x * (kThreads / kWarp) + threadIdx.x / kWarp) * R;
    __shared__ Input input[C * kUnits];
    for (int i = threadIdx.x; i < C * kUnits * 11; i += kThreads)
        reinterpret_cast<int*>(input)[i] = reinterpret_cast<const int*>(in)[i];
    __syncthreads();
    if (row >= rows)
        return;
    float acc[R][C]{}, mid[R][C]{};
#pragma unroll
    for (int u = lane; u < kUnits; u += kWarp) {
        unsigned q[R][8];
        float scale[R];
#pragma unroll
        for (int i = 0; i < R; i++) {
            const size_t off = size_t{static_cast<unsigned>(min(row + i, rows - 1))} * kUnits + u;
            const auto h = p.high[off];
            scale[i] = f16_to_f32(p.scale[off]);
            const unsigned w[4] = {h.x, h.y, h.z, h.w};
#pragma unroll
            for (int j = 0; j < 4; j++) {
                q[i][j] = w[j] & kHigh;
                q[i][j + 4] = (w[j] << 4) & kHigh;
            }
        }
#pragma unroll
        for (int c = 0; c < C; c++) {
            const auto& x = input[c * kUnits + u];
#pragma unroll
            for (int i = 0; i < R; i++) {
                int high = 0;
#pragma unroll
                for (int j = 0; j < 8; j++)
                    high = __dp4a(static_cast<int>(q[i][j]), x.q[j], high);
                const float s = scale[i] * x.scale;
                acc[i][c] += s * static_cast<float>(high + (scale[i] < 0 ? x.negative : x.positive));
                mid[i][c] += s * (static_cast<float>(high) + 0.5f * static_cast<float>(x.positive + x.negative));
            }
        }
    }
#pragma unroll
    for (int c = 0; c < C; c++)
#pragma unroll
        for (int i = 0; i < R; i++) {
            const float v = warp_sum(acc[i][c]), e = warp_sum(mid[i][c]);
            if (lane == 0 && row + i < rows)
                scores[c * rows + row + i] = v, estimates[c * rows + row + i] = e;
        }
}

// exact_score from the two planes: the weights' bytes put back together, then gemv_q8's arithmetic and order.
__device__ __forceinline__ float plane_score(const Planes& p, const Input* in, int row) {
    float result = 0;
#pragma unroll
    for (int u = threadIdx.x % kWarp; u < kUnits; u += kWarp) {
        const Input& x = in[u];
        const size_t off = size_t{static_cast<unsigned>(row)} * kUnits + u;
        const uint4 h = p.high[off], l = p.low[off];
        const unsigned hw[4] = {h.x, h.y, h.z, h.w}, lw[4] = {l.x, l.y, l.z, l.w};
        int dot = 0;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            dot = __dp4a(static_cast<int>((hw[j] & kHigh) | (lw[j] & ~kHigh)), x.q[j], dot);
            dot = __dp4a(static_cast<int>(((hw[j] << 4) & kHigh) | ((lw[j] >> 4) & ~kHigh)), x.q[j + 4], dot);
        }
        result += f16_to_f32(p.scale[off]) * x.scale * static_cast<float>(dot);
    }
    return warp_sum(result);
}

__global__ void head_first(Planes p, const Input* in, int rows, ArgmaxResult* top) {
    const int c = blockIdx.x, row = top[c].index;
    if (row < 0 || row >= rows)
        return;
    const float v = plane_score(p, in + c * kUnits, row);
    if (!threadIdx.x)
        top[c].value = isnan(v) ? -INFINITY : v;
}

// refine for the head: a row that can still win gets its full score in both arrays.
__global__ void head_refine(Planes p, const Input* in, int rows, const ArgmaxResult* top, float* scores,
                            float* estimates) {
    const int c = blockIdx.y, lane = threadIdx.x % kWarp;
    const int start = blockIdx.x * kThreads + threadIdx.x - lane;
    if (start >= rows)
        return;
    float *y = scores + c * rows + start, *e = estimates + c * rows + start;
    unsigned keep = __ballot_sync(0xffffffffu, start + lane < rows && !(y[min(lane, rows - 1 - start)] < top[c].value));
    while (keep) {
        const int k = __ffs(keep) - 1;
        const float v = plane_score(p, in + c * kUnits, start + k);
        if (!lane)
            y[k] = v, e[k] = v;
        keep &= keep - 1;
    }
}
}  // namespace

size_t head_input_bytes(int columns) {
    return sizeof(Input) * kUnits * static_cast<size_t>(columns);
}

void split_head(const uint8_t* q8_row, int row, int rows, uint8_t* out) {
    const size_t blocks = size_t{static_cast<unsigned>(rows)} * kUnits;
    auto* high = reinterpret_cast<uint32_t*>(out);
    auto* low = high + 4 * blocks;
    auto* scale = reinterpret_cast<uint16_t*>(low + 4 * blocks);
    for (int u = 0; u < kUnits; u++) {
        const uint8_t* b = q8_row + u * 34;
        const size_t at = size_t{static_cast<unsigned>(row)} * kUnits + u;
        std::memcpy(&scale[at], b, 2);
        for (int j = 0; j < 4; j++) {
            uint32_t first, second;  // bytes 4j..4j+3 and 16+4j..16+4j+3
            std::memcpy(&first, b + 2 + j * 4, 4);
            std::memcpy(&second, b + 18 + j * 4, 4);
            high[at * 4 + j] = (first & kHigh) | ((second >> 4) & ~kHigh);
            low[at * 4 + j] = (first & ~kHigh) | ((second << 4) & kHigh);
        }
    }
}

void head_argmax(const uint8_t* head, int rows, int used, int counted, const BlockQ8* x, void* input, float* work,
                 float* estimates, ArgmaxResult* scratch, ArgmaxResult* out, float* prob, int columns,
                 cudaStream_t stream) {
    if (used < 1 || used > rows || counted < 1 || counted > used || columns < 1 || columns > kOutputColumns)
        throw Error("head_argmax takes 1 to " + std::to_string(kOutputColumns) +
                    " columns of at most its rows, counting at most the rows it scores.");
    const Planes p = planes(head, rows);
    auto* in = static_cast<Input*>(input);
    prepare_input<<<(columns + 1) / 2, 128, 0, stream>>>(in, nullptr, x, columns * kUnits);
    static void (*const kernels[])(Planes, const Input*, int, float*, float*) = {
        head_bounds<1, 1>, head_bounds<2, 1>, head_bounds<3, 1>, head_bounds<4, 2>,
        head_bounds<5, 2>, head_bounds<6, 2>, head_bounds<7, 2>, head_bounds<8, 2>};
    const int rows_per_block = (kThreads / kWarp) * (columns <= 3 ? 1 : 2);
    kernels[columns - 1]<<<blocks_for(used, rows_per_block), kThreads, 0, stream>>>(p, in, used, work, estimates);
    argmax(work, counted, scratch, out, stream, columns, used);  // the refine threshold comes from the counted rows
    head_first<<<columns, kWarp, 0, stream>>>(p, in, used, out);
    head_refine<<<dim3(blocks_for(used, kThreads), columns), kThreads, 0, stream>>>(p, in, used, out, work, estimates);
    argmax(work, used, scratch, out, stream, columns);
    for (int c = 0; c < columns; c++)
        argmax_prob(estimates + int64_t{c} * used, counted, out + c, prob + c, stream);
}
}  // namespace torch::kernels

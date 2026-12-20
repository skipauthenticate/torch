#include <algorithm>
#include <array>
#include <string>
#include <utility>

#include "core/cuda_check.h"
#include "core/error.h"
#include "kernels/common.cuh"
#include "kernels/gemv/dot_q8.cuh"
#include "kernels/gemv/gemv.h"
#include "kernels/gemv/q8.cuh"
#include "kernels/hc/hc.h"

namespace torch::kernels {
namespace {

constexpr int kThreads = 256;
constexpr int kRowsPerBlock = kThreads / kWarp;  // one warp per row
constexpr int kQ8ShortBlocksPerSm = 6;           // gemv_q8_short_kernel blocks resident per SM

// One warp per 32 values.
__global__ void quantize_q8_kernel(const float* x, int64_t blocks, BlockQ8* out) {
    const int64_t block = blockIdx.x * int64_t{kRowsPerBlock} + threadIdx.x / kWarp;
    const int lane = threadIdx.x % kWarp;
    if (block >= blocks)
        return;
    quantize_q8_block(x[block * 32 + lane], out + block);
}

// The warp_sum butterfly over the 32 lane sums of the canonical layout, for a row that runs on kLanes lanes: lane j
// holds the sums of canonical lanes j + kLanes * k in acc[k]. Offsets 16 down to kLanes pair sums within a lane,
// the smaller ones pair lanes, so the result is bitwise warp_sum's. Every lane of the row's group gets it.
template <int kLanes>
__device__ __forceinline__ float row_sum(float (&acc)[kWarp / kLanes]) {
#pragma unroll
    for (int m = kWarp / kLanes / 2; m > 0; m /= 2)
#pragma unroll
        for (int k = 0; k < m; ++k)
            acc[k] += acc[k + m];
    float v = acc[0];
#pragma unroll
    for (int offset = kLanes / 2; offset > 0; offset /= 2)
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    return v;
}

// What one gemv_q8_kernel launch multiplies. Dense matrices pass `w`, experts the pointer tables (one entry per slot).
struct Q8Args {
    const uint8_t* w;
    const uint8_t* const* table;
    const uint8_t* const* up_table;  // non-null: SwiGLU of gate (table) and up
    int slots, rows, units;          // units of 32 values per row
    int64_t row_bytes;
    const BlockQ8* x;
    int64_t x_stride;  // blocks between the slots' activations; 0 when every slot reads the same
    float* y;
};

// Shared memory of one block: the format's IQ grid, the activations as Act (one set per slot unless shared), and
// each slot's matrices (gate, then up): the copies are read once per block instead of once per row group.
// Launches stay within the default 48 KB: gemv_q8_experts splits its slots to fit (about 1,000 activation blocks a
// launch; one token's down projection stages 200, a window of 8 columns 1,600).
template <Type T>
size_t q8_shared_bytes(const Q8Args& a) {
    return kGridBytes<T> + sizeof(Act) * static_cast<size_t>(a.x_stride == 0 ? 1 : a.slots) * a.units +
           2 * sizeof(const uint8_t*) * static_cast<size_t>(a.slots);
}

struct Q8Shared {
    const uint32_t* grid;
    const Act* act;
    const uint8_t* const* matrices;  // slot s: gate matrices[s], up matrices[slots + s]
};

// Fills the block's shared memory (q8_shared_bytes) and returns where each part is.
template <Type T>
__device__ Q8Shared stage_q8(const Q8Args& a, uint4* shared) {
    Act* act = reinterpret_cast<Act*>(shared + kGridBytes<T> / sizeof(uint4));
    if constexpr (kGridBytes<T> > 0) {
        const auto* source = static_cast<const uint4*>(grid_source<T>());
        for (int i = threadIdx.x; i < kGridBytes<T> / static_cast<int>(sizeof(uint4)); i += kThreads)
            shared[i] = source[i];
    }
    const int acts = (a.x_stride == 0 ? 1 : a.slots) * a.units;
    for (int i = threadIdx.x; i < acts; i += kThreads)
        act[i] = act_of<T>(a.x[i / a.units * a.x_stride + i % a.units]);
    auto* matrices = reinterpret_cast<const uint8_t**>(act + acts);
    for (int i = threadIdx.x; i < 2 * a.slots; i += kThreads) {
        const int slot = i % a.slots;
        matrices[i] = i < a.slots ? (a.table != nullptr ? a.table[slot] : a.w)
                                  : (a.up_table != nullptr ? a.up_table[slot] : nullptr);
    }
    __syncthreads();
    return {reinterpret_cast<const uint32_t*>(shared), act, matrices};
}

// gemv_q8_kernel blocks resident per SM: 4 (64 registers a thread), and 6 for IQ4_XS's plain products, which decode
// in fewer registers and gain from more warps in flight.
template <Type T, bool kSwiglu>
inline constexpr int kQ8BlocksPerSm = !kSwiglu && T == Type::IQ4_XS ? 6 : 4;

// A row runs on kLanes lanes (a warp takes 32 / kLanes rows at a time), picked so the row's units fill them: lane j
// owns the units of canonical lanes j, j + kLanes, ... (units u with u % kLanes == j) and keeps each canonical lane's
// sum apart, so row_sum gives the one-row-per-warp result bit for bit. Every block first copies the grid and the
// activations into shared memory; then warp w of W takes row groups w, w + W, ... over all slots (launch_q8 says how
// many blocks).
template <Type T, int kLanes, bool kSwiglu>
__global__ void __launch_bounds__(kThreads, kQ8BlocksPerSm<T, kSwiglu>) gemv_q8_kernel(Q8Args a) {
    constexpr int kSums = kWarp / kLanes, kGroups = kWarp / kLanes;
    extern __shared__ uint4 shared[];
    const Q8Shared sh = stage_q8<T>(a, shared);

    const int lane = threadIdx.x % kWarp, j = lane % kLanes;
    const int groups = (a.rows + kGroups - 1) / kGroups;
    const int warps = gridDim.x * (kThreads / kWarp);
    for (int item = blockIdx.x * (kThreads / kWarp) + threadIdx.x / kWarp; item < groups * a.slots; item += warps) {
        const int slot = item / groups;
        const int row = item % groups * kGroups + lane / kLanes;
        const int64_t offset = min(row, a.rows - 1) * a.row_bytes;  // a group past the last row repeats it
        const uint8_t* gate = sh.matrices[slot] + offset;
        const uint8_t* up = kSwiglu ? sh.matrices[a.slots + slot] + offset : nullptr;
        const Act* xs = sh.act + (a.x_stride == 0 ? 0 : slot * a.units);
        float acc[kSums] = {}, acc_up[kSums] = {};
        for (int base = j; base < a.units; base += kWarp) {
#pragma unroll
            for (int k = 0; k < kSums; ++k) {
                const int u = base + kLanes * k;
                if (u < a.units) {
                    const Act x = xs[u];
                    acc[k] += dot_unit<T>(gate, u, x, sh.grid);
                    if constexpr (kSwiglu)
                        acc_up[k] += dot_unit<T>(up, u, x, sh.grid);
                }
            }
        }
        const float sum = row_sum<kLanes>(acc);
        const float sum_up = kSwiglu ? row_sum<kLanes>(acc_up) : 0.0f;
        if (j == 0 && row < a.rows)
            a.y[int64_t{slot} * a.rows + row] = kSwiglu ? silu(sum) * sum_up : sum;
    }
}

// Formats whose decode reads the activations as stored, with no regrouping or extra sums (Q4_K, Q5_K, Q8_0), need
// no staging: each lane reads its activation blocks from global memory (L1-resident after the block's first warp),
// one warp per row, which measures faster for them than the staged kernels.
template <Type T, bool kSwiglu>
__global__ void __launch_bounds__(kThreads) gemv_q8_direct_kernel(Q8Args a) {
    const int item = blockIdx.x * (kThreads / kWarp) + threadIdx.x / kWarp;
    const int lane = threadIdx.x % kWarp;
    if (item >= a.rows * a.slots)
        return;  // the whole warp
    const int slot = item / a.rows, row = item % a.rows;
    const int64_t offset = row * a.row_bytes;
    const uint8_t* gate = (a.table != nullptr ? a.table[slot] : a.w) + offset;
    const uint8_t* up = kSwiglu ? a.up_table[slot] + offset : nullptr;
    const BlockQ8* xs = a.x + slot * a.x_stride;
    float acc = 0.0f, acc_up = 0.0f;
    for (int u = lane; u < a.units; u += kWarp)
        acc += dot_unit<T>(gate, u, act_of<T>(xs[u]), nullptr);
    // The up rows in a loop of their own, as the gate rows: in one loop with them the compiler fused the gate sums'
    // multiply-adds but not the up sums', which then differed from gemv_q8_group and the window kernels.
    for (int u = lane; kSwiglu && u < a.units; u += kWarp)
        acc_up += dot_unit<T>(up, u, act_of<T>(xs[u]), nullptr);
    const float sum = warp_sum(acc);
    const float sum_up = kSwiglu ? warp_sum(acc_up) : 0.0f;
    if (lane == 0)
        a.y[int64_t{slot} * a.rows + row] = kSwiglu ? silu(sum) * sum_up : sum;
}

// Rows of fewer than 32 units (640 columns are 20): a warp takes 8 rows at a time as one run of consecutive units,
// lane l computing units l, l + 32, ... of the run, so each load instruction reads consecutive bytes and no lane
// idles. Such a row has at most one unit per canonical lane, so each unit is a canonical lane's whole sum; the sums go
// through shared memory to the 4 lanes of their row, lane q holding canonical lanes q, q + 4, ..., q + 28 (zero past
// the row's units) for row_sum<4>.
constexpr int kQ8ShortRows = 8, kQ8ShortPitch = kWarp + 4;  // the pitch puts the 32 lanes' reads in 32 banks

// gemv_q8_short_kernel's static shared memory (its lane sums), besides q8_shared_bytes.
constexpr size_t q8_short_static_bytes(bool swiglu) {
    return sizeof(float) * (kThreads / kWarp) * (swiglu ? 2 : 1) * kQ8ShortRows * kQ8ShortPitch;
}

template <Type T, bool kSwiglu>
__global__ void __launch_bounds__(kThreads, kQ8ShortBlocksPerSm) gemv_q8_short_kernel(Q8Args a) {
    constexpr int kRows = kQ8ShortRows, kPitch = kQ8ShortPitch;
    constexpr int kParts = kSwiglu ? 2 : 1;
    extern __shared__ uint4 shared[];
    __shared__ float lane_sums[kThreads / kWarp][kParts][kRows * kPitch];
    const int warp = threadIdx.x / kWarp, lane = threadIdx.x % kWarp;
    for (int i = lane; i < kParts * kRows * kPitch; i += kWarp)
        lane_sums[warp][i / (kRows * kPitch)][i % (kRows * kPitch)] = 0.0f;
    const Q8Shared sh = stage_q8<T>(a, shared);

    const int groups = (a.rows + kRows - 1) / kRows;
    const int warps = gridDim.x * (kThreads / kWarp);
    for (int item = blockIdx.x * (kThreads / kWarp) + warp; item < groups * a.slots; item += warps) {
        const int slot = item / groups, first = item % groups * kRows;
        const uint8_t* gate = sh.matrices[slot];
        const uint8_t* up = sh.matrices[a.slots + slot];
        const Act* xs = sh.act + (a.x_stride == 0 ? 0 : slot * a.units);
        for (int r = lane / a.units, u = lane % a.units; r < kRows;) {
            const int64_t offset = min(first + r, a.rows - 1) * a.row_bytes;
            const Act x = xs[u];
            float acc = 0.0f;
            acc += dot_unit<T>(gate + offset, u, x, sh.grid);
            lane_sums[warp][0][r * kPitch + u] = acc;
            if constexpr (kSwiglu) {
                float acc_up = 0.0f;
                acc_up += dot_unit<T>(up + offset, u, x, sh.grid);
                lane_sums[warp][kParts - 1][r * kPitch + u] = acc_up;
            }
            for (u += kWarp; u >= a.units; u -= a.units)
                ++r;
        }
        __syncwarp();
        const int r = lane / 4, q = lane % 4;
        float sums[8], sums_up[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            sums[k] = lane_sums[warp][0][r * kPitch + q + 4 * k];
            sums_up[k] = lane_sums[warp][kParts - 1][r * kPitch + q + 4 * k];
        }
        __syncwarp();  // the next item overwrites lane_sums
        const float sum = row_sum<4>(sums);
        const float sum_up = kSwiglu ? row_sum<4>(sums_up) : 0.0f;
        if (q == 0 && first + r < a.rows)
            a.y[int64_t{slot} * a.rows + first + r] = kSwiglu ? silu(sum) * sum_up : sum;
    }
}

// What one gemv_q8_group_kernel launch multiplies: the parts' row groups one after the other, items[p] being the
// first of part p (so a warp's rows never span two parts and its format is uniform).
constexpr int kGroupParts = 4;
struct Q8GroupArgs {
    Q8Part part[kGroupParts];
    int64_t row_bytes[kGroupParts];
    int items[kGroupParts + 1];
    int units;
    const BlockQ8* x;
};

// One row of format T on kLanes lanes, the per-row work of gemv_q8_kernel.
template <Type T, int kLanes>
__device__ __forceinline__ float q8_row(const uint8_t* row, const Act* xs, int units, int j) {
    float acc[kWarp / kLanes] = {};
    for (int base = j; base < units; base += kWarp) {
#pragma unroll
        for (int k = 0; k < kWarp / kLanes; ++k) {
            const int u = base + kLanes * k;
            if (u < units) {
                const Act x = xs[u];
                acc[k] += dot_unit<T>(row, u, x, nullptr);
            }
        }
    }
    return row_sum<kLanes>(acc);
}

// A row of any format gemv_q8_groups takes; `plain` holds the activations in value order, `nibbles` in IQ4 order.
template <int kLanes>
__device__ float group_row(Type type, const uint8_t* row, const Act* plain, const Act* nibbles, int units, int j) {
    switch (type) {
        case Type::Q8_0:
            return q8_row<Type::Q8_0, kLanes>(row, plain, units, j);
        case Type::Q4_K:
            return q8_row<Type::Q4_K, kLanes>(row, plain, units, j);
        case Type::Q5_K:
            return q8_row<Type::Q5_K, kLanes>(row, plain, units, j);
        case Type::Q6_K:
            return q8_row<Type::Q6_K, kLanes>(row, plain, units, j);
        default:
            return q8_row<Type::IQ4_XS, kLanes>(row, nibbles, units, j);
    }
}

// Several dense matrices with one input: each warp takes one row group of one part (16 lanes a row, 2 rows a warp)
// and decodes it in that part's format, picked at run time; the activations are staged once in both word orders.
// With kSwiglu the items are part 0's and each also runs part 1's same rows.
constexpr int kGroupLanes = 16;  // lanes a row in gemv_q8_group_kernel

template <bool kSwiglu>
__global__ void __launch_bounds__(kThreads, 4) gemv_q8_group_kernel(Q8GroupArgs a) {
    constexpr int kLanes = kGroupLanes, kGroups = kWarp / kLanes;
    extern __shared__ uint4 shared[];
    Act* plain = reinterpret_cast<Act*>(shared);
    Act* nibbles = plain + a.units;
    for (int i = threadIdx.x; i < a.units; i += kThreads) {
        plain[i] = act_of<Type::Q6_K>(a.x[i]);
        nibbles[i] = act_of<Type::IQ4_XS>(a.x[i]);
    }
    __syncthreads();
    const int item = blockIdx.x * (kThreads / kWarp) + threadIdx.x / kWarp;
    const int parts = kSwiglu ? 1 : kGroupParts;
    if (item >= a.items[parts])
        return;  // the whole warp
    int p = 0;
    while (item >= a.items[p + 1])
        ++p;
    const int lane = threadIdx.x % kWarp, j = lane % kLanes;
    const Q8Part& part = a.part[p];
    const int row = (item - a.items[p]) * kGroups + lane / kLanes;
    const int64_t r = min(row, part.rows - 1);  // a group past the last row repeats it
    const float sum = group_row<kLanes>(part.type, part.w + r * a.row_bytes[p], plain, nibbles, a.units, j);
    float out = sum;
    if constexpr (kSwiglu)
        out =
            silu(sum) * group_row<kLanes>(a.part[1].type, a.part[1].w + r * a.row_bytes[1], plain, nibbles, a.units, j);
    if (j == 0 && row < part.rows)
        part.y[row] = out;
}

__device__ __forceinline__ float bf16_low(uint32_t v) {
    return __uint_as_float(v << 16);
}
__device__ __forceinline__ float bf16_high(uint32_t v) {
    return __uint_as_float(v & 0xffff0000u);
}

// acc += the eight products of one 16-byte chunk of BF16 weights with its eight activations, element by element.
__device__ __forceinline__ void bf16_chunk(float& acc, uint4 v, float4 a, float4 b) {
    acc += bf16_low(v.x) * a.x;
    acc += bf16_high(v.x) * a.y;
    acc += bf16_low(v.y) * a.z;
    acc += bf16_high(v.y) * a.w;
    acc += bf16_low(v.z) * b.x;
    acc += bf16_high(v.z) * b.y;
    acc += bf16_low(v.w) * b.z;
    acc += bf16_high(v.w) * b.w;
}

// A warp reuses each weight across its columns. The BF16 inject rows (`inject`) use the original F32 input and come
// first.
template <int kColumns>
__global__ void __launch_bounds__(kThreads)
    mixer_down_q8_kernel(const uint8_t* w, const uint8_t* inject, int rows, int inject_rows, int cols,
                         const BlockQ8* xq, const float* x, float* low, float* skip, float scale, int columns) {
    const int lane = threadIdx.x % kWarp, first = blockIdx.x * kColumns;
    const int row = blockIdx.y * kRowsPerBlock + threadIdx.x / kWarp;
    if (row >= rows + inject_rows)
        return;
    const bool is_inject = row < inject_rows;
    const int w_row = row - inject_rows, out_row = is_inject ? row : w_row;
    float sums[kColumns]{};
    if (is_inject) {
        const auto* weights = reinterpret_cast<const uint4*>(inject + int64_t{row} * cols * 2);
        for (int u = lane; u < cols / 8; u += kWarp) {
            const uint4 weight = weights[u];
#pragma unroll
            for (int c = 0; c < kColumns; ++c) {
                if (kColumns == 1 || first + c < columns) {
                    const auto* input = reinterpret_cast<const float4*>(x + int64_t{first + c} * cols);
                    bf16_chunk(sums[c], weight, input[2 * u], input[2 * u + 1]);
                }
            }
        }
    } else {
        const int units = cols / 32;
        const uint8_t* weight = w + int64_t{w_row} * units * 34;
        for (int u = lane; u < units; u += kWarp) {
            const Unit decoded = decode_unit<Type::Q8_0>(weight, u, nullptr);
#pragma unroll
            for (int c = 0; c < kColumns; ++c)
                if (kColumns == 1 || first + c < columns)
                    sums[c] += apply_unit<Type::Q8_0>(decoded, act_of<Type::Q8_0>(xq[(first + c) * units + u]));
        }
    }
#pragma unroll
    for (int c = 0; c < kColumns; ++c) {
        if (kColumns == 1 || first + c < columns) {
            const float sum = warp_sum(sums[c]);
            if (lane == 0) {
                if (is_inject)
                    skip[int64_t{first + c} * inject_rows + out_row] = sum;
                else
                    low[int64_t{first + c} * rows + out_row] = silu(sum * scale);
            }
        }
    }
}

// Q8_0 rows only (Qwen4's down rows with its inject rows merged after them, or none): mixer_down_q8_kernel's sums, a
// row a warp, every column in one pass from the activations staged in shared memory once a block (read per unit from
// L2 at eight columns they cost the matrix a second pass), and a lane's units loaded two ahead of its products. Nine
// rows a block keep every block resident at once, two an SM at eight columns of 8,192 values.
constexpr int kStagedRows = 9;

template <int kColumns>
__global__ void __launch_bounds__(kStagedRows* kWarp)
    mixer_down_staged_kernel(const uint8_t* w, int rows, int inject_rows, int cols, const BlockQ8* xq, float* low,
                             float* skip, float scale, int columns) {
    extern __shared__ uint32_t staged[];  // [columns][units] BlockQ8, as words
    const int lane = threadIdx.x % kWarp, row = blockIdx.x * kStagedRows + threadIdx.x / kWarp;
    const bool active = row < rows + inject_rows;
    const int units = cols / 32;
    const uint8_t* weight = w + int64_t{active ? row : 0} * units * 34;
    Unit ahead[2];
#pragma unroll
    for (int k = 0; k < 2; ++k)
        if (active && lane + kWarp * k < units)
            ahead[k] = decode_unit<Type::Q8_0>(weight, lane + kWarp * k, nullptr);
    if constexpr (kColumns > 1) {  // one column reads its few blocks a lane straight from L2
        for (int i = threadIdx.x; i < columns * units * 9; i += kStagedRows * kWarp)
            staged[i] = reinterpret_cast<const uint32_t*>(xq)[i];
        __syncthreads();
    }
    if (!active)
        return;
    const auto* xs = kColumns > 1 ? reinterpret_cast<const BlockQ8*>(staged) : xq;
    float sums[kColumns]{};
    const auto unit = [&](Unit& next, int u) {  // unit u's products, then unit u + 64's loads into its registers
        const Unit decoded = next;
        if (u + 2 * kWarp < units)
            next = decode_unit<Type::Q8_0>(weight, u + 2 * kWarp, nullptr);
#pragma unroll
        for (int c = 0; c < kColumns; ++c)
            if (kColumns == 1 || c < columns)
                sums[c] += apply_unit<Type::Q8_0>(decoded, act_of<Type::Q8_0>(xs[c * units + u]));
    };
    for (int u = lane; u < units; u += 2 * kWarp) {
        unit(ahead[0], u);
        if (u + kWarp < units)
            unit(ahead[1], u + kWarp);
    }
#pragma unroll
    for (int c = 0; c < kColumns; ++c) {
        if (kColumns == 1 || c < columns) {
            const float sum = warp_sum(sums[c]);
            if (lane == 0) {
                if (row >= rows)
                    skip[int64_t{c} * inject_rows + row - rows] = sum;
                else
                    low[int64_t{c} * rows + row] = silu(sum * scale);
            }
        }
    }
}

// Rows r < rows come from w into y, rows r >= rows from w2 into y2: two matrices with one input share a launch.
// With `scale` non-zero, the first matrix's rows store silu(scale * sum) (gemv_bf16_pair).
struct Bf16Rows {
    const uint8_t *w, *w2;
    int rows, total;
    int64_t row_bytes;
    float *y, *y2;
    float scale;
    __device__ const uint4* row(int r) const {
        return reinterpret_cast<const uint4*>(r < rows ? w + r * row_bytes : w2 + (r - rows) * row_bytes);
    }
    __device__ void store(int r, float sum, int column = 0) const {
        if (r >= rows)
            y2[int64_t{column} * (total - rows) + r - rows] = sum;
        else
            y[int64_t{column} * rows + r] = scale != 0.0f ? silu(sum * scale) : sum;  // as silu_scale of the sum
    }
};

// One warp per row: lane l sums 8-element chunks l, l + 32, ... element by element, then the warp adds the lane sums.
// A lane loads kAhead chunks before it multiplies the first, so short launches keep more bytes in flight.
__global__ void __launch_bounds__(kThreads) gemv_bf16_kernel(Bf16Rows m, int chunks, const float* x) {
    constexpr int kAhead = 4;
    const int row = blockIdx.x * kRowsPerBlock + threadIdx.x / kWarp;
    const int lane = threadIdx.x % kWarp;
    if (row >= m.total)
        return;
    const uint4* r = m.row(row);
    const auto* x4 = reinterpret_cast<const float4*>(x);
    float acc = 0.0f;
    for (int first = lane; first < chunks; first += kAhead * kWarp) {
        uint4 v[kAhead];
#pragma unroll
        for (int i = 0; i < kAhead; ++i)
            v[i] = first + i * kWarp < chunks ? r[first + i * kWarp] : uint4{};
#pragma unroll
        for (int i = 0; i < kAhead; ++i) {
            const int c = first + i * kWarp;
            if (c < chunks)
                bf16_chunk(acc, v[i], x4[2 * c], x4[2 * c + 1]);
        }
    }
    acc = warp_sum(acc);
    if (lane == 0)
        m.store(row, acc);
}

// Short rows (at most kShortLanes * kShortChunks chunks, 320 elements): a warp of one row would leave most lanes
// idle, so a row gets 8 lanes and a warp takes 4 rows at a time, kSteps times, with every step's weights loaded
// before the first product. Lane j holds its chunks' activations in registers and keeps the sums of canonical lanes
// j, j + 8, j + 16, j + 24 apart (chunk c belongs to lane c % 32), so row_sum gives the one-row-per-warp result.
constexpr int kShortLanes = 8, kShortChunks = 5, kShortSteps = 2;

template <int kSteps>
__global__ void __launch_bounds__(kThreads) gemv_bf16_short_kernel(Bf16Rows m, int chunks, const float* x) {
    constexpr int kGroups = kWarp / kShortLanes;
    const int lane = threadIdx.x % kWarp, j = lane % kShortLanes;
    const int first = (blockIdx.x * kRowsPerBlock + threadIdx.x / kWarp) * kSteps * kGroups + lane / kShortLanes;
    const auto* x4 = reinterpret_cast<const float4*>(x);
    float4 xa[kShortChunks], xb[kShortChunks];
    uint4 v[kSteps][kShortChunks];
#pragma unroll
    for (int i = 0; i < kShortChunks; ++i) {
        const int c = j + kShortLanes * i;
        xa[i] = c < chunks ? x4[2 * c] : float4{};
        xb[i] = c < chunks ? x4[2 * c + 1] : float4{};
    }
#pragma unroll
    for (int s = 0; s < kSteps; ++s) {
        const uint4* r = m.row(min(first + s * kGroups, m.total - 1));
#pragma unroll
        for (int i = 0; i < kShortChunks; ++i)
            v[s][i] = j + kShortLanes * i < chunks ? r[j + kShortLanes * i] : uint4{};
    }
#pragma unroll
    for (int s = 0; s < kSteps; ++s) {
        float acc[kWarp / kShortLanes] = {};
#pragma unroll
        for (int i = 0; i < kShortChunks; ++i)
            if (j + kShortLanes * i < chunks)
                bf16_chunk(acc[i % (kWarp / kShortLanes)], v[s][i], xa[i], xb[i]);
        const float sum = row_sum<kShortLanes>(acc);
        if (j == 0 && first + s * kGroups < m.total)
            m.store(first + s * kGroups, sum);
    }
}

// ---- Several columns (a verify window) ----------------------------------------------------------------------------
//
// The kernels below read each row's weights once and multiply them with up to kCols columns of activations, x and y
// holding the columns one after the other. Per column they compute exactly what the one-column kernels compute for
// it: the same integer sums and F32 formula per unit, the same lane placement and row_sum, so every column is bitwise
// the one-column result (dot_q8.cuh: decode_unit and apply_unit). A column count rounds up to the kernel's kCols of 2,
// 4 or 8; the columns past it are skipped. One column runs the one-column kernels.

template <int kCols>
__device__ __forceinline__ bool column_on(int c, int columns) {
    return c < kCols && c < columns;
}

// Stages `columns` columns of `units` activation blocks (x[c * units + u]) as Act in the format's word order.
template <Type T>
__device__ void stage_columns(const BlockQ8* x, int units, int columns, Act* act) {
    for (int i = threadIdx.x; i < columns * units; i += kThreads)
        act[i] = act_of<T>(x[i]);
}

template <Type T>
__device__ void stage_grid(uint4* shared, int threads = kThreads) {
    if constexpr (kColumnGridBytes<T> > 0) {
        const auto* source = static_cast<const uint4*>(column_grid_source<T>());
        for (int i = threadIdx.x; i < kColumnGridBytes<T> / static_cast<int>(sizeof(uint4)); i += threads)
            shared[i] = source[i];
    }
}

// What a multi-column dense launch multiplies.
struct ColumnsArgs {
    const uint8_t* w;
    int rows, units;
    int64_t row_bytes;
    const BlockQ8* x;  // columns x units blocks
    float* y;          // columns x rows
    int columns;
};

// A warp's run of 8 short rows (fewer than 32 units; gemv_q8_short_kernel's placement) from `first` times the columns
// c with bit c of `mask`, column c's activations at xs[c * units + u]: a lane's units decoded once and kept per column
// in registers, then each column's sums go through the warp's lane_sums (zero past the units) to their rows' lanes in
// turn; store(c, row, sum) for each row of the run.
template <Type T, int kCols, class Store>
__device__ __forceinline__ void short_run_columns(const uint8_t* w, int rows, int64_t row_bytes, int units, int first,
                                                  const Act* xs, unsigned mask, const uint32_t* grid, float* lane_sums,
                                                  Store store) {
    constexpr int kRows = kQ8ShortRows, kPitch = kQ8ShortPitch, kPairs = kRows;  // a lane's units: kRows * units / 32
    const int lane = threadIdx.x % kWarp;
    float v[kPairs][kCols];
    int at[kPairs];
    int r = lane / units, u = lane % units;
#pragma unroll
    for (int p = 0; p < kPairs; ++p) {
        at[p] = r < kRows ? r * kPitch + u : -1;
        if (r < kRows) {
            const Unit unit = decode_unit<T>(w + min(first + r, rows - 1) * row_bytes, u, grid);
#pragma unroll
            for (int c = 0; c < kCols; ++c) {
                float acc = 0.0f;
                if ((mask >> c & 1) != 0)
                    acc += apply_unit<T>(unit, xs[c * units + u]);
                v[p][c] = acc;
            }
        }
        for (u += kWarp; u >= units; u -= units)
            ++r;
    }
    const int row = lane / 4, q = lane % 4;
#pragma unroll
    for (int c = 0; c < kCols; ++c) {
        if ((mask >> c & 1) == 0)
            continue;
#pragma unroll
        for (int p = 0; p < kPairs; ++p)
            if (at[p] >= 0)
                lane_sums[at[p]] = v[p][c];
        __syncwarp();
        float sums[8];
#pragma unroll
        for (int k = 0; k < 8; ++k)
            sums[k] = lane_sums[row * kPitch + q + 4 * k];
        __syncwarp();  // the next column overwrites lane_sums
        const float sum = row_sum<4>(sums);
        if (q == 0 && first + row < rows)
            store(c, first + row, sum);
    }
}

// Rows of fewer than 32 units: a warp's run of 8 rows (short_run_columns), the columns staged once per block and taken
// kCols at a time; a later pass rereads the run's rows, which its first pass has just brought into L1 (shared down
// 2560x640 at 6 columns: 27.3 us, against 33.1 as two launches).
template <Type T, int kCols>
__global__ void __launch_bounds__(kThreads) gemv_q8_short_columns_kernel(ColumnsArgs a) {
    extern __shared__ uint4 shared[];
    __shared__ float lane_sums[kThreads / kWarp][kQ8ShortRows * kQ8ShortPitch];
    const int warp = threadIdx.x / kWarp, lane = threadIdx.x % kWarp;
    for (int i = lane; i < kQ8ShortRows * kQ8ShortPitch; i += kWarp)
        lane_sums[warp][i] = 0.0f;
    stage_grid<T>(shared);
    Act* act = reinterpret_cast<Act*>(shared + kColumnGridBytes<T> / sizeof(uint4));
    stage_columns<T>(a.x, a.units, a.columns, act);
    __syncthreads();
    const int first = (blockIdx.x * (kThreads / kWarp) + warp) * kQ8ShortRows;
    if (first >= a.rows)
        return;  // the whole warp
    for (int pass = 0; pass < a.columns; pass += kCols)
        short_run_columns<T, kCols>(a.w, a.rows, a.row_bytes, a.units, first, act + pass * a.units,
                                    (1u << min(kCols, a.columns - pass)) - 1, reinterpret_cast<const uint32_t*>(shared),
                                    lane_sums[warp],
                                    [&](int c, int row, float sum) { a.y[int64_t{pass + c} * a.rows + row] = sum; });
}

// An Act staged in value order, regrouped into IQ4_NL / IQ4_XS nibble order (act_of's permutation).
__device__ __forceinline__ Act nibble_order(const Act& a) {
    Act n = a;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        n.q[2 * k] = static_cast<int>(__byte_perm(a.q[k], a.q[k + 4], 0x5140));
        n.q[2 * k + 1] = static_cast<int>(__byte_perm(a.q[k], a.q[k + 4], 0x7362));
    }
    return n;
}

// kRows rows of format T on kLanes lanes for the columns c with bit c of `mask` (q8_row's work), row i's sums in
// out[i][c], the rows' units read in one loop (a SwiGLU's gate and up, as gemv_q8_kernel reads them); xs holds the
// columns' activations in value order (an IQ4_XS row regroups them unit by unit) or, without kValueOrder, in the
// format's order. With `at`, slot c multiplies column at[c].
template <Type T, int kLanes, int kCols, bool kValueOrder, int kRows>
__device__ __forceinline__ void q8_rows_columns(const uint8_t* const (&rows)[kRows], const Act* xs, int units, int j,
                                                unsigned mask, const uint32_t* grid, float (&out)[kRows][kCols],
                                                const int* at = nullptr) {
    constexpr int kSums = kWarp / kLanes;
    float acc[kRows][kCols][kSums] = {};
    for (int base = j; base < units; base += kWarp) {
#pragma unroll
        for (int k = 0; k < kSums; ++k) {
            const int u = base + kLanes * k;
            if (u < units) {
                Unit unit[kRows];
#pragma unroll
                for (int i = 0; i < kRows; ++i)
                    unit[i] = decode_unit<T>(rows[i], u, grid);
#pragma unroll
                for (int c = 0; c < kCols; ++c)
                    if ((mask >> c & 1) != 0) {
                        const Act& x = xs[(at != nullptr ? at[c] : c) * units + u];
                        const Act a = kValueOrder && T == Type::IQ4_XS ? nibble_order(x) : x;
#pragma unroll
                        for (int i = 0; i < kRows; ++i)
                            acc[i][c][k] += apply_unit<T>(unit[i], a);
                    }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < kRows; ++i)
#pragma unroll
        for (int c = 0; c < kCols; ++c)
            out[i][c] = (mask >> c & 1) != 0 ? row_sum<kLanes>(acc[i][c]) : 0.0f;
}

// Qwen4's Q8_0 rows of 2,048 or 4,096 values have two or four units per lane.
// Keep the inputs as BlockQ8 until use. Each warp decodes two weight rows,
// then applies the same activation to both. The units of a lane and
// the final warp sum follow gemv_q8_direct_kernel's order.
template <int units, int kColumns>
__global__ void q8_pair_kernel(ColumnsArgs a) {
    constexpr int bytes = units * 34;
    constexpr int words = kColumns * units * sizeof(BlockQ8) / sizeof(uint32_t);
    __shared__ uint32_t staged[words];
    for (int i = threadIdx.x; i < words; i += kThreads)
        staged[i] = reinterpret_cast<const uint32_t*>(a.x)[i];
    __syncthreads();
    const auto* x = reinterpret_cast<const BlockQ8*>(staged);
    const int lane = threadIdx.x % kWarp, row = (blockIdx.x * kRowsPerBlock + threadIdx.x / kWarp) * 2;
    const uint8_t* base = a.w + int64_t{row} * bytes;
    float acc[2][kColumns]{};
#pragma unroll
    for (int j = 0; j < units / kWarp; ++j) {
        const int u = lane + j * kWarp;
        const Unit first = decode_unit<Type::Q8_0>(base, u, nullptr);
        const Unit second = decode_unit<Type::Q8_0>(base + bytes, u, nullptr);
#pragma unroll
        for (int c = 0; c < kColumns; ++c) {
            const Act v = act_of<Type::Q8_0>(x[c * units + u]);
            acc[0][c] += apply_unit<Type::Q8_0>(first, v);
            acc[1][c] += apply_unit<Type::Q8_0>(second, v);
        }
    }
#pragma unroll
    for (int c = 0; c < kColumns; ++c)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float v = warp_sum(acc[i][c]);
            if (lane == 0)
                a.y[int64_t{c} * a.rows + row + i] = v;
        }
}

// Rows of at least 32 units on kLanes lanes (gemv_q8_kernel's placement). A lane group takes kRowsPerGroup rows that
// share each unit's activations: one read of a column's activation block serves both rows, which halves the shared
// memory reads that bound the kernel at 3 and 4 columns (Q6_K 2560x6144 at 4 columns: 135 us with one row, see
// the commit). Each row's units still go lane by lane in the one-column order, so its sums are unchanged.
// Two columns keep the one-row form: its smaller blocks of work measured faster there (Q6_K 2560x6144, 88 us against
// 108). With kLoop a launch has only the blocks that stay resident and each warp takes every gridDim.x * 8-th run of
// rows.
template <int kCols>
inline constexpr int kColumnRows = kCols <= 2 ? 1 : 2;
// Rows a lane group of gemv_q8_experts_window_kernel takes: Q6_K from 4 columns on two, whose gate and up share each
// activation read (the formats measured with one keep one).
template <Type T, int kCols>
inline constexpr int kExpertRows = T == Type::Q6_K && kCols > 2 ? 2 : 1;

template <Type T, int kLanes, int kCols, bool kLoop = false>
__global__ void __launch_bounds__(kThreads) gemv_q8_columns_kernel(ColumnsArgs a) {
    constexpr int kGroups = kWarp / kLanes;
    extern __shared__ uint4 shared[];
    stage_grid<T>(shared);
    Act* act = reinterpret_cast<Act*>(shared + kColumnGridBytes<T> / sizeof(uint4));
    stage_columns<T>(a.x, a.units, a.columns, act);
    __syncthreads();
    const int lane = threadIdx.x % kWarp, j = lane % kLanes;
    constexpr int kRowsEach = kColumnRows<kCols>;
    const auto work = [&](int warp_first) {
        const int first = warp_first + lane / kLanes * kRowsEach;
        const auto* grid = reinterpret_cast<const uint32_t*>(shared);
        const uint8_t* rows[kRowsEach];
#pragma unroll
        for (int i = 0; i < kRowsEach; ++i)
            rows[i] = a.w + int64_t{min(first + i, a.rows - 1)} * a.row_bytes;
        float sums[kRowsEach][kCols];
        q8_rows_columns<T, kLanes, kCols, false, kRowsEach>(rows, act, a.units, j, (1u << a.columns) - 1, grid, sums);
#pragma unroll
        for (int i = 0; i < kRowsEach; ++i)
#pragma unroll
            for (int c = 0; c < kCols; ++c)
                if (column_on<kCols>(c, a.columns) && j == 0 && first + i < a.rows)
                    a.y[int64_t{c} * a.rows + first + i] = sums[i][c];
    };
    const int warp_first = (blockIdx.x * (kThreads / kWarp) + threadIdx.x / kWarp) * kGroups * kRowsEach;
    if constexpr (kLoop) {
        for (int at = warp_first; at < a.rows; at += gridDim.x * (kThreads / kWarp) * kGroups * kRowsEach)
            work(at);
    } else if (warp_first < a.rows) {
        work(warp_first);
    }
}

// kRowsEach rows of a part of any format gemv_q8_groups takes (q8_rows_columns), the columns' activations in value
// order.
template <int kLanes, int kCols, int kRowsEach>
__device__ void group_rows_columns(Type type, const uint8_t* const (&rows)[kRowsEach], const Act* plain, int units,
                                   int j, int columns, float (&out)[kRowsEach][kCols]) {
    const unsigned mask = (1u << columns) - 1;
    switch (type) {
        case Type::Q8_0:
            return q8_rows_columns<Type::Q8_0, kLanes, kCols, true, kRowsEach>(rows, plain, units, j, mask, nullptr,
                                                                               out);
        case Type::Q4_K:
            return q8_rows_columns<Type::Q4_K, kLanes, kCols, true, kRowsEach>(rows, plain, units, j, mask, nullptr,
                                                                               out);
        case Type::Q5_K:
            return q8_rows_columns<Type::Q5_K, kLanes, kCols, true, kRowsEach>(rows, plain, units, j, mask, nullptr,
                                                                               out);
        case Type::Q6_K:
            return q8_rows_columns<Type::Q6_K, kLanes, kCols, true, kRowsEach>(rows, plain, units, j, mask, nullptr,
                                                                               out);
        default:
            return q8_rows_columns<Type::IQ4_XS, kLanes, kCols, true, kRowsEach>(rows, plain, units, j, mask, nullptr,
                                                                                 out);
    }
}

// gemv_q8_group_kernel for several columns: the columns' activations staged once in value order (eight columns of
// 2,560 in 31 KB), part p's outputs at y[c * rows + r]. With kLoop a launch has only the blocks that stay resident and
// each warp takes every gridDim.x * 8-th row group.
template <bool kSwiglu, int kCols, int kLanes, int kRowsEach, bool kLoop = false>
__global__ void __launch_bounds__(kThreads) gemv_q8_group_columns_kernel(Q8GroupArgs a, int columns) {
    constexpr int kGroups = kWarp / kLanes;
    extern __shared__ uint4 shared[];
    Act* plain = reinterpret_cast<Act*>(shared);
    for (int i = threadIdx.x; i < columns * a.units; i += kThreads)
        plain[i] = act_of<Type::Q6_K>(a.x[i]);
    __syncthreads();
    const int end = a.items[kSwiglu ? 1 : kGroupParts];
    const auto work = [&](int item) {
        int p = 0;
        while (item >= a.items[p + 1])
            ++p;
        const int lane = threadIdx.x % kWarp, j = lane % kLanes;
        const Q8Part& part = a.part[p];
        const int first = ((item - a.items[p]) * kGroups + lane / kLanes) * kRowsEach;
        const uint8_t* rows[kRowsEach];
        const uint8_t* ups[kRowsEach];
#pragma unroll
        for (int i = 0; i < kRowsEach; ++i) {
            const int64_t r = min(first + i, part.rows - 1);
            rows[i] = part.w + r * a.row_bytes[p];
            ups[i] = kSwiglu ? a.part[1].w + r * a.row_bytes[1] : nullptr;
        }
        float sum[kRowsEach][kCols], up[kRowsEach][kCols];
        group_rows_columns<kLanes, kCols, kRowsEach>(part.type, rows, plain, a.units, j, columns, sum);
        if constexpr (kSwiglu)
            group_rows_columns<kLanes, kCols, kRowsEach>(a.part[1].type, ups, plain, a.units, j, columns, up);
#pragma unroll
        for (int i = 0; i < kRowsEach; ++i)
#pragma unroll
            for (int c = 0; c < kCols; ++c)
                if (column_on<kCols>(c, columns) && j == 0 && first + i < part.rows)
                    part.y[int64_t{c} * part.rows + first + i] = kSwiglu ? silu(sum[i][c]) * up[i][c] : sum[i][c];
    };
    const int item = blockIdx.x * (kThreads / kWarp) + threadIdx.x / kWarp;
    if constexpr (kLoop) {
        for (int at = item; at < end; at += gridDim.x * (kThreads / kWarp))
            work(at);
    } else if (item < end) {
        work(item);
    }
}

// What gemv_q8_experts_window multiplies (gemv.h).
struct ExpertsWindowArgs {
    const uint8_t* const* gate;  // [slots]: unique expert u's gate matrix
    const uint8_t* const* up;    // [slots]
    const uint8_t* columns;      // [slots]: bit t when column t routed u
    const int8_t* rank;          // [slots][kMaxColumns]: the rank column t gave u
    const int32_t* count;        // unique experts, in device memory
    int slots, k, rows, units;
    int64_t row_bytes;
    const BlockQ8* x;  // window x units blocks
    float* h;          // (t * k + rank) * rows + r
    int window;
};

// The routed gate and up projections of a window's unique experts: a warp's 2 rows of expert u times the columns that
// routed u, kCols at a time (gemv_q8_kernel's SwiGLU per column: the same unit sums, lane placement and row_sum); a
// further pass over the same rows mostly hits L1. The columns' activations are staged once per block in the
// format's order; blocks loop over (expert, row group) items.
template <Type T, int kCols>
__global__ void __launch_bounds__(kThreads) gemv_q8_experts_window_kernel(ExpertsWindowArgs a) {
    constexpr int kLanes = 16, kGroups = kWarp / kLanes;
    constexpr int kEach = kExpertRows<T, kCols>;  // rows a lane group takes: their gate and up share an activation read
    extern __shared__ uint4 shared[];
    stage_grid<T>(shared);
    Act* act = reinterpret_cast<Act*>(shared + kColumnGridBytes<T> / sizeof(uint4));
    stage_columns<T>(a.x, a.units, a.window, act);
    __syncthreads();
    const auto* grid = reinterpret_cast<const uint32_t*>(shared);
    const int lane = threadIdx.x % kWarp, j = lane % kLanes;
    const int groups = (a.rows + kGroups * kEach - 1) / (kGroups * kEach);
    const int items = min(*a.count, a.slots) * groups;
    for (int item = blockIdx.x * (kThreads / kWarp) + threadIdx.x / kWarp; item < items;
         item += gridDim.x * (kThreads / kWarp)) {
        const int u = item / groups;
        const int first = (item % groups * kGroups + lane / kLanes) * kEach;
        const uint8_t* rows[2 * kEach];  // gate and up of each row
#pragma unroll
        for (int e = 0; e < kEach; ++e) {
            const int64_t offset = min(first + e, a.rows - 1) * a.row_bytes;
            rows[2 * e] = a.gate[u] + offset, rows[2 * e + 1] = a.up[u] + offset;
        }
        for (unsigned left = a.columns[u]; left != 0;) {
            int at[kCols];
            unsigned pass = 0;
#pragma unroll
            for (int c = 0; c < kCols; ++c) {
                at[c] = left != 0 ? __ffs(static_cast<int>(left)) - 1 : 0;
                pass |= left != 0 ? 1u << c : 0u;
                left &= left - 1;
            }
            float sums[2 * kEach][kCols];
            q8_rows_columns<T, kLanes, kCols, false, 2 * kEach>(rows, act, a.units, j, pass, grid, sums, at);
#pragma unroll
            for (int e = 0; e < kEach; ++e)
#pragma unroll
                for (int c = 0; c < kCols; ++c)
                    if ((pass >> c & 1) != 0 && j == 0 && first + e < a.rows)
                        a.h[(int64_t{at[c]} * a.k + a.rank[u * kMaxColumns + at[c]]) * a.rows + first + e] =
                            silu(sums[2 * e][c]) * sums[2 * e + 1][c];
        }
    }
}

// 8 short rows (fewer than 32 units) from `first` times the columns c with bit c of `mask`, column c's activations at
// xs[c * units + u], placed for row_sum<4> directly: lane 4i + q takes row first + i and its units q, q + 4, ... (the
// canonical lanes gemv_q8_short_kernel gathers there through shared memory), so each unit is decoded once and no
// sums move through shared memory; store(c, row, sum).
template <Type T, int kCols, class Store>
__device__ __forceinline__ void short_rows_columns(const uint8_t* w, int rows, int64_t row_bytes, int units, int first,
                                                   const Act* xs, unsigned mask, const uint32_t* grid, Store store) {
    const int lane = threadIdx.x % kWarp, q = lane % 4, row = first + lane / 4;
    const uint8_t* r = w + min(row, rows - 1) * row_bytes;
    float sums[kCols][8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int u = q + 4 * k;
        const bool on = u < units;
        Unit unit{};
        if (on)
            unit = decode_unit<T>(r, u, grid);
#pragma unroll
        for (int c = 0; c < kCols; ++c) {
            float acc = 0.0f;
            if (on && (mask >> c & 1) != 0)
                acc += apply_unit<T>(unit, xs[c * units + u]);
            sums[c][k] = acc;
        }
    }
#pragma unroll
    for (int c = 0; c < kCols; ++c) {
        if ((mask >> c & 1) == 0)
            continue;
        const float sum = row_sum<4>(sums[c]);
        if (q == 0 && row < rows)
            store(c, row, sum);
    }
}

// What gemv_q8_experts_down_window multiplies (gemv.h).
struct DownWindowArgs {
    const uint8_t* const* down;  // [slots]: unique expert u's down matrix
    const uint8_t* columns;      // [slots]: bit t when column t routed u
    const int8_t* rank;          // [slots][kMaxColumns]
    const int32_t* count;        // unique experts, in device memory
    int slots, k, rows, units;
    int64_t row_bytes;
    const BlockQ8* x;  // [window * k][units]: column t's rank-r input at (t * k + r) * units
    float* y;          // [window * k][rows]
};

constexpr int kDownRuns = 2;  // runs of 8 rows a warp takes of one expert

// The routed down projections of a window's unique experts (short rows): a warp takes kDownRuns runs of 8 rows of
// expert u and multiplies each run, read once a pass, with the inputs of the columns that routed u, kCols at a time
// (Q6_K: the window's columns as with_columns rounds them, at most 4, so an expert every column routed is read in
// one pass; other formats 2), staged in the warp's own shared memory. Each (column, rank) slot is computed as
// gemv_q8_short_kernel computes it (short_rows_columns), so y equals the per-slot launch byte for byte. Measured at T =
// 3 and 8 (IQ4_NL, us a launch), against 4 columns and 4 runs through shared lane sums: 151 / 361 against 161 / 372;
// Q2_0 113 / 264 against 141 / 323. Q6_K (Qwen4's 2048 x 512 experts, us a launch at T = 2, 3, 4 and 8): 2 columns a
// pass 85, 125, 154 and 282; 4 columns 91, 114, 143 and 246.
template <Type T, int kCols>
__global__ void __launch_bounds__(kThreads) gemv_q8_down_window_kernel(DownWindowArgs a) {
    extern __shared__ uint4 shared[];
    const int warp = threadIdx.x / kWarp, lane = threadIdx.x % kWarp;
    stage_grid<T>(shared);
    __syncthreads();
    const auto* grid = reinterpret_cast<const uint32_t*>(shared);
    Act* act = reinterpret_cast<Act*>(shared + kColumnGridBytes<T> / sizeof(uint4)) + warp * kCols * a.units;
    const int span = kQ8ShortRows * kDownRuns, chunks = (a.rows + span - 1) / span;
    const int items = min(*a.count, a.slots) * chunks;
    for (int item = blockIdx.x * (kThreads / kWarp) + warp; item < items; item += gridDim.x * (kThreads / kWarp)) {
        const int u = item / chunks, first = item % chunks * span;
        for (unsigned left = a.columns[u]; left != 0;) {
            int slot[kCols];  // the pass's (column, rank) slots
            unsigned pass = 0;
#pragma unroll
            for (int c = 0; c < kCols; ++c) {
                const int t = left != 0 ? __ffs(static_cast<int>(left)) - 1 : 0;
                slot[c] = t * a.k + a.rank[u * kMaxColumns + t];
                pass |= left != 0 ? 1u << c : 0u;
                left &= left - 1;
            }
            __syncwarp();  // the previous pass is done with act
            for (int i = lane; i < kCols * a.units; i += kWarp) {
                const int c = i / a.units;
                int s = slot[0];
#pragma unroll
                for (int k = 1; k < kCols; ++k)
                    s = c == k ? slot[k] : s;
                if ((pass >> c & 1) != 0)
                    act[i] = act_of<T>(a.x[int64_t{s} * a.units + i % a.units]);
            }
            __syncwarp();
            const auto store = [&](int c, int row, float sum) { a.y[int64_t{slot[c]} * a.rows + row] = sum; };
            for (int run = first; run < min(first + span, a.rows); run += kQ8ShortRows)
                short_rows_columns<T, kCols>(a.down[u], a.rows, a.row_bytes, a.units, run, act, pass, grid, store);
        }
    }
}

// ---- A window's experts in two launches (moe_gate_up, moe_down) -----------------------------------------------
//
// A warp's tile (a gate row and its up row, or 8 rows of down matrices) is read with 16-byte loads, lane l taking
// chunks l, l + 32, ..., into registers, stored to the warp's buffer in shared memory and decoded there while the next
// tile's loads are in flight. Reading a tile this way streams at the memory's rate (two 1,680-byte rows a tile: 167-172
// GB/s; cp.async to shared memory measured 105), which the per-unit loads of the kernels above do not reach. A tile is
// decoded once and applied to every column of the window that routed its expert (decode_unit, apply_unit).

constexpr int kTileChunks = 9;     // 16-byte chunks a lane holds
constexpr int kTileBytes = 4368;   // a warp's buffer: the largest tile (4,352 bytes), then a word staged_words reads
constexpr int kMoeDownRows = 8;    // output rows a moe_down warp takes
constexpr int kMoeDownWarps = 16;  // one block an SM: the activations staged once an SM
constexpr int kMoeMaxSlots = kMaxColumns * 8;  // a window's routes (8 a column)

// n chunks from `first`, the chunks past first_chunks from `second`, into the lanes' registers.
template <int kChunks>
__device__ __forceinline__ void load_tile(uint4 (&r)[kChunks], const uint8_t* first, int first_chunks,
                                          const uint8_t* second, int chunks) {
    const int lane = threadIdx.x % kWarp;
#pragma unroll
    for (int j = 0; j < kChunks; ++j) {
        const int c = lane + kWarp * j;
        r[j] = c < first_chunks ? __ldg(reinterpret_cast<const uint4*>(first) + c)
               : c < chunks     ? __ldg(reinterpret_cast<const uint4*>(second) + c - first_chunks)
                                : uint4{};
    }
}

// The tile into a warp's buffer of `tile` chunks.
template <int kChunks>
__device__ __forceinline__ void store_tile(const uint4 (&r)[kChunks], uint4* buf, int tile = kTileBytes / 16) {
    const int lane = threadIdx.x % kWarp;
#pragma unroll
    for (int j = 0; j < kChunks; ++j)
        if (lane + kWarp * j < tile)
            buf[lane + kWarp * j] = r[j];
}

// kWords words from byte `at` (2-byte aligned) of a tile in shared memory, as load_words reads them; reads one word
// past them (the buffer has room).
template <int kWords>
__device__ __forceinline__ void staged_words(const uint32_t* s, int at, uint32_t (&out)[kWords]) {
    const uint32_t* w = s + (at >> 2);
    const uint32_t shift = (at & 2) * 8;
    uint32_t prev = w[0];
#pragma unroll
    for (int i = 0; i < kWords; ++i) {
        const uint32_t next = w[i + 1];
        out[i] = __funnelshift_r(prev, next, shift);
        prev = next;
    }
}

__device__ __forceinline__ uint32_t staged_u16(const uint32_t* s, int at) {
    return reinterpret_cast<const uint16_t*>(s)[at >> 1];
}

// The fused launches of the IQ formats: one moe_gate_up block an SM, so the grid is staged once an SM, with 24 warps
// at one and two columns (80 registers) and 16 wider. The warps' buffers and registers hold an IQ tile (at most 1,760
// bytes) or a step of 32 units of a shared gate and up row (kMoeHalf of each) in moe_gate_up, 8 units of 8 shared down
// rows in moe_down: the shared rows take two steps, which leaves moe_down room for IQ3_S's signed grid at 8 columns.
template <Type T>
inline constexpr bool kMoeIq = T != Type::Q6_K && T != Type::Q8_0;
template <Type T, int kCols>
inline constexpr int kMoeGateUpThreads = !kMoeIq<T>   ? kThreads
                                         : kCols <= 2 ? 3 * kThreads
                                                      : 2 * kThreads;
constexpr int kMoeHalf = 32 * 34;                   // 32 Q8_0 units: half a shared row of 2,048 values
constexpr int kMoeDownHalf = 8 * 34;                // 8 Q8_0 units: half a shared down row of 512 values
constexpr int kMoeIqChunks = 5;                     // 16-byte chunks a lane holds
constexpr int kMoeIqTileBytes = 2 * kMoeHalf + 16;  // a warp's buffer, with the word staged_words reads past it
template <Type T>
inline constexpr int kMoeTileBytes = kMoeIq<T> ? kMoeIqTileBytes : kTileBytes;
// Bytes of 256 values of a routed format, for the kernels' Qwen4-35B-A3B sizes.
template <Type T>
inline constexpr int kMoeBytes256 = T == Type::Q6_K      ? 210
                                    : T == Type::IQ3_S   ? 110
                                    : T == Type::IQ3_XXS ? 98
                                    : T == Type::IQ2_S   ? 82
                                    : T == Type::IQ2_XS  ? 74
                                    : T == Type::IQ2_XXS ? 66
                                    : T == Type::IQ1_M   ? 56
                                                         : 8 * 34;

// The grid the fused launches stage for routed format T (IQ3_S's signed one: decode_iq3s_signed loads a word where
// decode_iq3s applies the signs), its bytes and the staging.
template <Type T>
inline constexpr int kMoeGridBytes = T == Type::IQ3_S ? sizeof g_iq3s_signed : kColumnGridBytes<T>;
template <Type T>
__device__ void stage_moe_grid(uint4* shared, int threads) {
    if constexpr (T == Type::IQ3_S) {
        for (int i = threadIdx.x; i < kMoeGridBytes<T> / static_cast<int>(sizeof(uint4)); i += threads)
            shared[i] = reinterpret_cast<const uint4*>(g_iq3s_signed)[i];
    } else {
        stage_grid<T>(shared, threads);
    }
}

// decode_unit<T> of unit u of the row at byte `row` of a staged tile: Q6_K and Q8_0 through staged_words, the other
// formats by decode_unit itself on the tile, an IQ format with its grid staged in shared memory at `grid` (IQ3_S's
// signed one).
template <Type T>
__device__ __forceinline__ Unit decode_staged(const uint32_t* s, int row, int u, const uint32_t* grid) {
    Unit w;
    if constexpr (T == Type::Q6_K) {
        const int b = row + u / 8 * 210;
        const int sb = u % 8, n = sb / 4, k = sb % 4;
        uint32_t lows[8], highs[8];
        staged_words(s, b + 64 * n + 32 * (k % 2), lows);
        staged_words(s, b + 128 + 32 * n, highs);
#pragma unroll
        for (int j = 0; j < 8; ++j)
            w.w[j] = static_cast<int>((lows[j] >> 4 * (k / 2) & 0x0f0f0f0fu) | (highs[j] >> 2 * k & 0x03030303u) << 4);
        const uint32_t scales = staged_u16(s, b + 192 + 8 * n + 2 * k);  // two int8
        w.s0 = static_cast<int8_t>(scales & 0xff), w.s1 = static_cast<int8_t>(scales >> 8);
        w.d = f16_to_f32(staged_u16(s, b + 208));
    } else if constexpr (T == Type::Q8_0) {
        const int b = row + u * 34;
        staged_words(s, b + 2, reinterpret_cast<uint32_t(&)[8]>(w.w));
        w.d = f16_to_f32(staged_u16(s, b));
    } else if constexpr (T == Type::IQ3_S) {
        w = decode_iq3s_signed(reinterpret_cast<const uint8_t*>(s) + row, u, grid);
    } else {
        w = decode_unit<T, true>(reinterpret_cast<const uint8_t*>(s) + row, u, grid);
    }
    return w;
}

// The window gate's tables (gemv.h), in shared memory.
struct MoeTables {
    const uint8_t* matrices[2][kMoeMaxSlots];
    unsigned columns[kMoeMaxSlots];
    int8_t rank[kMoeMaxSlots][kMaxColumns];
};

__device__ void stage_tables(MoeTables& t, const uint8_t* const* first, const uint8_t* const* second,
                             const uint8_t* columns, const int8_t* rank, int count) {
    for (int u = threadIdx.x; u < count; u += blockDim.x) {
        t.matrices[0][u] = first[u];
        t.matrices[1][u] = second != nullptr ? second[u] : nullptr;
        t.columns[u] = columns[u];
#pragma unroll
        for (int c = 0; c < kMaxColumns; ++c)
            t.rank[u][c] = rank[u * kMaxColumns + c];
    }
}

struct MoeGateUpArgs {
    const uint8_t* const* gate;  // [slots], as gemv_q8_experts_window takes them
    const uint8_t* const* up;
    const uint8_t* columns;
    const int8_t* rank;
    const int32_t* count;
    const uint8_t* shared_gate;
    const uint8_t* shared_up;
    int slots, k, rows, shared_rows, units, window;
    int row_bytes, shared_row_bytes;
    const BlockQ8* x;  // [window][units]
    float* h;          // [window * k][rows]
    float* shared_h;   // [window][shared_rows]
};

// Items (unique expert u's rows, expert by expert, then the shared expert's rows: a gate row and its up row) go to the
// warps in turn, item j to warp j % warps, so the warps sweep the matrices together (shared rows first measured 95.5
// against 94.1 us at one column). For each column c that routed the row's expert (every column for the shared rows),
// lane l sums units l and l + 32 (canonical lane l) and warp_sum adds the lanes: the routed rows as gemv_q8_kernel's 16
// lanes do, the shared ones as gemv_q8_group_kernel's. With IQ experts a shared row takes two steps, its units 0-31
// and then 32-63: a lane's two units in their order, so the sums are the same.
template <int kCols, Type TR, bool kQwen4 = false>
__global__ void __launch_bounds__((kMoeGateUpThreads<TR, kCols>), (kMoeIq<TR> ? 1 : 2))
    moe_gate_up_kernel(MoeGateUpArgs a) {
    // The host checks the Qwen4 dimensions. Constant strides let the compiler unroll the tile loads
    // and both 32-unit passes without changing the order of the floating-point sums.
    if constexpr (kQwen4) {
        a.rows = a.shared_rows = 512;
        a.k = 8;
        a.units = 2048 / 32;
        a.row_bytes = 2048 / 256 * kMoeBytes256<TR>;
        a.shared_row_bytes = 2048 / 32 * 34;
    }
    constexpr int kWarps = kMoeGateUpThreads<TR, kCols> / kWarp;
    extern __shared__ uint4 shared[];  // the routed format's IQ grid, if it has one, the warps' tiles, the activations
    __shared__ MoeTables tables;
    const int warp = threadIdx.x / kWarp, lane = threadIdx.x % kWarp;
    const int warps = gridDim.x * kWarps, g = blockIdx.x * kWarps + warp;
    const auto* grid = reinterpret_cast<const uint32_t*>(shared);
    uint4* tiles = shared + kMoeGridBytes<TR> / sizeof(uint4);
    uint4* buf = tiles + warp * (kMoeTileBytes<TR> / 16);
    const auto* s = reinterpret_cast<const uint32_t*>(buf);
    Act* acts = reinterpret_cast<Act*>(tiles + kWarps * (kMoeTileBytes<TR> / 16));  // [window][units]
    const int count = min(*a.count, a.slots);
    stage_moe_grid<TR>(shared, kWarps * kWarp);
    for (int i = threadIdx.x; i < a.window * a.units; i += blockDim.x)
        acts[i] = act_of<TR>(a.x[i]);  // the routed formats read the activations in value order, as Q8_0 does
    stage_tables(tables, a.gate, a.up, a.columns, a.rank, count);
    __syncthreads();
    const int routed = count * a.rows, items = routed + a.shared_rows;
    const int n = g < items ? (items - 1 - g) / warps + 1 : 0;
    uint4 r[kMoeIq<TR> ? kMoeIqChunks : kTileChunks];
    const auto load = [&](int t) {
        const int item = g + t * warps;
        if (item < routed) {
            const int u = item / a.rows, i = item % a.rows, rb = a.row_bytes;
            load_tile(r, tables.matrices[0][u] + int64_t{i} * rb, rb / 16, tables.matrices[1][u] + int64_t{i} * rb,
                      rb / 8);
        } else {
            const int i = item - routed, rb = a.shared_row_bytes;
            load_tile(r, a.shared_gate + int64_t{i} * rb, rb / 16, a.shared_up + int64_t{i} * rb, rb / 8);
        }
    };
    // The row's SwiGLU for each column of `mask`; out(c) is where column c's value goes.
    const auto row = [&]<Type T>(int rb, unsigned mask, auto out) {
        float sum[kCols] = {}, sum_up[kCols] = {};
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int u = lane + kWarp * j;
            if (u >= a.units)
                break;
            const Unit gate = decode_staged<T>(s, 0, u, grid), up = decode_staged<T>(s, rb, u, grid);
#pragma unroll
            for (int c = 0; c < kCols; ++c)
                if ((mask >> c & 1) != 0) {
                    const Act& x = acts[c * a.units + u];
                    sum[c] += apply_unit<T>(gate, x);
                    sum_up[c] += apply_unit<T>(up, x);
                }
        }
#pragma unroll
        for (int c = 0; c < kCols; ++c)
            if ((mask >> c & 1) != 0) {
                const float g_sum = warp_sum(sum[c]), u_sum = warp_sum(sum_up[c]);
                if (lane == 0)
                    *out(c) = silu(g_sum) * u_sum;
            }
    };
    if constexpr (!kMoeIq<TR>) {
        if (n > 0)
            load(0);
        for (int t = 0; t < n; ++t) {
            __syncwarp();  // the previous tile's decode is done with buf
            store_tile(r, buf);
            __syncwarp();
            if (t + 1 < n)
                load(t + 1);
            const int item = g + t * warps;
            if (item < routed) {
                const int u = item / a.rows, i = item % a.rows;
                row.template operator()<TR>(a.row_bytes, tables.columns[u], [&](int c) {
                    return a.h + (int64_t{c} * a.k + tables.rank[u][c]) * a.rows + i;
                });
            } else {
                const int i = item - routed;
                row.template operator()<Type::Q8_0>(a.shared_row_bytes, (1u << a.window) - 1,
                                                    [&](int c) { return a.shared_h + int64_t{c} * a.shared_rows + i; });
            }
        }
    } else {
        // The warp's routed items, then its shared rows in two steps each: units 0-31 of the gate and the up row
        // (kMoeHalf bytes of each), then 32-63.
        const int routed_n = min(n, g < routed ? (routed - 1 - g) / warps + 1 : 0),
                  steps = routed_n + 2 * (n - routed_n);
        const auto load_step = [&](int step) {
            if (step < routed_n) {
                load(step);
            } else {
                const int i = g + (routed_n + (step - routed_n) / 2) * warps - routed;
                const int64_t at = int64_t{i} * a.shared_row_bytes + (step - routed_n) % 2 * kMoeHalf;
                load_tile(r, a.shared_gate + at, kMoeHalf / 16, a.shared_up + at, kMoeHalf / 8);
            }
        };
        // The step's tile into buf (an IQ tile fills part of it), then the next step's loads.
        const auto stage = [&](int step) {
            __syncwarp();  // the previous tile's decode is done with buf
            store_tile(r, buf, (step < routed_n ? a.row_bytes : kMoeHalf) / 8);
            __syncwarp();
            if (step + 1 < steps)
                load_step(step + 1);
        };
        if (steps > 0)
            load_step(0);
        for (int step = 0; step < routed_n; ++step) {
            stage(step);
            const int item = g + step * warps, u = item / a.rows, i = item % a.rows;
            row.template operator()<TR>(a.row_bytes, tables.columns[u], [&](int c) {
                return a.h + (int64_t{c} * a.k + tables.rank[u][c]) * a.rows + i;
            });
        }
        for (int t = routed_n; t < n; ++t) {
            const int i = g + t * warps - routed;
            float sum[kCols] = {}, sum_up[kCols] = {};
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                stage(routed_n + 2 * (t - routed_n) + h);
                const Unit gate = decode_staged<Type::Q8_0>(s, 0, lane, nullptr),
                           up = decode_staged<Type::Q8_0>(s, kMoeHalf, lane, nullptr);
#pragma unroll
                for (int c = 0; c < kCols; ++c)
                    if (c < a.window) {
                        const Act& x = acts[c * a.units + kWarp * h + lane];
                        sum[c] += apply_unit<Type::Q8_0>(gate, x);
                        sum_up[c] += apply_unit<Type::Q8_0>(up, x);
                    }
            }
#pragma unroll
            for (int c = 0; c < kCols; ++c)
                if (c < a.window) {
                    const float g_sum = warp_sum(sum[c]), u_sum = warp_sum(sum_up[c]);
                    if (lane == 0)
                        a.shared_h[int64_t{c} * a.shared_rows + i] = silu(g_sum) * u_sum;
                }
        }
    }
}

struct MoeDownArgs {
    const uint8_t* const* down;  // [slots], as gemv_q8_experts_down_window takes them
    const uint8_t* columns;
    const int8_t* rank;
    const int32_t* count;
    const uint8_t* shared_down;
    int slots, k, rows, units, shared_units, window;
    int row_bytes, shared_row_bytes;
    const BlockQ8* q8_h;       // [window * k][units]
    const float* shared_h;     // [window][shared_units * 32]
    const float* weights;      // [window][k]
    const float* shared_gate;  // [window]
    float* out;                // [window][rows]
    int tile;                  // moe_down_wide_kernel: a warp's buffer, in 16-byte chunks
    int block_rows;            // moe_down_wide_kernel: output rows a block takes (a multiple of kMoeDownRows)
};

// A warp takes kMoeDownRows output rows of every column: each unique expert's down rows, then the shared expert's, a
// tile each; lane 4i + q sums units q, q + 4, ... of row i (canonical lanes q + 4k, short_rows_columns' placement) for
// each column that routed the expert and row_sum<4> adds them, as gemv_q8_short_kernel (routed) and
// gemv_q8_direct_kernel (shared) do. The products wait in shared memory (row i's route (c, r) at c * k + r, the shared
// expert's after the routes) for the combine, which sums each column's in its rank order, as moe_combine_kernel does.
// The block first quantizes the shared expert's h and stages every activation block.
// kCols is the exact window size for Qwen4 and an upper bound for other shapes.
template <int kCols, Type TR, bool kQwen4 = false>
__global__ void __launch_bounds__(kMoeDownWarps* kWarp, 1) moe_down_kernel(MoeDownArgs a) {
    if constexpr (kQwen4) {
        // Keep the activation and output strides constant, including windows of 3, 5, 6 and 7 (Q6_K, launched at the
        // exact width; the IQ formats at 1, 2, 4 or 8 columns).
        if constexpr (!kMoeIq<TR>)
            a.window = kCols;
        a.rows = 2048;
        a.k = 8;
        a.units = a.shared_units = 512 / 32;
        a.row_bytes = 512 / 256 * kMoeBytes256<TR>;
        a.shared_row_bytes = 512 / 32 * 34;
    }
    extern __shared__ uint4 shared[];  // the routed format's IQ grid, if it has one, the tiles, activations, products
    __shared__ MoeTables tables;
    const int warp = threadIdx.x / kWarp, lane = threadIdx.x % kWarp;
    const int routed = a.window * a.k * a.units, blocks = routed + a.window * a.shared_units;
    const int kept = a.window * a.k + a.window;  // products a row keeps
    const auto* grid = reinterpret_cast<const uint32_t*>(shared);
    uint4* tiles = shared + kMoeGridBytes<TR> / sizeof(uint4);
    uint4* buf = tiles + warp * (kMoeTileBytes<TR> / 16);
    const auto* s = reinterpret_cast<const uint32_t*>(buf);
    Act* acts = reinterpret_cast<Act*>(tiles + kMoeDownWarps * (kMoeTileBytes<TR> / 16));
    float* products = reinterpret_cast<float*>(acts + blocks);
    auto* q8 = reinterpret_cast<BlockQ8*>(products);  // the shared expert's h quantized, before the products
    const int count = min(*a.count, a.slots);
    stage_moe_grid<TR>(shared, kMoeDownWarps * kWarp);
    for (int b = warp; b < a.window * a.shared_units; b += kMoeDownWarps)
        quantize_q8_block(a.shared_h[b * 32 + lane], q8 + b);
    stage_tables(tables, a.down, nullptr, a.columns, a.rank, count);
    __syncthreads();
    for (int b = threadIdx.x; b < blocks; b += blockDim.x)
        acts[b] = b < routed ? act_of<TR>(a.q8_h[b]) : act_of<Type::Q8_0>(q8[b - routed]);
    __syncthreads();
    products += warp * kMoeDownRows * kept;
    const int first = (blockIdx.x * kMoeDownWarps + warp) * kMoeDownRows;
    const int n = first < a.rows ? count + (kMoeIq<TR> ? 2 : 1) : 0;  // the IQ formats' shared rows in two steps
    uint4 r[kMoeIq<TR> ? kMoeIqChunks : kTileChunks];
    // Tile t: unique expert t's rows, then the shared expert's.
    const auto load = [&](int t) {
        if constexpr (kMoeIq<TR>) {
            if (t >= count) {  // half t - count of the shared rows: kMoeDownHalf bytes of each
                constexpr int kChunks = kMoeDownHalf / 16;
                const uint8_t* src = a.shared_down + int64_t{first} * a.shared_row_bytes + (t - count) * kMoeDownHalf;
#pragma unroll
                for (int j = 0; j < kMoeIqChunks; ++j) {
                    const int c = lane + kWarp * j;
                    if (c < kMoeDownRows * kChunks)
                        r[j] = __ldg(reinterpret_cast<const uint4*>(src + int64_t{c / kChunks} * a.shared_row_bytes) +
                                     c % kChunks);
                }
                return;
            }
        }
        const int rb = t == count ? a.shared_row_bytes : a.row_bytes;
        const uint8_t* src = (t == count ? a.shared_down : tables.matrices[0][t]) + int64_t{first} * rb;
        load_tile(r, src, kMoeDownRows * rb / 16, src, kMoeDownRows * rb / 16);
    };
    if (n > 0)
        load(0);  // after the staging: tile registers held across it measured slower
    const int i = lane / 4, q = lane % 4;
    // Row i's product for each column of `mask`, each column's activations at xs(c), kept at at(c).
    const auto row = [&]<Type T>(int rb, int units, unsigned mask, auto xs, auto at) {
        Unit unit[4];
#pragma unroll
        for (int k = 0; k < 4; ++k)
            if (q + 4 * k < units)
                unit[k] = decode_staged<T>(s, i * rb, q + 4 * k, grid);
#pragma unroll
        for (int c = 0; c < kCols; ++c)
            if ((mask >> c & 1) != 0) {
                float sums[8] = {};
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    if (q + 4 * k < units) {
                        float v = 0.0f;
                        v += apply_unit<T>(unit[k], xs(c)[q + 4 * k]);
                        sums[k] = v;
                    }
                const float y = row_sum<4>(sums);
                if (q == 0)
                    products[i * kept + at(c)] = y;
            }
    };
    if constexpr (!kMoeIq<TR>) {
        for (int t = 0; t < n; ++t) {
            __syncwarp();
            store_tile(r, buf);
            __syncwarp();
            if (t + 1 < n)
                load(t + 1);
            if (t < count)
                row.template operator()<TR>(
                    a.row_bytes, a.units, tables.columns[t],
                    [&](int c) { return acts + (c * a.k + tables.rank[t][c]) * a.units; },
                    [&](int c) { return c * a.k + tables.rank[t][c]; });
            else
                row.template operator()<Type::Q8_0>(
                    a.shared_row_bytes, a.shared_units, (1u << a.window) - 1,
                    [&](int c) { return acts + routed + c * a.shared_units; },
                    [&](int c) { return a.window * a.k + c; });
        }
    } else {
        for (int t = 0; t < n - 2; ++t) {  // the routed tiles (n is count + 2)
            __syncwarp();
            store_tile(r, buf, kMoeDownRows * a.row_bytes / 16);  // an IQ tile fills part of the buffer
            __syncwarp();
            load(t + 1);
            row.template operator()<TR>(
                a.row_bytes, a.units, tables.columns[t],
                [&](int c) { return acts + (c * a.k + tables.rank[t][c]) * a.units; },
                [&](int c) { return c * a.k + tables.rank[t][c]; });
        }
        // The shared rows' 16 units in two steps: lane 4i + q's units q and q + 4 of each half, the first half's
        // products kept for row_sum<4>, so the four sums are row()'s.
        if (n > 0) {
            float kept0[kCols][2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                __syncwarp();
                store_tile(r, buf, kMoeDownRows * kMoeDownHalf / 16);
                __syncwarp();
                if (h == 0)
                    load(count + 1);
                const Unit u0 = decode_staged<Type::Q8_0>(s, i * kMoeDownHalf, q, nullptr),
                           u1 = decode_staged<Type::Q8_0>(s, i * kMoeDownHalf, q + 4, nullptr);
#pragma unroll
                for (int c = 0; c < kCols; ++c)
                    if (c < a.window) {
                        const Act* x = acts + routed + c * a.shared_units + 8 * h;
                        float v0 = 0.0f, v1 = 0.0f;
                        v0 += apply_unit<Type::Q8_0>(u0, x[q]);
                        v1 += apply_unit<Type::Q8_0>(u1, x[q + 4]);
                        if (h == 0) {
                            kept0[c][0] = v0, kept0[c][1] = v1;
                        } else {
                            float sums[8] = {kept0[c][0], kept0[c][1], v0, v1};
                            const float y = row_sum<4>(sums);
                            if (q == 0)
                                products[i * kept + a.window * a.k + c] = y;
                        }
                    }
            }
        }
    }
    __syncwarp();
    for (int p = lane; n > 0 && p < kMoeDownRows * a.window; p += kWarp) {
        const int at = p / a.window, c = p % a.window;  // row first + at of column c
        if (first + at >= a.rows)
            continue;
        const float* kept_row = products + at * kept;
        float acc = 0.0f;
        for (int rk = 0; rk < a.k; ++rk)
            acc += a.weights[c * a.k + rk] * kept_row[c * a.k + rk];
        a.out[int64_t{c} * a.rows + first + at] = acc + sigmoid(a.shared_gate[c]) * kept_row[a.window * a.k + c];
    }
}

// moe_down_kernel for IQ4_NL or Q2_0 experts of 20 units with an IQ4_NL shared expert (Qwen3.8-Flash-Next). A block
// takes block_rows output rows of every column, in tiles of kMoeDownRows rows of one matrix: each unique expert's down
// rows, then the shared expert's. Its warps take the tiles in turn, row group by row group within each
// matrix (one block an SM, the rows split evenly over the SMs: Qwen3.8-Flash-Next's 2,560 rows as 20 blocks of 128
// took two waves). Lane 4i + q sums units q, q + 4, ... of row i (canonical lanes q + 4k, short_rows_columns'
// placement) for each column that routed the expert and row_sum<4> adds them, as gemv_q8_short_kernel (routed) and
// gemv_q8_direct_kernel (shared) do. The products wait in shared memory (row i's route (c, r) at c * k + r, the shared
// expert's after the routes) for the combine, which sums each column's in its rank order, as moe_combine_kernel does.
// The block first quantizes the shared expert's h and stages every activation block.
template <int kCols, Type TR>  // the window's columns, rounded up as with_moe_columns does; the routed format
__global__ void __launch_bounds__(kMoeDownWarps* kWarp, 1) moe_down_wide_kernel(MoeDownArgs a) {
    extern __shared__ uint4 shared[];
    __shared__ MoeTables tables;
    const int warp = threadIdx.x / kWarp, lane = threadIdx.x % kWarp;
    const int routed = a.window * a.k * a.units, blocks = routed + a.window * a.shared_units;
    constexpr Type TS = Type::IQ4_NL;
    const int kept = a.window * a.k + a.window;  // products a row keeps
    uint4* buf = shared + warp * a.tile;
    const auto* s = reinterpret_cast<const uint32_t*>(buf);
    Act* acts = reinterpret_cast<Act*>(shared + kMoeDownWarps * a.tile);
    float* products = reinterpret_cast<float*>(acts + blocks);
    auto* q8 = reinterpret_cast<BlockQ8*>(products);  // the shared expert's h quantized, before the products
    const int count = min(*a.count, a.slots);
    for (int b = warp; b < a.window * a.shared_units; b += kMoeDownWarps)
        quantize_q8_block(a.shared_h[b * 32 + lane], q8 + b);
    stage_tables(tables, a.down, nullptr, a.columns, a.rank, count);
    __syncthreads();
    for (int b = threadIdx.x; b < blocks; b += blockDim.x)
        acts[b] = b < routed ? act_of<TR>(a.q8_h[b]) : act_of<TS>(q8[b - routed]);
    __syncthreads();
    const int block_first = blockIdx.x * a.block_rows;
    const int groups = min(a.block_rows, a.rows - block_first) / kMoeDownRows, tiles = groups * (count + 1);
    const int n = warp < tiles ? (tiles - 1 - warp) / kMoeDownWarps + 1 : 0;
    uint4 r[kTileChunks];
    // The warp's tiles j = warp, warp + kMoeDownWarps, ...: row group g = j % groups of matrix t = j / groups, stepped
    // without a division (one per tile measured 2% slower).
    int g = warp % groups, t = warp / groups;
    const auto load = [&]() {
        const int rb = t == count ? a.shared_row_bytes : a.row_bytes;
        const uint8_t* src =
            (t == count ? a.shared_down : tables.matrices[0][t]) + int64_t{block_first + g * kMoeDownRows} * rb;
        load_tile(r, src, kMoeDownRows * rb / 16, src, kMoeDownRows * rb / 16);
    };
    if (n > 0)
        load();  // after the staging: tile registers held across it measured slower
    const int i = lane / 4, q = lane % 4;
    // Row i's product for each column of `mask`, each column's activations at xs(c), kept at at(c) of the block's row
    // `kept_row`.
    const auto row = [&]<Type T>(int rb, int units, unsigned mask, float* kept_row, auto xs, auto at) {
        constexpr int kUnits = 5;
        Unit unit[kUnits];
#pragma unroll
        for (int k = 0; k < kUnits; ++k)
            if (q + 4 * k < units)
                unit[k] = decode_staged<T>(s, i * rb, q + 4 * k, nullptr);
#pragma unroll
        for (int c = 0; c < kCols; ++c)
            if ((mask >> c & 1) != 0) {
                float sums[8] = {};
#pragma unroll
                for (int k = 0; k < kUnits; ++k)
                    if (q + 4 * k < units) {
                        float v = 0.0f;
                        v += apply_unit<T>(unit[k], xs(c)[q + 4 * k]);
                        sums[k] = v;
                    }
                const float y = row_sum<4>(sums);
                if (q == 0)
                    kept_row[i * kept + at(c)] = y;
            }
    };
    for (int m = 0; m < n; ++m) {
        __syncwarp();
        store_tile(r, buf, a.tile);
        __syncwarp();
        const int e = t;  // this tile's matrix (count: the shared expert's)
        float* kept_row = products + g * kMoeDownRows * kept;
        for (g += kMoeDownWarps; g >= groups; g -= groups)
            ++t;
        if (m + 1 < n)
            load();
        if (e < count)
            row.template operator()<TR>(
                a.row_bytes, a.units, tables.columns[e], kept_row,
                [&](int c) { return acts + (c * a.k + tables.rank[e][c]) * a.units; },
                [&](int c) { return c * a.k + tables.rank[e][c]; });
        else
            row.template operator()<TS>(
                a.shared_row_bytes, a.shared_units, (1u << a.window) - 1, kept_row,
                [&](int c) { return acts + routed + c * a.shared_units; }, [&](int c) { return a.window * a.k + c; });
    }
    __syncthreads();
    for (int p = threadIdx.x; p < groups * kMoeDownRows * a.window; p += blockDim.x) {
        const int at = p / a.window, c = p % a.window;  // row block_first + at of column c
        const float* kept_row = products + at * kept;
        float acc = 0.0f;
        for (int rk = 0; rk < a.k; ++rk)
            acc += a.weights[c * a.k + rk] * kept_row[c * a.k + rk];
        a.out[int64_t{c} * a.rows + block_first + at] = acc + sigmoid(a.shared_gate[c]) * kept_row[a.window * a.k + c];
    }
}

// Stages n chunks from `first` of each column's activations (x[c * 2 * chunks + 2 * k + h], h the chunk's half) as
// xs[(c * 2 + h) * pitch + k - first]: a warp's lanes reading consecutive chunks then read consecutive 16-byte words.
__device__ __forceinline__ void stage_bf16(const float* x, int chunks, int first, int n, int columns, int pitch,
                                           float4* xs) {
    const auto* x4 = reinterpret_cast<const float4*>(x);
    for (int i = threadIdx.x; i < columns * 2 * n; i += kThreads) {
        const int c = i / (2 * n), k = i % (2 * n);
        xs[(c * 2 + k % 2) * pitch + k / 2] = x4[int64_t{c} * 2 * chunks + 2 * first + k];
    }
}

// gemv_bf16_short_kernel for several columns: 4 rows a warp on 8 lanes each, kShortSteps times, the weights loaded
// before the columns' activations are staged; each staged chunk read serves the lane's kShortSteps rows, and each
// row and column sums in the one-column order.
template <int kCols>
__global__ void __launch_bounds__(kThreads)
    gemv_bf16_short_columns_kernel(Bf16Rows m, int chunks, const float* x, int columns) {
    constexpr int kGroups = kWarp / kShortLanes, kSums = kWarp / kShortLanes;
    extern __shared__ float4 xs[];  // columns x 2 halves x chunks
    const int lane = threadIdx.x % kWarp, j = lane % kShortLanes;
    const int first = (blockIdx.x * kRowsPerBlock + threadIdx.x / kWarp) * kShortSteps * kGroups + lane / kShortLanes;
    uint4 v[kShortSteps][kShortChunks];
#pragma unroll
    for (int s = 0; s < kShortSteps; ++s) {
        const uint4* r = m.row(min(first + s * kGroups, m.total - 1));
#pragma unroll
        for (int i = 0; i < kShortChunks; ++i)
            v[s][i] = j + kShortLanes * i < chunks ? r[j + kShortLanes * i] : uint4{};
    }
    stage_bf16(x, chunks, 0, chunks, columns, chunks, xs);
    __syncthreads();
#pragma unroll
    for (int c = 0; c < kCols; ++c) {
        if (!column_on<kCols>(c, columns))
            continue;
        float acc[kShortSteps][kSums] = {};
#pragma unroll
        for (int i = 0; i < kShortChunks; ++i) {
            const int k = j + kShortLanes * i;
            if (k < chunks) {
                const float4 lo = xs[2 * c * chunks + k], hi = xs[(2 * c + 1) * chunks + k];
#pragma unroll
                for (int s = 0; s < kShortSteps; ++s)
                    bf16_chunk(acc[s][i % kSums], v[s][i], lo, hi);
            }
        }
#pragma unroll
        for (int s = 0; s < kShortSteps; ++s) {
            const float sum = row_sum<kShortLanes>(acc[s]);
            if (j == 0 && first + s * kGroups < m.total)
                m.store(first + s * kGroups, sum, c);
        }
    }
}

// gemv_bf16_collapse: block b takes values e = 32 b .. 32 b + 31 of all 4 streams, 128 rows (row i of the block is
// stream i / 32, value 32 b + i % 32), each as gemv_bf16_short_columns_kernel computes it (8 lanes, the same chunks
// and row_sum), into shared memory; then warp c collapses column c's 32 values and quantizes them as one Q8 block, as
// hc_collapse_kernel does.
constexpr int kCollapseSteps = 4;  // 8 warps x 4 lane groups x 4 steps = 128 rows

// The 4 xn values finish_collapse's warp c < columns reads, loaded at a kernel's start: at its end they would wait
// behind the rows' loads (0.6 us of a 16-us one-column launch).
struct CollapseInputs {
    float x[4];
};

__device__ CollapseInputs collapse_inputs(const float* xn, int e0, int n, int columns) {
    const int warp = threadIdx.x / kWarp, lane = threadIdx.x % kWarp;
    CollapseInputs in{};
    if (warp < columns)
#pragma unroll
        for (int s = 0; s < 4; ++s)
            in.x[s] = xn[(int64_t{warp} * 4 + s) * n + e0 + lane];
    return in;
}

__device__ void finish_collapse(const float* gate, const CollapseInputs& in, float* mixed, BlockQ8* q8, int e0, int n,
                                int columns) {
    __syncthreads();
    const int warp = threadIdx.x / kWarp, lane = threadIdx.x % kWarp;
    if (warp < columns) {
        const int64_t t = warp;
        const int e = e0 + lane;
        float sum = 0.0f;
        for (int s = 0; s < 4; ++s)
            sum += in.x[s] * sigmoid(gate[(warp * 4 + s) * kWarp + lane]);
        const float m = sum * 0.25f;
        mixed[t * n + e] = m;
        quantize_q8_block(m, q8 + t * (n / 32) + e0 / 32);
    }
}

// kUnits 32-value units a row: 10 (rank 320, Qwen3.8-Flash-Next) or 8 (rank 256, Qwen4-35B-A3B). Lane j of a row's
// 8 takes units j and j + 8, canonical lanes j and j + 8, so the row sum is the canonical one either way.
template <int kCols, int kUnits>
__global__ void __launch_bounds__(kThreads)
    mixer_up_q8_kernel(const uint8_t* w, int n, const float* low, const float* xn, float* mixed, BlockQ8* q8,
                       int columns) {
    constexpr int kLanes = 8;
    static_assert(kUnits > 0 && kUnits <= 2 * kLanes, "a lane takes at most two units");
    __shared__ BlockQ8 x[kCols * kUnits];
    __shared__ float gate[kCols][4 * kWarp];
    const int warp = threadIdx.x / kWarp, lane = threadIdx.x % kWarp, j = lane % kLanes;
    const int e0 = blockIdx.x * kWarp;
    const CollapseInputs in = collapse_inputs(xn, e0, n, columns);
    for (int i = warp; i < columns * kUnits; i += kRowsPerBlock)
        quantize_q8_block(low[i * kWarp + lane], &x[i]);
    __syncthreads();
#pragma unroll
    for (int step = 0; step < kCollapseSteps; ++step) {
        const int i = (warp * kCollapseSteps + step) * (kWarp / kLanes) + lane / kLanes;
        const uint8_t* row = w + (int64_t{i / kWarp} * n + e0 + i % kWarp) * (kUnits * 34);
        const Unit first = decode<Type::Q8_0>(row, j, nullptr);
        Unit last{};
        if (j + kLanes < kUnits)
            last = decode<Type::Q8_0>(row, j + kLanes, nullptr);
#pragma unroll
        for (int c = 0; c < kCols; ++c) {
            if (c >= columns)
                continue;
            float acc[kWarp / kLanes] = {};
            acc[0] += apply<Type::Q8_0>(first, act_of<Type::Q8_0>(x[c * kUnits + j]));
            if (j + kLanes < kUnits)
                acc[1] += apply<Type::Q8_0>(last, act_of<Type::Q8_0>(x[c * kUnits + j + kLanes]));
            const float v = row_sum<kLanes>(acc);
            if (j == 0)
                gate[c][i] = v;
        }
    }
    finish_collapse(&gate[0][0], in, mixed, q8, e0, n, columns);
}

template <int kCols>
__global__ void __launch_bounds__(kThreads)
    gemv_bf16_collapse_kernel(const uint8_t* w, int n, int chunks, const float* x, const float* xn, float* mixed,
                              BlockQ8* q8, int columns) {
    constexpr int kGroups = kWarp / kShortLanes, kSums = kWarp / kShortLanes, kHc = 4;
    extern __shared__ float4 xs[];  // columns x 2 halves x chunks
    __shared__ float gate[kCols][kHc * kWarp];
    const int warp = threadIdx.x / kWarp, lane = threadIdx.x % kWarp, j = lane % kShortLanes;
    const int e0 = static_cast<int>(blockIdx.x) * kWarp;
    const CollapseInputs in = collapse_inputs(xn, e0, n, columns);
    uint4 v[kCollapseSteps][kShortChunks];
#pragma unroll
    for (int s = 0; s < kCollapseSteps; ++s) {
        const int i = (warp * kCollapseSteps + s) * kGroups + lane / kShortLanes;
        const auto* r = reinterpret_cast<const uint4*>(w + (int64_t{i / kWarp} * n + e0 + i % kWarp) * chunks * 16);
#pragma unroll
        for (int k = 0; k < kShortChunks; ++k)
            v[s][k] = j + kShortLanes * k < chunks ? r[j + kShortLanes * k] : uint4{};
    }
    stage_bf16(x, chunks, 0, chunks, columns, chunks, xs);
    __syncthreads();
#pragma unroll
    for (int c = 0; c < kCols; ++c) {
        if (!column_on<kCols>(c, columns))
            continue;
        float acc[kCollapseSteps][kSums] = {};
#pragma unroll
        for (int k = 0; k < kShortChunks; ++k) {
            const int at = j + kShortLanes * k;
            if (at < chunks) {
                const float4 lo = xs[2 * c * chunks + at], hi = xs[(2 * c + 1) * chunks + at];
#pragma unroll
                for (int s = 0; s < kCollapseSteps; ++s)
                    bf16_chunk(acc[s][k % kSums], v[s][k], lo, hi);
            }
        }
#pragma unroll
        for (int s = 0; s < kCollapseSteps; ++s) {
            const float sum = row_sum<kShortLanes>(acc[s]);
            if (j == 0)
                gate[c][(warp * kCollapseSteps + s) * kGroups + lane / kShortLanes] = sum;
        }
    }
    finish_collapse(&gate[0][0], in, mixed, q8, e0, n, columns);
}

// gemv_bf16_kernel for several columns, its activations read directly (L1-resident for rows of up to 4,096 values): one
// warp a row, kAhead chunks loaded before the first product, each column's lane sums in the one-column order, no
// staging and no block barriers, which cost the staged kernel most of a short matrix's time (the router, 513 x 2560,
// 23 against 17 us at 2 columns).
template <int kCols>
__global__ void __launch_bounds__(kThreads)
    gemv_bf16_direct_columns_kernel(Bf16Rows m, int chunks, const float* x, int columns) {
    constexpr int kAhead = 4;
    const int row = blockIdx.x * kRowsPerBlock + threadIdx.x / kWarp;
    const int lane = threadIdx.x % kWarp;
    if (row >= m.total)
        return;
    const uint4* r = m.row(row);
    const auto* x4 = reinterpret_cast<const float4*>(x);
    float acc[kCols] = {};
    for (int first = lane; first < chunks; first += kAhead * kWarp) {
        uint4 v[kAhead];
#pragma unroll
        for (int i = 0; i < kAhead; ++i)
            v[i] = first + i * kWarp < chunks ? r[first + i * kWarp] : uint4{};
#pragma unroll
        for (int i = 0; i < kAhead; ++i) {
            const int k = first + i * kWarp;
            if (k < chunks)
#pragma unroll
                for (int c = 0; c < kCols; ++c)
                    if (column_on<kCols>(c, columns))
                        bf16_chunk(acc[c], v[i], x4[int64_t{c} * 2 * chunks + 2 * k],
                                   x4[int64_t{c} * 2 * chunks + 2 * k + 1]);
        }
    }
#pragma unroll
    for (int c = 0; c < kCols; ++c)
        if (column_on<kCols>(c, columns)) {
            const float sum = warp_sum(acc[c]);
            if (lane == 0)
                m.store(row, sum, c);
        }
}

// gemv_bf16_kernel for several columns: a warp takes kR rows and a block's warps share each segment of the columns'
// activations, staged in shared memory (kSegment chunks of every column at a time); each staged chunk read serves
// the warp's kR rows, and lane l keeps chunks l, l + 32, ... in order per row and column. The next segment's weights
// load while the current one is multiplied.
constexpr int kSegment = 128;  // chunks of 8 values: 4 KB of each column

template <int kCols, int kR>
__global__ void __launch_bounds__(kThreads)
    gemv_bf16_columns_kernel(Bf16Rows m, int chunks, const float* x, int columns) {
    constexpr int kPer = kSegment / kWarp;
    __shared__ float4 xs[kCols * 2 * kSegment];
    const int first = (blockIdx.x * kRowsPerBlock + threadIdx.x / kWarp) * kR;
    const int lane = threadIdx.x % kWarp;
    const uint4* r[kR];
#pragma unroll
    for (int q = 0; q < kR; ++q)
        r[q] = m.row(min(first + q, m.total - 1));
    uint4 next[kR][kPer];
    const auto load = [&](int segment) {
#pragma unroll
        for (int q = 0; q < kR; ++q)
#pragma unroll
            for (int i = 0; i < kPer; ++i) {
                const int k = segment + lane + kWarp * i;
                next[q][i] = k < chunks ? r[q][k] : uint4{};
            }
    };
    load(0);
    float acc[kR][kCols] = {};
    for (int segment = 0; segment < chunks; segment += kSegment) {
        const int n = min(kSegment, chunks - segment);
        uint4 v[kR][kPer];
#pragma unroll
        for (int q = 0; q < kR; ++q)
#pragma unroll
            for (int i = 0; i < kPer; ++i)
                v[q][i] = next[q][i];
        if (segment + kSegment < chunks)
            load(segment + kSegment);
        __syncthreads();  // the previous segment is used up
        stage_bf16(x, chunks, segment, n, columns, kSegment, xs);
        __syncthreads();
#pragma unroll
        for (int c = 0; c < kCols; ++c) {
            if (!column_on<kCols>(c, columns))
                continue;
#pragma unroll
            for (int i = 0; i < kPer; ++i) {
                const int k = lane + kWarp * i;
                if (k < n) {
                    const float4 lo = xs[2 * c * kSegment + k], hi = xs[(2 * c + 1) * kSegment + k];
#pragma unroll
                    for (int q = 0; q < kR; ++q)
                        bf16_chunk(acc[q][c], v[q][i], lo, hi);
                }
            }
        }
    }
#pragma unroll
    for (int q = 0; q < kR; ++q) {
#pragma unroll
        for (int c = 0; c < kCols; ++c) {
            if (column_on<kCols>(c, columns)) {
                const float sum = warp_sum(acc[q][c]);
                if (lane == 0 && first + q < m.total)
                    m.store(first + q, sum, c);
            }
        }
    }
}

// Calls f.template operator()<T>() for the formats gemv_q8 takes; false for any other.
template <class F>
bool with_q8_type(Type type, F&& f) {
    switch (type) {
        case Type::Q8_0:
            f.template operator()<Type::Q8_0>();
            return true;
        case Type::Q2_0:
            f.template operator()<Type::Q2_0>();
            return true;
        case Type::Q4_K:
            f.template operator()<Type::Q4_K>();
            return true;
        case Type::Q5_K:
            f.template operator()<Type::Q5_K>();
            return true;
        case Type::Q6_K:
            f.template operator()<Type::Q6_K>();
            return true;
        case Type::IQ2_S:
            f.template operator()<Type::IQ2_S>();
            return true;
        case Type::IQ3_XXS:
            f.template operator()<Type::IQ3_XXS>();
            return true;
        case Type::IQ3_S:
            f.template operator()<Type::IQ3_S>();
            return true;
        case Type::IQ4_NL:
            f.template operator()<Type::IQ4_NL>();
            return true;
        case Type::IQ4_XS:
            f.template operator()<Type::IQ4_XS>();
            return true;
        case Type::IQ2_XXS:
            f.template operator()<Type::IQ2_XXS>();
            return true;
        case Type::IQ2_XS:
            f.template operator()<Type::IQ2_XS>();
            return true;
        case Type::IQ1_M:
            f.template operator()<Type::IQ1_M>();
            return true;
        default:
            return false;
    }
}

// with_q8_type for a launch: a format the kernels do not take (BF16 goes to gemv_bf16) is a bug in the caller, which
// would otherwise launch nothing and leave its output as it was.
template <class F>
void launch_q8_type(Type type, F&& f) {
    if (!with_q8_type(type, std::forward<F>(f)))
        throw Error("The quantized matrix-vector kernels do not take " +
                    std::string(type_info(static_cast<uint32_t>(type))->name) +
                    " weights; this is a bug in the engine.");
}

int64_t q8_row_bytes(Type type, int cols) {
    return static_cast<int64_t>(row_bytes(*type_info(static_cast<uint32_t>(type)), static_cast<uint64_t>(cols)));
}

// Blocks that stay resident together, `per_sm` on each SM: a launch whose warps loop over the rows needs no more.
int resident_blocks(int per_sm) {
    static const int sms = [] {
        int count = 0;
        TORCH_CUDA_CHECK(cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, 0));
        return count;
    }();
    return sms * per_sm;
}

// The blocks of `kernel` that stay resident together with `shared` bytes of dynamic shared memory, at most `blocks`:
// a launch whose warps loop over their work (kLoop) stages its activations once per resident block.
template <class K>
int looping_blocks(K kernel, size_t shared, int blocks) {
    int per_sm = 1;
    TORCH_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, kThreads, shared));
    return std::min(blocks, resident_blocks(std::max(per_sm, 1)));
}

// A block of a grid format copies its grid (1-8 KB) once and its warps loop over the rows, in as many blocks as stay
// resident. Blocks of the other formats copy only the activations and take one row group a warp; the hardware
// schedules them, which spreads the work more evenly than a fixed share per warp (Q6_K output head: 165 against 158
// GB/s).
template <Type T, int kLanes, bool kSwiglu>
void launch_q8(const Q8Args& a, cudaStream_t stream) {
    const int64_t groups = (a.rows + kWarp / kLanes - 1) / (kWarp / kLanes) * int64_t{a.slots};
    const int blocks = kGridBytes<T> > 0
                           ? std::min(blocks_for(groups, kThreads / kWarp), resident_blocks(kQ8BlocksPerSm<T, kSwiglu>))
                           : blocks_for(groups, kThreads / kWarp);
    gemv_q8_kernel<T, kLanes, kSwiglu><<<blocks, kThreads, q8_shared_bytes<T>(a), stream>>>(a);
}

template <Type T, bool kSwiglu>
void launch_q8_direct(const Q8Args& a, cudaStream_t stream) {
    const int64_t rows = int64_t{a.rows} * a.slots;
    gemv_q8_direct_kernel<T, kSwiglu><<<blocks_for(rows, kThreads / kWarp), kThreads, 0, stream>>>(a);
}

template <Type T, bool kSwiglu>
void launch_q8_short(const Q8Args& a, cudaStream_t stream) {
    const int64_t groups = (a.rows + 7) / 8 * int64_t{a.slots};
    const int blocks = std::min(blocks_for(groups, kThreads / kWarp), resident_blocks(kQ8ShortBlocksPerSm));
    gemv_q8_short_kernel<T, kSwiglu><<<blocks, kThreads, q8_shared_bytes<T>(a), stream>>>(a);
}

// Q4_K, Q5_K and Q8_0 take the unstaged kernel (Q5_K 10240x2560: 154 against 150 GB/s on 32 lanes staged, Q8_0
// 2560x640: 141 against 127 as short rows). Rows of fewer than 32 units take the short-row kernel, others 16 lanes
// when their units fill them (2,560 and 6,144 columns), else a warp.
void launch_q8(Type type, const Q8Args& a, cudaStream_t stream) {
    launch_q8_type(type, [&]<Type T>() {
        const bool swiglu = a.up_table != nullptr;
        if constexpr (T == Type::Q4_K || T == Type::Q5_K || T == Type::Q8_0)
            swiglu ? launch_q8_direct<T, true>(a, stream) : launch_q8_direct<T, false>(a, stream);
        else if (a.units < kWarp)
            swiglu ? launch_q8_short<T, true>(a, stream) : launch_q8_short<T, false>(a, stream);
        else if (a.units % 16 == 0)
            swiglu ? launch_q8<T, 16, true>(a, stream) : launch_q8<T, 16, false>(a, stream);
        else
            swiglu ? launch_q8<T, 32, true>(a, stream) : launch_q8<T, 32, false>(a, stream);
    });
}

// Calls f.template operator()<C>() with the smallest compiled column count C >= columns (2 to 8).
template <class F>
void with_columns(int columns, F&& f) {
    if (columns <= 2)
        f.template operator()<2>();
    else if (columns <= 4)
        f.template operator()<4>();
    else
        f.template operator()<8>();
}

// with_columns, and one column on its own (moe_gate_up keeping two columns' sums measured 6.7 us slower at one).
template <class F>
void with_moe_columns(int window, F&& f) {
    if (window == 1)
        f.template operator()<1>();
    else
        with_columns(window, std::forward<F>(f));
}

// Lets `kernel` take `bytes` of dynamic shared memory besides its `static_bytes`: past the 48 KB default only wide
// rows at many columns ask.
template <class K>
void allow_shared(K kernel, size_t bytes, size_t static_bytes = 0) {
    if (bytes + static_bytes > 48 * 1024)
        TORCH_CUDA_CHECK(
            cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)));
}

// Every format stages its columns' activations, Q4_K, Q5_K and Q8_0 too: their unstaged one-column kernel, which
// converts each column's activations per unit, took Q5_K 2560x6144 at 8 columns 886 us against 652 staged.
void launch_q8_columns(Type type, const ColumnsArgs& a, cudaStream_t stream) {
    // Full blocks of 16 rows only. The Qwen4 state and attention output matrices
    // have 2,048 rows of 128 units. Large vocabulary matrices of 64 units showed
    // little benefit at five and six columns.
    if (type == Type::Q8_0 && a.columns >= 2 && a.columns <= 8 &&
        reinterpret_cast<uintptr_t>(a.x) % alignof(uint32_t) == 0) {
        if (a.units == 128 && a.rows == 2048) {
            static void (*const pair[])(ColumnsArgs) = {
                q8_pair_kernel<128, 2>, q8_pair_kernel<128, 3>, q8_pair_kernel<128, 4>, q8_pair_kernel<128, 5>,
                q8_pair_kernel<128, 6>, q8_pair_kernel<128, 7>, q8_pair_kernel<128, 8>};
            pair[a.columns - 2]<<<a.rows / (2 * kRowsPerBlock), kThreads, 0, stream>>>(a);
            return;
        }
        if (a.units == 64 && a.rows >= 256 && a.rows % (2 * kRowsPerBlock) == 0 && a.columns >= 3 &&
            (a.rows <= 12288 || a.columns < 5 || a.columns > 6)) {
            static void (*const pair[])(ColumnsArgs) = {q8_pair_kernel<64, 3>, q8_pair_kernel<64, 4>,
                                                        q8_pair_kernel<64, 5>, q8_pair_kernel<64, 6>,
                                                        q8_pair_kernel<64, 7>, q8_pair_kernel<64, 8>};
            pair[a.columns - 3]<<<a.rows / (2 * kRowsPerBlock), kThreads, 0, stream>>>(a);
            return;
        }
    }
    launch_q8_type(type, [&]<Type T>() {
        if (a.units < kWarp) {
            // runs of 8 rows keep each column's unit sums in registers: four columns a pass
            const size_t shared = kColumnGridBytes<T> + sizeof(Act) * static_cast<size_t>(a.columns) * a.units;
            const int blocks = blocks_for(a.rows, kThreads / kWarp * 8);
            if (a.columns <= 2)
                gemv_q8_short_columns_kernel<T, 2><<<blocks, kThreads, shared, stream>>>(a);
            else
                gemv_q8_short_columns_kernel<T, 4><<<blocks, kThreads, shared, stream>>>(a);
        } else if (a.units % 32 == 0 && a.columns > 2) {
            // a row on a whole warp: twice the blocks of 16 lanes a row, so 3-4 columns of a 2,560-row matrix leave
            // a shorter last wave (80 blocks for 64 resident). At 3-4 columns the resident blocks loop over the rows,
            // staging the columns once each (ssm_out Q6_K 2560x6144 at 4 columns: 112 against 117 us; slower at 5-8).
            const size_t shared = kColumnGridBytes<T> + sizeof(Act) * static_cast<size_t>(a.columns) * a.units;
            with_columns(a.columns, [&]<int C>() {
                const int blocks = blocks_for(a.rows, kThreads / kWarp * kColumnRows<C>);
                if constexpr (C == 4) {
                    const auto kernel = gemv_q8_columns_kernel<T, 32, C, true>;
                    allow_shared(kernel, shared);
                    kernel<<<looping_blocks(kernel, shared, blocks), kThreads, shared, stream>>>(a);
                } else {
                    allow_shared(gemv_q8_columns_kernel<T, 32, C>, shared);
                    gemv_q8_columns_kernel<T, 32, C><<<blocks, kThreads, shared, stream>>>(a);
                }
            });
        } else if (a.units % 16 == 0) {
            const size_t shared = kColumnGridBytes<T> + sizeof(Act) * static_cast<size_t>(a.columns) * a.units;
            with_columns(a.columns, [&]<int C>() {
                allow_shared(gemv_q8_columns_kernel<T, 16, C>, shared);
                gemv_q8_columns_kernel<T, 16, C><<<blocks_for(a.rows, kThreads / kWarp * (kWarp / 16) * kColumnRows<C>),
                                                   kThreads, shared, stream>>>(a);
            });
        } else {
            // shortcut: rows whose units do not fill 16 lanes (no matrix of the model) run one column a launch
            for (int c = 0; c < a.columns; ++c)
                launch_q8(type,
                          {a.w, nullptr, nullptr, 1, a.rows, a.units, a.row_bytes, a.x + int64_t{c} * a.units, 0,
                           a.y + int64_t{c} * a.rows},
                          stream);
        }
    });
}

}  // namespace

void quantize_q8(const float* x, int64_t n, BlockQ8* out, cudaStream_t stream) {
    const int64_t blocks = n / 32;
    quantize_q8_kernel<<<blocks_for(blocks, kRowsPerBlock), kThreads, 0, stream>>>(x, blocks, out);
}

void upload_iq_tables() {
    TORCH_CUDA_CHECK(cudaMemcpyToSymbol(g_iq2s_grid, kIq2sGrid, sizeof kIq2sGrid));
    TORCH_CUDA_CHECK(cudaMemcpyToSymbol(g_iq3xxs_grid, kIq3xxsGrid, sizeof kIq3xxsGrid));
    TORCH_CUDA_CHECK(cudaMemcpyToSymbol(g_iq3s_grid, kIq3sGrid, sizeof kIq3sGrid));
    static uint32_t signed_grid[256 * 16];
    for (int i = 0; i < 256; ++i)
        for (uint32_t n = 0; n < 16; ++n) {
            uint32_t m = 0;
            for (int b = 0; b < 4; ++b)
                m |= (n >> b & 1u) * (0xffu << 8 * b);
            signed_grid[16 * i + n] = (kIq3xxsGrid[i] ^ m) + (m & 0x01010101u);  // set_signed's word
        }
    TORCH_CUDA_CHECK(cudaMemcpyToSymbol(g_iq3xxs_signed, signed_grid, sizeof signed_grid));
    TORCH_CUDA_CHECK(cudaMemcpyToSymbol(g_iq2xxs_grid, kIq2xxsGrid, sizeof kIq2xxsGrid));
    TORCH_CUDA_CHECK(cudaMemcpyToSymbol(g_iq2xs_grid, kIq2xsGrid, sizeof kIq2xsGrid));
    TORCH_CUDA_CHECK(cudaMemcpyToSymbol(g_iq1m_grid, iq1m_grid(), sizeof g_iq1m_grid));
    static uint32_t iq3s_signed[512 * 16];
    for (int i = 0; i < 512; ++i)
        for (uint32_t n = 0; n < 16; ++n) {
            uint32_t m = 0;
            for (int b = 0; b < 4; ++b)
                m |= (n >> b & 1u) * (0xffu << 8 * b);
            iq3s_signed[16 * i + n] = (kIq3sGrid[i] ^ m) + (m & 0x01010101u);  // set_signed's word
        }
    TORCH_CUDA_CHECK(cudaMemcpyToSymbol(g_iq3s_signed, iq3s_signed, sizeof iq3s_signed));
}

const uint32_t* iq1m_grid() {
    static const auto grid = [] {
        std::array<uint32_t, 2048> g{};
        for (int i = 0; i < 2048; ++i)
            for (int t = 0; t < 8; ++t)  // value t (int8 -1, 0 or 1) as nibble t, plus 1
                g[i] |= static_cast<uint32_t>(static_cast<int8_t>(kIq1sGrid[i] >> 8 * t & 0xff) + 1) << 4 * t;
        return g;
    }();
    return grid.data();
}

bool gemv_q8_supports(Type type) {
    return with_q8_type(type, []<Type>() {});
}

void gemv_q8(Type type, const uint8_t* w, int rows, int cols, const BlockQ8* x, float* y, cudaStream_t stream,
             int columns) {
    // A window stages its columns' activations in shared memory, 48 bytes a unit and column besides a grid of at
    // most 16 KB: rows of 19,968 values (Muse Glimmer's FFN down) hold 5 columns, so a wider window runs in launches
    // of as many columns as fit, each column bitwise its own either way.
    static const int optin = [] {
        int bytes = 0;
        TORCH_CUDA_CHECK(cudaDeviceGetAttribute(&bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0));
        return bytes;
    }();
    const int units = cols / 32;
    const int fit = std::max(1, (optin - 16 * 1024) / static_cast<int>(sizeof(Act) * static_cast<size_t>(units)));
    for (int g = 0; g < columns; g += fit) {
        const int n = std::min(fit, columns - g);
        const BlockQ8* xg = x + int64_t{g} * units;
        float* yg = y + int64_t{g} * rows;
        if (n <= 1)
            launch_q8(type, {w, nullptr, nullptr, 1, rows, units, q8_row_bytes(type, cols), xg, 0, yg}, stream);
        else
            launch_q8_columns(type, {w, rows, units, q8_row_bytes(type, cols), xg, yg, n}, stream);
    }
}

bool gemv_q8_groups(Type type) {
    return type == Type::Q8_0 || type == Type::Q4_K || type == Type::Q5_K || type == Type::Q6_K || type == Type::IQ4_XS;
}

void gemv_q8_group(const Q8Part* parts, int count, int cols, const BlockQ8* x, bool swiglu, cudaStream_t stream,
                   int columns) {
    if (count < 1 || count > kGroupParts || (swiglu && count != 2))
        throw Error("gemv_q8_group takes 1 to 4 matrices (2 with swiglu); this is a bug in the engine.");
    Q8GroupArgs a{};
    a.units = cols / 32;
    a.x = x;
    for (int p = 0; p < kGroupParts; ++p) {
        a.items[p + 1] = a.items[p];
        if (p < count) {
            a.part[p] = parts[p];
            a.row_bytes[p] = q8_row_bytes(parts[p].type, cols);
            a.items[p + 1] += (parts[p].rows + kWarp / kGroupLanes - 1) / (kWarp / kGroupLanes);
        }
    }
    const size_t shared = sizeof(Act) * static_cast<size_t>(a.units) * (columns <= 1 ? 2 : columns);
    const int blocks = blocks_for(swiglu ? a.items[1] : a.items[count], kThreads / kWarp);
    if (columns <= 1) {
        if (swiglu)
            gemv_q8_group_kernel<true><<<blocks, kThreads, shared, stream>>>(a);
        else
            gemv_q8_group_kernel<false><<<blocks, kThreads, shared, stream>>>(a);
        return;
    }
    const auto run = [&]<int C, int R>() {
        Q8GroupArgs b = a;
        for (int p = 0; p < kGroupParts; ++p)
            b.items[p + 1] =
                b.items[p] +
                (p < count ? (parts[p].rows + kWarp / kGroupLanes * R - 1) / (kWarp / kGroupLanes * R) : 0);
        const int n = blocks_for(swiglu ? b.items[1] : b.items[count], kThreads / kWarp);
        if (R == 2 && !swiglu) {  // as many blocks as stay resident, each staging the columns once
            const auto kernel = gemv_q8_group_columns_kernel<false, C, kGroupLanes, R, true>;
            allow_shared(kernel, shared);
            kernel<<<looping_blocks(kernel, shared, n), kThreads, shared, stream>>>(b, columns);
            return;
        }
        if (swiglu) {
            allow_shared(gemv_q8_group_columns_kernel<true, C, kGroupLanes, R>, shared);
            gemv_q8_group_columns_kernel<true, C, kGroupLanes, R><<<n, kThreads, shared, stream>>>(b, columns);
        } else {
            allow_shared(gemv_q8_group_columns_kernel<false, C, kGroupLanes, R>, shared);
            gemv_q8_group_columns_kernel<false, C, kGroupLanes, R><<<n, kThreads, shared, stream>>>(b, columns);
        }
    };
    // From 3 columns a plain group's lane group takes two rows that share each activation read (DeltaNet qkv+z Q6_K at
    // 5 columns: 279 against 326 us; attention q+k+v at 4: 144 against 167). The shared expert's SwiGLU (640 rows)
    // keeps one: two measured slower (gate+up Q4_K at 4 columns 27.8 against 24.6 us), as do Q6_K-only groups at
    // exactly 3 columns (qkv+z: 224 against 236 us). Two-row launches run as many blocks as stay resident, their warps
    // looping over the row groups, so each block stages the columns once (qkv+z Q6_K+Q4_K at 4 columns: 217 against
    // 243 us; the loop made the one-row launches slower).
    const bool q6k_only = std::all_of(parts, parts + count, [](const Q8Part& p) { return p.type == Type::Q6_K; });
    with_columns(columns, [&]<int C>() {
        if (C >= 4 && !swiglu && !(columns == 3 && q6k_only))
            run.template operator()<C, 2>();
        else
            run.template operator()<C, 1>();
    });
}

void gemv_bf16(const uint8_t* w, int rows, int cols, const float* x, float* y, cudaStream_t stream, int columns) {
    gemv_bf16_pair(w, rows, nullptr, 0, cols, x, y, nullptr, stream, 0.0f, columns);
}

void gemv_bf16_pair(const uint8_t* w, int rows, const uint8_t* w2, int rows2, int cols, const float* x, float* y,
                    float* y2, cudaStream_t stream, float silu_scale, int columns) {
    const Bf16Rows m{w, w2, rows, rows + rows2, int64_t{cols} * 2, y, y2, silu_scale};
    const int chunks = cols / 8;
    if (columns > 1) {
        with_columns(columns, [&]<int C>() {
            if (chunks <= kShortLanes * kShortChunks)
                gemv_bf16_short_columns_kernel<C>
                    <<<blocks_for(m.total, kRowsPerBlock * kShortSteps * (kWarp / kShortLanes)), kThreads,
                       sizeof(float4) * 2 * static_cast<size_t>(chunks) * columns, stream>>>(m, chunks, x, columns);
            // short matrices of short rows, and at 2 columns of long rows too (a mixer's down projection and inject
            // rows, 324 x 10,240: 42.0 against 43.6 us; no faster at 3-6 columns)
            else if (m.total < 2048 && (cols <= 4096 ? columns <= 4 : columns <= 2))
                gemv_bf16_direct_columns_kernel<C>
                    <<<blocks_for(m.total, kRowsPerBlock), kThreads, 0, stream>>>(m, chunks, x, columns);
            else if (m.total >= 2048)  // two rows a warp: 486 against 596 us at 10240x2560, 8 columns
                gemv_bf16_columns_kernel<C, 2>
                    <<<blocks_for(m.total, kRowsPerBlock * 2), kThreads, 0, stream>>>(m, chunks, x, columns);
            else
                gemv_bf16_columns_kernel<C, 1>
                    <<<blocks_for(m.total, kRowsPerBlock), kThreads, 0, stream>>>(m, chunks, x, columns);
        });
        return;
    }
    if (chunks <= kShortLanes * kShortChunks) {
        constexpr int kRows = kRowsPerBlock * kShortSteps * (kWarp / kShortLanes);
        gemv_bf16_short_kernel<kShortSteps><<<blocks_for(m.total, kRows), kThreads, 0, stream>>>(m, chunks, x);
    } else {
        gemv_bf16_kernel<<<blocks_for(m.total, kRowsPerBlock), kThreads, 0, stream>>>(m, chunks, x);
    }
}

bool gemv_bf16_collapse(const uint8_t* w, int n, int hc, int cols, const float* x, const float* xn, float* mixed,
                        BlockQ8* q8, cudaStream_t stream, int columns) {
    const int chunks = cols / 8;
    if (hc != 4 || n % kWarp != 0 || cols % 8 != 0 || chunks > kShortLanes * kShortChunks || columns < 1 ||
        columns > kMaxColumns)
        return false;
    const size_t shared = sizeof(float4) * 2 * static_cast<size_t>(chunks) * columns;
    const auto run = [&]<int C>() {
        gemv_bf16_collapse_kernel<C><<<n / kWarp, kThreads, shared, stream>>>(w, n, chunks, x, xn, mixed, q8, columns);
    };
    if (columns == 1)
        run.template operator()<1>();
    else
        with_columns(columns, run);
    return true;
}

void mixer_down_q8(const uint8_t* w, const uint8_t* inject, int rows, int inject_rows, int cols, const BlockQ8* xq,
                   const float* x, float* low, float* skip, float scale, int columns, cudaStream_t stream) {
    if (!mixer_down_q8_fuses(columns, inject_rows > 0)) {
        gemv_q8(Type::Q8_0, w, rows, cols, xq, low, stream, columns);
        silu_scale(low, rows, scale, stream, columns);
        return;
    }
    if (inject == nullptr) {  // Q8_0 rows only
        const size_t bytes = columns > 1 ? size_t{static_cast<size_t>(columns)} * (cols / 32) * sizeof(BlockQ8) : 0;
        with_moe_columns(columns, [&]<int C>() {
            allow_shared(mixer_down_staged_kernel<C>, bytes);
            mixer_down_staged_kernel<C>
                <<<blocks_for(rows + inject_rows, kStagedRows), kStagedRows * kWarp, bytes, stream>>>(
                    w, rows, inject_rows, cols, xq, low, skip, scale, columns);
        });
        return;
    }
    const auto run = [&]<int C>() {
        mixer_down_q8_kernel<C>
            <<<dim3(blocks_for(columns, C), blocks_for(rows + inject_rows, kRowsPerBlock)), kThreads, 0, stream>>>(
                w, inject, rows, inject_rows, cols, xq, x, low, skip, scale, columns);
    };
    if (columns == 1)
        run.template operator()<1>();
    else if (columns <= 4)
        run.template operator()<2>();
    else
        run.template operator()<4>();
}

void mixer_up_q8(const uint8_t* w, int n, int cols, const float* low, const float* xn, float* mixed, BlockQ8* q8,
                 int columns, cudaStream_t stream) {
    if (cols != 320 && cols != 256)
        throw Error("mixer_up_q8 takes rows of 256 or 320 values; this is a bug in the engine.");
    auto run = [&]<int C>() {
        if (cols == 320)
            mixer_up_q8_kernel<C, 10><<<n / kWarp, kThreads, 0, stream>>>(w, n, low, xn, mixed, q8, columns);
        else
            mixer_up_q8_kernel<C, 8><<<n / kWarp, kThreads, 0, stream>>>(w, n, low, xn, mixed, q8, columns);
    };
    if (columns == 1)
        run.template operator()<1>();
    else
        with_columns(columns, run);
}

void gemv_q8_experts(Type type, const uint8_t* const* table, const uint8_t* const* up_table, int slots, int rows,
                     int cols, const BlockQ8* x, int64_t x_stride, float* y, cudaStream_t stream) {
    // Slots a launch stages within 48 KB of shared memory (q8_shared_bytes, and the short-row kernel's lane sums): a
    // window's down projection (8 x 10 slots, each with its own activations) runs as two launches; a slot's rows do
    // not depend on its launch.
    const int units = cols / 32;
    int per = slots;
    launch_q8_type(type, [&]<Type T>() {
        const size_t fixed = kGridBytes<T> + (x_stride == 0 ? sizeof(Act) * units : 0) +
                             (units < kWarp ? q8_short_static_bytes(up_table != nullptr) : 0);
        const size_t each = 2 * sizeof(const uint8_t*) + (x_stride == 0 ? 0 : sizeof(Act) * units);
        per = static_cast<int>(std::min<size_t>(static_cast<size_t>(slots), (48 * 1024 - fixed) / each));
    });
    for (int s = 0; s < slots; s += per)
        launch_q8(type,
                  {nullptr, table + s, up_table != nullptr ? up_table + s : nullptr, std::min(per, slots - s), rows,
                   units, q8_row_bytes(type, cols), x + s * x_stride, x_stride, y + int64_t{s} * rows},
                  stream);
}

// Columns a pass of gemv_q8_experts_window (an expert routed by more columns takes further passes over its rows, mostly
// from L1): at 8 columns a pass needs 80 registers and fewer blocks stay resident (IQ2_S at T = 8, half of each
// column's experts shared: 14.4 us per unique expert in one pass, 11.2 in passes of 4, 12.2 in passes of 2).
constexpr int kWindowPass = 4;

void gemv_q8_experts_window(Type type, const uint8_t* const* gate, const uint8_t* const* up, const uint8_t* columns,
                            const int8_t* rank, const int32_t* count, int slots, int k, int rows, int cols,
                            const BlockQ8* x, float* h, int window, cudaStream_t stream) {
    if (window <= 1) {  // one column numbers its unique experts by rank: M3's launch
        gemv_q8_experts(type, gate, up, k, rows, cols, x, 0, h, stream);
        return;
    }
    const ExpertsWindowArgs a{gate, up, columns, rank, count, slots, k, rows, cols / 32, q8_row_bytes(type, cols),
                              x,    h,  window};
    launch_q8_type(type, [&]<Type T>() {
        const size_t shared = kColumnGridBytes<T> + sizeof(Act) * static_cast<size_t>(window) * a.units;
        with_columns(std::min(window, kWindowPass), [&]<int C>() {
            const int64_t span = 2 * kExpertRows<T, C>;  // rows a warp takes of one expert
            const int64_t items = int64_t{slots} * ((rows + span - 1) / span);
            const auto kernel = gemv_q8_experts_window_kernel<T, C>;
            allow_shared(kernel, shared);
            // as many blocks as are resident at once: a block past them would start its share of the items late
            static size_t cached_shared = 0;
            static int per_sm = 0;
            if (cached_shared != shared) {
                TORCH_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, kThreads, shared));
                cached_shared = shared;
            }
            const int blocks = static_cast<int>(
                std::min<int64_t>(blocks_for(items, kThreads / kWarp), resident_blocks(std::max(per_sm, 1))));
            kernel<<<blocks, kThreads, shared, stream>>>(a);
        });
    });
}

void gemv_q8_experts_down_window(Type type, const uint8_t* const* down, const uint8_t* columns, const int8_t* rank,
                                 const int32_t* count, int slots, int k, int rows, int cols, const BlockQ8* x, float* y,
                                 int window, cudaStream_t stream) {
    const int units = cols / 32;
    if (window <= 1)  // one column numbers its unique experts by rank: M3's launch
        return gemv_q8_experts(type, down, nullptr, k, rows, cols, x, units, y, stream);
    if (units >= kWarp)
        throw Error("gemv_q8_experts_down_window takes rows of fewer than 1,024 values.");
    const DownWindowArgs a{down, columns, rank, count, slots, k, rows, units, q8_row_bytes(type, cols), x, y};
    const int64_t items = int64_t{slots} * ((rows + kQ8ShortRows * kDownRuns - 1) / (kQ8ShortRows * kDownRuns));
    launch_q8_type(type, [&]<Type T>() {
        // Q6_K a pass of the window's columns (at most 4); the formats measured below at 2 keep 2
        with_columns(T == Type::Q6_K ? std::min(window, kWindowPass) : 2, [&]<int C>() {
            const size_t shared = kColumnGridBytes<T> + sizeof(Act) * kThreads / kWarp * C * static_cast<size_t>(units);
            const auto kernel = gemv_q8_down_window_kernel<T, C>;
            allow_shared(kernel, shared);
            static size_t cached_shared = 0;
            static int per_sm = 0;
            if (cached_shared != shared) {
                TORCH_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, kThreads, shared));
                cached_shared = shared;
            }
            const int blocks = static_cast<int>(
                std::min<int64_t>(blocks_for(items, kThreads / kWarp), resident_blocks(std::max(per_sm, 1))));
            kernel<<<blocks, kThreads, shared, stream>>>(a);
        });
    });
}

namespace {

// Bytes of `rows` rows of `cols` values when they are whole 16-byte chunks that fit a tile with the word staged_words
// reads past them, else 0.
int64_t tile_bytes(Type type, int cols, int rows) {
    const int64_t bytes = q8_row_bytes(type, cols) * rows;
    return bytes % 16 == 0 && bytes + 4 <= kTileBytes ? bytes : 0;
}

// The routed formats of the fused launches: Qwen4-35B-A3B UD-Q6_K_XL's and its draft layer's, and the IQ formats of
// the GSQ-RCO IQ3_XXS file's experts, which stage their grids in shared memory as the window kernels do.
template <Type T>
inline constexpr bool kMoeRouted = T == Type::Q6_K || T == Type::Q8_0 || T == Type::IQ1_M || T == Type::IQ2_XXS ||
                                   T == Type::IQ2_XS || T == Type::IQ2_S || T == Type::IQ3_XXS || T == Type::IQ3_S;

bool moe_routed(Type t) {
    bool routed = false;
    with_q8_type(t, [&]<Type T>() { routed = kMoeRouted<T>; });
    return routed;
}

// f.template operator()<C, TR>() for the window's columns and the routed format.
template <class F>
void with_moe(int window, Type routed, F&& f) {
    if (!moe_routed(routed))
        throw Error("The fused expert launches do not take " +
                    std::string(type_info(static_cast<uint32_t>(routed))->name) +
                    " experts; this is a bug in the engine.");
    with_moe_columns(window, [&]<int C>() {
        with_q8_type(routed, [&]<Type T>() {
            if constexpr (kMoeRouted<T>)
                f.template operator()<C, T>();
        });
    });
}

// The fused launches' grid bytes (kMoeGridBytes) and warp buffer bytes (kMoeTileBytes) for routed format t.
size_t moe_grid_bytes(Type t) {
    size_t bytes = 0;
    with_q8_type(t, [&]<Type T>() { bytes = kMoeGridBytes<T>; });
    return bytes;
}
size_t moe_tile_bytes(Type t) {
    size_t bytes = 0;
    with_q8_type(t, [&]<Type T>() { bytes = kMoeTileBytes<T>; });
    return bytes;
}

// The IQ formats' launches take Qwen4-35B-A3B's sizes (constants in the kernels, kQwen4): their buffers
// (kMoeIqTileBytes) hold a tile of a gate and an up row or of 8 down rows, and a step of the shared rows.
bool moe_iq_sizes(Type gate_up, Type down, int n_embd, int n_ff, int n_ff_shared, int k) {
    const auto iq = [](Type t) { return moe_tile_bytes(t) == kMoeIqTileBytes; };
    return (!iq(gate_up) && !iq(down)) || (n_embd == 2048 && n_ff == 512 && n_ff_shared == 512 && k == 8);
}

// moe_down's dynamic shared memory: the routed format's grid, the warps' tiles, the activations, the products the rows
// keep (first the shared expert's h quantized), within what a block may take besides its tables.
constexpr size_t kMoeDownMaxShared = 163 * 1024 - sizeof(MoeTables);
size_t moe_down_shared_bytes(Type routed, int k, int cols, int shared_cols, int window) {
    const size_t acts = sizeof(Act) * window * (k * (cols / 32) + shared_cols / 32);
    const size_t kept = sizeof(float) * kMoeDownWarps * kMoeDownRows * (window * k + window);
    return moe_grid_bytes(routed) + kMoeDownWarps * moe_tile_bytes(routed) + acts +
           std::max(kept, sizeof(BlockQ8) * window * static_cast<size_t>(shared_cols / 32));
}

// moe_down_wide_kernel's rows a block: the rows split evenly over the SMs, in whole tiles.
int moe_down_block_rows(int rows) {
    const int sms = resident_blocks(1);
    return (rows + kMoeDownRows * sms - 1) / (kMoeDownRows * sms) * kMoeDownRows;
}

// moe_down_wide_kernel's warp buffer (chunks): its largest tile, then the chunk staged_words reads past it.
int moe_down_tile(Type routed, Type shared, int cols, int shared_cols) {
    const uint64_t bytes =
        std::max(tile_bytes(routed, cols, kMoeDownRows), tile_bytes(shared, shared_cols, kMoeDownRows));
    return static_cast<int>(bytes / 16) + 1;
}

// moe_down_wide_kernel's dynamic shared memory, as moe_down_shared_bytes counts it.
size_t moe_down_wide_bytes(int tile, int k, int rows, int cols, int shared_cols, int window) {
    const size_t acts = sizeof(Act) * window * (k * (cols / 32) + shared_cols / 32);
    const size_t kept = sizeof(float) * moe_down_block_rows(rows) * (window * k + window);
    return size_t{kMoeDownWarps} * 16 * tile + acts +
           std::max(kept, sizeof(BlockQ8) * window * static_cast<size_t>(shared_cols / 32));
}

}  // namespace

bool moe_down_supports(Type routed, Type shared, int rows, int cols, int shared_cols, int k, int window) {
    return (routed == Type::IQ4_NL || routed == Type::Q2_0) && shared == Type::IQ4_NL && rows % kMoeDownRows == 0 &&
           cols % 32 == 0 && cols / 32 <= 20 && shared_cols % 32 == 0 && shared_cols / 32 <= 20 && k >= 1 &&
           window >= 1 && window <= kMaxColumns && k * window <= kMoeMaxSlots &&
           tile_bytes(routed, cols, kMoeDownRows) > 0 && tile_bytes(shared, shared_cols, kMoeDownRows) > 0 &&
           moe_down_wide_bytes(moe_down_tile(routed, shared, cols, shared_cols), k, rows, cols, shared_cols, window) <=
               kMoeDownMaxShared;
}

bool moe_fused_supports(Type routed_gate_up, Type routed_down, Type shared_gate_up, Type shared_down, int n_embd,
                        int n_ff, int n_ff_shared, int k) {
    return moe_routed(routed_gate_up) && moe_routed(routed_down) && shared_gate_up == Type::Q8_0 &&
           shared_down == Type::Q8_0 && n_embd % 32 == 0 && n_embd / 32 <= 2 * kWarp && n_ff % 32 == 0 &&
           n_ff / 32 <= 16 && n_ff_shared % 32 == 0 && n_ff_shared / 32 <= 16 && n_embd % kMoeDownRows == 0 && k >= 1 &&
           k * kMaxColumns <= kMoeMaxSlots && tile_bytes(routed_gate_up, n_embd, 2) > 0 &&
           tile_bytes(shared_gate_up, n_embd, 2) > 0 && tile_bytes(routed_down, n_ff, kMoeDownRows) > 0 &&
           tile_bytes(shared_down, n_ff_shared, kMoeDownRows) > 0 &&
           moe_iq_sizes(routed_gate_up, routed_down, n_embd, n_ff, n_ff_shared, k) &&
           moe_down_shared_bytes(routed_down, k, n_ff, n_ff_shared, kMaxColumns) <= kMoeDownMaxShared;
}

void moe_gate_up(Type routed, const uint8_t* const* gate, const uint8_t* const* up, const uint8_t* columns,
                 const int8_t* rank, const int32_t* count, int slots, int k, int rows, const uint8_t* shared_gate,
                 const uint8_t* shared_up, int shared_rows, int cols, const BlockQ8* x, float* h, float* shared_h,
                 int window, cudaStream_t stream) {
    const MoeGateUpArgs a{gate,
                          up,
                          columns,
                          rank,
                          count,
                          shared_gate,
                          shared_up,
                          slots,
                          k,
                          rows,
                          shared_rows,
                          cols / 32,
                          window,
                          static_cast<int>(q8_row_bytes(routed, cols)),
                          static_cast<int>(q8_row_bytes(Type::Q8_0, cols)),
                          x,
                          h,
                          shared_h};
    const int items = slots * rows + shared_rows;  // at most: the unique experts are counted on the GPU
    // kernel with `threads` a block, `per_sm` blocks an SM, a warp buffer of `tile` bytes
    const auto launch = [&](auto kernel, int threads, int per_sm, int tile) {
        const size_t bytes =
            moe_grid_bytes(routed) + static_cast<size_t>(threads / kWarp) * tile + sizeof(Act) * window * (cols / 32);
        allow_shared(kernel, bytes, sizeof(MoeTables));
        kernel<<<std::min(blocks_for(items, threads / kWarp), resident_blocks(per_sm)), threads, bytes, stream>>>(a);
    };
    if (routed == Type::Q6_K && cols == 2048 && rows == 512 && shared_rows == 512 && k == 8)
        with_moe_columns(window,
                         [&]<int C>() { launch(moe_gate_up_kernel<C, Type::Q6_K, true>, kThreads, 2, kTileBytes); });
    else
        with_moe(window, routed, [&]<int C, Type TR>() {
            if constexpr (kMoeIq<TR>)  // at Qwen4-35B-A3B's sizes only (moe_iq_sizes)
                launch(moe_gate_up_kernel<C, TR, true>, kMoeGateUpThreads<TR, C>, 1, kMoeIqTileBytes);
            else
                launch(moe_gate_up_kernel<C, TR>, kThreads, 2, kTileBytes);
        });
}

void moe_down(Type routed, const uint8_t* const* down, const uint8_t* columns, const int8_t* rank, const int32_t* count,
              int slots, int k, Type shared_type, const uint8_t* shared_down, int rows, int cols, int shared_cols,
              const BlockQ8* q8_h, const float* shared_h, const float* weights, const float* shared_gate, float* out,
              int window, cudaStream_t stream) {
    MoeDownArgs a{down,
                  columns,
                  rank,
                  count,
                  shared_down,
                  slots,
                  k,
                  rows,
                  cols / 32,
                  shared_cols / 32,
                  window,
                  static_cast<int>(q8_row_bytes(routed, cols)),
                  static_cast<int>(q8_row_bytes(shared_type, shared_cols)),
                  q8_h,
                  shared_h,
                  weights,
                  shared_gate,
                  out};
    if (routed == Type::IQ4_NL || routed == Type::Q2_0) {
        a.tile = moe_down_tile(routed, shared_type, cols, shared_cols);
        a.block_rows = moe_down_block_rows(rows);
        const size_t bytes = moe_down_wide_bytes(a.tile, k, rows, cols, shared_cols, window);
        with_moe_columns(window, [&]<int C>() {
            const auto launch = [&](auto kernel) {
                allow_shared(kernel, bytes, sizeof(MoeTables));
                kernel<<<blocks_for(rows, a.block_rows), kMoeDownWarps * kWarp, bytes, stream>>>(a);
            };
            if (routed == Type::IQ4_NL)
                launch(moe_down_wide_kernel<C, Type::IQ4_NL>);
            else
                launch(moe_down_wide_kernel<C, Type::Q2_0>);
        });
        return;
    }
    const size_t bytes = moe_down_shared_bytes(routed, k, cols, shared_cols, window);
    const auto launch = [&](auto kernel) {
        allow_shared(kernel, bytes, sizeof(MoeTables));
        kernel<<<blocks_for(rows, kMoeDownWarps * kMoeDownRows), kMoeDownWarps * kWarp, bytes, stream>>>(a);
    };
    if (routed == Type::Q6_K && shared_type == Type::Q8_0 && rows == 2048 && cols == 512 && shared_cols == 512 &&
        k == 8 && window >= 1 && window <= 8) {
        // Rounding up the width would change the offsets in shared memory.
        static void (*const exact[])(MoeDownArgs) = {
            moe_down_kernel<1, Type::Q6_K, true>, moe_down_kernel<2, Type::Q6_K, true>,
            moe_down_kernel<3, Type::Q6_K, true>, moe_down_kernel<4, Type::Q6_K, true>,
            moe_down_kernel<5, Type::Q6_K, true>, moe_down_kernel<6, Type::Q6_K, true>,
            moe_down_kernel<7, Type::Q6_K, true>, moe_down_kernel<8, Type::Q6_K, true>};
        launch(exact[window - 1]);
    } else
        with_moe(window, routed, [&]<int C, Type TR>() {
            if constexpr (kMoeIq<TR>)  // at Qwen4-35B-A3B's sizes only (moe_iq_sizes)
                launch(moe_down_kernel<C, TR, true>);
            else
                launch(moe_down_kernel<C, TR>);
        });
}

namespace {

constexpr int kPlanarUnits = 64;  // q6k_planar_supports: rows of 2,048 values, units l and l + 32 on lane l

// One warp per row: lane l loads units l and l + 32 (three vector loads and d each) before any arithmetic, then sums
// them as dot_unit<Q6_K> does (each 16-value half's exact sum of (q - 32) * a, times its scale), canonical order.
__global__ void __launch_bounds__(kThreads)
    gemv_q6k_planar_kernel(const uint8_t* __restrict__ w, int rows, int count, const BlockQ8* __restrict__ x,
                           float* __restrict__ y, int columns) {
    constexpr int U = kPlanarUnits, kPerLane = U / kWarp;
    const int lane = threadIdx.x % kWarp, row = blockIdx.x * (kThreads / kWarp) + threadIdx.x / kWarp;
    if (row >= count)
        return;
    const int64_t units = int64_t{rows} * U;
    const uint4* lo = reinterpret_cast<const uint4*>(w) + row * U;
    const uint2* hi = reinterpret_cast<const uint2*>(w + units * 16) + row * U;
    const uint16_t* sc = reinterpret_cast<const uint16_t*>(w + units * 24) + row * U;
    const uint16_t* d = reinterpret_cast<const uint16_t*>(w + units * 26) + row * (U / 8);
    uint4 low[kPerLane];
    uint2 high[kPerLane];
    uint16_t scales[kPerLane], ds[kPerLane];
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
        const int u = lane + kWarp * i;
        low[i] = __ldg(lo + u), high[i] = __ldg(hi + u), scales[i] = __ldg(sc + u), ds[i] = __ldg(d + u / 8);
    }
    for (int col = 0; col < columns; ++col, x += U, y += count) {  // the row's weights read once for every column
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < kPerLane; ++i) {
            const BlockQ8& b = x[lane + kWarp * i];
            int q[8], sum[2];
#pragma unroll
            for (int k = 0; k < 8; ++k)
                q[k] = reinterpret_cast<const int*>(b.q)[k];
#pragma unroll
            for (int h = 0; h < 2; ++h)  // the (q - 32) offset: -32 times the half's activation sum
                sum[h] = -32 * __dp4a(q[4 * h], 0x01010101,
                                      __dp4a(q[4 * h + 1], 0x01010101,
                                             __dp4a(q[4 * h + 2], 0x01010101, __dp4a(q[4 * h + 3], 0x01010101, 0))));
            const uint32_t lw[4] = {low[i].x, low[i].y, low[i].z, low[i].w}, hw[2] = {high[i].x, high[i].y};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t l4 = (j % 2 == 0 ? lw[j / 2] : lw[j / 2] >> 4) & 0x0f0f0f0fu;
                const uint32_t h2 = (hw[j / 4] >> 2 * (j % 4) & 0x03030303u) << 4;
                sum[j / 4] = __dp4a(static_cast<int>(l4 | h2), q[j], sum[j / 4]);
            }
            const int total =
                static_cast<int8_t>(scales[i] & 0xff) * sum[0] + static_cast<int8_t>(scales[i] >> 8) * sum[1];
            acc +=
                __half2float(__ushort_as_half(ds[i])) * __half2float(__ushort_as_half(b.d)) * static_cast<float>(total);
        }
        acc = warp_sum(acc);
        if (lane == 0)
            y[row] = acc;
    }
}

// gemv_q6k_planar_kernel for rows of 80 units, two a warp: lane l loads units l, l + 32 and l + 64 of each and sums
// them in that order, each activation block read once for both rows (one row a warp: 1.29 against gemv_q8's 1.10 ms at
// 4 columns on 81,920 rows; the weights unpacked once for every column: 1.18).
__global__ void __launch_bounds__(kThreads)
    gemv_q6k_planar_wide_kernel(const uint8_t* __restrict__ w, int rows, int count, const BlockQ8* __restrict__ x,
                                float* __restrict__ y, int columns) {
    constexpr int U = 80, R = 2, kPerLane = 3;
    const int lane = threadIdx.x % kWarp, first = (blockIdx.x * (kThreads / kWarp) + threadIdx.x / kWarp) * R;
    if (first >= count)
        return;
    const int64_t units = int64_t{rows} * U;
    uint4 low[R][kPerLane];
    uint2 high[R][kPerLane];
    uint16_t scales[R][kPerLane], ds[R][kPerLane];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = min(first + r, count - 1);  // past count: the last row again, not stored
        const uint4* lo = reinterpret_cast<const uint4*>(w) + row * U;
        const uint2* hi = reinterpret_cast<const uint2*>(w + units * 16) + row * U;
        const uint16_t* sc = reinterpret_cast<const uint16_t*>(w + units * 24) + row * U;
        const uint16_t* d = reinterpret_cast<const uint16_t*>(w + units * 26) + row * (U / 8);
#pragma unroll
        for (int i = 0; i < kPerLane; ++i) {
            const int u = lane + kWarp * i;
            if (u >= U)
                break;
            low[r][i] = __ldg(lo + u), high[r][i] = __ldg(hi + u), scales[r][i] = __ldg(sc + u);
            ds[r][i] = __ldg(d + u / 8);
        }
    }
    for (int col = 0; col < columns; ++col, x += U, y += count) {  // the rows' weights read once for every column
        float acc[R] = {};
#pragma unroll
        for (int i = 0; i < kPerLane; ++i) {
            if (lane + kWarp * i >= U)
                break;
            const BlockQ8& b = x[lane + kWarp * i];
            int q[8], offset[2];
#pragma unroll
            for (int k = 0; k < 8; ++k)
                q[k] = reinterpret_cast<const int*>(b.q)[k];
#pragma unroll
            for (int h = 0; h < 2; ++h) {  // the (q - 32) offset: -32 times the half's activation sum
                const int half = __dp4a(q[4 * h + 2], 0x01010101, __dp4a(q[4 * h + 3], 0x01010101, 0));
                offset[h] = -32 * __dp4a(q[4 * h], 0x01010101, __dp4a(q[4 * h + 1], 0x01010101, half));
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                int sum[2] = {offset[0], offset[1]};
                const uint32_t lw[4] = {low[r][i].x, low[r][i].y, low[r][i].z, low[r][i].w},
                               hw[2] = {high[r][i].x, high[r][i].y};
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t l4 = (j % 2 == 0 ? lw[j / 2] : lw[j / 2] >> 4) & 0x0f0f0f0fu;
                    const uint32_t h2 = (hw[j / 4] >> 2 * (j % 4) & 0x03030303u) << 4;
                    sum[j / 4] = __dp4a(static_cast<int>(l4 | h2), q[j], sum[j / 4]);
                }
                const int total =
                    static_cast<int8_t>(scales[r][i] & 0xff) * sum[0] + static_cast<int8_t>(scales[r][i] >> 8) * sum[1];
                acc[r] += __half2float(__ushort_as_half(ds[r][i])) * __half2float(__ushort_as_half(b.d)) *
                          static_cast<float>(total);
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float sum = warp_sum(acc[r]);
            if (lane == 0 && first + r < count)
                y[first + r] = sum;
        }
    }
}

}  // namespace

bool q6k_planar_supports(int cols, int columns) {
    // 2,560-value rows at 8 columns: 1.50 against gemv_q8's 1.48 ms on 81,920 rows (1 to 7 columns faster)
    return cols == kPlanarUnits * 32 || (cols == 2560 && columns < 8);
}

void q6k_planar(const uint8_t* q6k_row, int cols, int row, int rows, uint8_t* out) {
    const int units = cols / 32;
    const uint64_t all = static_cast<uint64_t>(rows) * static_cast<uint64_t>(units), at = static_cast<uint64_t>(row);
    uint8_t* lo = out + at * units * 16;
    uint8_t* hi = out + all * 16 + at * units * 8;
    uint8_t* sc = out + all * 24 + at * units * 2;
    uint8_t* d = out + all * 26 + at * (units / 8) * 2;
    for (int blk = 0; blk < cols / 256; ++blk) {
        const uint8_t* b = q6k_row + blk * 210;  // ql[128], qh[64], scales[16], d
        d[2 * blk] = b[208], d[2 * blk + 1] = b[209];
        for (int s = 0; s < 8; ++s) {  // values 32s .. 32s + 31 of the block: half n, quarter k
            const int n = s / 4, k = s % 4, u = blk * 8 + s;
            uint8_t low4[32], high2[32];
            for (int l = 0; l < 32; ++l) {
                low4[l] = (b[64 * n + 32 * (k % 2) + l] >> 4 * (k / 2)) & 0xf;
                high2[l] = (b[128 + 32 * n + l] >> 2 * k) & 3;
            }
            for (int m = 0; m < 4; ++m)
                for (int i = 0; i < 4; ++i)
                    lo[16 * u + 4 * m + i] = static_cast<uint8_t>(low4[8 * m + i] | low4[8 * m + 4 + i] << 4);
            for (int h = 0; h < 2; ++h)
                for (int i = 0; i < 4; ++i)
                    hi[8 * u + 4 * h + i] =
                        static_cast<uint8_t>(high2[16 * h + i] | high2[16 * h + 4 + i] << 2 |
                                             high2[16 * h + 8 + i] << 4 | high2[16 * h + 12 + i] << 6);
            sc[2 * u] = b[192 + 8 * n + 2 * k], sc[2 * u + 1] = b[192 + 8 * n + 2 * k + 1];
        }
    }
}

void gemv_q6k_planar(const uint8_t* w, int rows, int count, int cols, const BlockQ8* x, float* y, cudaStream_t stream,
                     int columns) {
    if (!q6k_planar_supports(cols) || count > rows || columns < 1 || columns > 8)
        throw Error(
            "gemv_q6k_planar takes rows of 2,048 or 2,560 values and 1 to 8 columns; this is a bug in the "
            "engine.");
    if (cols == 2560)
        gemv_q6k_planar_wide_kernel<<<blocks_for(count, kThreads / kWarp * 2), kThreads, 0, stream>>>(w, rows, count, x,
                                                                                                      y, columns);
    else
        gemv_q6k_planar_kernel<<<blocks_for(count, kThreads / kWarp), kThreads, 0, stream>>>(w, rows, count, x, y,
                                                                                             columns);
}

}  // namespace torch::kernels

#include <algorithm>

#include "core/cuda_check.h"
#include "core/error.h"
#include "formats/codebooks.h"
#include "kernels/common.cuh"
#include "kernels/gemm/gemm.h"
#include "kernels/gemv/q8.cuh"

namespace torch::kernels {
namespace {

constexpr int kStages = 2;  // each warp's private ring of activation stages
// An item's raw rows are staged 32 units at a time (two stages) through the same shared memory as the rings; the
// widest run is Q8_0's 32 blocks of 34 bytes.
constexpr int kRawMax = 32 * 34, kRawPitchMax = (kRawMax + 15 + 15) / 16 * 16 + 16;
// A warp's unit of one octet: 32 columns x 32 int8, their scales (F32) and their sums (int16).
constexpr int kWarpStage = 32 * 32 + 32 * 4 + 32 * 2;
// The tree's nodes [lane set][16 rows][pass columns], rows 6 floats more apart than a pass is wide: the warps' pair
// stores and the cross-set reads (16 rows of 2 columns a warp) then hit nearly distinct banks (at the pass width: 8-
// and 16-way conflicts).
__host__ __device__ constexpr int node_pitch(int threads) {
    return 32 * (threads / 256) + 6;
}
// The ring of a block of 512 threads (8 lane sets x 2 column halves, 64-column passes, one block an SM).
constexpr int kRing = std::max({16 * kStages * kWarpStage, 2 * 16 * kRawPitchMax, 8 * 16 * node_pitch(512) * 4});

// The 16 IQ4_NL levels as four words of int8 bytes, and the levels of the 4 nibbles held in bytes 0-3 of x (each below
// 16), in byte order (gemv's dot_q8.cuh does the same per 8 nibbles).
__host__ __device__ constexpr uint32_t iq4_word(int w) {
    uint32_t word = 0;
    for (int i = 0; i < 4; ++i)
        word |= static_cast<uint32_t>(static_cast<uint8_t>(kIq4nlValues[4 * w + i])) << 8 * i;
    return word;
}
__device__ __forceinline__ uint32_t iq4_plain(uint32_t x) {
    const uint32_t v = __byte_perm(x | x >> 4, 0, 0x0020);  // nibbles 0-3 into bytes 0 and 1
    const uint32_t index = v & 0x77777777u;
    const uint32_t pick = (v >> 1 & 0x44444444u) | 0x32103210u;
    return __byte_perm(__byte_perm(iq4_word(0), iq4_word(1), index), __byte_perm(iq4_word(2), iq4_word(3), index),
                       pick);
}

// Scale j (0-7) and its minimum from the 12 packed 6-bit values of Q4_K and Q5_K (as formats/dequant.h).
__device__ __forceinline__ void k_scale_min(const uint8_t* q, int j, int& scale, int& min) {
    if (j < 4) {
        scale = q[j] & 63;
        min = q[j + 4] & 63;
    } else {
        scale = (q[j + 4] & 0xf) | (q[j - 4] >> 6) << 4;
        min = (q[j + 4] >> 4) | (q[j] >> 6) << 4;
    }
}

__device__ __forceinline__ void mma16(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a0), "r"(a1), "r"(b), "r"(0));
}
__device__ __forceinline__ void mma32(int (&d)[4], uint4 a, uint2 b) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y), "r"(0));
}
__device__ __forceinline__ void copy16(void* shared, const void* global) {
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(static_cast<unsigned>(__cvta_generic_to_shared(shared))),
        "l"(global));
}
// copy16 when `copy`, as one predicated instruction: no branch splits the code around it
__device__ __forceinline__ void copy16_if(void* shared, const void* global, bool copy) {
    asm volatile("{ .reg .pred p; setp.ne.b32 p, %2, 0; @p cp.async.cg.shared.global [%0], [%1], 16; }" ::"r"(
                     static_cast<unsigned>(__cvta_generic_to_shared(shared))),
                 "l"(global), "r"(static_cast<int>(copy)));
}
__device__ __forceinline__ void copy_commit() {
    asm volatile("cp.async.commit_group;");
}
template <int kPending>
__device__ __forceinline__ void copy_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(kPending));
}

// Four six-bit values in separate bytes, from a two-byte-aligned block.
__device__ __forceinline__ uint32_t q6k_unsigned(const uint8_t* b, int s, int j) {
    const int n = s / 4, k = s % 4;
    const uint32_t low = load_u32_a2(b + 64 * n + 32 * (k % 2) + 4 * j) >> 4 * (k / 2) & 0x0f0f0f0fu;
    const uint32_t high = (load_u32_a2(b + 128 + 32 * n + 4 * j) >> 2 * k & 0x03030303u) << 4;
    return low | high;
}

// Word j (values 4j..4j+3) of sub-block s of the Q6_K block at b (2-byte aligned), as q - 32 in int8 bytes: the
// formula's -32 * sum16 folds into the exact sum.
__device__ __forceinline__ uint32_t q6k_word(const uint8_t* b, int s, int j) {
    const uint32_t x = q6k_unsigned(b, s, j) ^ 0x20202020u;  // q - 32 where q >= 32; q + 32 where q < 32
    return x | (x & 0x20202020u) * 6;                        // ... then bits 6 and 7 set: q - 32 as int8
}

// Per format: units and bytes of a block; whether each 16-value half has a sum of its own (Q6_K) and whether the
// formula reads the activations' sums (Q4_K, Q5_K); `words` gives a row's words t and 4 + t of sub-unit s in plain
// value order (2-byte-aligned loads: decode runs once per item); `record` packs rows g (ba) and g + 8 (bb)'s scales of
// sub-unit s into 16 bytes; `value` is gemv_q8's per-unit formula (dot_q8.cuh) for row i (0: g, 1: g + 8) of the
// record, from the unit's integer sum(s), the column's scale and its activation sum, written as the one-column kernel
// writes it so the same compiler contraction applies.
template <Type T>
struct Fmt;

template <>
struct Fmt<Type::Q6_K> {
    static constexpr int kUnits = 8, kBytes = 210;
    static constexpr bool kHalves = true, kSums = false;
    __device__ static void words(const uint8_t* b, int s, int t, uint32_t& w0, uint32_t& w1) {
        w0 = q6k_word(b, s, t), w1 = q6k_word(b, s, 4 + t);
    }
    __device__ static uint4 record(const uint8_t* ba, const uint8_t* bb, int s) {
        const uint32_t sa = load_u16(ba + 192 + 8 * (s / 4) + 2 * (s % 4));
        const uint32_t sb = load_u16(bb + 192 + 8 * (s / 4) + 2 * (s % 4));
        return make_uint4(load_u16(ba + 208), load_u16(bb + 208), sa | sb << 16, 0);
    }
    __device__ static float value(const uint4& r, int i, int h0, int h1, float dx, int) {
        const uint32_t sc = r.z >> 16 * i;
        const float d = f16_to_f32(static_cast<uint16_t>(i == 0 ? r.x : r.y));
        return d * dx *
               static_cast<float>(static_cast<int8_t>(sc & 0xff) * h0 + static_cast<int8_t>(sc >> 8 & 0xff) * h1);
    }
};

template <Type T>
struct FmtK {  // Q4_K and Q5_K: d, dmin @0; 12 packed 6-bit scales and minima @4; Q5_K's high bits @16, nibbles @48
    static constexpr int kUnits = 8, kBytes = T == Type::Q4_K ? 144 : 176;
    static constexpr bool kHalves = false, kSums = true;
    __device__ static uint32_t word(const uint8_t* b, int s, int j) {
        const uint32_t low =
            load_u32_a2(b + (T == Type::Q4_K ? 16 : 48) + 32 * (s / 2) + 4 * j) >> 4 * (s % 2) & 0x0f0f0f0fu;
        if constexpr (T == Type::Q4_K)
            return low;
        else
            return low | (load_u32_a2(b + 16 + 4 * j) >> s & 0x01010101u) << 4;
    }
    __device__ static void words(const uint8_t* b, int s, int t, uint32_t& w0, uint32_t& w1) {
        w0 = word(b, s, t), w1 = word(b, s, 4 + t);
    }
    __device__ static uint4 record(const uint8_t* ba, const uint8_t* bb, int s) {
        int sa, ma, sb, mb;
        k_scale_min(ba + 4, s, sa, ma);
        k_scale_min(bb + 4, s, sb, mb);
        return make_uint4(load_u16(ba) | load_u16(ba + 2) << 16, load_u16(bb) | load_u16(bb + 2) << 16,
                          static_cast<uint32_t>(sa | ma << 8 | sb << 16 | mb << 24), 0);
    }
    __device__ static float value(const uint4& r, int i, int sum, int, float dx, int xsum) {
        const uint32_t dd = i == 0 ? r.x : r.y, sm = r.z >> 16 * i;
        const float d = f16_to_f32(static_cast<uint16_t>(dd & 0xffff)),
                    dmin = f16_to_f32(static_cast<uint16_t>(dd >> 16));
        const int scale = static_cast<int>(sm & 0xff), min = static_cast<int>(sm >> 8 & 0xff);
        return dx * (d * static_cast<float>(sum * scale) - dmin * static_cast<float>(xsum * min));
    }
};
template <>
struct Fmt<Type::Q4_K> : FmtK<Type::Q4_K> {};
template <>
struct Fmt<Type::Q5_K> : FmtK<Type::Q5_K> {};

template <>
struct Fmt<Type::IQ4_XS> {  // d @0, high scale bits @2, low scale nibbles @4, nibbles @8: byte i of sub-unit s holds
                            // values i (low nibble) and 16 + i (high)
    static constexpr int kUnits = 8, kBytes = 136;
    static constexpr bool kHalves = false, kSums = false;
    __device__ static void words(const uint8_t* b, int s, int t, uint32_t& w0, uint32_t& w1) {
        const uint32_t v = load_u32_a2(b + 8 + 16 * s + 4 * t);
        w0 = iq4_plain(v & 0x0f0f0f0fu), w1 = iq4_plain(v >> 4 & 0x0f0f0f0fu);
    }
    __device__ static int scale(const uint8_t* b, int s) {
        return static_cast<int>((b[4 + s / 2] >> 4 * (s % 2) & 0xf) | (load_u16(b + 2) >> 2 * s & 3) << 4);
    }
    __device__ static uint4 record(const uint8_t* ba, const uint8_t* bb, int s) {
        return make_uint4(load_u16(ba), load_u16(bb), static_cast<uint32_t>(scale(ba, s) | scale(bb, s) << 16), 0);
    }
    __device__ static float value(const uint4& r, int i, int sum, int, float dx, int) {
        const float d = f16_to_f32(static_cast<uint16_t>(i == 0 ? r.x : r.y));
        return d * dx * static_cast<float>(sum * (static_cast<int>(r.z >> 16 * i & 0xffff) - 32));
    }
};

template <>
struct Fmt<Type::IQ4_NL> {  // 32 values in 18 bytes: d @0, nibbles @2 as IQ4_XS's sub-units
    static constexpr int kUnits = 1, kBytes = 18;
    static constexpr bool kHalves = false, kSums = false;
    __device__ static void words(const uint8_t* b, int, int t, uint32_t& w0, uint32_t& w1) {
        const uint32_t v = load_u32_a2(b + 2 + 4 * t);
        w0 = iq4_plain(v & 0x0f0f0f0fu), w1 = iq4_plain(v >> 4 & 0x0f0f0f0fu);
    }
    __device__ static uint4 record(const uint8_t* ba, const uint8_t* bb, int) {
        return make_uint4(load_u16(ba), load_u16(bb), 0, 0);
    }
    __device__ static float value(const uint4& r, int i, int sum, int, float dx, int) {
        return f16_to_f32(static_cast<uint16_t>(i == 0 ? r.x : r.y)) * dx * static_cast<float>(sum);
    }
};

template <>
struct Fmt<Type::Q8_0> {  // 32 values in 34 bytes: d @0, int8 @2
    static constexpr int kUnits = 1, kBytes = 34;
    static constexpr bool kHalves = false, kSums = false;
    __device__ static void words(const uint8_t* b, int, int t, uint32_t& w0, uint32_t& w1) {
        w0 = load_u32_a2(b + 2 + 4 * t), w1 = load_u32_a2(b + 18 + 4 * t);
    }
    __device__ static uint4 record(const uint8_t* ba, const uint8_t* bb, int) {
        return make_uint4(load_u16(ba), load_u16(bb), 0, 0);
    }
    __device__ static float value(const uint4& r, int i, int sum, int, float dx, int) {
        return f16_to_f32(static_cast<uint16_t>(i == 0 ? r.x : r.y)) * dx * static_cast<float>(sum);
    }
};

// The IQ grids (formats/codebooks.h), copied by upload_gemm_tables(); decode reads them once per item.
__device__ __align__(16) uint64_t g_grid2s[1024];
__device__ __align__(16) uint32_t g_grid3xxs[256];
__device__ __align__(16) uint32_t g_grid3s[512];
__device__ __align__(16) uint64_t g_grid2xxs[256];
__device__ __align__(16) uint64_t g_grid2xs[512];
__device__ __align__(16) uint32_t g_grid1m[2048];  // iq1m_grid(): values as byte_perm selectors

// Four grid bytes g, negated where bits 0-3 of `signs` are set, as int8 bytes (gemv's set_signed).
__device__ __forceinline__ uint32_t signed_word(uint32_t g, uint32_t signs) {
    uint32_t m = 0;
    asm("prmt.b32 %0, %1, 0, 0xba98;" : "=r"(m) : "r"((signs & 0xf) * 0x10204080u));
    return (g ^ m) + (m & 0x01010101u);
}

template <>
struct Fmt<Type::IQ2_S> {  // d @0, qs[32] @2, signs[32] @34, qh[8] @66, scales[8] @74: group j of sub-unit s is grid
                           // entry qs[4s + j] with 2 high bits from qh[s], signs[4s + j]; scales per 16 values
    static constexpr int kUnits = 8, kBytes = 82;
    static constexpr bool kHalves = true, kSums = false;
    __device__ static uint32_t word(const uint8_t* b, int s, int w) {  // w = 0..7: values 4w..4w+3
        const int j = w / 2;
        const uint32_t qs = b[2 + 4 * s + j], qh = b[66 + s], signs = b[34 + 4 * s + j];
        const uint2 entry = reinterpret_cast<const uint2*>(g_grid2s)[qs | (qh << (8 - 2 * j) & 0x300)];
        return signed_word(w % 2 == 0 ? entry.x : entry.y, w % 2 == 0 ? signs : signs >> 4);
    }
    __device__ static void words(const uint8_t* b, int s, int t, uint32_t& w0, uint32_t& w1) {
        w0 = word(b, s, t), w1 = word(b, s, 4 + t);
    }
    __device__ static uint4 record(const uint8_t* ba, const uint8_t* bb, int s) {
        return make_uint4(load_u16(ba), load_u16(bb), ba[74 + s] | static_cast<uint32_t>(bb[74 + s]) << 16, 0);
    }
    __device__ static float value(const uint4& r, int i, int h0, int h1, float dx, int) {
        const uint32_t sc = r.z >> 16 * i;
        const int total = (2 * static_cast<int>(sc & 0xf) + 1) * h0 + (2 * static_cast<int>(sc >> 4 & 0xf) + 1) * h1;
        return f16_to_f32(static_cast<uint16_t>(i == 0 ? r.x : r.y)) * dx * (0.125f * static_cast<float>(total));
    }
};

template <>
struct Fmt<Type::IQ2_XS> : Fmt<Type::IQ2_S> {  // d @0, qs[32] (u16) @2: per group a 9-bit grid index and a 7-bit sign
                                               // index; scales[8] @66 as IQ2_S's
    static constexpr int kBytes = 74;
    __device__ static uint32_t word(const uint8_t* b, int s, int w) {
        const uint32_t q = load_u16(b + 2 + 8 * s + 2 * (w / 2)), signs7 = q >> 9;
        const uint32_t signs = signs7 | (__popc(signs7) & 1u) << 7;
        const uint2 entry = reinterpret_cast<const uint2*>(g_grid2xs)[q & 511];
        return signed_word(w % 2 == 0 ? entry.x : entry.y, w % 2 == 0 ? signs : signs >> 4);
    }
    __device__ static void words(const uint8_t* b, int s, int t, uint32_t& w0, uint32_t& w1) {
        w0 = word(b, s, t), w1 = word(b, s, 4 + t);
    }
    __device__ static uint4 record(const uint8_t* ba, const uint8_t* bb, int s) {
        return make_uint4(load_u16(ba), load_u16(bb), ba[66 + s] | static_cast<uint32_t>(bb[66 + s]) << 16, 0);
    }
};

template <>
struct Fmt<Type::IQ1_M> : Fmt<Type::IQ2_S> {  // qs[32] @0, qh[16] @32, scale words @48 (dot_q8.cuh): eight times a
                                              // value is an int8 level; the record holds IQ2_S's scale nibbles
    static constexpr int kBytes = 56;
    __device__ static uint32_t word(const uint8_t* b, int s, int w) {
        const int j = w / 2;
        const uint32_t h = b[32 + 2 * s + j / 2] >> 4 * (j % 2), entry = g_grid1m[b[4 * s + j] | (h & 7) << 8];
        return __byte_perm(h & 8 ? 0x0007fff7u : 0x000901f9u, 0, w % 2 == 0 ? entry : entry >> 16);
    }
    __device__ static void words(const uint8_t* b, int s, int t, uint32_t& w0, uint32_t& w1) {
        w0 = word(b, s, t), w1 = word(b, s, 4 + t);
    }
    __device__ static uint32_t d_bits(const uint8_t* b) {  // the F16 scale: the scale words' top nibbles
        return load_u16(b + 48) >> 12 | (load_u16(b + 50) >> 8 & 0xf0) | (load_u16(b + 52) >> 4 & 0xf00) |
               (load_u16(b + 54) & 0xf000);
    }
    __device__ static uint32_t scales(const uint8_t* b, int s) {  // sub-unit s's two 3-bit scales as two nibbles
        const uint32_t sc = load_u16(b + 48 + 2 * (s / 2)) >> 6 * (s % 2);
        return (sc & 7) | (sc & 0x38) << 1;
    }
    __device__ static uint4 record(const uint8_t* ba, const uint8_t* bb, int s) {
        return make_uint4(d_bits(ba), d_bits(bb), scales(ba, s) | scales(bb, s) << 16, 0);
    }
};

template <>
struct Fmt<Type::IQ2_XXS> {  // d @0, then 8 bytes per sub-unit @2 + 8s: four grid indices, a u32 of four 7-bit sign
                             // indices and a 4-bit scale worth (2s + 1) / 8
    static constexpr int kUnits = 8, kBytes = 66;
    static constexpr bool kHalves = false, kSums = false;
    __device__ static uint32_t word(const uint8_t* b, int s, int w) {
        const int j = w / 2;
        const uint32_t signs7 = load_u32_a2(b + 6 + 8 * s) >> 7 * j & 127;
        const uint32_t signs = signs7 | (__popc(signs7) & 1u) << 7;
        const uint2 entry = reinterpret_cast<const uint2*>(g_grid2xxs)[b[2 + 8 * s + j]];
        return signed_word(w % 2 == 0 ? entry.x : entry.y, w % 2 == 0 ? signs : signs >> 4);
    }
    __device__ static void words(const uint8_t* b, int s, int t, uint32_t& w0, uint32_t& w1) {
        w0 = word(b, s, t), w1 = word(b, s, 4 + t);
    }
    __device__ static uint4 record(const uint8_t* ba, const uint8_t* bb, int s) {
        return make_uint4(load_u16(ba), load_u16(bb),
                          load_u32_a2(ba + 6 + 8 * s) >> 28 | (load_u32_a2(bb + 6 + 8 * s) >> 28) << 16, 0);
    }
    __device__ static float value(const uint4& r, int i, int sum, int, float dx, int) {
        const int s0 = 2 * static_cast<int>(r.z >> 16 * i & 0xf) + 1;
        return f16_to_f32(static_cast<uint16_t>(i == 0 ? r.x : r.y)) * dx * (0.125f * static_cast<float>(s0 * sum));
    }
};

template <>
struct Fmt<Type::IQ3_XXS> {  // d @0, qs[64] @2, per sub-unit a u32 @66: four 7-bit sign indices and a 4-bit scale
    static constexpr int kUnits = 8, kBytes = 98;
    static constexpr bool kHalves = false, kSums = false;
    __device__ static uint32_t word(const uint8_t* b, int s, int w) {
        const int j = w / 2;
        const uint32_t aux = load_u32_a2(b + 66 + 4 * s), signs7 = aux >> 7 * j & 127;
        const uint32_t signs = signs7 | (__popc(signs7) & 1u) << 7;
        return signed_word(g_grid3xxs[b[2 + 8 * s + w]], w % 2 == 0 ? signs : signs >> 4);
    }
    __device__ static void words(const uint8_t* b, int s, int t, uint32_t& w0, uint32_t& w1) {
        w0 = word(b, s, t), w1 = word(b, s, 4 + t);
    }
    __device__ static uint4 record(const uint8_t* ba, const uint8_t* bb, int s) {
        return make_uint4(load_u16(ba), load_u16(bb),
                          load_u32_a2(ba + 66 + 4 * s) >> 28 | (load_u32_a2(bb + 66 + 4 * s) >> 28) << 16, 0);
    }
    __device__ static float value(const uint4& r, int i, int sum, int, float dx, int) {
        const int s0 = 2 * static_cast<int>(r.z >> 16 * i & 0xf) + 1;
        return f16_to_f32(static_cast<uint16_t>(i == 0 ? r.x : r.y)) * dx * (0.25f * static_cast<float>(s0 * sum));
    }
};

template <>
struct Fmt<Type::IQ3_S> {  // d @0, qs[64] @2, qh[8] @66, signs[32] @74, scales[4] @106: entry 2j + k of sub-unit s
                           // is qs[8s + 2j + k] with a ninth bit from qh[s], sign byte signs[4s + j]
    static constexpr int kUnits = 8, kBytes = 110;
    static constexpr bool kHalves = false, kSums = false;
    __device__ static uint32_t word(const uint8_t* b, int s, int w) {
        const int j = w / 2;
        const uint32_t qh = b[66 + s], signs = b[74 + 4 * s + j];
        const uint32_t index = b[2 + 8 * s + w] | (qh << (8 - w) & 256);
        return signed_word(g_grid3s[index], w % 2 == 0 ? signs : signs >> 4);
    }
    __device__ static void words(const uint8_t* b, int s, int t, uint32_t& w0, uint32_t& w1) {
        w0 = word(b, s, t), w1 = word(b, s, 4 + t);
    }
    __device__ static uint4 record(const uint8_t* ba, const uint8_t* bb, int s) {
        const uint32_t sa = ba[106 + s / 2] >> 4 * (s % 2) & 0xf, sb = bb[106 + s / 2] >> 4 * (s % 2) & 0xf;
        return make_uint4(load_u16(ba), load_u16(bb), sa | sb << 16, 0);
    }
    __device__ static float value(const uint4& r, int i, int sum, int, float dx, int) {
        const int s0 = 1 + 2 * static_cast<int>(r.z >> 16 * i & 0xf);
        return f16_to_f32(static_cast<uint16_t>(i == 0 ? r.x : r.y)) * dx * static_cast<float>(s0 * sum);
    }
};

template <>
struct Fmt<Type::Q2_0> {  // 64 values in 18 bytes: d @0, qs[16] @2; value 4i + k of sub-unit s is crumb k of byte
                          // 8s + i, meaning code - 1 (-1, 0, 1, 2): the formula's - sum folds into the exact sum
    static constexpr int kUnits = 2, kBytes = 18;
    static constexpr bool kHalves = false, kSums = false;
    __device__ static uint32_t word(const uint8_t* b, int s, int w) {
        const uint32_t x = b[2 + 8 * s + w];
        return __vsub4((x | x << 6 | x << 12 | x << 18) & 0x03030303u, 0x01010101u);
    }
    __device__ static void words(const uint8_t* b, int s, int t, uint32_t& w0, uint32_t& w1) {
        w0 = word(b, s, t), w1 = word(b, s, 4 + t);
    }
    __device__ static uint4 record(const uint8_t* ba, const uint8_t* bb, int) {
        return make_uint4(load_u16(ba), load_u16(bb), 0, 0);
    }
    __device__ static float value(const uint4& r, int i, int sum, int, float dx, int) {
        return f16_to_f32(static_cast<uint16_t>(i == 0 ? r.x : r.y)) * dx * static_cast<float>(sum);
    }
};

struct GemmArgs {
    const uint8_t* w;
    int rows, units;
    int64_t row_bytes;
    Q8Columns x;
    int range;  // columns an item (a multiple of 64)
    float* y;
    // Routed experts (gemm_q8_experts): an item is (expert, 16 rows) over the expert's bucket of slots; null for a
    // dense matrix. index: the output row of each slot (negative: a padding slot, not stored); null: the slot itself.
    const uint8_t* const* table;
    ExpertBuckets buckets;
    const int32_t* index;
    // gemm_q8_collapse: the mixer's normalized streams (or what recomputes them) and the collapse's outputs
    // (hc_collapse), n_embd values a stream
    const float* xn = nullptr;
    CollapseNorm norm;
    float* mixed = nullptr;
    BlockQ8* q8 = nullptr;
    int n_embd = 0;
};

// An item's raw rows: 32 units of a row at a time, each run 16-byte aligned with its offset kept.
template <Type T>
__host__ __device__ constexpr int raw_pitch() {
    return (32 / Fmt<T>::kUnits * Fmt<T>::kBytes + 15 + 15) / 16 * 16 + 16;
}
// The ring of a block of 256 threads (8 lane sets, 32-column passes): two such blocks share an SM when they fit, so one
// block's decode and tree run beside the other's products.
template <Type T>
constexpr int kRing256 = std::max({8 * kStages * kWarpStage, 2 * 16 * raw_pitch<T>(), 8 * 16 * node_pitch(256) * 4});

// The kernel (gemm.h) for format T at kT threads (512 or 256). Shared memory: the item's fragments [unit][32 lanes]
// [16 B] (a thread's a0..a3: words t of rows g and g + 8, then words 4 + t), its records [unit][8 g][16 B], then the
// ring.
template <Type T, int kT, bool kDirect = false, bool kRouted = false>
__global__ void __launch_bounds__(kT, 512 / kT) gemm_kernel(GemmArgs a) {
    using F = Fmt<T>;
    static_assert(!kDirect || T == Type::Q8_0);
    constexpr int kRunUnits = 32, kRun = kRunUnits / F::kUnits * F::kBytes;  // raw bytes of 32 units of a row
    constexpr int kRawPitch = raw_pitch<T>(), kRawChunks = kRawPitch / 16;
    constexpr int kPass = 32 * (kT / 256), kPitch = node_pitch(kT);  // a pass's columns
    static_assert(2 * 16 * kRawPitch <= (kT == 512 ? kRing : kRing256<T>), "the ring holds two raw stages");
    extern __shared__ uint4 smem[];
    uint8_t* frag = reinterpret_cast<uint8_t*>(smem);
    uint8_t* rec = kDirect ? frag : frag + size_t{512} * a.units;
    uint8_t* ring = kDirect ? frag : rec + size_t{128} * a.units;
    const int warp = threadIdx.x / kWarp, lane = threadIdx.x % kWarp, g = lane / 4, t = lane % 4;
    const int ls = warp % 8, half = warp / 8;
    const int octets = (a.units + 7) / 8;  // a last octet may be short (K = 640: 20 units)
    // A last row tile may be short (Qwen4's 4 inject rows): its rows past the end repeat the last row and are not
    // stored.
    const int row_tiles = (a.rows + 15) / 16;
    const auto row_at = [&](const uint8_t* w, int r) { return w + int64_t{min(r, a.rows - 1)} * a.row_bytes; };
    const bool routed = a.table != nullptr;
    const int ranges = routed ? *a.buckets.n_list : (a.x.columns + a.range - 1) / a.range, items = row_tiles * ranges;
    for (int item = blockIdx.x; item < items; item += gridDim.x) {
        const int row0 = item % row_tiles * 16, group = item / row_tiles;
        const int expert = routed ? a.buckets.list[group] : 0;
        const uint8_t* const w = routed ? a.table[expert] : a.w;
        const int first = routed ? a.buckets.first[expert] : group * a.range;
        const int last = routed ? first + a.buckets.counts[expert] : min(first + a.range, a.x.columns);
        if (first >= last)
            continue;  // an unrouted expert of a read-ahead pass (the whole block)
        if constexpr (!kDirect) {
            // ---- decode the 16 rows, 32 units at a time
            const int chunks = (a.units + kRunUnits - 1) / kRunUnits;
            const auto run_of = [&](int i, int c) { return row_at(w, row0 + i) + c * kRun; };
            const auto issue_raw = [&](int c) {
                uint8_t* stage = ring + (c % 2) * 16 * kRawPitch;
                const int bytes = min(kRunUnits, a.units - kRunUnits * c) / F::kUnits * F::kBytes;
                // kRouted: odd runs start half a block on, so that no warp has the longer share of both runs. A warp's
                // copies of rows queue, and an item's rows are in when the longest queue is (measured 2026-12-07:
                // Qwen4's gate and up 1 to 2% faster).
                const int f0 = kRouted ? (threadIdx.x + kT / 2 * (c % 2)) % kT : threadIdx.x;
                for (int f = f0; f < 16 * kRawChunks; f += kT) {
                    const int i = f / kRawChunks, j = f % kRawChunks;
                    const uint8_t* run = run_of(i, c);
                    const auto* src =
                        reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(run) & ~uintptr_t{15}) + 16 * j;
                    if (src < run + bytes)
                        copy16(stage + i * kRawPitch + 16 * j, src);
                }
                copy_commit();
            };
            issue_raw(0);
            for (int c = 0; c < chunks; ++c) {
                if (c + 1 < chunks) {
                    issue_raw(c + 1);
                    copy_wait<1>();
                } else {
                    copy_wait<0>();
                }
                __syncthreads();
                const uint8_t* stage = ring + (c % 2) * 16 * kRawPitch;
                const int units = min(kRunUnits, a.units - kRunUnits * c);
                for (int task = threadIdx.x; task < units * kWarp; task += kT) {
                    const int lu = task / kWarp, l = task % kWarp, gg = l / 4, tt = l % 4;
                    const int s = lu % F::kUnits, at = lu / F::kUnits * F::kBytes, u = kRunUnits * c + lu;
                    const uint8_t* ra = stage + gg * kRawPitch + (reinterpret_cast<uintptr_t>(run_of(gg, c)) & 15) + at;
                    const uint8_t* rb =
                        stage + (gg + 8) * kRawPitch + (reinterpret_cast<uintptr_t>(run_of(gg + 8, c)) & 15) + at;
                    uint32_t a0, a1, a2, a3;
                    F::words(ra, s, tt, a0, a2);
                    F::words(rb, s, tt, a1, a3);
                    *reinterpret_cast<uint4*>(frag + size_t{512} * u + 16 * l) = make_uint4(a0, a1, a2, a3);
                    if (tt == 0)
                        *reinterpret_cast<uint4*>(rec + size_t{128} * u + 16 * gg) = F::record(ra, rb, s);
                }
                __syncthreads();  // the next issue overwrites this stage; the last hands the ring to the passes
            }
        }
        // ---- passes of kPass columns
        for (int col0 = first; col0 < last; col0 += kPass) {
            uint8_t* wring = ring + warp * kStages * kWarpStage;
            const int wcol = col0 + 32 * half;
            // kRouted: the n-tiles (8 columns) of this warp's 32 that hold a column. A short bucket's or a last pass's
            // other tiles are not staged, multiplied or stored (a chunk of 256 tokens routes 8 columns an expert). A
            // dense matrix's passes are full but for a prompt's last, and keep the one run of four n-tiles.
            const int tiles = kRouted ? min(4, (last - wcol + 7) / 8) : 4;
            // the output column of each of this thread's tree outputs (i = tid + kT m: column i / 16), read now so a
            // routed down projection's route index is not a load in the tree
            constexpr int kOuts = 16 * kPass / kT;
            int outs[kOuts];
#pragma unroll
            for (int m = 0; m < kOuts; ++m) {
                const int c = (static_cast<int>(threadIdx.x) + kT * m) / 16;
                outs[m] = col0 + c >= last ? -1 : a.index ? a.index[col0 + c] : col0 + c;
            }
            float acc[4][4][4] = {};  // [n-tile][pair][canonical lane ls + 8j]
            // The products of a pass whose warp has kN n-tiles, one straight run per count: a test per n-tile inside
            // the octet loop keeps the compiler from scheduling the tiles' loads and products together (measured: a
            // prompt's dense products 6 to 8% slower).
            const auto products = [&]<int kN>() {
                const auto issue = [&](int b) {  // this warp's unit of octet b (an empty group past the end)
                    if (b < octets && 8 * b + ls < a.units) {
                        uint8_t* stage = wring + (b % kStages) * kWarpStage;
                        const int64_t at = int64_t{8 * b + ls} * a.x.stride + wcol;
                        // kN n-tiles: 2 chunks a column, then 4 columns' scales a chunk, then 8 columns' sums a
                        // chunk, in as few copies a lane as hold them (one n-tile's are one copy a lane)
                        for (int f = lane; f < (F::kSums ? 19 : 18) * kN; f += kWarp) {
                            if (f < 16 * kN)
                                copy16(stage + 16 * f, a.x.q + at * 32 + 16 * f);
                            else if (f < 18 * kN)
                                copy16(stage + 1024 + 16 * (f - 16 * kN), a.x.d + at + 4 * (f - 16 * kN));
                            else
                                copy16(stage + 1152 + 16 * (f - 18 * kN), a.x.sum + at + 8 * (f - 18 * kN));
                        }
                    }
                    copy_commit();
                };
#pragma unroll
                for (int b = 0; b < kStages - 1; ++b)
                    issue(b);
                for (int b0 = 0; b0 < octets; b0 += 4)
#pragma unroll
                    for (int j = 0; j < 4; ++j) {  // octet b0 + j's unit ls is canonical lane ls + 8j
                        const int b = b0 + j;
                        if (b >= octets)
                            break;
                        issue(b + kStages - 1);
                        copy_wait<kStages - 1>();
                        __syncwarp();
                        const int u = 8 * b + ls;
                        if (u >= a.units)  // this lane set has no unit in a short last octet
                            continue;
                        uint4 fr, rc;
                        if constexpr (kDirect) {  // wide Q8 rows read their two weight blocks for this pass only
                            const uint8_t* ra = row_at(w, row0 + g) + F::kBytes * u;
                            const uint8_t* rb = row_at(w, row0 + g + 8) + F::kBytes * u;
                            F::words(ra, 0, t, fr.x, fr.z);
                            F::words(rb, 0, t, fr.y, fr.w);
                            rc = F::record(ra, rb, 0);
                        } else {
                            fr = *reinterpret_cast<const uint4*>(frag + size_t{512} * u + 16 * lane);
                            rc = *reinterpret_cast<const uint4*>(rec + size_t{128} * u + 16 * g);
                        }
                        const uint8_t* stage = wring + (b % kStages) * kWarpStage;
#pragma unroll
                        for (int n = 0; n < kN; ++n) {
                            const uint2 xb = *reinterpret_cast<const uint2*>(stage + (8 * n + g) * 32 + 8 * t);
                            const float2 dx = *reinterpret_cast<const float2*>(stage + 1024 + (8 * n + 2 * t) * 4);
                            int xs[2] = {0, 0};
                            if constexpr (F::kSums) {
                                const uint32_t two =
                                    *reinterpret_cast<const uint32_t*>(stage + 1152 + (8 * n + 2 * t) * 2);
                                xs[0] = static_cast<int16_t>(two & 0xffff), xs[1] = static_cast<int16_t>(two >> 16);
                            }
                            int h0[4], h1[4] = {};
                            if constexpr (F::kHalves) {
                                mma16(h0, fr.x, fr.y, xb.x);
                                mma16(h1, fr.z, fr.w, xb.y);
                            } else {
                                mma32(h0, fr, xb);
                            }
#pragma unroll
                            for (int p = 0; p < 4; ++p)
                                acc[n][p][j] += F::value(rc, p / 2, h0[p], h1[p], p % 2 == 0 ? dx.x : dx.y, xs[p % 2]);
                        }
                        __syncwarp();  // this warp's next issue overwrites the stage it read
                    }
            };
            switch (tiles) {  // 0 or less: the second column half's warps past a short pass's columns
                case 1:
                    products.template operator()<1>();
                    break;
                case 2:
                    products.template operator()<2>();
                    break;
                case 3:
                    products.template operator()<3>();
                    break;
                case 4:
                    products.template operator()<4>();
                    break;
                default:
                    break;
            }
            copy_wait<0>();
            __syncthreads();  // every warp is done with its ring: the tree takes it
            auto* node = reinterpret_cast<float(*)[16][kPitch]>(ring);
            const auto pair = [&](int n, int p) {  // ^16 and ^8 of the butterfly: lanes j, j + 2, then the pairs
                return (acc[n][p][0] + acc[n][p][2]) + (acc[n][p][1] + acc[n][p][3]);
            };
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                if (n >= tiles)
                    break;
#pragma unroll
                for (int h = 0; h < 2; ++h)  // rows g and g + 8: pairs 2h and 2h + 1 are adjacent columns
                    *reinterpret_cast<float2*>(&node[ls][g + 8 * h][32 * half + 8 * n + 2 * t]) =
                        make_float2(pair(n, 2 * h), pair(n, 2 * h + 1));
            }
            __syncthreads();
#pragma unroll
            for (int m = 0; m < kOuts; ++m) {  // ^4, ^2, ^1 across the lane sets
                const int i = static_cast<int>(threadIdx.x) + kT * m, row = i % 16, c = i / 16, out = outs[m];
                if (out < 0 || row0 + row >= a.rows)
                    continue;
                float v[8];
#pragma unroll
                for (int k = 0; k < 8; ++k)
                    v[k] = node[k][row][c];
                a.y[int64_t{out} * a.rows + row0 + row] =
                    ((v[0] + v[4]) + (v[2] + v[6])) + ((v[1] + v[5]) + (v[3] + v[7]));
            }
            __syncthreads();  // the ring is the next pass's (or item's) again
        }
    }
}

template <Type T, int kT, bool kRouted = false>
void run_gemm(const GemmArgs& a, size_t shared, int blocks, cudaStream_t stream) {
    static size_t allowed = 0;
    if (shared > allowed) {
        TORCH_CUDA_CHECK(cudaFuncSetAttribute(gemm_kernel<T, kT, false, kRouted>,
                                              cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(shared)));
        allowed = shared;
    }
    gemm_kernel<T, kT, false, kRouted><<<blocks, kT, shared, stream>>>(a);
}

template <Type T>
bool launch_short(const GemmArgs& a, cudaStream_t stream);

// K <= 640 in the formats gemm_short_kernel takes; else two blocks of 256 threads an SM when their shared memory fits
// (K up to ~4,000), else one of 512. Routed experts in blocks of 256 have their own instantiation (kRouted).
template <Type T>
void launch_gemm(const GemmArgs& a, cudaStream_t stream) {
    if (launch_short<T>(a, stream))
        return;
    static int sms = 0, per_sm = 0, reserved = 0;
    if (sms == 0) {
        TORCH_CUDA_CHECK(cudaDeviceGetAttribute(&per_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, 0));
        TORCH_CUDA_CHECK(cudaDeviceGetAttribute(&reserved, cudaDevAttrReservedSharedMemoryPerBlock, 0));
        TORCH_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    }
    const size_t base = size_t{640} * a.units, two = base + kRing256<T>;
    if (2 * (two + static_cast<size_t>(reserved)) <= static_cast<size_t>(per_sm))
        return a.table ? run_gemm<T, 256, true>(a, two, 2 * sms, stream) : run_gemm<T, 256>(a, two, 2 * sms, stream);
    run_gemm<T, 512>(a, base + kRing, sms, stream);
}

// Qwen4's gate, up and down products for small buckets. Each block fetches 16 rows in their original
// six-bit layout. A warp decodes only its own units directly from those rows. For few
// slots this costs less than staging the decoded matrix and a ring of activations.
// Each pass uses eight slots, including the bucket's padding on the last pass.
template <bool kDown>
__global__ void __launch_bounds__(256, 3) gemm_q6_small_kernel(GemmArgs a) {
    using F = Fmt<Type::Q6_K>;
    // Add 96 to each six-bit value (159 at most, so no carry into the next byte).
    // Flipping each sign bit then gives the signed byte for q - 32.
    const auto word = [](const uint8_t* p, int s, int j) {
        return (q6k_unsigned(p, s, j) + 0x60606060u) ^ 0x80808080u;
    };
    constexpr int kRows = kDown ? 2048 : 512, kBlocks = kDown ? 2 : 8;
    constexpr int kTiles = kRows / 16, kPitch = kBlocks * F::kBytes;
    __shared__ __align__(16) uint8_t raw[16 * kPitch + 16];  // 16 rows, plus space for the initial offset
    __shared__ __align__(8) float node[8][16][8 + 6];
    const int tid = threadIdx.x, lane = tid % kWarp, g = lane / 4, t = lane % 4, ls = tid / kWarp;
    const int items = *a.buckets.n_list * kTiles;
    for (int item = blockIdx.x; item < items; item += gridDim.x) {
        const int e = a.buckets.list[item / kTiles], count = a.buckets.counts[e];
        if (!count)
            continue;
        const int row = item % kTiles * 16, first = a.buckets.first[e];
        const auto* src = a.table[e] + row * kPitch;
        const int offset = static_cast<int>(reinterpret_cast<uintptr_t>(src) & 15);
#pragma unroll
        for (int i = tid; i < kPitch; i += 256)
            if (i || !offset)
                copy16(raw + 16 * i, src + (16 * i - offset));
        if (offset && tid < 8) {
            // Copy the two partial lines without reading outside the row tile.
            const int at = 2 * tid + (2 * tid < offset ? 16 * kPitch : 0);
            *reinterpret_cast<uint16_t*>(raw + at) = load_u16(src + (at - offset));
        }
        copy_commit();
        copy_wait<0>();
        __syncthreads();
        const uint8_t* bytes = raw + offset;
        for (int c = first; c < first + count; c += 8) {
            // Warp ls computes lanes ls, ls + 8, ls + 16 and ls + 24 of each output.
            // Gate and up lanes visit their two units in order. Down has only 16 units,
            // one each for lanes 0 to 15, so the remaining lanes contribute zero.
            float s[4][4] = {};
#pragma unroll
            for (int b = 0; b < kBlocks; ++b) {
                const int u = 8 * b + ls;
                const uint8_t* ra = bytes + g * kPitch + b * F::kBytes;
                const uint8_t* rb = ra + 8 * kPitch;
                const uint4 f = make_uint4(word(ra, ls, t), word(rb, ls, t), word(ra, ls, t + 4), word(rb, ls, t + 4));
                const uint4 rc = F::record(ra, rb, ls);
                const int base = u * a.x.stride + c;
                const uint2 xb = *reinterpret_cast<const uint2*>(a.x.q + (base + g) * 32 + 8 * t);
                const float2 dx = *reinterpret_cast<const float2*>(a.x.d + base + 2 * t);
                int h0[4], h1[4];
                mma16(h0, f.x, f.y, xb.x);
                mma16(h1, f.z, f.w, xb.y);
#pragma unroll
                for (int p = 0; p < 4; ++p)
                    s[p][b % 4] += F::value(rc, p / 2, h0[p], h1[p], p % 2 ? dx.y : dx.x, 0);
            }
            const auto pair = [&](int p) { return (s[p][0] + s[p][2]) + (s[p][1] + s[p][3]); };
#pragma unroll
            for (int h = 0; h < 2; ++h)
                *reinterpret_cast<float2*>(&node[ls][g + 8 * h][2 * t]) = make_float2(pair(2 * h), pair(2 * h + 1));
            __syncthreads();
            const int r = tid % 16, j = tid / 16;
            if (tid < 128 && c + j < first + count) {
                float v[8];
#pragma unroll
                for (int k = 0; k < 8; ++k)
                    v[k] = node[k][r][j];
                const int out = kDown ? a.index[c + j] : c + j;
                if (out >= 0)
                    a.y[int64_t{out} * kRows + row + r] =
                        ((v[0] + v[4]) + (v[2] + v[6])) + ((v[1] + v[5]) + (v[3] + v[7]));
            }
            __syncthreads();
        }
    }
}

// ---- K <= 640 (the experts' down projections, the shared expert's down): a warp runs an output's whole tree ----
//
// With at most 20 units, every canonical lane holds at most one unit: a lane's sum is that unit's value, and an output
// is warp_sum's butterfly over them. A block of 16 warps takes items of 128 rows x a column range or bucket: it stages
// the item's raw rows, decodes them into fragments as gemm_kernel does, then for each 32-column pass (the activations
// staged by the block, two stages) each warp takes 16 rows x 2 of the 4 n-tiles, runs their units in the butterfly's
// depth-first order (lanes 0, 16, 8, 24, ...: bitrev5) and folds each finished pair into the tree at once, as
// gemm_bf16_kernel folds its passes: no tree through shared memory. Measured (Orin, 2026-11-14) against gemm_kernel on
// the experts' IQ4_NL down projections of a 4,096-token prompt: 1,115 -> 707 ms; Qwen4's Q6_K ones (K = 512),
// 2026-12-04: 724 -> 590 ms. kU is the most units an instantiation takes: 20 (K = 640) for IQ4_NL and Q2_0, 16 (K =
// 512) for Q4_K, Q5_K, Q6_K and Q8_0, whose raw rows of 20 units would not fit the shared memory (kShortMax).
constexpr int kShortRows = 128, kShortThreads = 512;
__host__ __device__ constexpr int short_act_q(int units) {
    return units * 32 * 32;
}
__host__ __device__ constexpr int short_act_d(int units) {
    return units * 32 * 4;
}
__host__ __device__ constexpr int short_stage(int units) {
    return short_act_q(units) + short_act_d(units) + units * 32 * 2;
}
template <Type T, int kU>
__host__ __device__ constexpr int short_pitch() {  // a row's raw run, 16-byte aligned with its offset kept
    return ((kU + Fmt<T>::kUnits - 1) / Fmt<T>::kUnits * Fmt<T>::kBytes + 15 + 15) / 16 * 16 + 16;
}
template <Type T, int kU>
constexpr int kShortShared =
    kShortRows / 16 * kU * 640 + std::max(2 * short_stage(kU), kShortRows* short_pitch<T, kU>());
// A fetching block (kAhead: routed experts, where its shared memory fits) has an item's raw rows cross beside other
// work: an item's 54 KB of rows take 5 us of its 19 (a chunk of 256 tokens; an SM reads about 12 GB/s of them whatever
// the other SMs do, and nothing is cached). The next item's first kShortAheadRows rows go past the passes' stages,
// issued behind the last pass's activations so that they cross beside its products; an item's last rows go into the
// stages beside its first rows' decode. A warp's cp.async groups complete in order: the rows are issued where nothing
// the warp waits for comes behind them. Copies issued between the products' lanes cost more than they hide (measured
// 2026-12-07: 2,044 ms against 1,541, and 1,705 with no fetching block).
constexpr int kShortAheadRows = 96;
template <Type T, int kU>
constexpr int kShortAheadShared =
    kShortRows / 16 * kU * 640 + 2 * short_stage(kU) + kShortAheadRows * short_pitch<T, kU>();
template <Type T>
constexpr int kShortMax = T == Type::IQ4_NL || T == Type::Q2_0 ? 20 : 16;
// kCollapse with 8 units (K = 256): each pass's residual (or xn) values of its 32 columns' 4 streams, and their norm
// scales, come in with the pass's activations, two stages past the kernel's shared memory, instead of the collapse
// loading them from L2 after the products (measured 2026-12-28, Qwen4's mixer up rows at 4,096 columns: 3.74 -> 2.65
// ms, with one column range for the 64 row items)
constexpr int kCollapseTile = 32 * kShortRows * 4 + 32 * 4 * 4;
template <Type T, int kU, bool kCollapse>
constexpr int kShortSharedAll = kShortShared<T, kU> + (kCollapse && kU == 8 ? 2 * kCollapseTile : 0);

template <int L, int kN>
__device__ __forceinline__ void short_fold(float (&node)[5][kN][4], float (&s)[kN][4]) {
#pragma unroll
    for (int n = 0; n < kN; ++n)
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            float v = s[n][q];
#pragma unroll
            for (int t = 0; t < L; ++t)
                v = node[t][n][q] + v;
            if constexpr (L < 5)
                node[L][n][q] = v;
            else
                s[n][q] = v;
        }
}

// kCollapse (gemm_q8_collapse): a mixer's up rows (4 streams of n_embd rows) with hc_collapse in the epilogue. Item r's
// 128 rows are elements 32 r .. 32 r + 31 of each of the 4 streams (row_of), so a pass holds every stream of its 32
// elements x 32 columns: the outputs go to shared memory instead of y, and each column's 32 elements are collapsed as
// hc_collapse_kernel collapses them (the same expressions; a warp a column, writing its Q8 block), with no 4-stream
// gate written or read.
template <Type T, int kU, bool kRouted = false, bool kAhead = false, bool kCollapse = false>
__global__ void __launch_bounds__(kShortThreads, 1) gemm_short_kernel(GemmArgs a) {
    using F = Fmt<T>;
    constexpr int kPitch = short_pitch<T, kU>(), kRawChunks = kPitch / 16, kTiles = kShortRows / 16;
    constexpr int kShortUnits = kU, kShortActQ = short_act_q(kU), kShortActD = short_act_d(kU);
    constexpr int kShortStage = short_stage(kU);
    static_assert(!kAhead || (kRouted && (kShortRows - kShortAheadRows) * kPitch <= 2 * kShortStage));
    extern __shared__ uint4 smem[];
    uint8_t* const frags = reinterpret_cast<uint8_t*>(smem);   // [tile][unit][32 lanes][16 B]
    uint8_t* const recs = frags + kTiles * kShortUnits * 512;  // [tile][unit][8 g][16 B]
    uint8_t* const act = recs + kTiles * kShortUnits * 128;    // raw rows, then the passes' two stages
    // kCollapse: a pass's gates [32 columns][128 rows], past the two stages in the raw rows' memory
    float* const gate_tile = reinterpret_cast<float*>(act + 2 * kShortStage);
    constexpr bool kXTiles = kCollapse && kU == 8;
    uint8_t* const xtiles = reinterpret_cast<uint8_t*>(smem) + kShortShared<T, kU>;
    static_assert(!kCollapse || (2 * kShortStage + 32 * kShortRows * 4 <= kShortRows * kPitch && !kRouted));
    const int warp = threadIdx.x / kWarp, lane = threadIdx.x % kWarp, g = lane / 4, t = lane % 4;
    // The warp's 16 rows, and its two 8-column n-tiles of a pass's four: 2 nfirst and 2 nfirst + 1 of a dense matrix;
    // nfirst and nfirst + 2 of a bucket (kRouted), so that a pass of two n-tiles runs on every warp.
    const int tile = warp % kTiles, nfirst = warp / kTiles;
    const auto ntile = [&](int n) { return kRouted ? nfirst + 2 * n : 2 * nfirst + n; };
    const uint8_t* const frag = frags + tile * kShortUnits * 512;
    const uint8_t* const rec = recs + tile * kShortUnits * 128;
    const bool routed = a.table != nullptr;
    const int row_items = a.rows / kShortRows;
    const int ranges = routed ? *a.buckets.n_list : (a.x.columns + a.range - 1) / a.range, items = row_items * ranges;
    const int run = (a.units + F::kUnits - 1) / F::kUnits * F::kBytes;
    // kAhead. The copies of rows i0 .. i1 - 1 of the item from row r0 of the matrix at wi, as one run (16-byte aligned
    // with its offset kept): against a run a row, one copy fewer in the longest queue and no row and offset to compute
    // (measured 2026-12-07, Qwen4's down projections at 256 tokens a chunk: 1,541 -> 1,412 ms).
    uint8_t* const head = act + 2 * kShortStage;  // the first rows of the item after this one, then of this one
    const auto fetch = [&](const uint8_t* wi, int r0, int i0, int i1, uint8_t* stage) {
        const uint8_t* r = wi + int64_t{r0 + i0} * a.row_bytes;
        const auto* src = reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(r) & ~uintptr_t{15});
        const int bytes = static_cast<int>(r - src) + (i1 - i0 - 1) * static_cast<int>(a.row_bytes) + run;
        for (int f = 16 * threadIdx.x; f < bytes; f += 16 * kShortThreads)
            copy16(stage + f, src + f);
    };
    const auto fetch_head = [&](int item) {  // of this block's first item from `item` that has columns: one group
        for (; item < items; item += gridDim.x) {
            const int e = routed ? a.buckets.list[item / row_items] : 0;
            if (!routed || a.buckets.counts[e] > 0) {
                fetch(routed ? a.table[e] : a.w, item % row_items * kShortRows, 0, kShortAheadRows, head);
                break;
            }
        }
        copy_commit();
    };
    if constexpr (kAhead)
        fetch_head(blockIdx.x);
    for (int item = blockIdx.x; item < items; item += gridDim.x) {
        const int row0 = item % row_items * kShortRows, group = item / row_items;
        const int expert = routed ? a.buckets.list[group] : 0;
        const uint8_t* const w = routed ? a.table[expert] : a.w;
        const int first = routed ? a.buckets.first[expert] : group * a.range;
        const int last = routed ? first + a.buckets.counts[expert] : min(first + a.range, a.x.columns);
        if (first >= last)
            continue;  // an unrouted expert of a read-ahead pass (the whole block)
        // ---- the item's raw rows, then their fragments and records (gemm_kernel's decode)
        const auto row_of = [&](int i) {  // kCollapse: row i is element row0 / 4 + i % 32 of stream i / 32
            return w + (kCollapse ? int64_t{i / 32} * a.n_embd + row0 / 4 + i % 32 : int64_t{row0 + i}) * a.row_bytes;
        };
        if constexpr (kAhead) {  // the first rows are here (fetch_head), the last cross beside their decode
            // Rows i0 .. i1 - 1: the decode below's tasks, a thread's being its lane's words of the (tile m, unit u)
            // pairs warp, warp + 16, ... of those tiles (stepped: a task's divisions cost more than its words).
            const auto decode = [&](int i0, int i1, const uint8_t* stage) {
                const int pitch = static_cast<int>(a.row_bytes);  // the rows are one run from row i0's offset in 16
                const uint8_t* rows = stage + (reinterpret_cast<uintptr_t>(row_of(i0)) & 15);
                int m = i0 / 16, u = warp;
                for (;; u += kShortThreads / kWarp) {
                    while (u >= a.units)
                        u -= a.units, ++m;
                    if (m >= i1 / 16)
                        break;
                    const int s = u % F::kUnits, at = u / F::kUnits * F::kBytes;
                    const uint8_t* ra = rows + (16 * m + g - i0) * pitch + at;
                    const uint8_t* rb = ra + 8 * pitch;
                    uint32_t a0, a1, a2, a3;
                    F::words(ra, s, t, a0, a2);
                    F::words(rb, s, t, a1, a3);
                    *reinterpret_cast<uint4*>(frags + (m * kShortUnits + u) * 512 + 16 * lane) =
                        make_uint4(a0, a1, a2, a3);
                    if (t == 0)
                        *reinterpret_cast<uint4*>(recs + (m * kShortUnits + u) * 128 + 16 * g) = F::record(ra, rb, s);
                }
            };
            fetch(w, row0, kShortAheadRows, kShortRows, act);
            copy_commit();
            copy_wait<1>();  // the first rows, issued beside the products of the item before
            __syncthreads();
            decode(0, kShortAheadRows, head);
            copy_wait<0>();  // the last rows
            __syncthreads();
            decode(kShortAheadRows, kShortRows, act);
        } else {
            for (int f = threadIdx.x; f < kShortRows * kRawChunks; f += kShortThreads) {
                const int i = f / kRawChunks, j = f % kRawChunks;
                const uint8_t* r = row_of(i);
                const auto* src =
                    reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(r) & ~uintptr_t{15}) + 16 * j;
                if (src < r + run)
                    copy16(act + i * kPitch + 16 * j, src);
            }
            copy_commit();
            copy_wait<0>();
            __syncthreads();
            for (int task = threadIdx.x; task < kTiles * a.units * kWarp; task += kShortThreads) {
                const int l = task % kWarp, u = task / kWarp % a.units, m = task / kWarp / a.units;
                const int gg = l / 4, tt = l % 4, s = u % F::kUnits, at = u / F::kUnits * F::kBytes;
                const int ia = 16 * m + gg, ib = ia + 8;
                const uint8_t* ra = act + ia * kPitch + (reinterpret_cast<uintptr_t>(row_of(ia)) & 15) + at;
                const uint8_t* rb = act + ib * kPitch + (reinterpret_cast<uintptr_t>(row_of(ib)) & 15) + at;
                uint32_t a0, a1, a2, a3;
                F::words(ra, s, tt, a0, a2);
                F::words(rb, s, tt, a1, a3);
                *reinterpret_cast<uint4*>(frags + (m * kShortUnits + u) * 512 + 16 * l) = make_uint4(a0, a1, a2, a3);
                if (tt == 0)
                    *reinterpret_cast<uint4*>(recs + (m * kShortUnits + u) * 128 + 16 * gg) = F::record(ra, rb, s);
            }
        }
        __syncthreads();  // the fragments are ready; the passes' stages take the raw rows' memory
        // ---- 32-column passes
        const int passes = (last - first + 31) / 32;
        const auto issue = [&](int p) {  // pass p's activations (units x 32 columns) into stage p % 2
            uint8_t* st = act + (p % 2) * kShortStage;
            const int col0 = first + 32 * p, nq = 64 * a.units, nd = 8 * a.units, ns = F::kSums ? 4 * a.units : 0;
            // kRouted: the pass's n-tiles that hold a column (gemm_kernel)
            const int tiles = kRouted ? min(4, (last - col0 + 7) / 8) : 4;
            for (int f = threadIdx.x; f < nq + nd + ns; f += kShortThreads) {
                if (f < nq) {
                    if (f % 64 < 16 * tiles)
                        copy16(st + 1024 * (f / 64) + 16 * (f % 64),
                               a.x.q + (int64_t{f / 64} * a.x.stride + col0) * 32 + 16 * (f % 64));
                } else if (f < nq + nd) {
                    if ((f - nq) % 8 < 2 * tiles)
                        copy16(st + kShortActQ + 128 * ((f - nq) / 8) + 16 * ((f - nq) % 8),
                               a.x.d + int64_t{(f - nq) / 8} * a.x.stride + col0 + 4 * ((f - nq) % 8));
                } else if ((f - nq - nd) % 4 < tiles) {
                    copy16(st + kShortActQ + kShortActD + 64 * ((f - nq - nd) / 4) + 16 * ((f - nq - nd) % 4),
                           a.x.sum + int64_t{(f - nq - nd) / 4} * a.x.stride + col0 + 8 * ((f - nq - nd) % 4));
                }
            }
            if constexpr (kXTiles) {  // [column][stream][element] values, then [column][stream] scales
                uint8_t* const xt = xtiles + (p % 2) * kCollapseTile;
                const float* const src = a.xn ? a.xn : a.norm.res;
                const int64_t n = a.n_embd;
                for (int f = threadIdx.x; f < 32 * 4 * 8; f += kShortThreads) {
                    const int64_t c = min(col0 + f / 32, last - 1);
                    copy16(xt + 16 * f, src + (c * 4 + f / 8 % 4) * n + row0 / 4 + 4 * (f % 8));
                }
                if (!a.xn && threadIdx.x < 32)
                    copy16(xt + 32 * kShortRows * 4 + 16 * threadIdx.x,
                           a.norm.scales + int64_t{min(col0 + static_cast<int>(threadIdx.x), last - 1)} * 4);
            }
            copy_commit();
        };
        // kCollapse: the epilogue's xn (or residual) values of pass p's columns into L2 a pass ahead, so the collapse
        // after the barrier reads them from L2 rather than DRAM (they are 4 x 128 B a column, read once)
        const auto prefetch = [&](int p) {
            if constexpr (kCollapse && !kXTiles) {
                const float* src = a.xn ? a.xn : a.norm.res;
                for (int cc = warp; cc < 32 && first + 32 * p + cc < last; cc += kShortThreads / kWarp)
                    if (lane < 4)
                        asm volatile("prefetch.global.L2 [%0];" ::"l"(
                            src + (int64_t{first + 32 * p + cc} * 4 + lane) * a.n_embd + row0 / 4));
            }
        };
        prefetch(0);
        issue(0);
        for (int p = 0; p < passes; ++p) {
            if (p + 1 < passes) {
                prefetch(p + 1);
                issue(p + 1);
                copy_wait<1>();
            } else if constexpr (kAhead) {
                fetch_head(item + gridDim.x);  // behind the last pass's activations
                copy_wait<1>();
            } else {
                copy_wait<0>();
            }
            __syncthreads();  // pass p's stage is in
            const uint8_t* st = act + (p % 2) * kShortStage;
            const int col0 = first + 32 * p;
            // kRouted: the warp's n-tiles of this pass that hold a column (gemm_kernel). Of a pass of 8, 16, 24 or 32
            // columns the warps take n-tiles 0 | 1 | 0, 2 and 1 | 0, 2 and 1, 3. One straight run per count.
            // kStep: the depth-first steps run, every kStep-th (2 for 16 units or fewer, 4 for 8): the others' lanes
            // hold no unit, and adding their +0 to sums that are never -0 changes no bit, so their tree levels are left
            // out (the 8 units of a K = 256 row need 7 of the 31 adds).
            const auto products = [&]<int kN, int kStep>() {
                float node[5][kN][4], s[kN][4];  // [level][n-tile][rows g, g + 8 x columns 2t, 2t + 1]
#pragma unroll
                for (int i = 0; i < 32 / kStep; ++i) {  // canonical lane bitrev5(kStep i): unit u (or none)
                    const int u = static_cast<int>(__brev(static_cast<unsigned>(kStep * i)) >> 27);
#pragma unroll
                    for (int n = 0; n < kN; ++n)
#pragma unroll
                        for (int q = 0; q < 4; ++q)
                            s[n][q] = 0.0f;
                    if (u < a.units) {
                        const uint4 fr = *reinterpret_cast<const uint4*>(frag + 512 * u + 16 * lane);
                        const uint4 rc = *reinterpret_cast<const uint4*>(rec + 128 * u + 16 * g);
#pragma unroll
                        for (int n = 0; n < kN; ++n) {
                            const int c = 8 * ntile(n);
                            const uint2 xb = *reinterpret_cast<const uint2*>(st + (32 * u + c + g) * 32 + 8 * t);
                            const float2 dx =
                                *reinterpret_cast<const float2*>(st + kShortActQ + (32 * u + c + 2 * t) * 4);
                            int xs[2] = {0, 0};
                            if constexpr (F::kSums) {
                                const uint32_t two = *reinterpret_cast<const uint32_t*>(st + kShortActQ + kShortActD +
                                                                                        (32 * u + c + 2 * t) * 2);
                                xs[0] = static_cast<int16_t>(two & 0xffff), xs[1] = static_cast<int16_t>(two >> 16);
                            }
                            int h0[4], h1[4] = {};
                            if constexpr (F::kHalves) {
                                mma16(h0, fr.x, fr.y, xb.x);
                                mma16(h1, fr.z, fr.w, xb.y);
                            } else {
                                mma32(h0, fr, xb);
                            }
#pragma unroll
                            for (int q = 0; q < 4; ++q)  // the lane's sum: 0 + its one unit's value, as gemm_kernel's
                                s[n][q] += F::value(rc, q / 2, h0[q], h1[q], q % 2 == 0 ? dx.x : dx.y, xs[q % 2]);
                        }
                    }
                    switch (__ffs(i + 1) - 1) {  // known once unrolled: levels 0 .. L - 1 complete
                        case 0:
                            short_fold<0>(node, s);
                            break;
                        case 1:
                            short_fold<1>(node, s);
                            break;
                        case 2:
                            short_fold<2>(node, s);
                            break;
                        case 3:
                            short_fold<3>(node, s);
                            break;
                        case 4:
                            short_fold<4>(node, s);
                            break;
                        default:
                            short_fold<5>(node, s);
                            break;
                    }
                }
                constexpr int kRoot = kStep == 4 ? 3 : 4;  // left out levels: the total waits at level kRoot
#pragma unroll
                for (int n = 0; n < kN; ++n)
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int c = col0 + 8 * ntile(n) + 2 * t + q % 2;
                        const int row = row0 + 16 * tile + g + 8 * (q / 2);
                        const float v = kStep == 1 ? s[n][q] : node[kRoot][n][q];
                        if constexpr (kCollapse) {  // [pass column][stream][element]: the item's row is its index
                            gate_tile[(c - col0) * kShortRows + row - row0] = v;
                            continue;
                        }
                        const int out = c >= last ? -1 : a.index ? a.index[c] : c;
                        if (out >= 0)
                            a.y[int64_t{out} * a.rows + row] = v;
                    }
            };
            const auto run = [&]<int kN>() {
                if (a.units <= 8)
                    products.template operator()<kN, 4>();
                else if (kU <= 16 || a.units <= 16)
                    products.template operator()<kN, 2>();
                else if constexpr (kU > 16)
                    products.template operator()<kN, 1>();
            };
            const int tiles = kRouted ? (min(4, (last - col0 + 7) / 8) - nfirst + 1) / 2 : 2;
            if (tiles == 2)
                run.template operator()<2>();
            else if (tiles == 1)
                run.template operator()<1>();
            if constexpr (kCollapse) {  // warp w collapses pass columns w and w + 16, lane l element row0 / 4 + l
                __syncthreads();        // the pass's gates are in
                const float* const xt = reinterpret_cast<const float*>(xtiles + (p % 2) * kCollapseTile);
                for (int cc = warp; cc < 32 && col0 + cc < last; cc += kShortThreads / kWarp) {
                    const int64_t c = col0 + cc, n = a.n_embd, e = row0 / 4 + lane;
                    float acc = 0.0f;
                    for (int st = 0; st < 4; ++st) {
                        // xn as hc_combine_norm computes it: (res * scale) * w
                        float x;
                        if constexpr (kXTiles)
                            x = a.xn ? xt[(cc * 4 + st) * 32 + lane]
                                     : xt[(cc * 4 + st) * 32 + lane] * xt[32 * kShortRows + cc * 4 + st] *
                                           a.norm.w[st * n + e];
                        else
                            x = a.xn ? a.xn[c * 4 * n + st * n + e]
                                     : a.norm.res[c * 4 * n + st * n + e] * a.norm.scales[c * 4 + st] *
                                           a.norm.w[st * n + e];
                        acc += x * sigmoid(gate_tile[cc * kShortRows + 32 * st + lane]);
                    }
                    const float m = acc * (1.0f / static_cast<float>(4));
                    a.mixed[c * n + e] = m;
                    quantize_q8_block(m, a.q8 + (c * n + e) / 32);
                }
            }
            __syncthreads();  // every warp is done with this stage (and, after the last pass, the fragments)
        }
    }
}

// Whole 128-row items of K <= 640 in IQ4_NL or Q2_0, or K <= 512 in Q4_K, Q5_K, Q6_K, Q8_0 or IQ1_M to IQ3_S:
// gemm_short_kernel, one block an SM (kRouted for experts: a fetching block when its memory fits, as it does for the
// formats of 256-value blocks).
template <Type T>
bool launch_short(const GemmArgs& a, cudaStream_t stream) {
    if constexpr (T != Type::IQ4_NL && T != Type::Q2_0 && T != Type::Q4_K && T != Type::Q5_K && T != Type::Q6_K &&
                  T != Type::Q8_0 && T != Type::IQ1_M && T != Type::IQ2_XXS && T != Type::IQ2_XS && T != Type::IQ2_S &&
                  T != Type::IQ3_XXS && T != Type::IQ3_S) {
        return false;
    } else {
        constexpr int kU = kShortMax<T>;
        if (a.units > kU || a.rows % kShortRows != 0)
            return false;
        static int sms = 0, optin = 0;
        if (sms == 0) {
            TORCH_CUDA_CHECK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0));
            constexpr auto kSize = cudaFuncAttributeMaxDynamicSharedMemorySize;
            TORCH_CUDA_CHECK(cudaFuncSetAttribute(gemm_short_kernel<T, kU>, kSize, kShortShared<T, kU>));
            TORCH_CUDA_CHECK(cudaFuncSetAttribute(gemm_short_kernel<T, kU, true>, kSize, kShortShared<T, kU>));
            if (kShortAheadShared<T, kU> <= optin)
                TORCH_CUDA_CHECK(
                    cudaFuncSetAttribute(gemm_short_kernel<T, kU, true, true>, kSize, kShortAheadShared<T, kU>));
            TORCH_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
        }
        if (!a.table)
            gemm_short_kernel<T, kU><<<sms, kShortThreads, kShortShared<T, kU>, stream>>>(a);
        else if (kShortAheadShared<T, kU> <= optin)
            gemm_short_kernel<T, kU, true, true><<<sms, kShortThreads, kShortAheadShared<T, kU>, stream>>>(a);
        else
            gemm_short_kernel<T, kU, true><<<sms, kShortThreads, kShortShared<T, kU>, stream>>>(a);
        return true;
    }
}

// ---- Wide Q8_0 rows (K = 2,048, 4,096 and 8,192): an item's rows resident, each output's tree in registers ----
//
// gemm_kernel streams every column's activations again for each 16-row item (about 4.8 GB of L2 reads for an 8,192 x
// 2,048 matrix at 4,096 columns), and rows too wide for its shared memory (the mixers' 8,192) read their weights again
// every 32 columns. gemm_wide_kernel takes items of rows x a column range, one block an SM, and keeps the item's rows
// decoded in shared memory for the whole range: 4,096 values of each of 64 rows (K up to 4,096) or 8,192 of 32 rows in
// fragment order, and their scales as F32 (144 KB). Warp (rg, cg) holds rows 32 rg .. 32 rg + 31 and columns 16 cg ..
// 16 cg + 15 of each pass (2 x 2 mma tiles, 16 outputs a thread) and runs each output's whole canonical order in
// registers, as gemm_short_kernel does: canonical lanes in the butterfly's depth-first order (bitrev5), each lane's
// units summed in order from 0 with the one-column kernel's expression, each finished lane folded into the tree at
// once (5 pending nodes and the lane's sum at most). The two warps in a column group for 64-row items share a ring of 4
// stages of a unit each, met by a named barrier; a stage's slot is refilled once its products are issued, before their
// F32 work, so that work covers the barrier and the next loads. Rows of 128 or 256 units run as two halves of the
// canonical lanes, each with its units resident in turn: the even lanes (the butterfly's first 16 in depth-first order,
// units 0, 2, 4, ...), whose subtree waits in y, then the odd lanes, whose subtree meets it as the butterfly's last
// add.
constexpr int kWideThreads = 256, kWideSlot = 576;  // a slot: one unit of 16 columns, q (512 B), then d (64 B)
constexpr int kWideStages = 4;                      // stages in a column group's ring
constexpr int kWideFrag = 4096 * 32, kWideScale = 4096 * 4, kWideRing = 8 * kWideStages * kWideSlot;
constexpr int kWideChunk = 8, kWideRawPitch = kWideChunk * 34 + 16;  // raw rows go through the rings 8 blocks a time
// a row's kU units: in halves past 64 (kRes resident), over items of 4,096 / kRes rows (kRG row groups of warps)
template <int kU>
struct Wide {
    static constexpr int kHalves = kU > 64 ? 2 : 1, kRes = kU / kHalves, kRows = 4096 / kRes, kRG = kRows / 32;
    static constexpr int kPass = 16 * 8 / kRG, kShared = kWideFrag + kWideScale + kU * 4 + kWideRing;
    static_assert(kRows * kWideRawPitch <= kWideRing, "an item's raw rows are staged in the rings");
};

template <int kU>
__global__ void __launch_bounds__(kWideThreads, 1) gemm_wide_kernel(GemmArgs a) {
    using W = Wide<kU>;
    // For the 8,192-value mixer rows one warp uses each activation tile.
    // It can load that tile directly. The narrower rows still share the ring.
    constexpr bool direct = kU == 256;
    constexpr int kHalves = W::kHalves, kRes = W::kRes, kRows = W::kRows, kRG = W::kRG, kPass = W::kPass;
    constexpr int kP = kU / 32, kGroups = 4 / kHalves;  // kP: units a canonical lane
    using F = Fmt<Type::Q8_0>;
    extern __shared__ uint4 smem[];
    uint8_t* const frag = reinterpret_cast<uint8_t*>(smem);             // [rg][half's unit][m-tile][32 lanes][16 B]
    float4* const scale = reinterpret_cast<float4*>(frag + kWideFrag);  // [rg][half's unit][g]: rows g, +8, +16, +24
    uint32_t* const table = reinterpret_cast<uint32_t*>(frag + kWideFrag + kWideScale);
    uint8_t* const ring = reinterpret_cast<uint8_t*>(table + kU);
    const int warp = threadIdx.x / kWarp, lane = threadIdx.x % kWarp, g = lane / 4, t = lane % 4;
    const int rg = warp % kRG, cg = warp / kRG;
    // Step k of a pass (half k / kRes's step k % kRes) is canonical lane bitrev5(k / kP)'s unit k % kP: its offset.
    if constexpr (!direct)
        for (int k = threadIdx.x; k < kU; k += kWideThreads)
            table[k] =
                ((__brev(static_cast<unsigned>(k / kP)) >> 27) + 32 * (k % kP)) * static_cast<uint32_t>(a.x.stride);
    const int row_items = (a.rows + kRows - 1) / kRows;
    const int items = row_items * ((a.x.columns + a.range - 1) / a.range);
    // a run's offset in its 16-byte line: the same for every run (rows and runs are multiples of 16 bytes)
    const auto off = static_cast<unsigned>(reinterpret_cast<uintptr_t>(a.w) & 15);
    uint8_t* const pring = ring + cg * (kWideStages * kRG * kWideSlot);
    const uint8_t* const fw = frag + rg * kRes * 1024 + 16 * lane;
    const float4* const sw = scale + rg * kRes * 8 + g;
    const auto sync_group = [&] {
        if constexpr (kRG == 2)
            asm volatile("bar.sync %0, 64;" ::"r"(1 + cg));
        else
            __syncwarp();
    };
    for (int item = blockIdx.x; item < items; item += gridDim.x) {
        const int row0 = item % row_items * kRows, first = item / row_items * a.range;  // range % kPass == 0
        const int last = min(first + a.range, a.x.columns);
        const int passes = (last - first + kPass - 1) / kPass, steps = passes * kRes;
        for (int h = 0; h < kHalves; ++h) {
            __syncthreads();  // the table (first item); the half before is done with the rows and the rings
            // ---- this half's units (u % kHalves == h, kept as u / kHalves) of the item's rows, 8 blocks at a time
            for (int c = 0; c < kU / kWideChunk; ++c) {
                for (int f = threadIdx.x; f < kRows * (kWideRawPitch / 16); f += kWideThreads) {
                    const int i = f / (kWideRawPitch / 16), j = f % (kWideRawPitch / 16);
                    const uint8_t* run = a.w + int64_t{min(row0 + i, a.rows - 1)} * a.row_bytes + c * kWideChunk * 34;
                    const uint8_t* src = run - off + 16 * j;
                    if (src < run + kWideChunk * 34)
                        copy16(ring + i * kWideRawPitch + 16 * j, src);
                }
                copy_commit();
                copy_wait<0>();
                __syncthreads();
                constexpr int kMine = kWideChunk / kHalves;
                for (int task = threadIdx.x; task < kRows / 16 * kMine * kWarp; task += kWideThreads) {
                    const int l = task % kWarp, uu = task / kWarp % kMine * kHalves + h, m = task / kWarp / kMine;
                    const int gg = l / 4, tt = l % 4, u = (c * kWideChunk + uu) / kHalves;
                    const uint8_t* ra = ring + (16 * m + gg) * kWideRawPitch + off + 34 * uu;
                    const uint8_t* rb = ra + 8 * kWideRawPitch;
                    uint32_t a0, a1, a2, a3;
                    F::words(ra, 0, tt, a0, a2);
                    F::words(rb, 0, tt, a1, a3);
                    *reinterpret_cast<uint4*>(frag + ((m / 2 * kRes + u) * 2 + m % 2) * 512 + 16 * l) =
                        make_uint4(a0, a1, a2, a3);
                    if (tt == 0)
                        reinterpret_cast<float2*>(scale + (m / 2 * kRes + u) * 8 + gg)[m % 2] =
                            make_float2(f16_to_f32(static_cast<uint16_t>(load_u16(ra))),
                                        f16_to_f32(static_cast<uint16_t>(load_u16(rb))));
                }
                __syncthreads();  // the next chunk (or the rings) takes the raw rows' memory
            }
            // ---- the group's ring: stage S holds the half's steps kRG S .., this warp copying step kRG S + rg
            const uint8_t* const qb = a.x.q + (int64_t{first} + 16 * cg) * 32 + 16 * lane;
            const float* const db = a.x.d + first + 16 * cg + 4 * t;
            const uint32_t* const ht = table + h * kRes;
            const auto issue = [&](int S) {
                const int T = S * kRG + rg;
                const uint32_t cell = ht[T % kRes] + static_cast<uint32_t>(T / kRes * kPass);
                uint8_t* slot = pring + S % kWideStages * (kRG * kWideSlot) + rg * kWideSlot;
                copy16_if(slot + 16 * lane, qb + int64_t{cell} * 32, T < steps);
                copy16_if(slot + 512 + 16 * t, db + cell, T < steps && lane < 4);
                copy_commit();
            };
            if constexpr (!direct) {
#pragma unroll
                for (int S = 0; S < kWideStages; ++S)
                    issue(S);
                copy_wait<kWideStages - 1>();
                sync_group();
            }
            for (int pass = 0; pass < passes; ++pass) {
                const int col0 = first + pass * kPass;
                const auto out_at = [&](int o) {  // y's index of output o of this thread (-1: past the rows or columns)
                    const int row = row0 + 32 * rg + 16 * (o / 8) + g + 8 * (o % 4 / 2);
                    const int col = col0 + 16 * cg + 8 * (o / 4 % 2) + 2 * t + o % 2;
                    return row < a.rows && col < last ? int64_t{col} * a.rows + row : int64_t{-1};
                };
                // [level][m-tile * 2 + n-tile][q]: the tree's pending nodes (short_fold), and a lane's sum
                float node[5][4][4], s[4][4];
                if (kHalves == 2 && h == 1)  // the even lanes' subtree waits at level 4
#pragma unroll
                    for (int o = 0; o < 16; ++o) {
                        const int64_t at = out_at(o);
                        node[4][o / 4][o % 4] = at >= 0 ? a.y[at] : 0.0f;
                    }
#pragma unroll 1
                for (int ga = kGroups * h; ga < kGroups * (h + 1); ++ga) {
                    // group ga's lanes are bitrev5(8 ga + b) = bitrev5(b) + lo; gl: the group within the half
                    const int lo = (ga >> 1) | (ga & 1) << 1, gl = ga % kGroups;
                    const uint8_t* const fl = fw + lo / kHalves * 1024;
                    const float4* const sl = sw + lo / kHalves * 8;
#pragma unroll
                    for (int b = 0; b < 8; ++b) {
#pragma unroll
                        for (int o = 0; o < 16; ++o)
                            s[o / 4][o % 4] = 0.0f;
#pragma unroll
                        for (int p = 0; p < kP; ++p) {  // the lane's unit bitrev5(b) + lo + 32 p
                            const int step = b * kP + p;
                            const int du =
                                (static_cast<int>(__brev(static_cast<unsigned>(b)) >> 27) + 32 * p) / kHalves;
                            const uint8_t* st =
                                pring + step / kRG % kWideStages * (kRG * kWideSlot) + step % kRG * kWideSlot;
                            const uint4 a0 = *reinterpret_cast<const uint4*>(fl + du * 1024);
                            const uint4 a1 = *reinterpret_cast<const uint4*>(fl + du * 1024 + 512);
                            const float4 dw = sl[du * 8];
                            uint2 xb[2];
                            float2 dx[2];
#pragma unroll
                            for (int n = 0; n < 2; ++n) {
                                if constexpr (direct) {
                                    // Padding fills groups of 64 columns. A whole group past the last
                                    // column can read the first group. Its results are never written.
                                    const int start = col0 + 16 * cg < last ? col0 + 16 * cg : first;
                                    const int64_t cell = int64_t{du * kHalves + lo} * a.x.stride + start + 8 * n;
                                    xb[n] = *reinterpret_cast<const uint2*>(a.x.q + (cell + g) * 32 + 8 * t);
                                    dx[n] = *reinterpret_cast<const float2*>(a.x.d + cell + 2 * t);
                                } else {
                                    xb[n] = *reinterpret_cast<const uint2*>(st + (8 * n + g) * 32 + 8 * t);
                                    dx[n] = *reinterpret_cast<const float2*>(st + 512 + (8 * n + 2 * t) * 4);
                                }
                            }
                            int sum[2][2][4];
#pragma unroll
                            for (int mm = 0; mm < 2; ++mm)
#pragma unroll
                                for (int n = 0; n < 2; ++n)
                                    mma32(sum[mm][n], mm == 0 ? a0 : a1, xb[n]);
                            if (!direct && step % kRG == kRG - 1) {  // the stage is read: wait for the next one
                                copy_wait<kWideStages - 2>();
                                sync_group();
                                issue(pass * (kRes / kRG) + (gl * 8 * kP + step) / kRG + kWideStages);
                            }
#pragma unroll
                            for (int mm = 0; mm < 2; ++mm)
#pragma unroll
                                for (int n = 0; n < 2; ++n)
#pragma unroll
                                    for (int q = 0; q < 4; ++q) {
                                        const float d = mm == 0 ? (q < 2 ? dw.x : dw.y) : (q < 2 ? dw.z : dw.w);
                                        // Fmt<Q8_0>::value: d * dx * float(sum), as the one-column kernel writes it
                                        s[mm * 2 + n][q] +=
                                            d * (q % 2 == 0 ? dx[n].x : dx[n].y) * static_cast<float>(sum[mm][n][q]);
                                    }
                        }
                        // lane 8 ga + b completes its trailing ones' levels: b's, and at b == 7 ga's above them
                        constexpr int kLevels[8] = {0, 1, 0, 2, 0, 1, 0, 3};
                        if (kLevels[b] == 0)
                            short_fold<0>(node, s);
                        else if (kLevels[b] == 1)
                            short_fold<1>(node, s);
                        else if (kLevels[b] == 2)
                            short_fold<2>(node, s);
                        else if (ga == 1)
                            short_fold<4>(node, s);
                        else if (ga == 3)
                            short_fold<5>(node, s);  // s: the butterfly's total
                        else
                            short_fold<3>(node, s);
                    }
                }
#pragma unroll
                for (int o = 0; o < 16; ++o) {
                    const int64_t at = out_at(o);
                    if (at >= 0)
                        a.y[at] = kHalves == 2 && h == 0 ? node[4][o / 4][o % 4] : s[o / 4][o % 4];
                }
            }
            if constexpr (!direct)
                copy_wait<0>();
        }
    }
}

// ---- Wide Q4_K, Q5_K, Q6_K and IQ4_XS rows (K = 2,048 to 6,144: Qwen3.8's and the GSQ-RCO file's dense matrices) ----
//
// gemm_wide_kernel's scheme for the formats with sub-block scales, always in two halves of the canonical lanes: an
// item's rows keep their half's fragments and records (Fmt<T>::record split per row: 8 bytes a row and unit) resident
// for the whole column range, and Q4_K's and Q5_K's activation sums ride in the ring beside the scales. A lane's units
// are those of its canonical lane below kU (K = 2,560: lanes 0-15 sum three, 16-31 two), each step one unit. Items of
// 64 rows for 32 or 40 resident units (K = 2,048 or 2,560), 32 for 64 or 96 (K = 4,096 or 6,144); raw rows go through
// the rings a block (or two) at a time, each row at its own offset in 16 bytes. Measured (Orin, 4,096 columns, ms,
// gemm_kernel / this): Q6_K 10240x2560 22.7 / 19.4, Q4_K 27.2 / 24.3, IQ4_XS 20.0 / 17.6, Q6_K 2560x6144 13.1 / 11.1;
// with Q4_K's and Q5_K's records below (2026-12-20): Q5_K 12288x2048 27.0 / 16.0, IQ4_XS 12288x2048 19.8 / 14.6, Q5_K
// 2048x4096 8.4 / 6.2, Q4_K 10240x2560 19.1. The steps are bound by their loads and integer work more than by the
// formula (Q4_K 12288x2048 with no F32 work at all: 11.7 ms against 15.9), not by the ring (4 to 12 stages the same).
// A row's record as the wide kernel keeps it: three words (d as F32, then the format's own), decoded once per item so
// that the steps extract nothing, and the per-unit formula of Fmt<T>::value over them, written the same way. xs is
// the activations' sum as F32 (Q4_K and Q5_K).
template <Type T>
struct WideRow;
template <>
struct WideRow<Type::Q6_K> {
    __device__ static uint3 of(const uint4& r, int i) {
        const uint32_t sc = r.z >> 16 * i;
        return make_uint3(__float_as_uint(f16_to_f32(static_cast<uint16_t>(i == 0 ? r.x : r.y))),
                          static_cast<uint32_t>(static_cast<int8_t>(sc & 0xff)),
                          static_cast<uint32_t>(static_cast<int8_t>(sc >> 8 & 0xff)));
    }
    __device__ static float value(const uint3& w, int h0, int h1, float dx, float) {
        return __uint_as_float(w.x) * dx * static_cast<float>(static_cast<int>(w.y) * h0 + static_cast<int>(w.z) * h1);
    }
};
// Q4_K and Q5_K keep d * scale and dmin * min: an F16 times a 6-bit integer is exact in F32, and so are the integer
// sums, so ds * float(sum) and dm * float(xsum) are the products the formula rounds, d * float(sum * scale) and
// dmin * float(xsum * min), without an integer multiply or a conversion of its result per output.
template <Type T>
struct WideRowK {
    __device__ static uint3 of(const uint4& r, int i) {
        const uint32_t dd = i == 0 ? r.x : r.y, sm = r.z >> 16 * i;
        const float d = f16_to_f32(static_cast<uint16_t>(dd & 0xffff)),
                    dmin = f16_to_f32(static_cast<uint16_t>(dd >> 16));
        return make_uint3(__float_as_uint(d * static_cast<float>(sm & 0xff)),
                          __float_as_uint(dmin * static_cast<float>(sm >> 8 & 0xff)), 0);
    }
    __device__ static float value(const uint3& w, int sum, int, float dx, float xs) {
        return dx * (__uint_as_float(w.x) * static_cast<float>(sum) - __uint_as_float(w.y) * xs);
    }
};
template <>
struct WideRow<Type::Q4_K> : WideRowK<Type::Q4_K> {};
template <>
struct WideRow<Type::Q5_K> : WideRowK<Type::Q5_K> {};
template <>
struct WideRow<Type::IQ4_XS> {
    __device__ static uint3 of(const uint4& r, int i) {
        return make_uint3(__float_as_uint(f16_to_f32(static_cast<uint16_t>(i == 0 ? r.x : r.y))),
                          static_cast<uint32_t>(static_cast<int>(r.z >> 16 * i & 0xffff) - 32), 0);
    }
    __device__ static float value(const uint3& w, int sum, int, float dx, float) {
        return __uint_as_float(w.x) * dx * static_cast<float>(sum * static_cast<int>(w.y));
    }
};

__host__ __device__ constexpr int brev3(int b) {  // bitrev5 of b < 8
    return (b & 1) << 4 | (b & 2) << 2 | (b & 4);
}
template <Type T, int kU>
struct WideK {
    static constexpr int kRes = kU / 2, kRows = kRes <= 48 ? 64 : 32, kRG = kRows / 32, kPass = 16 * 8 / kRG;
    static constexpr int kSteps = kRes / 2;                  // a group's (8 lanes') steps
    static constexpr int kSlot = Fmt<T>::kSums ? 608 : 576;  // a unit of 16 columns: q, d, then the sums
    // stages in a column group's ring: a divisor of a run's stages (a pass, a group, four lanes), so that every step's
    // stage is known when compiled
    static constexpr int kStages = kSteps / kRG % 4 == 0 ? 4 : 5;
    static constexpr int kFrag = kRows * kRes * 32, kRec = kRows * kRes * 12, kRing = 8 * kStages * kSlot;
    static constexpr int kChunk = kRows == 64 ? 1 : 2;  // blocks a raw chunk
    static constexpr int kRawPitch = (kChunk * Fmt<T>::kBytes + 15 + 15) / 16 * 16 + 16;
    static constexpr int kShared = kFrag + kRec + kU * 8 + kRing;
    static_assert(kRows * kRawPitch <= kRing && kU % (8 * kChunk) == 0 && kU % 4 == 0);
    static_assert(kSteps % kRG == 0);
    __host__ __device__ static constexpr int units(int b) {  // lane bitrev5(b) + lo's units (lo < 4)
        return (kU - brev3(b) + 31) / 32;
    }
    __host__ __device__ static constexpr int before(int b) {  // the group's steps before lane b's
        return b == 0 ? 0 : before(b - 1) + units(b - 1);
    }
};

template <Type T, int kU>
__global__ void __launch_bounds__(kWideThreads, 1) gemm_wide_k_kernel(GemmArgs a) {
    using F = Fmt<T>;
    using W = WideK<T, kU>;
    constexpr int kRes = W::kRes, kRows = W::kRows, kRG = W::kRG, kPass = W::kPass, kSlot = W::kSlot;
    constexpr int kPitch = W::kRawPitch;
    static_assert(W::kSteps % (kRG * W::kStages) == 0);
    extern __shared__ uint4 smem[];
    uint8_t* const frag = reinterpret_cast<uint8_t*>(smem);  // [rg][half's unit][m-tile][32 lanes][16 B]
    uint8_t* const rec = frag + W::kFrag;  // [rg][half's unit][g][m-tile][rows g, g + 8]: WideRow (12 B)
    uint32_t* const table = reinterpret_cast<uint32_t*>(rec + W::kRec);
    uint8_t* const ring = reinterpret_cast<uint8_t*>(table + 2 * kU);
    const int warp = threadIdx.x / kWarp, lane = threadIdx.x % kWarp, g = lane / 4, t = lane % 4;
    const int rg = warp % kRG, cg = warp / kRG;
    // Step k of half h, group gl (lanes bitrev5(b) + lo, lo = bitrev2(2 h + gl)) is that group's lanes' units in order:
    // their activations' offset, twice (the second time a pass on, for the issues ahead of the next pass)
    if (threadIdx.x < 4) {
        const int ga = threadIdx.x, lo = (ga >> 1) | (ga & 1) << 1;
        int k = ga / 2 * 2 * kRes + ga % 2 * W::kSteps;
        for (int b = 0; b < 8; ++b)
            for (int p = 0; p < W::units(b); ++p, ++k) {
                table[k] = static_cast<uint32_t>(brev3(b) + lo + 32 * p) * static_cast<uint32_t>(a.x.stride);
                table[k + kRes] = table[k] + kPass;
            }
    }
    const int row_items = (a.rows + kRows - 1) / kRows;
    const int items = row_items * ((a.x.columns + a.range - 1) / a.range);
    uint8_t* const pring = ring + cg * (W::kStages * kRG * kSlot);
    const uint8_t* const fw = frag + rg * kRes * 1024 + 16 * lane;
    const uint8_t* const rw = rec + rg * kRes * 384 + 48 * g;
    const auto sync_group = [&] {
        if constexpr (kRG == 2)
            asm volatile("bar.sync %0, 64;" ::"r"(1 + cg));
        else
            __syncwarp();
    };
    for (int item = blockIdx.x; item < items; item += gridDim.x) {
        const int row0 = item % row_items * kRows, first = item / row_items * a.range;  // range % kPass == 0
        const int last = min(first + a.range, a.x.columns);
        const int passes = (last - first + kPass - 1) / kPass, steps = passes * kRes;
        for (int h = 0; h < 2; ++h) {
            __syncthreads();  // the table (first item); the half before is done with the rows and the rings
            // ---- this half's units (u % 2 == h, kept as u / 2) of the item's rows, kChunk blocks at a time
            for (int c = 0; c < kU / (8 * W::kChunk); ++c) {
                const auto run_of = [&](int i) {
                    return a.w + int64_t{min(row0 + i, a.rows - 1)} * a.row_bytes + c * W::kChunk * F::kBytes;
                };
                for (int f = threadIdx.x; f < kRows * (kPitch / 16); f += kWideThreads) {
                    const int i = f / (kPitch / 16), j = f % (kPitch / 16);
                    const uint8_t* run = run_of(i);
                    const auto* src =
                        reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(run) & ~uintptr_t{15}) + 16 * j;
                    if (src < run + W::kChunk * F::kBytes)
                        copy16(ring + i * kPitch + 16 * j, src);
                }
                copy_commit();
                copy_wait<0>();
                __syncthreads();
                constexpr int kMine = 4 * W::kChunk;
                for (int task = threadIdx.x; task < kRows / 16 * kMine * kWarp; task += kWideThreads) {
                    const int l = task % kWarp, uu = task / kWarp % kMine, m = task / kWarp / kMine;
                    const int gg = l / 4, tt = l % 4, cu = 2 * uu + h, s = cu % 8, du = c * kMine + uu;
                    const int ia = 16 * m + gg, ib = ia + 8;
                    const uint8_t* ra =
                        ring + ia * kPitch + (reinterpret_cast<uintptr_t>(run_of(ia)) & 15) + cu / 8 * F::kBytes;
                    const uint8_t* rb =
                        ring + ib * kPitch + (reinterpret_cast<uintptr_t>(run_of(ib)) & 15) + cu / 8 * F::kBytes;
                    uint32_t a0, a1, a2, a3;
                    F::words(ra, s, tt, a0, a2);
                    F::words(rb, s, tt, a1, a3);
                    *reinterpret_cast<uint4*>(frag + ((m / 2 * kRes + du) * 2 + m % 2) * 512 + 16 * l) =
                        make_uint4(a0, a1, a2, a3);
                    if (tt == 0) {
                        const uint4 r = F::record(ra, rb, s);
                        auto* to = reinterpret_cast<uint3*>(rec + ((m / 2 * kRes + du) * 8 + gg) * 48 + m % 2 * 24);
                        to[0] = WideRow<T>::of(r, 0), to[1] = WideRow<T>::of(r, 1);
                    }
                }
                __syncthreads();  // the next chunk (or the rings) takes the raw rows' memory
            }
            // ---- the group's ring: stage S holds the half's steps kRG S .., this warp copying step kRG S + rg
            const uint8_t* const qb = a.x.q + (int64_t{first} + 16 * cg) * 32 + 16 * lane;
            const float* const db = a.x.d + first + 16 * cg + 4 * t;
            const int16_t* const xb16 = a.x.sum + first + 16 * cg + 8 * (lane % 2);
            const uint32_t* const ht = table + h * 2 * kRes;
            // stage S (stage `stage` of the ring) of pass `pass` (S < 2 kRes / kRG: up to the next pass's)
            const auto issue = [&](int pass, int S, int stage) {
                const int at = S * kRG + rg;
                const uint32_t cell = ht[at] + static_cast<uint32_t>(pass * kPass);
                uint8_t* slot = pring + stage * (kRG * kSlot) + rg * kSlot;
                // a pass's last column groups past the columns are not read (past the padding, the sums' end)
                const bool in = pass * kRes + at < steps && first + (pass + at / kRes) * kPass + 16 * cg < last;
                copy16_if(slot + 16 * lane, qb + int64_t{cell} * 32, in);
                copy16_if(slot + 512 + 16 * t, db + cell, in && lane < 4);
                if constexpr (F::kSums)
                    copy16_if(slot + 576 + 16 * (lane % 2), xb16 + cell, in && lane / 2 == 2);
                copy_commit();
            };
#pragma unroll
            for (int S = 0; S < W::kStages; ++S)
                issue(0, S, S);
            copy_wait<W::kStages - 1>();
            sync_group();
            for (int pass = 0; pass < passes; ++pass) {
                const int col0 = first + pass * kPass;
                const auto out_at = [&](int o) {  // y's index of output o of this thread (-1: past the rows or columns)
                    const int row = row0 + 32 * rg + 16 * (o / 8) + g + 8 * (o % 4 / 2);
                    const int col = col0 + 16 * cg + 8 * (o / 4 % 2) + 2 * t + o % 2;
                    return row < a.rows && col < last ? int64_t{col} * a.rows + row : int64_t{-1};
                };
                // [level][m-tile * 2 + n-tile][q]: the tree's pending nodes (short_fold), and a lane's sum
                float node[5][4][4], s[4][4];
                if (h == 1)  // the even lanes' subtree waits at level 4
#pragma unroll
                    for (int o = 0; o < 16; ++o) {
                        const int64_t at = out_at(o);
                        node[4][o / 4][o % 4] = at >= 0 ? a.y[at] : 0.0f;
                    }
#pragma unroll 1
                for (int gl = 0; gl < 2; ++gl) {
                    const int ga = 2 * h + gl, lo = (ga >> 1) | (ga & 1) << 1;
                    const uint8_t* const fl = fw + lo / 2 * 1024;
                    const uint8_t* const rl = rw + lo / 2 * 384;
                    const int s0 = gl * (W::kSteps / kRG);  // the group's first stage in the pass
#pragma unroll
                    for (int b = 0; b < 8; ++b) {
#pragma unroll
                        for (int o = 0; o < 16; ++o)
                            s[o / 4][o % 4] = 0.0f;
#pragma unroll(kRG == 1 ? 1 : 3)
                        for (int p = 0; p < W::units(b); ++p) {  // the lane's unit bitrev5(b) + lo + 32 p
                            const int k = W::before(b) + p, du = (brev3(b) + 32 * p) / 2;
                            const uint8_t* st = pring + k / kRG % W::kStages * (kRG * kSlot) + k % kRG * kSlot;
                            const uint4 a0 = *reinterpret_cast<const uint4*>(fl + du * 1024);
                            const uint4 a1 = *reinterpret_cast<const uint4*>(fl + du * 1024 + 512);
                            uint3 w[4];  // rows g, g + 8, g + 16, g + 24
                            {
                                const uint4* rp = reinterpret_cast<const uint4*>(rl + du * 384);
                                const uint4 r0 = rp[0], r1 = rp[1], r2 = rp[2];
                                w[0] = make_uint3(r0.x, r0.y, r0.z), w[1] = make_uint3(r0.w, r1.x, r1.y);
                                w[2] = make_uint3(r1.z, r1.w, r2.x), w[3] = make_uint3(r2.y, r2.z, r2.w);
                            }
                            uint2 xb[2];
                            float2 dx[2];
                            float xs[2][2] = {};
#pragma unroll
                            for (int n = 0; n < 2; ++n) {
                                xb[n] = *reinterpret_cast<const uint2*>(st + (8 * n + g) * 32 + 8 * t);
                                dx[n] = *reinterpret_cast<const float2*>(st + 512 + (8 * n + 2 * t) * 4);
                                if constexpr (F::kSums) {
                                    const uint32_t two =
                                        *reinterpret_cast<const uint32_t*>(st + 576 + (8 * n + 2 * t) * 2);
                                    xs[n][0] = static_cast<float>(static_cast<int16_t>(two & 0xffff));
                                    xs[n][1] = static_cast<float>(static_cast<int16_t>(two >> 16));
                                }
                            }
                            int h0[2][2][4], h1[2][2][4] = {};
#pragma unroll
                            for (int mm = 0; mm < 2; ++mm)
#pragma unroll
                                for (int n = 0; n < 2; ++n) {
                                    const uint4 fr = mm == 0 ? a0 : a1;
                                    if constexpr (F::kHalves) {
                                        mma16(h0[mm][n], fr.x, fr.y, xb[n].x);
                                        mma16(h1[mm][n], fr.z, fr.w, xb[n].y);
                                    } else {
                                        mma32(h0[mm][n], fr, xb[n]);
                                    }
                                }
                            if (k % kRG == kRG - 1) {  // the stage is read: wait for the next one
                                copy_wait<W::kStages - 2>();
                                sync_group();
                                issue(pass, s0 + k / kRG + W::kStages, k / kRG % W::kStages);
                            }
#pragma unroll
                            for (int mm = 0; mm < 2; ++mm)
#pragma unroll
                                for (int n = 0; n < 2; ++n)
#pragma unroll
                                    for (int q = 0; q < 4; ++q) {
                                        s[mm * 2 + n][q] +=
                                            WideRow<T>::value(w[mm * 2 + q / 2], h0[mm][n][q], h1[mm][n][q],
                                                              q % 2 == 0 ? dx[n].x : dx[n].y, xs[n][q % 2]);
                                    }
                        }
                        // lane 8 ga + b completes its trailing ones' levels: b's, and at b == 7 ga's above them
                        constexpr int kLevels[8] = {0, 1, 0, 2, 0, 1, 0, 3};
                        if (kLevels[b] == 0)
                            short_fold<0>(node, s);
                        else if (kLevels[b] == 1)
                            short_fold<1>(node, s);
                        else if (kLevels[b] == 2)
                            short_fold<2>(node, s);
                        else if (ga == 1)
                            short_fold<4>(node, s);
                        else if (ga == 3)
                            short_fold<5>(node, s);  // s: the butterfly's total
                        else
                            short_fold<3>(node, s);
                    }
                }
#pragma unroll
                for (int o = 0; o < 16; ++o) {
                    const int64_t at = out_at(o);
                    if (at >= 0)
                        a.y[at] = h == 0 ? node[4][o / 4][o % 4] : s[o / 4][o % 4];
                }
            }
            copy_wait<0>();
        }
    }
}

// A wide kernel, one block an SM. Matrices of few row items split the columns, so that every SM has an item.
template <typename W>
void launch_wide(void (*kernel)(GemmArgs), GemmArgs a, cudaStream_t stream) {
    static int sms = 0;
    if (sms == 0) {
        TORCH_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
        TORCH_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, W::kShared));
    }
    const int row_items = (a.rows + W::kRows - 1) / W::kRows, ranges = (sms + row_items - 1) / row_items;
    a.range = (a.x.columns + ranges - 1) / ranges;
    a.range = (a.range + W::kPass - 1) / W::kPass * W::kPass;
    kernel<<<sms, kWideThreads, W::kShared, stream>>>(a);
}
template <Type T, int kU>
void launch_wide_k(const GemmArgs& a, cudaStream_t stream) {
    launch_wide<WideK<T, kU>>(gemm_wide_k_kernel<T, kU>, a, stream);
}
// Rows of 2,048, 2,560, 4,096 or 6,144 values (`cols`).
template <Type T>
void launch_wide_k(int cols, const GemmArgs& a, cudaStream_t stream) {
    return cols == 2048   ? launch_wide_k<T, 64>(a, stream)
           : cols == 2560 ? launch_wide_k<T, 80>(a, stream)
           : cols == 4096 ? launch_wide_k<T, 128>(a, stream)
                          : launch_wide_k<T, 192>(a, stream);
}

// ---- Routed experts' gate and up with their SwiGLU in one launch (Q6_K or IQ rows of 2,048 values) ----
//
// Item i is listed expert i / (rows / 32)'s FF rows 32 (i % (rows / 32)) .. + 31, one unit of h: so every block takes
// one row block of each expert, whatever the buckets' sizes. The item's 32 rows of gate and of up are decoded into
// shared memory (128 KB); its eight raw Q6_K chunks (a block of each of the 64 rows) are read at once, chunk c landing
// where chunk c + 1's fragments go (the last in the rings), rows 240 bytes apart so that a warp's loads of 8 rows fall
// in distinct banks, and each chunk is decoded as it lands. Warp (cg, mt) of 16 then holds rows 16 mt .. 16 mt + 15 of
// both matrices for 8 slots of each 64-slot pass (2 mma tiles, 8 outputs a thread, so 16 warps fit an SM) and runs each
// output's whole canonical order in registers as gemm_wide_kernel does; the two warps of a slot group share its
// cp.async ring, met by a named barrier. h = silu(gate) * up and its Q8 unit then go out as expert_h_columns writes
// them, the pair meeting on each slot's maximum and integer sum, with no gate and up outputs. Measured (Orin, one
// Qwen4-35B-A3B layer, 4,096 tokens x 8 routes, skewed buckets, 2026-12-08): gate, up and expert_h_columns 22.9 ms ->
// 18.5 ms; 16 warps of 8 slots instead of 8 of 16, and the block groups' staggered starts (2026-12-28): 18.2 -> 16.6
// ms. The IQ formats (blocks of 256 values) take the same items, their outputs made with Fmt::value.
struct SwigluArgs {
    const uint8_t* const* gate;
    const uint8_t* const* up;
    ExpertBuckets b;
    int rows;
    int64_t row_bytes;
    Q8Columns x, h;
};
constexpr int kSwRows = 32, kSwUnits = 64, kSwThreads = 512, kSwPass = 64;  // a pair: 8 slots a pass
constexpr int kSwSlot = 288;                                                // a unit of 8 slots: q (256 B), then d
constexpr int kSwStage = 2, kSwStages = 4;  // units a stage (one a warp of the pair), stages a pair's ring
// groups of blocks that start at different experts, so that their raw rows are not all read at once (measured
// 2026-12-28: -5% with 8 groups; 16 thrash the L2 with activations; the down rows' gemm_short_kernel gained nothing)
constexpr int kSwPhases = 8;
constexpr int kSwTile = kSwUnits * 512;  // a 16-row tile's fragments: [unit][32 lanes][16 B]
constexpr int kSwScale = kSwUnits * 8 * 16, kSwD = kSwUnits / 8 * 8 * 32;
constexpr int kSwMax = 8 * 2 * 8 * 8, kSwOut = 8 * 8 * 32, kSwRing = 8 * kSwStages * kSwStage * kSwSlot;
constexpr int kSwShared = 4 * kSwTile + kSwScale + kSwD + kSwUnits * 4 + kSwMax + kSwOut + kSwRing;
static_assert(64 * 240 <= kSwRing, "the last raw chunk is staged in the rings");
template <Type T>
constexpr int kSwPitch = T == Type::Q6_K ? 240 : 144;  // a staged raw block's row pitch

// Byte k of w as a signed int: prmt's selector nibble k + 8 replicates the byte's sign (__byte_perm drops that bit).
template <int k>
__device__ __forceinline__ int signed_byte(uint32_t w) {
    int d;
    asm("prmt.b32 %0, %1, 0, %2;" : "=r"(d) : "r"(w), "n"(k | (8 + k) << 4 | (8 + k) << 8 | (8 + k) << 12));
    return d;
}

template <Type T>
__global__ void __launch_bounds__(kSwThreads, 1) gemm_swiglu_kernel(SwigluArgs a) {
    using F = Fmt<T>;
    constexpr int kPitch = kSwPitch<T>;
    static_assert(F::kUnits == 8 && (F::kBytes + 30) / 16 * 16 <= kPitch && 16 * kPitch <= 4096);
    extern __shared__ uint4 smem[];
    uint8_t* const frag = reinterpret_cast<uint8_t*>(smem);  // tiles [matrix][m-tile]: [unit][32 lanes][16 B]
    uint32_t* const scale = reinterpret_cast<uint32_t*>(frag + 4 * kSwTile);      // [unit][g][m-tile][matrix]
    float2* const dq = reinterpret_cast<float2*>(frag + 4 * kSwTile + kSwScale);  // [Q6_K block][g][m-tile][matrix]
    uint32_t* const table = reinterpret_cast<uint32_t*>(frag + 4 * kSwTile + kSwScale + kSwD);
    float2* const maxes = reinterpret_cast<float2*>(table + kSwUnits);  // [pair][m-tile][slot]: (maximum, sum)
    uint8_t* const out = reinterpret_cast<uint8_t*>(maxes) + kSwMax;    // [pair][slot][32 B]
    uint8_t* const ring = out + kSwOut;
    const int warp = threadIdx.x / kWarp, lane = threadIdx.x % kWarp, g = lane / 4, t = lane % 4;
    const int mt = warp % 2, cg = warp / 2;  // rows 16 mt .. of both matrices, slots 16 cg .. of a pass
    for (int k = threadIdx.x; k < kSwUnits; k += kSwThreads)  // step k: lane bitrev5(k / 2)'s unit k % 2
        table[k] = ((__brev(static_cast<unsigned>(k / 2)) >> 27) + 32 * (k % 2)) * static_cast<uint32_t>(a.x.stride);
    const int per = a.rows / kSwRows, items = *a.b.n_list * per;
    uint8_t* const pring = ring + cg * (kSwStages * kSwStage * kSwSlot);
    const auto sync_pair = [&] { asm volatile("bar.sync %0, 64;" ::"r"(1 + cg)); };
    for (int item = blockIdx.x; item < items; item += gridDim.x) {
        // when every block takes one row block of each expert, its group (kSwPhases) starts at its own expert
        const int n_list = items / per, pos = item / per;
        const int at =
            gridDim.x % per == 0 ? (pos + static_cast<int>(blockIdx.x) % kSwPhases * n_list / kSwPhases) % n_list : pos;
        const int e = a.b.list[at], row0 = item % per * kSwRows;
        const int first = a.b.first[e], count = a.b.counts[e];
        if (count == 0)
            continue;     // an unrouted expert of a read-ahead pass (the whole block)
        __syncthreads();  // the table (first item); the item before is done with the fragments and the rings
        const uint8_t *const gate = a.gate[e] + row0 * a.row_bytes, *const up = a.up[e] + row0 * a.row_bytes;
        const auto row_of = [&](int r) { return (r < 32 ? gate : up) + (r % 32) * a.row_bytes; };  // gate's 32, up's
        const auto staged = [&](int c, int r) {  // raw chunk c of row r
            return c < 7 ? frag + r / 16 * kSwTile + (c + 1) * 4096 + r % 16 * kPitch : ring + r * kPitch;
        };
        // this thread copies row tid / 8's lines tid % 8 + 8 k of each chunk (15 lines of 16 B hold a Q6_K block from
        // its offset)
        const int crow = static_cast<int>(threadIdx.x) / 8, cline = static_cast<int>(threadIdx.x) % 8;
        const uint8_t* const crun = row_of(crow);
        for (int c = 0; c < 8; ++c) {
            const uint8_t* run = crun + F::kBytes * c;
            const uint8_t* base = run - (reinterpret_cast<uintptr_t>(run) & 15);
            uint8_t* const dst = staged(c, crow);
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int j = cline + 8 * k;
                if (base + 16 * j < run + F::kBytes)
                    copy16(dst + 16 * j, base + 16 * j);
            }
            copy_commit();
        }
        // a block's offset in its 16-byte line, per matrix: rows are 8 blocks apart (a multiple of 16 bytes)
        const auto off_gate = static_cast<int>(reinterpret_cast<uintptr_t>(gate) & 15);
        const auto off_up = static_cast<int>(reinterpret_cast<uintptr_t>(up) & 15);
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            if (c == 0)
                copy_wait<7>();
            else if (c == 1)
                copy_wait<6>();
            else if (c == 2)
                copy_wait<5>();
            else if (c == 3)
                copy_wait<4>();
            else if (c == 4)
                copy_wait<3>();
            else if (c == 5)
                copy_wait<2>();
            else if (c == 6)
                copy_wait<1>();
            else
                copy_wait<0>();
            __syncthreads();  // chunk c is in; chunk c - 1 is decoded, so its memory takes chunk c's fragments
#pragma unroll
            for (int tk = 0; tk < 2; ++tk) {  // [matrix][m-tile]: rows 16 tile + g, + 8; unit 8 c + warp % 8
                const int tile = 2 * (warp / 8) + tk;
                const int s = warp % 8, o = ((tile < 2 ? off_gate : off_up) + F::kBytes * c) & 15;
                // rows 240 bytes apart (60 words: 28 banks on), 144 for the IQ formats' shorter blocks (36 words: 4
                // banks on), so the 8 rows of a warp's loads fall in distinct banks
                const uint8_t* ra =
                    (c < 7 ? frag + tile * kSwTile + (c + 1) * 4096 : ring + tile * 16 * kPitch) + g * kPitch + o;
                const uint8_t* rb = ra + 8 * kPitch;
                uint32_t a0, a1, a2, a3;
                F::words(ra, s, t, a0, a2);
                F::words(rb, s, t, a1, a3);
                const int u = 8 * c + s, slot = tile % 2 * 2 + tile / 2;  // [m-tile][matrix]
                *reinterpret_cast<uint4*>(frag + tile * kSwTile + u * 512 + 16 * lane) = make_uint4(a0, a1, a2, a3);
                if (t == 0) {
                    scale[(u * 8 + g) * 4 + slot] = F::record(ra, rb, s).z;
                    if constexpr (T == Type::Q6_K) {
                        if (s == 0)
                            dq[(c * 8 + g) * 4 + slot] =
                                make_float2(f16_to_f32(static_cast<uint16_t>(load_u16(ra + 208))),
                                            f16_to_f32(static_cast<uint16_t>(load_u16(rb + 208))));
                    } else if (s == 0) {  // the IQ formats keep their records' F16 bits, for Fmt::value
                        const uint4 r = F::record(ra, rb, s);
                        dq[(c * 8 + g) * 4 + slot] = make_float2(__uint_as_float(r.x), __uint_as_float(r.y));
                    }
                }
            }
        }
        __syncthreads();  // the fragments are in; the rings are the pairs' again
        // ---- the pair's slots first + 8 cg + 64 p; stage S holds steps 2 S, 2 S + 1, this warp copying 2 S + mt
        const int last = first + count, passes = count > 8 * cg ? (count - 8 * cg + kSwPass - 1) / kSwPass : 0;
        const int steps = passes * kSwUnits;
        const uint8_t* const qb = a.x.q + (int64_t{first} + 8 * cg) * 32 + 16 * lane;
        const float* const db = a.x.d + first + 8 * cg + 4 * t;
        const auto issue = [&](int S) {
            const int T = S * kSwStage + mt;
            const uint32_t cell = table[T % kSwUnits] + static_cast<uint32_t>(T / kSwUnits * kSwPass);
            uint8_t* slot = pring + S % kSwStages * (kSwStage * kSwSlot) + mt * kSwSlot;
            copy16_if(slot + 16 * lane, qb + int64_t{cell} * 32, T < steps && lane < 16);
            copy16_if(slot + 256 + 16 * t, db + cell, T < steps && lane < 2);
            copy_commit();
        };
        if (passes > 0) {
#pragma unroll
            for (int S = 0; S < kSwStages; ++S)
                issue(S);
            copy_wait<kSwStages - 1>();
            sync_pair();
        }
        const uint8_t* const fg = frag + mt * kSwTile + 16 * lane;  // gate's tile; up's is 2 tiles on
        const uint2* const sw = reinterpret_cast<const uint2*>(scale + 4 * g + 2 * mt);
        const float4* const dw = reinterpret_cast<const float4*>(dq + 4 * g + 2 * mt);
        for (int pass = 0; pass < passes; ++pass) {
            const int col0 = first + pass * kSwPass + 8 * cg;
            float node[5][2][4], s[2][4];  // [level][matrix][q]
#pragma unroll 1
            for (int ga = 0; ga < 4; ++ga) {
                const int lo = (ga >> 1) | (ga & 1) << 1;  // group ga's lanes: bitrev5(b) + lo
#pragma unroll
                for (int b = 0; b < 8; ++b) {
#pragma unroll
                    for (int o = 0; o < 8; ++o)
                        s[o / 4][o % 4] = 0.0f;
#pragma unroll
                    for (int p = 0; p < 2; ++p) {  // the lane's units, in order
                        const int step = 2 * b + p;
                        const int u = static_cast<int>(__brev(static_cast<unsigned>(b)) >> 27) + lo + 32 * p;
                        const uint8_t* st =
                            pring + step / kSwStage % kSwStages * (kSwStage * kSwSlot) + step % kSwStage * kSwSlot;
                        const uint4 fr[2] = {*reinterpret_cast<const uint4*>(fg + u * 512),
                                             *reinterpret_cast<const uint4*>(fg + 2 * kSwTile + u * 512)};
                        const uint2 sc = sw[16 * u];
                        const float4 dd = dw[16 * (u / 8)];
                        const uint2 xb = *reinterpret_cast<const uint2*>(st + g * 32 + 8 * t);
                        const float2 dx = *reinterpret_cast<const float2*>(st + 256 + 2 * t * 4);
                        int h0[2][4], h1[2][4] = {};
#pragma unroll
                        for (int mi = 0; mi < 2; ++mi) {
                            if constexpr (F::kHalves) {
                                mma16(h0[mi], fr[mi].x, fr[mi].y, xb.x);
                                mma16(h1[mi], fr[mi].z, fr[mi].w, xb.y);
                            } else {
                                mma32(h0[mi], fr[mi], xb);
                            }
                        }
                        if (step % kSwStage == kSwStage - 1) {  // the stage is read: wait for the next one
                            copy_wait<kSwStages - 2>();
                            sync_pair();
                            issue(pass * (kSwUnits / kSwStage) + (16 * ga + step) / kSwStage + kSwStages);
                        }
                        if constexpr (T != Type::Q6_K) {  // Fmt::value of matrix mi's record for rows g, g + 8
#pragma unroll
                            for (int mi = 0; mi < 2; ++mi) {
                                const uint4 r =
                                    make_uint4(__float_as_uint(mi == 0 ? dd.x : dd.z),
                                               __float_as_uint(mi == 0 ? dd.y : dd.w), mi == 0 ? sc.x : sc.y, 0);
#pragma unroll
                                for (int q = 0; q < 4; ++q)
                                    s[mi][q] += F::value(r, q / 2, h0[mi][q], h1[mi][q], q % 2 == 0 ? dx.x : dx.y, 0);
                            }
                            continue;
                        }
                        // the two int8 scales of rows g (bytes 0, 1) and g + 8 (bytes 2, 3), sign-extended
                        int sv[2][4];
#pragma unroll
                        for (int mi = 0; mi < 2; ++mi) {
                            const uint32_t w = mi == 0 ? sc.x : sc.y;
                            sv[mi][0] = signed_byte<0>(w);
                            sv[mi][1] = signed_byte<1>(w);
                            sv[mi][2] = signed_byte<2>(w);
                            sv[mi][3] = signed_byte<3>(w);
                        }
                        const float ds[2][2] = {{dd.x, dd.y}, {dd.z, dd.w}};
#pragma unroll
                        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                const int i = q / 2;
                                // Fmt<Q6_K>::value: d * dx * float(sc0 * h0 + sc1 * h1), as the one-column kernel
                                s[mi][q] +=
                                    ds[mi][i] * (q % 2 == 0 ? dx.x : dx.y) *
                                    static_cast<float>(sv[mi][2 * i] * h0[mi][q] + sv[mi][2 * i + 1] * h1[mi][q]);
                            }
                    }
                    constexpr int kLevels[8] = {0, 1, 0, 2, 0, 1, 0, 3};  // as gemm_wide_kernel
                    if (kLevels[b] == 0)
                        short_fold<0>(node, s);
                    else if (kLevels[b] == 1)
                        short_fold<1>(node, s);
                    else if (kLevels[b] == 2)
                        short_fold<2>(node, s);
                    else if (ga == 1)
                        short_fold<4>(node, s);
                    else if (ga == 3)
                        short_fold<5>(node, s);
                    else
                        short_fold<3>(node, s);
                }
            }
            // h = silu(gate) * up for this warp's rows 16 mt + 8 i + g of slots 2 t + c, quantized as
            // expert_h_columns quantizes a unit: the pair meets on each slot's maximum, then on its integer sum
            float hv[4];
            float amax[2];
#pragma unroll
            for (int q = 0; q < 4; ++q)
                hv[q] = silu(s[0][q]) * s[1][q];
            float2* const mx = maxes + cg * 16;  // [m-tile][8 slots]
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                float m = fmaxf(fabsf(hv[c]), fabsf(hv[2 + c]));
#pragma unroll
                for (int off = 4; off < kWarp; off *= 2)  // the 8 lanes of the slot
                    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
                amax[c] = m;
                if (g == 0)
                    mx[mt * 8 + 2 * t + c].x = m;
            }
            sync_pair();
            uint8_t* const po = out + cg * 256;  // [8 slots][32 B]
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int col = 2 * t + c;
                const float m = fmaxf(amax[c], mx[(1 - mt) * 8 + col].x), d = m / 127.0f;
                int sum = 0;
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int x = m == 0.0f ? 0 : static_cast<int>(roundf(hv[2 * i + c] / d));
                    const int v = 16 * mt + 8 * i + g, w = v / 4;  // value v: word w, stored 0, 4, 1, 5, ...
                    po[col * 32 + 4 * (w < 4 ? 2 * w : 2 * w - 7) + v % 4] =
                        static_cast<uint8_t>(static_cast<int8_t>(x));
                    sum += x;
                }
#pragma unroll
                for (int off = 4; off < kWarp; off *= 2)
                    sum += __shfl_xor_sync(0xffffffffu, sum, off);
                if (g == 0)
                    mx[mt * 8 + col].y = __int_as_float(sum);
                amax[c] = d;
            }
            sync_pair();  // the pair's bytes and sums are in
            const int64_t unit = int64_t{row0 / kSwRows} * a.h.stride;
            if (lane < 8 && col0 + 4 * mt + lane / 2 < last)  // warp mt stores slots 4 mt .. 4 mt + 3
                *reinterpret_cast<uint4*>(a.h.q + (unit + col0 + 4 * mt + lane / 2) * 32 + 16 * (lane % 2)) =
                    *reinterpret_cast<const uint4*>(po + (4 * mt + lane / 2) * 32 + 16 * (lane % 2));
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int col = 2 * t + c;
                if (g == 0 && t / 2 == mt && col0 + col < last) {
                    a.h.d[unit + col0 + col] = f16_to_f32(__half_as_ushort(__float2half_rn(amax[c])));
                    a.h.sum[unit + col0 + col] =
                        static_cast<int16_t>(__float_as_int(mx[col].y) + __float_as_int(mx[8 + col].y));
                }
            }
        }
        copy_wait<0>();
    }
}

// Buckets (gemm.h): block e counts expert e's routes; one block turns the counts into bucket starts (padded to
// multiples of 8 slots) and the list of routed experts; block e then writes its routes' slots in route order, marks its
// padding, adds its count to the route counts and stamps it with the window stamp of its last route.
constexpr int kBucketThreads = 256;

// h = silu(g) * u (as swiglu) of the real slots of each expert in b's list, quantized (as quantize_q8) into out's
// column layout (as q8_to_columns): one thread a (slot, unit), one block a listed expert. A thread quantizes its 32
// values as quantize_q8_block does across a warp: the same per-value arithmetic, and the maximum and the integer sum
// do not depend on order.
__global__ void expert_h_columns_kernel(const float* g, const float* u, ExpertBuckets b, Q8Columns out) {
    if (static_cast<int>(blockIdx.x) >= *b.n_list)
        return;
    const int e = b.list[blockIdx.x], first = b.first[e], tasks = b.counts[e] * out.units;
    for (int task = threadIdx.x; task < tasks; task += kBucketThreads) {
        const int s = first + task / out.units, unit = task % out.units;
        const int64_t i = (int64_t{s} * out.units + unit) * 32;
        const auto* g4 = reinterpret_cast<const float4*>(g + i);
        const auto* u4 = reinterpret_cast<const float4*>(u + i);
        float v[32];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float4 a = g4[k], c = u4[k];
            v[4 * k] = silu(a.x) * c.x, v[4 * k + 1] = silu(a.y) * c.y;
            v[4 * k + 2] = silu(a.z) * c.z, v[4 * k + 3] = silu(a.w) * c.w;
        }
        float amax = fabsf(v[0]);
#pragma unroll
        for (int k = 1; k < 32; ++k)
            amax = fmaxf(amax, fabsf(v[k]));
        const float d = amax / 127.0f;
        uint32_t q[8] = {};
        int sum = 0;
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            const int x = amax == 0.0f ? 0 : static_cast<int>(roundf(v[k] / d));
            sum += x;
            q[k / 4] |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(x))) << 8 * (k % 4);
        }
        const int64_t at = int64_t{unit} * out.stride + s;
        auto* o = reinterpret_cast<uint4*>(out.q + at * 32);
        o[0] = make_uint4(q[0], q[4], q[1], q[5]);
        o[1] = make_uint4(q[2], q[6], q[3], q[7]);
        out.d[at] = f16_to_f32(__half_as_ushort(__float2half_rn(d)));
        out.sum[at] = static_cast<int16_t>(sum);
    }
}

__global__ void bucket_count_kernel(const int32_t* ids, int routes, int32_t* counts) {
    __shared__ int partial[kBucketThreads / kWarp];
    int n = 0;
    for (int r = threadIdx.x; r < routes; r += kBucketThreads)
        n += ids[r] == static_cast<int>(blockIdx.x);
    for (int offset = 16; offset > 0; offset >>= 1)
        n += __shfl_xor_sync(0xffffffffu, n, offset);
    if (threadIdx.x % kWarp == 0)
        partial[threadIdx.x / kWarp] = n;
    __syncthreads();
    if (threadIdx.x == 0) {
        int total = 0;
        for (int w = 0; w < kBucketThreads / kWarp; ++w)
            total += partial[w];
        counts[blockIdx.x] = total;
    }
}

__global__ void bucket_scan_kernel(int n_expert, ExpertBuckets b) {
    if (threadIdx.x != 0)
        return;
    int at = 0, listed = 0;
    for (int e = 0; e < n_expert; ++e) {
        b.first[e] = at;
        at += (b.counts[e] + 7) / 8 * 8;
        if (b.counts[e] > 0)
            b.list[listed++] = e;
    }
    *b.n_list = listed;
}

__global__ void bucket_fill_kernel(const int32_t* ids, int routes, int k, ExpertBuckets b, int layer, int n_expert,
                                   const int32_t* pos, unsigned long long* route_counts, uint32_t* last_use) {
    __shared__ int offsets[kBucketThreads / kWarp];
    const int e = static_cast<int>(blockIdx.x), lane = threadIdx.x % kWarp, warp = threadIdx.x / kWarp;
    const int start = b.first[e], count = b.counts[e];
    if (count == 0)
        return;
    int placed = 0, last_route = 0;
    for (int base = 0; base < routes; base += kBucketThreads) {
        const int r = base + static_cast<int>(threadIdx.x);
        const bool mine = r < routes && ids[r] == e;
        const unsigned ballot = __ballot_sync(0xffffffffu, mine);
        if (lane == 0)
            offsets[warp] = __popc(ballot);
        __syncthreads();
        int before = placed;
        for (int w = 0; w < warp; ++w)
            before += offsets[w];
        if (mine) {
            b.slot_route[start + before + __popc(ballot & ((1u << lane) - 1u))] = r;
            last_route = r;
        }
        for (int w = 0; w < kBucketThreads / kWarp; ++w)
            placed += offsets[w];
        __syncthreads();  // offsets is the next round's
    }
    for (int i = count + static_cast<int>(threadIdx.x); i < (count + 7) / 8 * 8; i += kBucketThreads)
        b.slot_route[start + i] = -1;
    // the window stamp of the expert's last route: its 8-column group's first position + 1, as feeding windows of 8
    // from the chunk's start stamps it (expert_gate)
    for (int offset = 16; offset > 0; offset >>= 1)
        last_route = max(last_route, __shfl_xor_sync(0xffffffffu, last_route, offset));
    __syncthreads();
    if (lane == 0)
        offsets[warp] = last_route;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 0; w < kBucketThreads / kWarp; ++w)
            last_route = max(last_route, offsets[w]);
        const int64_t at = int64_t{layer} * n_expert + e;
        route_counts[at] += static_cast<unsigned long long>(count);
        last_use[at] = static_cast<uint32_t>(*pos + last_route / k / 8 * 8) + 1u;
    }
}

// A block gathers 32 slots x 8 units through shared memory: it reads each slot's 8 BlockQ8 (72 words in a row of its
// route's column), then writes each unit's 32 slots in a row. A null slot_route re-lays columns in order (slot s is
// column s: q8_to_columns).
constexpr int kGatherSlots = 32, kGatherUnits = 8, kGatherWords = kGatherUnits * 9, kGatherPitch = kGatherWords + 1;
__global__ void q8_gather_kernel(const BlockQ8* x, int units, const int32_t* slot_route, int k, Q8Columns out) {
    __shared__ uint32_t tile[kGatherSlots * kGatherPitch];  // [slot][BlockQ8 words], pitch 73: no bank conflicts
    __shared__ int32_t routes[kGatherSlots];
    const int s0 = static_cast<int>(blockIdx.x) * kGatherSlots, u0 = static_cast<int>(blockIdx.y) * kGatherUnits;
    const int t = static_cast<int>(threadIdx.x);
    if (t < kGatherSlots)
        routes[t] = s0 + t >= out.columns ? -1 : slot_route ? slot_route[s0 + t] : s0 + t;
    __syncthreads();
    const int words = min(kGatherUnits, units - u0) * 9;
    for (int w = t; w < kGatherSlots * kGatherWords; w += kBucketThreads) {
        const int j = w / kGatherWords, wi = w % kGatherWords, r = routes[j];
        if (r >= 0 && wi < words)
            tile[j * kGatherPitch + wi] = reinterpret_cast<const uint32_t*>(x + int64_t{r / k} * units + u0)[wi];
    }
    __syncthreads();
    const int j = t % kGatherSlots, s = s0 + j, u = u0 + t / kGatherSlots;  // a warp: one unit's 32 slots
    if (s >= out.columns || u >= units)
        return;
    const int64_t at = int64_t{u} * out.stride + s;
    auto* o = reinterpret_cast<uint4*>(out.q + at * 32);
    if (routes[j] < 0) {  // padding
        o[0] = o[1] = make_uint4(0, 0, 0, 0);
        out.d[at] = 0.0f;
        out.sum[at] = 0;
        return;
    }
    const uint32_t* b = tile + j * kGatherPitch + (u - u0) * 9;  // d and sum, then the 8 words of q
    o[0] = make_uint4(b[1], b[5], b[2], b[6]);
    o[1] = make_uint4(b[3], b[7], b[4], b[8]);
    out.d[at] = f16_to_f32(static_cast<uint16_t>(b[0] & 0xffff));
    out.sum[at] = static_cast<int16_t>(b[0] >> 16);
}

// ---- BF16 (gemm.h) ----
constexpr int kBfRows = 64, kBfCols = 64, kBfThreads = 256, kBfStage = 8;  // chunks staged at a time
constexpr uint16_t kBfLast = 0x8000;  // in the pass sequence: the chunk ends its pass

struct BfArgs {
    const uint8_t *w, *w2;    // rows r < rows from w (into y), the rest from w2 (into y2): a pair shares the launch
    int rows, total, chunks;  // chunks of 8 values a row
    int end;                  // gemm_bf16_kernel stores rows < end; gemm_bf16_few_kernel the rest
    const float* x;
    float *y, *y2;
    int columns;
    float silu_scale;               // non-zero: w's rows store silu(silu_scale * sum)
    const uint4* packed = nullptr;  // pack_bf16_tiles's weights
};

// Store the same 16-byte chunks in the order the product reads them across rows: a 64-row tile's chunk j is 64
// consecutive chunks.
__global__ void pack_bf16_tiles(BfArgs a, uint4* out) {
    constexpr int tile = 16, pitch = kBfRows;
    __shared__ uint4 values[tile][tile + 1];
    const int x = threadIdx.x % tile, y = threadIdx.x / tile;
    const int chunk0 = blockIdx.x * tile, row0 = blockIdx.y * tile;
    const int width = a.chunks;
    const int row = min(row0 + y, a.total - 1);
    const uint4* const src = row < a.rows ? reinterpret_cast<const uint4*>(a.w) + int64_t{row} * width
                                          : reinterpret_cast<const uint4*>(a.w2) + int64_t{row - a.rows} * width;
    if (chunk0 + x < width)
        values[y][x] = src[chunk0 + x];
    __syncthreads();
    if (chunk0 + y < width)
        out[(int64_t{row0 / pitch} * width + chunk0 + y) * pitch + row0 % pitch + x] = values[x][y];
}

__device__ __forceinline__ float bf16_value(uint32_t v) {
    return __uint_as_float(v << 16);
}

// One stage of chunks in shared memory, value-major: a thread's 4 rows and 4 columns at one value are one 8-byte and
// one 16-byte load.
struct BfStage {
    uint16_t w[kBfStage * 8][kBfRows];
    float x[kBfStage * 8][kBfCols];
};

// A thread's share of a stage's loads: 2 weight chunks (16 B, rows f % 64 for f = tid, tid + 256) and 4 activation
// half-chunks (16 B, columns f % 64), consecutive threads on consecutive rows and columns so the transposed stores
// fall in different banks.
struct BfLoads {
    uint4 w[2];
    float4 x[4];
};

// A pass's sums into the tree when levels 0 .. L - 1 complete: they join the pending nodes in order and wait at
// level L (or, after pass 31, L = 5, are the butterfly's total); the next pass starts from 0.
template <int L>
__device__ __forceinline__ void bf_fold(float (&node)[5][4][4], float (&acc)[4][4]) {
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float v = acc[r][c];
#pragma unroll
            for (int t = 0; t < L; ++t)
                v = node[t][r][c] + v;
            if constexpr (L < 5) {
                node[L][r][c] = v;
                acc[r][c] = 0.0f;
            } else {
                acc[r][c] = v;
            }
        }
}

// Thread (ty, tx) = (threadIdx.x % 16, threadIdx.x / 16) holds rows 4 ty .. 4 ty + 3 and columns 4 tx .. 4 tx + 3 of
// the block's tile: a warp's weight loads at one value are 128 contiguous bytes and its activation loads two
// broadcasts, one shared-memory wavefront each. Pass i runs canonical lane bitrev5(i) over its chunks in order; the 32
// passes' chunks form one sequence (shared memory after the stages: chunk index, kBfLast on a pass's last), which goes
// through two shared-memory stages kBfStage chunks at a time whatever the passes' bounds (the next stage's loads in
// flight while the current one is multiplied), multiplied in chunk then value order into one accumulator per output. At
// a pass's last chunk its sums join the tree: a binary counter over the passes, level t combining when 2^(t + 1) passes
// are done, which with the bit-reversed order pairs lanes l and l ^ 16 first, then ^ 8, ^ 4, ^ 2, ^ 1, as warp_sum
// does. Every lane has a chunk (chunks >= 32), so no pass is empty. Short chunks only: longer ones take the kernels
// below.
__global__ void __launch_bounds__(kBfThreads, 1) gemm_bf16_kernel(BfArgs a) {
    extern __shared__ uint4 bf_shared[];
    BfStage* stage = reinterpret_cast<BfStage*>(bf_shared);
    uint16_t* order = reinterpret_cast<uint16_t*>(stage + 2);
    if (threadIdx.x < 32) {  // pass i's chunks start after passes 0 .. i - 1's
        const auto count = [&](int i) {
            return (a.chunks - static_cast<int>(__brev(static_cast<unsigned>(i)) >> 27) + 31) / 32;
        };
        const int i = static_cast<int>(threadIdx.x), lane = static_cast<int>(__brev(threadIdx.x) >> 27), n = count(i);
        int f = 0;
        for (int p = 0; p < i; ++p)
            f += count(p);
        for (int j = 0; j < n; ++j)
            order[f + j] = static_cast<uint16_t>((lane + 32 * j) | (j == n - 1 ? kBfLast : 0));
    }
    __syncthreads();
    const int ty = threadIdx.x % 16, tx = threadIdx.x / 16;  // a warp: 16 row groups, 2 column groups
    const int row0 = blockIdx.y * kBfRows, col0 = blockIdx.x * kBfCols;
    const auto weights = [&](int row) {
        const int r = min(row, a.total - 1);
        return reinterpret_cast<const uint4*>(r < a.rows ? a.w + int64_t{r} * a.chunks * 16
                                                         : a.w2 + int64_t{r - a.rows} * a.chunks * 16);
    };
    const uint4* wrow[2] = {weights(row0 + static_cast<int>(threadIdx.x) % kBfRows),
                            weights(row0 + (static_cast<int>(threadIdx.x) + kBfThreads) % kBfRows)};
    const auto load = [&](int f0, int n, BfLoads& l) {  // sequence entries f0 .. f0 + n - 1
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int j = (static_cast<int>(threadIdx.x) + k * kBfThreads) / kBfRows;
            const int chunk = j < n ? order[f0 + j] & ~kBfLast : 0;
            l.w[k] = j < n ? wrow[k][chunk] : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int f = static_cast<int>(threadIdx.x) + k * kBfThreads, c = f % kBfCols, j = f / kBfCols / 2,
                      h = f / kBfCols % 2;
            const int col = min(col0 + c, a.columns - 1);
            l.x[k] = j < n ? *reinterpret_cast<const float4*>(
                                 a.x + (int64_t{col} * a.chunks + (order[f0 + j] & ~kBfLast)) * 8 + 4 * h)
                           : make_float4(0, 0, 0, 0);
        }
    };
    const auto store = [&](const BfLoads& l, BfStage& st) {
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int f = static_cast<int>(threadIdx.x) + k * kBfThreads, r = f % kBfRows, j = f / kBfRows;
            const uint32_t words[4] = {l.w[k].x, l.w[k].y, l.w[k].z, l.w[k].w};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                st.w[8 * j + 2 * e][r] = static_cast<uint16_t>(words[e] & 0xffff);
                st.w[8 * j + 2 * e + 1][r] = static_cast<uint16_t>(words[e] >> 16);
            }
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int f = static_cast<int>(threadIdx.x) + k * kBfThreads, c = f % kBfCols, j = f / kBfCols / 2,
                      h = f / kBfCols % 2;
            st.x[8 * j + 4 * h][c] = l.x[k].x, st.x[8 * j + 4 * h + 1][c] = l.x[k].y;
            st.x[8 * j + 4 * h + 2][c] = l.x[k].z, st.x[8 * j + 4 * h + 3][c] = l.x[k].w;
        }
    };
    float node[5][4][4];  // the tree's pending node at each level
    float acc[4][4] = {};
    int pass = 0;
    BfLoads next;
    load(0, min(kBfStage, a.chunks), next);
    for (int f0 = 0, s = 0; f0 < a.chunks; f0 += kBfStage, s ^= 1) {
        const int n = min(kBfStage, a.chunks - f0);
        store(next, stage[s]);  // its last readers finished before the barrier at the end of the stage before last
        __syncthreads();
        if (f0 + kBfStage < a.chunks)  // the next stage's loads fly while this one is multiplied
            load(f0 + kBfStage, min(kBfStage, a.chunks - f0 - kBfStage), next);
        const BfStage& st = stage[s];
        for (int j = 0; j < n; ++j) {  // chunk by chunk, value by value: the lane's FMA chain
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int k = 8 * j + e;
                const uint2 wv = *reinterpret_cast<const uint2*>(&st.w[k][4 * ty]);
                const float4 xv = *reinterpret_cast<const float4*>(&st.x[k][4 * tx]);
                const float wr[4] = {bf16_value(wv.x & 0xffff), bf16_value(wv.x >> 16), bf16_value(wv.y & 0xffff),
                                     bf16_value(wv.y >> 16)};
                const float xc[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
                for (int r = 0; r < 4; ++r)
#pragma unroll
                    for (int c = 0; c < 4; ++c)
                        acc[r][c] += wr[r] * xc[c];  // as gemv's bf16_chunk writes it
            }
            if ((order[f0 + j] & kBfLast) == 0)
                continue;
            // fold the pass into the tree: levels 0 .. tz - 1 complete (tz: the trailing zeros of pass + 1, the same
            // for the whole block), the sum waits at level tz; after pass 31 (tz 5) it is the butterfly's total
            switch (__ffs(pass + 1) - 1) {  // a branch the whole block takes: only its levels' adds run
                case 0:
                    bf_fold<0>(node, acc);
                    break;
                case 1:
                    bf_fold<1>(node, acc);
                    break;
                case 2:
                    bf_fold<2>(node, acc);
                    break;
                case 3:
                    bf_fold<3>(node, acc);
                    break;
                case 4:
                    bf_fold<4>(node, acc);
                    break;
                default:
                    bf_fold<5>(node, acc);
                    break;
            }
            ++pass;
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int row = row0 + 4 * ty + r, col = col0 + 4 * tx + c;
            if (row >= a.end || col >= a.columns)
                continue;
            if (row < a.rows)
                a.y[int64_t{col} * a.rows + row] =
                    a.silu_scale != 0.0f ? silu(acc[r][c] * a.silu_scale) : acc[r][c];  // as gemv_bf16_pair
            else
                a.y2[int64_t{col} * (a.total - a.rows) + row - a.rows] = acc[r][c];
        }
}

// The last few rows of a product (at most kBfFewMax past its whole 64-row tiles: a mixer's inject rows, the router's
// shared gate), which would otherwise take a tile of their own: a warp a column and 4 rows, as gemv_bf16 runs a row
// (lane l's chunks l, l + 32, ... as one FMA chain each, then warp_sum), so each output is the same sum as the tiles'.
constexpr int kBfFewRows = 4, kBfFewMax = 16;
__global__ void __launch_bounds__(kBfThreads) gemm_bf16_few_kernel(BfArgs a) {
    const int lane = static_cast<int>(threadIdx.x) % kWarp;
    const int col = static_cast<int>(blockIdx.x) * (kBfThreads / kWarp) + static_cast<int>(threadIdx.x) / kWarp;
    const int row0 = a.end + static_cast<int>(blockIdx.y) * kBfFewRows;
    if (col >= a.columns)
        return;
    const uint4* w[kBfFewRows];
#pragma unroll
    for (int i = 0; i < kBfFewRows; ++i) {
        const int r = min(row0 + i, a.total - 1);
        w[i] = reinterpret_cast<const uint4*>(r < a.rows ? a.w + int64_t{r} * a.chunks * 16
                                                         : a.w2 + int64_t{r - a.rows} * a.chunks * 16);
    }
    const auto* x = reinterpret_cast<const float4*>(a.x + int64_t{col} * a.chunks * 8);
    float acc[kBfFewRows] = {};
    for (int j = lane; j < a.chunks; j += kWarp) {
        const float4 x0 = x[2 * j], x1 = x[2 * j + 1];
        const float xs[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
        for (int i = 0; i < kBfFewRows; ++i) {
            const uint4 v = w[i][j];
            const uint32_t ws[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int e = 0; e < 8; ++e)  // as gemv's bf16_chunk
                acc[i] += bf16_value(e % 2 == 0 ? ws[e / 2] & 0xffff : ws[e / 2] >> 16) * xs[e];
        }
    }
#pragma unroll
    for (int i = 0; i < kBfFewRows; ++i) {
        const float v = warp_sum(acc[i]);
        const int row = row0 + i;
        if (lane != 0 || row >= a.total)
            continue;
        if (row < a.rows)
            a.y[int64_t{col} * a.rows + row] = a.silu_scale != 0.0f ? silu(v * a.silu_scale) : v;
        else
            a.y2[int64_t{col} * (a.total - a.rows) + row - a.rows] = v;
    }
}

// Chunks of at least 256 columns read packed weight tiles (pack_bf16_tiles) and the input as it is, copied into
// shared-memory stages with cp.async, and run the same passes and tree as gemm_bf16_kernel with larger register
// tiles: per value staged, more products for each shared-memory load (measured on a 4,096-token chunk, 2026-12-10:
// loads, not products, bound the 4 x 4 tile).
template <int L, int kLevels, int kR, int kC>
__device__ __forceinline__ void bw_fold(float (&node)[kLevels][kR][kC], float* deep, int pitch, float (&acc)[kR][kC]) {
#pragma unroll
    for (int i = 0; i < kR; ++i)
#pragma unroll
        for (int j = 0; j < kC; ++j) {
            float* const d = deep + (kC * i + j) * kBfThreads;  // level kLevels + l at d[l * pitch]
            float v = acc[i][j];
#pragma unroll
            for (int t = 0; t < L; ++t)
                v = (t < kLevels ? node[t][i][j] : d[(t - kLevels) * pitch]) + v;
            if constexpr (L < kLevels)
                node[L][i][j] = v;
            else if constexpr (L < 5)
                d[(L - kLevels) * pitch] = v;
            acc[i][j] = L < 5 ? 0.0f : v;
        }
}

// A chunk's products for rows r0 + 8 i and columns c0 + 4 j: its 8 values in order, each the lane's next FMA (as
// gemv's bf16_chunk), from w[r] (the row's 8 BF16 values) and x[h][c] (the column's values 4 h .. 4 h + 3). kFresh:
// the chunk starts a pass, its first FMA adds to 0 (as the zeroed accumulator would), with no zeroing to run.
template <int h, bool kFresh, int kR, int kC, int kCols>
__device__ __forceinline__ void bw_half(const uint4 (&wv)[kR], const float4 (*x)[kCols], int c0, float (&acc)[kR][kC]) {
    float4 xv[kC];
#pragma unroll
    for (int j = 0; j < kC; ++j)
        xv[j] = x[h][c0 + 4 * j];
#pragma unroll
    for (int e = 0; e < 4; ++e)
#pragma unroll
        for (int i = 0; i < kR; ++i) {
            const uint32_t word = e < 2 ? (h == 0 ? wv[i].x : wv[i].z) : (h == 0 ? wv[i].y : wv[i].w);
            const float w = __uint_as_float(e % 2 == 0 ? word << 16 : word & 0xffff0000u);
#pragma unroll
            for (int j = 0; j < kC; ++j) {
                const float v = e == 0 ? xv[j].x : e == 1 ? xv[j].y : e == 2 ? xv[j].z : xv[j].w;
                acc[i][j] = __fmaf_rn(w, v, kFresh && h == 0 && e == 0 ? 0.0f : acc[i][j]);
            }
        }
}
template <bool kFresh = false, int kR, int kC, int kCols>
__device__ __forceinline__ void bw_chunk(const uint4* w, const float4 (*x)[kCols], int r0, int c0,
                                         float (&acc)[kR][kC]) {
    uint4 wv[kR];
#pragma unroll
    for (int i = 0; i < kR; ++i)
        wv[i] = w[r0 + 8 * i];
    bw_half<0, kFresh>(wv, x, c0, acc);  // two calls: the compiler keeps a loop over the halves, moving the sums
    bw_half<1, kFresh>(wv, x, c0, acc);
}

template <int kR, int kC>
__device__ __forceinline__ void bw_store(const BfArgs& a, int row0, int col0, const float (&acc)[kR][kC]) {
#pragma unroll
    for (int i = 0; i < kR; ++i)
#pragma unroll
        for (int j = 0; j < kC; ++j) {
            const int row = row0 + 8 * i, col = col0 + 4 * j;
            if (row >= a.end || col >= a.columns)
                continue;
            if (row < a.rows)
                a.y[int64_t{col} * a.rows + row] =
                    a.silu_scale != 0.0f ? silu(acc[i][j] * a.silu_scale) : acc[i][j];  // as gemv_bf16_pair
            else
                a.y2[int64_t{col} * (a.total - a.rows) + row - a.rows] = acc[i][j];
        }
}

// Long rows: a 64 x 256 tile, 8 x 8 a thread (rows ty + 8 i, columns 32 w + tx + 4 j for lane (ty, tx) = (% 8, / 8)
// of warp w): per chunk 24 shared-memory loads for 512 products. The accumulator and the tree's level 0 stay in
// registers; levels 1 to 4, written at most once a pass, wait in global memory, a region per block (`deep`,
// kBwDeepBytes each: the registers and the stages' shared memory, over half an SM's, keep one block an SM, so the grid
// is a block an SM, each running tiles in turn). Weight chunks are 8 consecutive rows' 16 bytes, input chunks two
// 16-byte halves.
constexpr int kBwCols = 256, kBwStage = 2, kBwStages = 6;
struct BwStage {
    uint4 w[kBwStage][kBfRows];
    float4 x[kBwStage][2][kBwCols];
};
constexpr size_t kBwDeepBytes = size_t{4} * 64 * kBfThreads * sizeof(float);

__global__ void __launch_bounds__(kBfThreads, 1)
    gemm_bf16_wide_kernel(BfArgs a, float* deep_all, int row_tiles, int col_tiles) {
    extern __shared__ uint4 bf_shared[];
    BwStage* stage = reinterpret_cast<BwStage*>(bf_shared);
    float* const deep = deep_all + blockIdx.x * (kBwDeepBytes / sizeof(float)) + threadIdx.x;
    const int t = static_cast<int>(threadIdx.x), lane = t % kWarp;
    const int r0 = lane % 8, c0 = t / kWarp * 32 + lane / 8;
    const int q = a.chunks / 32, extra = a.chunks % 32;  // pass p runs lane bitrev5(p): q chunks, one more below extra
    const auto lane_of = [](int p) { return static_cast<int>(__brev(static_cast<unsigned>(p)) >> 27); };
    const auto count = [&](int p) { return q + (lane_of(p) < extra ? 1 : 0); };
    // copies: weight row t % 64 of slot t / 64 (threads below 128), and halves t % 2 of columns t / 2 and t / 2 + 128
    // of every slot (a warp's copies are whole 32-byte sectors)
    // a column tile's row tiles in turn, so its inputs are read from memory once
    for (int i = static_cast<int>(blockIdx.x); i < row_tiles * col_tiles; i += static_cast<int>(gridDim.x)) {
        const int tile = i % row_tiles, col0 = i / row_tiles * kBwCols;
        const uint4* const wsrc = a.packed + int64_t{tile} * a.chunks * kBfRows + t % kBfRows;
        const float4* xsrc[2];
#pragma unroll
        for (int m = 0; m < 2; ++m)
            xsrc[m] = reinterpret_cast<const float4*>(
                          a.x + int64_t{min(col0 + t / 2 + m * kBfThreads / 2, a.columns - 1)} * a.chunks * 8) +
                      t % 2;
        int lp = 0, lj = 0;  // the next stage's first chunk: its pass, its index in the pass
        const auto load = [&](int f0, BwStage& st) {
#pragma unroll
            for (int s = 0; s < kBwStage; ++s) {
                if (f0 + s < a.chunks) {
                    const int c = lane_of(lp) + 32 * lj;
                    copy16_if(&st.w[s][t % kBfRows], wsrc + int64_t{c} * kBfRows, s == t / kBfRows);
#pragma unroll
                    for (int m = 0; m < 2; ++m)
                        copy16(&st.x[s][t % 2][t / 2 + m * kBfThreads / 2], xsrc[m] + 2 * c);
                }
                if (++lj == count(lp))
                    ++lp, lj = 0;
            }
            copy_commit();
        };
#pragma unroll
        for (int s = 0; s < kBwStages - 1; ++s)
            load(s * kBwStage, stage[s]);
        float node[1][8][8];
        float acc[8][8] = {};
        constexpr int pitch = 64 * kBfThreads;
        int f = 0;
        for (int pass = 0; pass < 32; ++pass) {
            for (int j = count(pass); j > 0; --j, ++f) {  // the pass's chunks in order: the lane's FMA chain
                if (f % kBwStage == 0) {
                    copy_wait<kBwStages - 2>();
                    __syncthreads();  // stage f is in; every thread is past the stage whose buffer the next load takes
                    load(f + (kBwStages - 1) * kBwStage, stage[(f / kBwStage + kBwStages - 1) % kBwStages]);
                }
                const BwStage& st = stage[f / kBwStage % kBwStages];
                bw_chunk(st.w[f % kBwStage], st.x[f % kBwStage], r0, c0, acc);
            }
            // as gemm_bf16_kernel: the levels pass + 1 completes, the same for the block
            switch (__ffs(pass + 1) - 1) {
                case 0:
                    bw_fold<0>(node, deep, pitch, acc);
                    break;
                case 1:
                    bw_fold<1>(node, deep, pitch, acc);
                    break;
                case 2:
                    bw_fold<2>(node, deep, pitch, acc);
                    break;
                case 3:
                    bw_fold<3>(node, deep, pitch, acc);
                    break;
                case 4:
                    bw_fold<4>(node, deep, pitch, acc);
                    break;
                default:
                    bw_fold<5>(node, deep, pitch, acc);
                    break;
            }
        }
        bw_store(a, tile * kBfRows + r0, col0 + c0, acc);
        __syncthreads();  // every thread is past the stages before the next tile's first loads
    }
}

// A mixer's up projection with hc_collapse as its epilogue: rows of 320 values (40 chunks), hc == 4. A block owns 32
// elements of the 4 streams (128 rows, row r element r % 32 of stream r / 32), so a column's 32 mixed values and their
// Q8 block come from one block and the gate never leaves shared memory. Each output's sum runs as gemm_bf16's: passes
// of one or two chunks, so the tree's folds weigh: pass 4 g runs lane l = bitrev3(g) (chunks l and l + 32), passes
// 4 g + 1, + 2, + 3 lanes l + 16, l + 8, l + 24 (one chunk each). The block keeps its weights in shared memory and
// runs every 64-column tile in turn, a group of 4 passes (5 chunks) a stage; 4 x 8 a thread as gemm_bf16_wide_kernel
// lays out 8 x 8, levels 0 to 2 and 4 in registers (the folds inside a group fixed), 3 in shared memory.
constexpr int kBuChunks = 40, kBcRows = 128, kBcCols = 64, kBcPitch = kBcCols + 1;
struct BcShared {
    uint4 w[kBuChunks][kBcRows];
    float4 x[2][5][2][kBcCols];      // a group's chunks, two stages
    float deep[kBcRows * kBcPitch];  // level 3 (32 a thread), then a column tile's gate
};
static_assert(kBcRows * kBcPitch >= 32 * kBfThreads, "level 3 fits where the gate goes");

__global__ void __launch_bounds__(kBfThreads, 1)
    gemm_bf16_collapse_kernel(const uint8_t* w, const float* x, const float* xn, float* mixed, BlockQ8* q8, int n,
                              int columns) {
    extern __shared__ uint4 bf_shared[];
    BcShared& sh = *reinterpret_cast<BcShared*>(bf_shared);
    const int t = static_cast<int>(threadIdx.x), lane = t % kWarp, warp = t / kWarp;
    const int r0 = (warp % 4) * 32 + lane % 8, c0 = (warp / 4) * 32 + lane / 8;
    const int e0 = static_cast<int>(blockIdx.x) * 32, groups = (columns + kBcCols - 1) / kBcCols * 8;
    for (int i = t; i < kBuChunks * kBcRows; i += kBfThreads) {
        const int r = i / kBuChunks, c = i % kBuChunks;
        const uint8_t* const row = w + (int64_t{r / 32} * n + e0 + r % 32) * kBuChunks * 16;
        copy16(&sh.w[c][r], reinterpret_cast<const uint4*>(row) + c);
    }
    const auto lane_of = [](int g) { return static_cast<int>(__brev(static_cast<unsigned>(g)) >> 29); };
    const auto load = [&](int G) {  // group G % 8 of column tile G / 8: chunk m, half i % 2 of column i / 2 % 64
        if (G < groups) {
            const int l = lane_of(G % 8);
#pragma unroll
            for (int k = 0; k < 3; ++k) {
                const int i = t + k * kBfThreads, m = i / (2 * kBcCols);
                if (i < 5 * 2 * kBcCols) {
                    const int col = min(G / 8 * kBcCols + i / 2 % kBcCols, columns - 1);
                    const int chunk = l + (m == 0 ? 0 : m == 1 ? 32 : m == 2 ? 16 : m == 3 ? 8 : 24);
                    copy16(&sh.x[G % 2][m][i % 2][i / 2 % kBcCols],
                           reinterpret_cast<const float4*>(x + int64_t{col} * kBuChunks * 8) + i % 2 + 2 * chunk);
                }
            }
        }
        copy_commit();
    };
    load(0);  // with the weights
    float n0[4][8], n1[4][8], n2[4][8], n3[4][8], acc[4][8];
    const auto settle = [&](float(&n)[4][8], bool add) {  // a pass's sum into level 0 or (add) level 1
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j)
                n[i][j] = add ? n0[i][j] + acc[i][j] : acc[i][j];
    };
    float* const d = &sh.deep[t];
    for (int G = 0; G < groups; ++G) {
        copy_wait<0>();
        __syncthreads();  // group G is in; every thread is past group G - 1, whose buffer the next load takes
        load(G + 1);
        const int s = G % 2, g = G % 8, l = lane_of(g);
        if (g == 0)  // the epilogue's xn (4 x 128 B a column) into L2, 7 groups before it reads them
            asm volatile("prefetch.global.L2 [%0];" ::"l"(
                xn + (int64_t{min(G / 8 * kBcCols + t / 4, columns - 1)} * 4 + t % 4) * n + e0));
        bw_chunk<true>(sh.w[l], sh.x[s][0], r0, c0, acc);
        bw_chunk(sh.w[l + 32], sh.x[s][1], r0, c0, acc);
        settle(n0, false);
        bw_chunk<true>(sh.w[l + 16], sh.x[s][2], r0, c0, acc);
        settle(n1, true);
        bw_chunk<true>(sh.w[l + 8], sh.x[s][3], r0, c0, acc);
        settle(n0, false);
        bw_chunk<true>(sh.w[l + 24], sh.x[s][4], r0, c0, acc);
        // pass 4 g + 3 completes levels 0 .. 1 + trailing zeros of g + 1: a branch the whole block takes
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j)
                acc[i][j] = n1[i][j] + (n0[i][j] + acc[i][j]);
        switch (g) {
            case 0:
            case 2:
            case 4:
            case 6:
                settle(n2, false);
                break;
            case 1:
            case 5:
#pragma unroll
                for (int o = 0; o < 32; ++o)
                    d[o * kBfThreads] = n2[o / 8][o % 8] + acc[o / 8][o % 8];
                break;
            case 3:
#pragma unroll
                for (int o = 0; o < 32; ++o)
                    n3[o / 8][o % 8] = d[o * kBfThreads] + (n2[o / 8][o % 8] + acc[o / 8][o % 8]);
                break;
            default: {
                // hc_collapse's: a warp a column, a lane an element (8 columns a warp), xn's loads all in flight
                const int col0 = G / 8 * kBcCols + warp * 8;
                float v[8][4];
#pragma unroll
                for (int c = 0; c < 8; ++c)
#pragma unroll
                    for (int k = 0; k < 4; ++k)
                        v[c][k] = xn[(int64_t{min(col0 + c, columns - 1)} * 4 + k) * n + e0 + lane];
#pragma unroll
                for (int o = 0; o < 32; ++o)
                    acc[o / 8][o % 8] = n3[o / 8][o % 8] + (d[o * kBfThreads] + (n2[o / 8][o % 8] + acc[o / 8][o % 8]));
                __syncthreads();  // every thread has read its level 3; the gate takes its place
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        sh.deep[(r0 + 8 * i) * kBcPitch + c0 + 4 * j] = acc[i][j];
                __syncthreads();
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const int64_t col = col0 + c;
                    if (col >= columns)
                        break;
                    float sum = 0.0f;
#pragma unroll
                    for (int k = 0; k < 4; ++k)
                        sum += v[c][k] * sigmoid(sh.deep[(k * 32 + lane) * kBcPitch + warp * 8 + c]);
                    const float m = sum * (1.0f / 4.0f);
                    mixed[col * n + e0 + lane] = m;
                    quantize_q8_block(m, q8 + col * (n / 32) + blockIdx.x);
                }
                break;
            }
        }
    }
}

int bw_blocks() {  // gemm_bf16_wide_kernel's: a block an SM
    static const int sms = [] {
        int device = 0, count = 0;
        TORCH_CUDA_CHECK(cudaGetDevice(&device));
        TORCH_CUDA_CHECK(cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device));
        return count;
    }();
    return sms;
}

}  // namespace

size_t gemm_bf16_workspace_bytes(int rows, int cols) {
    return static_cast<size_t>((rows + kBfRows - 1) / kBfRows) * kBfRows * cols * 2 + bw_blocks() * kBwDeepBytes + 16;
}

void gemm_bf16(const uint8_t* w, int rows, int cols, const float* x, float* y, int columns, float silu_scale,
               cudaStream_t stream, const uint8_t* w2, int rows2, float* y2, void* workspace, size_t workspace_bytes) {
    if (cols % 8 != 0 || cols < 256 || cols / 8 > kBfLast || rows < 1 || columns < 1 || rows2 < 0)
        throw Error("gemm_bf16 takes rows of 256 to 262,144 values (a multiple of 8) and at least one column.");
    BfArgs a{w, w2, rows, rows + rows2, cols / 8, rows + rows2, x, y, y2, columns, silu_scale};
    const int few = a.total % kBfRows;
    if (a.total > kBfRows && few <= kBfFewMax) {
        a.end = a.total - few;
        if (few > 0)
            gemm_bf16_few_kernel<<<dim3(
                                       static_cast<unsigned>((columns + kBfThreads / kWarp - 1) / (kBfThreads / kWarp)),
                                       static_cast<unsigned>((few + kBfFewRows - 1) / kBfFewRows)),
                                   kBfThreads, 0, stream>>>(a);
    }
    const size_t shared = 2 * sizeof(BfStage) + sizeof(uint16_t) * static_cast<size_t>(a.chunks);
    const dim3 grid(static_cast<unsigned>((columns + kBfCols - 1) / kBfCols),
                    static_cast<unsigned>((a.end + kBfRows - 1) / kBfRows));
    const size_t weight_bytes = size_t{grid.y} * kBfRows * cols * 2;
    const int sms = bw_blocks();
    const size_t deep_bytes = sms * kBwDeepBytes + 16;
    if (columns >= 256 && workspace && weight_bytes + deep_bytes <= workspace_bytes) {
        auto* weights = static_cast<uint4*>(workspace);
        pack_bf16_tiles<<<dim3((a.chunks + 15) / 16, grid.y * (kBfRows / 16)), 256, 0, stream>>>(a, weights);
        a.packed = weights;
        const auto shared_for = [](const void* kernel, size_t bytes) {
            TORCH_CUDA_CHECK(
                cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)));
        };
        static const bool allowed =
            (shared_for(reinterpret_cast<const void*>(gemm_bf16_wide_kernel), kBwStages * sizeof(BwStage)), true);
        (void)allowed;
        // a block an SM, each with its own tree region
        gemm_bf16_wide_kernel<<<sms, kBfThreads, kBwStages * sizeof(BwStage), stream>>>(
            a, reinterpret_cast<float*>(static_cast<uint8_t*>(workspace) + (weight_bytes + 15) / 16 * 16),
            static_cast<int>(grid.y), (columns + kBwCols - 1) / kBwCols);
    } else {
        static size_t allowed = 0;
        if (shared > allowed) {
            TORCH_CUDA_CHECK(cudaFuncSetAttribute(gemm_bf16_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                  static_cast<int>(shared)));
            allowed = shared;
        }
        gemm_bf16_kernel<<<grid, kBfThreads, shared, stream>>>(a);
    }
}

bool gemm_bf16_collapse(const uint8_t* w, int n, int hc, int cols, const float* x, const float* xn, float* mixed,
                        BlockQ8* q8, int columns, cudaStream_t stream) {
    if (hc != 4 || n % 32 != 0 || cols != kBuChunks * 8 || columns < 256)
        return false;
    static const bool allowed = [] {
        TORCH_CUDA_CHECK(cudaFuncSetAttribute(gemm_bf16_collapse_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                              static_cast<int>(sizeof(BcShared))));
        return true;
    }();
    (void)allowed;
    gemm_bf16_collapse_kernel<<<n / 32, kBfThreads, sizeof(BcShared), stream>>>(w, x, xn, mixed, q8, n, columns);
    return true;
}

int expert_slots(int n_expert, int routes) {
    return routes + 7 * n_expert;
}

size_t expert_buckets_bytes(int n_expert, int routes) {
    return sizeof(int32_t) *
           (3 * static_cast<size_t>(n_expert) + 4 + static_cast<size_t>(expert_slots(n_expert, routes)));
}

ExpertBuckets expert_buckets_at(void* memory, int n_expert, int routes) {
    auto* p = static_cast<int32_t*>(memory);
    const size_t n = static_cast<size_t>(n_expert);
    return {p, p + n, p + 2 * n, p + 3 * n, p + 3 * n + 4, expert_slots(n_expert, routes)};
}

void expert_buckets(const int32_t* ids, int routes, int k, int n_expert, const ExpertBuckets& b, int layer,
                    const int32_t* pos, unsigned long long* route_counts, uint32_t* last_use, cudaStream_t stream) {
    TORCH_CUDA_CHECK(cudaMemsetAsync(b.slot_route, 0xff, sizeof(int32_t) * static_cast<size_t>(b.slots), stream));
    bucket_count_kernel<<<n_expert, kBucketThreads, 0, stream>>>(ids, routes, b.counts);
    bucket_scan_kernel<<<1, kWarp, 0, stream>>>(n_expert, b);
    bucket_fill_kernel<<<n_expert, kBucketThreads, 0, stream>>>(ids, routes, k, b, layer, n_expert, pos, route_counts,
                                                                last_use);
}

void q8_gather_columns(const BlockQ8* x, int units, const ExpertBuckets& b, int k, const Q8Columns& out,
                       cudaStream_t stream) {
    static_assert(kBucketThreads == kGatherSlots * kGatherUnits, "a thread writes one (unit, slot)");
    const dim3 grid(static_cast<unsigned>((out.columns + kGatherSlots - 1) / kGatherSlots),
                    static_cast<unsigned>((units + kGatherUnits - 1) / kGatherUnits));
    q8_gather_kernel<<<grid, kBucketThreads, 0, stream>>>(x, units, b.slot_route, k, out);
}

void upload_gemm_tables() {
    TORCH_CUDA_CHECK(cudaMemcpyToSymbol(g_grid2s, kIq2sGrid, sizeof kIq2sGrid));
    TORCH_CUDA_CHECK(cudaMemcpyToSymbol(g_grid3xxs, kIq3xxsGrid, sizeof kIq3xxsGrid));
    TORCH_CUDA_CHECK(cudaMemcpyToSymbol(g_grid3s, kIq3sGrid, sizeof kIq3sGrid));
    TORCH_CUDA_CHECK(cudaMemcpyToSymbol(g_grid2xxs, kIq2xxsGrid, sizeof kIq2xxsGrid));
    TORCH_CUDA_CHECK(cudaMemcpyToSymbol(g_grid2xs, kIq2xsGrid, sizeof kIq2xsGrid));
    TORCH_CUDA_CHECK(cudaMemcpyToSymbol(g_grid1m, iq1m_grid(), sizeof g_grid1m));
}

size_t q8_columns_bytes(int units, int columns) {
    const size_t cells = static_cast<size_t>(units) * static_cast<size_t>(gemm_padded_columns(columns));
    return cells * 32 + (cells * sizeof(float) + 15) / 16 * 16 + (cells * sizeof(int16_t) + 15) / 16 * 16;
}

Q8Columns q8_columns_at(void* memory, int units, int columns) {
    const int stride = gemm_padded_columns(columns);
    const size_t cells = static_cast<size_t>(units) * static_cast<size_t>(stride);
    auto* q = static_cast<uint8_t*>(memory);
    auto* d = reinterpret_cast<float*>(q + cells * 32);
    auto* sum = reinterpret_cast<int16_t*>(reinterpret_cast<uint8_t*>(d) + (cells * sizeof(float) + 15) / 16 * 16);
    return {q, d, sum, units, columns, stride};
}

void expert_h_columns(const float* g, const float* u, const ExpertBuckets& b, int n_expert, const Q8Columns& out,
                      cudaStream_t stream) {
    expert_h_columns_kernel<<<n_expert, kBucketThreads, 0, stream>>>(g, u, b, out);
}

void q8_to_columns(const BlockQ8* x, const Q8Columns& out, cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned>((out.columns + kGatherSlots - 1) / kGatherSlots),
                    static_cast<unsigned>((out.units + kGatherUnits - 1) / kGatherUnits));
    q8_gather_kernel<<<grid, kBucketThreads, 0, stream>>>(x, out.units, nullptr, 1, out);
}

bool gemm_q8_supports(Type type) {
    return type == Type::Q6_K || type == Type::Q5_K || type == Type::Q4_K || type == Type::IQ4_XS ||
           type == Type::IQ4_NL || type == Type::Q8_0;
}

bool gemm_q8_fits(int cols) {
    static int optin = 0;
    if (optin == 0)
        TORCH_CUDA_CHECK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0));
    return size_t{640} * static_cast<size_t>(cols / 32) + kRing <= static_cast<size_t>(optin);  // launch_gemm's largest
}

bool gemm_q8_experts_supports(Type type) {
    return type == Type::IQ1_M || type == Type::IQ2_XXS || type == Type::IQ2_XS || type == Type::IQ2_S ||
           type == Type::IQ3_XXS || type == Type::IQ3_S || type == Type::IQ4_XS || type == Type::IQ4_NL ||
           type == Type::Q2_0 || type == Type::Q4_K || type == Type::Q5_K || type == Type::Q6_K || type == Type::Q8_0;
}

void gemm_q8_experts(Type type, const uint8_t* const* table, const ExpertBuckets& b, int n_expert, int rows, int cols,
                     const Q8Columns& x, const int32_t* index, float* y, cudaStream_t stream, int active) {
    const TypeInfo& info = *type_info(static_cast<uint32_t>(type));
    if (!gemm_q8_experts_supports(type) || rows % 16 != 0 || cols % static_cast<int>(info.block_elements) != 0 ||
        x.units != cols / 32 || x.columns < b.slots)
        throw Error(
            "gemm_q8_experts takes IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL, Q2_0, Q4_K, Q5_K, "
            "Q6_K or Q8_0 experts (a multiple of 16 rows of whole blocks) and their buckets' slots.");
    const auto row = static_cast<int64_t>(row_bytes(info, static_cast<uint64_t>(cols)));
    const GemmArgs a{nullptr, rows, cols / 32, row, x, 64, y, table, b, index};
    // Use the small kernel only when the host already has the route counts. Larger
    // buckets amortize gemm_kernel's full decode over more columns.
    if (type == Type::Q6_K && active > 0) {
        const int routes = b.slots - expert_slots(n_expert, 0);
        if (rows == 512 && cols == 2048 && !index && routes <= 2048 && routes <= 20 * active) {
            gemm_q6_small_kernel<false><<<2048, 256, 0, stream>>>(a);
            return;
        }
        if (rows == 2048 && cols == 512 && index && routes <= 512 && routes <= 8 * active) {
            gemm_q6_small_kernel<true><<<2048, 256, 0, stream>>>(a);
            return;
        }
    }
    switch (type) {
        case Type::IQ1_M:
            return launch_gemm<Type::IQ1_M>(a, stream);
        case Type::IQ2_XXS:
            return launch_gemm<Type::IQ2_XXS>(a, stream);
        case Type::IQ2_XS:
            return launch_gemm<Type::IQ2_XS>(a, stream);
        case Type::IQ2_S:
            return launch_gemm<Type::IQ2_S>(a, stream);
        case Type::IQ3_XXS:
            return launch_gemm<Type::IQ3_XXS>(a, stream);
        case Type::IQ3_S:
            return launch_gemm<Type::IQ3_S>(a, stream);
        case Type::IQ4_XS:
            return launch_gemm<Type::IQ4_XS>(a, stream);
        case Type::IQ4_NL:
            return launch_gemm<Type::IQ4_NL>(a, stream);
        case Type::Q4_K:
            return launch_gemm<Type::Q4_K>(a, stream);
        case Type::Q5_K:
            return launch_gemm<Type::Q5_K>(a, stream);
        case Type::Q6_K:
            return launch_gemm<Type::Q6_K>(a, stream);
        case Type::Q8_0:
            return launch_gemm<Type::Q8_0>(a, stream);
        default:
            return launch_gemm<Type::Q2_0>(a, stream);
    }
}

template <Type T>
bool launch_swiglu(SwigluArgs a, int cols, cudaStream_t stream) {
    a.row_bytes = int64_t{cols / 256} * Fmt<T>::kBytes;
    static int sms = 0;
    if (sms == 0) {
        TORCH_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
        TORCH_CUDA_CHECK(
            cudaFuncSetAttribute(gemm_swiglu_kernel<T>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSwShared));
    }
    gemm_swiglu_kernel<T><<<sms, kSwThreads, kSwShared, stream>>>(a);
    return true;
}

bool expert_swiglu_columns(Type type, const uint8_t* const* gate, const uint8_t* const* up, const ExpertBuckets& b,
                           int rows, int cols, const Q8Columns& x, const Q8Columns& h, cudaStream_t stream) {
    if (cols != kSwUnits * 32 || rows % kSwRows != 0 || x.units != cols / 32 || h.units != rows / 32)
        return false;
    const SwigluArgs a{gate, up, b, rows, 0, x, h};
    switch (type) {
        case Type::Q6_K:
            return launch_swiglu<Type::Q6_K>(a, cols, stream);
        case Type::IQ3_S:
            return launch_swiglu<Type::IQ3_S>(a, cols, stream);
        case Type::IQ3_XXS:
            return launch_swiglu<Type::IQ3_XXS>(a, cols, stream);
        case Type::IQ2_S:
            return launch_swiglu<Type::IQ2_S>(a, cols, stream);
        case Type::IQ2_XS:
            return launch_swiglu<Type::IQ2_XS>(a, cols, stream);
        case Type::IQ2_XXS:
            return launch_swiglu<Type::IQ2_XXS>(a, cols, stream);
        case Type::IQ1_M:
            return launch_swiglu<Type::IQ1_M>(a, cols, stream);
        default:
            return false;
    }
}

void gemm_q8_collapse(const uint8_t* w, int cols, const Q8Columns& x, const float* xn, const CollapseNorm& norm,
                      float* mixed, BlockQ8* q8, int n_embd, cudaStream_t stream) {
    static_assert(kShortMax<Type::Q8_0> * 32 >= 512);
    if (!gemm_q8_collapse_supports(Type::Q8_0, cols, n_embd, 4) || x.units != cols / 32 || (!xn && !norm.scales))
        throw Error("gemm_q8_collapse takes the shapes gemm_q8_collapse_supports names; this is a bug in the engine.");
    GemmArgs a{w, 4 * n_embd, cols / 32, cols / 32 * 34, x, 512, nullptr, nullptr, {}, nullptr};
    a.xn = xn, a.norm = norm, a.mixed = mixed, a.q8 = q8, a.n_embd = n_embd;
    static int sms = 0;
    if (sms == 0)
        TORCH_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    const auto launch = [&]<int kU>() {
        static bool shared = false;
        if (!shared) {
            TORCH_CUDA_CHECK(cudaFuncSetAttribute(gemm_short_kernel<Type::Q8_0, kU, false, false, true>,
                                                  cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                  kShortSharedAll<Type::Q8_0, kU, true>));
            shared = true;
        }
        gemm_short_kernel<Type::Q8_0, kU, false, false, true>
            <<<sms, kShortThreads, kShortSharedAll<Type::Q8_0, kU, true>, stream>>>(a);
    };
    if (cols == 256) {  // the 4 n_embd / 32 row items share one column range (64 items for n_embd 2048)
        a.range = (x.columns + 63) / 64 * 64;
        launch.template operator()<8>();
    } else {
        launch.template operator()<kShortMax<Type::Q8_0>>();
    }
}

void gemm_q8(Type type, const uint8_t* w, int rows, int cols, const Q8Columns& x, float* y, cudaStream_t stream) {
    const TypeInfo& info = *type_info(static_cast<uint32_t>(type));
    if (!gemm_q8_supports(type) || !(gemm_q8_fits(cols) || type == Type::Q8_0) || rows < 1 ||
        cols % static_cast<int>(info.block_elements) != 0 || x.units != cols / 32 || x.columns < 1)
        throw Error(
            "gemm_q8 takes Q6_K, Q5_K, Q4_K, IQ4_XS, IQ4_NL or Q8_0 rows (of whole blocks, with a supported width and "
            "column count) and their columns.");
    // Items of one column range run on every SM at once, so the range's activations stay in the 4 MB L2: 256
    // columns at K = 6,144 (1.8 MB), 512 below.
    const bool direct = type == Type::Q8_0 && !gemm_q8_fits(cols);
    const int range = direct ? 32 : (cols > 4096 ? 256 : 512);
    const auto row = static_cast<int64_t>(row_bytes(info, static_cast<uint64_t>(cols)));
    const GemmArgs a{w, rows, cols / 32, row, x, range, y, nullptr, {}, nullptr};
    // Wide Q8_0 rows from 256 columns: below, gemm_wide_kernel's decode of an item's rows before its passes costs more
    // than it saves (measured 2026-12-08, us, gemm_kernel / gemm_wide_kernel: 8192x2048 at 64 columns 266 / 298, 256:
    // 795 / 598; 2048x4096 at 128: 223 / 285, 256: 380 / 388, 512: 705 / 594). Fewer rows than an item (the mixers' 4
    // inject rows, DeltaNet's 32 beta and 32 alpha rows) fill gemm_kernel's 16-row tiles better (4x8192: 230 / 777,
    // 32x2048: 105 / 295).
    if (type == Type::Q8_0 && (cols == 2048 || cols == 4096 || cols == 8192) && x.columns >= 256 &&
        rows >= (cols == 8192 ? Wide<256>::kRows : Wide<64>::kRows))
        return cols == 2048   ? launch_wide<Wide<64>>(gemm_wide_kernel<64>, a, stream)
               : cols == 4096 ? launch_wide<Wide<128>>(gemm_wide_kernel<128>, a, stream)
                              : launch_wide<Wide<256>>(gemm_wide_kernel<256>, a, stream);
    if ((cols == 2048 || cols == 2560 || cols == 4096 || cols == 6144) && x.columns >= 256 && rows >= 64) {
        switch (type) {
            case Type::Q6_K:
                return launch_wide_k<Type::Q6_K>(cols, a, stream);
            case Type::Q5_K:
                return launch_wide_k<Type::Q5_K>(cols, a, stream);
            case Type::Q4_K:
                return launch_wide_k<Type::Q4_K>(cols, a, stream);
            case Type::IQ4_XS:
                return launch_wide_k<Type::IQ4_XS>(cols, a, stream);
            default:
                break;
        }
    }
    if (direct) {
        const int blocks = (rows + 15) / 16 * blocks_for(x.columns, range);
        gemm_kernel<Type::Q8_0, 256, true><<<blocks, 256, kRing256<Type::Q8_0>, stream>>>(a);
        return;
    }
    switch (type) {
        case Type::Q6_K:
            return launch_gemm<Type::Q6_K>(a, stream);
        case Type::Q5_K:
            return launch_gemm<Type::Q5_K>(a, stream);
        case Type::Q4_K:
            return launch_gemm<Type::Q4_K>(a, stream);
        case Type::IQ4_XS:
            return launch_gemm<Type::IQ4_XS>(a, stream);
        case Type::IQ4_NL:
            return launch_gemm<Type::IQ4_NL>(a, stream);
        default:
            return launch_gemm<Type::Q8_0>(a, stream);
    }
}

}  // namespace torch::kernels

// A decode window's matrix products on Q8_0 weights laid out as tensor-core tiles: 1 to 64 columns in one pass over the
// weights, each column bitwise the same at every window width.
//
// Numbers: each output (row r, column c) starts at +0 and, for units u = 0, 1, ... of 32 values in order, takes
//   t = RN(dw * isum)   then   acc = fmaf(dx, t, acc)
// where isum is the unit's exact int32 dot product, dw the weight block's F16 scale and dx the activation block's.
// No partial sums and no reduction tree, so neither the width nor the tiling can change a bit. The tensor cores give
// isum: an mma.sync s8 started from C = 0x4B400000 (1.5 * 2^23 as F32 bits) leaves 1.5 * 2^23 + isum, an exact F32
// (|isum| <= 32 * 128 * 127 < 2^22), and fmaf(dw, that, -(dw * 1.5 * 2^23)) is RN(dw * isum), the product being exact.
//
// Tiles: tile_q8_0 re-lays a matrix in place. Tile T (rows 16T .. 16T + 15) keeps its 544 * units bytes; within it
// group j (units 4j .. 4j + 3) takes bytes 2,176j .. 2,176j + 2,175: first [unit i][lane l][16 bytes], lane l = 4g + t
// holding mma.sync m16n8k32's A fragment (row g bytes 4t .. 4t + 3, row g + 8 bytes 4t.., row g bytes 16 + 4t..,
// row g + 8 bytes 16 + 4t..), then [g][unit i][F16 scales of rows g and g + 8]. A warp reads a group as five 16-byte
// loads a lane, straight into registers, with no shuffles; the window's activations are Q8Columns (gemm.h), whose
// B fragment is one 8-byte load.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "kernels/gemm/gemm.h"

namespace torch::kernels {

inline constexpr int kWindowMaxColumns = 64;

// The shapes tile_q8_0 and the window products take.
inline bool window_q8_fits(int rows, int cols) {
    return rows > 0 && rows % 16 == 0 && cols > 0 && cols % 128 == 0;
}

// Device scratch tile_q8_0 needs: one tile of the widest matrix at least; more tiles per pass make it faster.
inline constexpr size_t kTileScratchBytes = size_t{64} << 20;

// Re-lays a Q8_0 matrix (GGUF blocks, rows x cols, window_q8_fits) in place into tiles, through `scratch` (device
// memory of scratch_bytes >= 544 * cols / 32).
void tile_q8_0(uint8_t* w, int rows, int cols, uint8_t* scratch, size_t scratch_bytes, cudaStream_t stream);

// One matrix of a window product: rows x cols in tiles, y[c * rows + r] for c < x.columns.
struct WindowPart {
    const uint8_t* w;
    int rows;
    float* y;
};
inline constexpr int kWindowMaxParts = 4;

// y = W x for every part, in one launch: the parts share the input x (x.units == cols / 32, 1 to kWindowMaxColumns
// columns; q+k+v+gate take one launch).
void window_q8(const WindowPart* parts, int count, int cols, const Q8Columns& x, cudaStream_t stream);

// The FFN's gate and up products (rows x cols each, in tiles) and h = silu(gate x) * (up x), written as the Q8
// activations of the down product: h's units are rows / 32 (h.units), each column's blocks bitwise what window_q8,
// swiglu, quantize_q8 and q8_to_columns give (q and d; sum is not written, as Q8_0 products do not read it).
void window_swiglu_q8(const uint8_t* gate, const uint8_t* up, int rows, int cols, const Q8Columns& x,
                      const Q8Columns& h, cudaStream_t stream);

// window_q8 and window_swiglu_q8 for a prompt chunk: any number of columns (x and h as q8_columns_at lays them out, not
// column slices), the same bits, on output tiles of 128 x 128 that read each weight once a column tile.
void chunk_q8(const WindowPart* parts, int count, int cols, const Q8Columns& x, cudaStream_t stream);
void chunk_swiglu_q8(const uint8_t* gate, const uint8_t* up, int rows, int cols, const Q8Columns& x, const Q8Columns& h,
                     cudaStream_t stream);

// 4-bit weights on the model's own INT4 grid: Muse Glimmer's UD-Q4_K_XL file keeps the released INT4 codes in Q4_K with
// one scale and one min for all 8 sub-blocks of every super-block (groups of 256 along a row), so a row's group is
// w = ds * q + ndm with ds = d * sc and ndm = -(dmin * m), both exact in F32.
//
// Numbers, shared with the prompt chunks: activations come in blocks of 256 (Q8Blocks): s = F16(max(amax / 127,
// 2^-24)), q = rint(x / s) within +-127 (IEEE division), e = the block's sum of q. Each output (row r, column c) starts
// at +0 and, for groups j in order, takes
//   U = RN(ds * I1),   t = fmaf(ndm, e, U),   acc = fmaf(s, t, acc)
// where I1 is the group's exact int32 dot product of codes and q (|I1| <= 256 * 15 * 127 < 2^22): an mma.sync u8 x s8
// chain started at 0x4B400000 holds 1.5 * 2^23 + I1 as F32 bits, and fmaf(ds, that, -(ds * 1.5 * 2^23)) is RN(ds * I1)
// (ds has at most 17 significant bits, so ds * 1.5 * 2^23 is exact).
//
// Tiles: tile_q4_k re-lays a matrix in place, smaller. Tile T (rows 16T .. 16T + 15) takes 2,144 bytes a group, group j
// at 2,144j of it: [unit pair i][lane l][16 bytes: unit 2i's 8, then unit 2i + 1's], l = 4g + t, a unit's bytes b =
// 0-3 the codes of row g | row g + 8 << 4 at unit column 4t + b, bytes 4-7 the same at 16 + 4t + b-4 (mma.sync
// m16n8k32's A fragment in nibbles); then [g][d, d of row g + 8, dmin, dmin of row g + 8] F16; then [g][sc, sc of row
// g + 8, m, m of row g + 8] bytes. The prompt chunks read the same tiles.
inline bool window_q4_fits(int rows, int cols) {
    return rows > 0 && rows % 16 == 0 && cols > 0 && cols % 256 == 0;
}

// Re-lays a Q4_K matrix (GGUF blocks, rows x cols, window_q4_fits) in place into tiles, through `scratch` (device
// memory of scratch_bytes >= 2,304 * cols / 256), when every super-block is uniform; otherwise returns false and
// leaves it as it was (it then keeps the engine's other Q4_K paths).
bool tile_q4_k(uint8_t* w, int rows, int cols, uint8_t* scratch, size_t scratch_bytes, cudaStream_t stream);

// N columns of int8 activations in blocks of 256: q as Q8Columns lays it out (units of 32), then per block j and
// column c (stride apart, gemm_padded_columns(N)): s[j * stride + c], the block's F16 scale as F32, and e[...], its
// sum of q as F32 (exact).
struct Q8Blocks {
    uint8_t* q;
    float* s;
    float* e;
    int units, columns, stride;
};
size_t q8_blocks_bytes(int units, int columns);
Q8Blocks q8_blocks_at(void* memory, int units, int columns);

// x [column][n] (n a multiple of 256) as Q8Blocks; with `up`, h = silu(x) * up first (kernels::swiglu's).
void quantize_q8_blocks(const float* x, const float* up, int n, int columns, const Q8Blocks& out, cudaStream_t stream);

// window_q8 for tile_q4_k's tiles: x.units == cols / 32.
void window_q4(const WindowPart* parts, int count, int cols, const Q8Blocks& x, cudaStream_t stream);

// window_q4 for a prompt chunk: any number of columns (x as quantize_q8_blocks writes it, not a column slice), the
// same bits, on output tiles of 128 x 128 that read each weight once a column tile.
void chunk_q4(const WindowPart* parts, int count, int cols, const Q8Blocks& x, cudaStream_t stream);

// Muse Glimmer's attention for a decode window of 1 to 64 columns that may be a tree of candidates, on the F16 tensor
// cores. Column c has position pos[c] (device memory; the root, column 0, at p = pos[0], and pos[c] = p + its depth)
// and has written its key and value rows to cache row p + c; anc[c] (device) has bit j set when column j is c or one
// of its ancestors (a chain: bits 0 .. c). q and gate are [column][32 heads][128] F32, the caches [max_ctx][2][128]
// F16 (pages as attention.h has them). out[column][head][128] = o / l * sigmoid(gate) over cache positions lo .. p - 1
// (lo = 0, or with a sliding window (window > 0) max(0, pos[c] - window + 1)) and over the column's ancestors, each at
// position p + its depth: the bits a one-token step on the column's own branch gives.
//
// Order of operations, shared with the prompt chunks: q rounded to F16; per 128-position chunk (chunk i = positions
// 128i ..), scores s = the m16n8k16 chain over the 128 dimensions in 8 steps from +0, times log2(e) / sqrt(128) (one
// rounding), -inf where masked; mc = the chunk's largest; p = F16(2^(s - mc)) (ex2.approx); oc and lc = p times
// [V | ones], the chain over the chunk's 128 keys in 8 steps from +0. Chunks fold into (m, l, o) from (-inf, 0, 0) in
// ascending order within each aligned super-chunk of 2,048 positions, then the super-chunks the same way:
//   mn = max(m, mc), a = 2^(m - mn), b = 2^(mc - mn), l = fmaf(l, a, lc * b), o = fmaf(o, a, oc * b), m = mn
// skipping those without a visible key. out = o / l * sigmoid(gate), with IEEE division; out_q8 (4,096 / 32 units,
// `columns` columns) holds it as the output product's activations, bitwise quantize_q8 and q8_to_columns of out; with
// out_q8.q == nullptr there is none (window_q4's activations come from quantize_q8_blocks of out).
// Floats of scratch window_attention needs for up to `columns` columns, on full blocks and on sliding ones of `window`.
int64_t window_attention_scratch_floats(int max_ctx, int window, int columns);
void window_attention(const float* q, const float* gate, const uint16_t* k_cache, const uint16_t* v_cache,
                      const int32_t* pages, const int32_t* pos, const uint64_t* anc, int columns, int window,
                      int max_ctx, float* scratch, float* out, const Q8Columns& out_q8, cudaStream_t stream);

// window_attention for a prompt chunk: `columns` consecutive tokens of one sequence (any count), column t at position
// pos[0] + t (device memory) seeing cache positions lo .. pos[0] + t, its own K and V rows already in the cache. Each
// column's out (and out_q8, as window_attention's) are bitwise what window_attention gives it in any window, in one
// launch with no scratch.
void chunk_attention(const float* q, const float* gate, const uint16_t* k_cache, const uint16_t* v_cache,
                     const int32_t* pages, const int32_t* pos, int columns, int window, float* out,
                     const Q8Columns& out_q8, cudaStream_t stream);
// Chunks of at least this many columns take chunk_attention. Its blocks (8 columns by KV head) then fill the Orin's 16
// SMs at least twice; a narrower chunk at a long context leaves SMs idle, where window_attention splits the keys (65
// columns at position 30,000, full attention: 3.17 ms against 2.55).
constexpr int kChunkAttentionColumns = 128;

// pos and anc for window_attention (host arrays of `columns`) from a tree of candidates: parent[0] = -1 (the root, at
// position p), parent[c] an earlier column (a chain: c - 1). Throws Error for any other parent.
void window_tree(const int32_t* parent, int columns, int p, int32_t* pos, uint64_t* anc);

}  // namespace torch::kernels

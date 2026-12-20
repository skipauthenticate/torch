// Full attention for one decode token: 24 query heads and 2 KV heads of 256 dimensions, a rotary embedding on the
// first 64 dimensions of each head, and an F16 KV cache. Positions come from device memory (`pos`) so a captured CUDA
// graph can replay them.
//
// The KV cache is [max_ctx][kv_heads * 256] F16 for keys and again for values; row p holds position p. With a page
// table (paged KV, `pages`: device memory, one entry per kKvPageRows positions) position p is in cache row
// pages[p / kKvPageRows] * kKvPageRows + p % kKvPageRows instead: the same values in the same order, so results are
// bitwise the unpaged ones.
//
// Parity test: tests/parity/attention_test.cpp. Bytes moved by attention_decode: the K and V rows 0..*pos once
// (2 * (pos + 1) * kv_heads * 256 * 2 bytes; the 8 or 12 query heads of a KV head share one read), plus the scratch the
// two passes write and read (heads * chunks * 258 floats at most).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "kernels/attention/mrope.h"
#include "kernels/indexer/indexer.h"
namespace torch::kernels {

inline constexpr int kKvPageRows = 256;  // positions per page of a paged KV cache

// NeoX-style rotary embedding. Head h is x + h * head_stride; pairs (i, i + n_rot / 2) for
// i < n_rot / 2 rotate by theta = (float)*pos * powf(powf(base, -2.0f / n_rot), (float)i). Dimensions >= n_rot are
// untouched. With mrope (device memory), pair i takes the position mrope_position(mrope, *pos, i) instead (M-RoPE:
// kernels/attention/mrope.h); for a sequence without images that is *pos, bit for bit.
void rope_neox(float* x, int64_t head_stride, int heads, int n_rot, const int32_t* pos, float base, cudaStream_t stream,
               const Mrope* mrope = nullptr);

// Writes row *pos of both caches from k and v (n = kv_heads * 256 floats each), rounded to F16 (round to nearest
// even).
void store_kv(const float* k, const float* v, uint16_t* k_cache, uint16_t* v_cache, int n, const int32_t* pos,
              cudaStream_t stream);

// The five launches that precede attention_decode in one, for a window of `columns` tokens (column t is the token at
// position *pos + t): RMS norm (weight, no gate, eps) of the q heads (head h of column t is q + (t * heads + h) *
// q_stride) and of the k heads (k + (t * kv_heads + h) * 256), rope_neox on both with n_rot at position *pos + t, and
// store_kv of rows *pos + t from the normed, rotated k and from v (columns * kv_heads * 256 floats). Heads have 256
// dimensions. q and k are updated in place. Column t is bitwise equal to rms_norm, rope_neox and store_kv run in
// sequence on that column (tests/parity/attention_test.cpp). With cache_row, the K/V rows written are *cache_row + t
// instead (a ring of rows); the rotary embedding still uses *pos + t. With mrope, as rope_neox's. With pages (not with
// cache_row), the rows go where the page table puts them.
void qk_norm_rope_store(float* q, int64_t q_stride, const float* q_weight, float* k, const float* k_weight,
                        const float* v, uint16_t* k_cache, uint16_t* v_cache, int heads, int kv_heads, int n_rot,
                        const int32_t* pos, float base, float eps, int columns, cudaStream_t stream,
                        const int32_t* cache_row = nullptr, const Mrope* mrope = nullptr,
                        const int32_t* pages = nullptr);

// Floats of scratch attention_decode needs for a cache of max_ctx rows and a window of `columns` tokens.
int64_t attention_scratch_floats(int heads, int max_ctx, int columns);

// Dense causal attention of the window's queries: column t (1 <= columns <= kMaxColumns) attends to cache rows
// 0..*pos + t. Query head h of column t is q + (t * heads + h) * q_stride and its gate gate + (t * heads + h) *
// q_stride (the projection interleaves [q | gate] per head, so q_stride is 512 and gate = q + 256); it reads KV head
// h / (heads / kv_heads), and heads / kv_heads must be 8 or 12. out + (t * heads + h) * 256 =
// softmax(q . k * scale) v * sigmoid(gate), in F32 from F16 cache values; *pos + columns - 1 must be < max_ctx. The
// rows of every column must already be in the cache (qk_norm_rope_store writes them first).
//
// Split-K in two launches. Pass 1 gives each (KV head, 128-row chunk) one block that reads its K rows once for all
// columns and all 8 or 12 query heads, then its V rows for each column, and writes the chunk's maximum score, sum of
// exp(score - maximum) and unnormalized weighted sum of V per (column, head) to scratch (attention_scratch_floats
// floats of device memory); blocks past the last column's row exit. Pass 2 merges the used chunks of each (column,
// head) in ascending order and applies the gate. Scores, softmax and sums are F32 with IEEE expf; every reduction has
// a fixed order and column t follows exactly the order of a one-token decode at *pos + t, so its result is bitwise
// that decode's.
void attention_decode(const float* q, const float* gate, int64_t q_stride, const uint16_t* k_cache,
                      const uint16_t* v_cache, float* out, float* scratch, const int32_t* pos, int heads, int kv_heads,
                      float scale, int max_ctx, int columns, cudaStream_t stream);

// Attention over the cell lists of the sparse indexer (kernels/indexer/indexer.h), for the columns of a window or a
// prefill batch (any count) whose K and V rows are already in the cache (qk_norm_rope_store): column t attends to the
// cells of its list, as attention_decode does to rows 0..*pos + t, in chunks of 128 cells merged in ascending order.
// For a list that is every position in order the result is bitwise attention_decode's. A window splits each column's
// chunks over blocks and merges them through scratch (attention_cells_scratch_floats floats, per column); more columns
// than a window with 8 or 12 query heads per KV head take a whole column per block (12: 8 and 4 in two launches) and
// need none. With pages, the rows are read where the page table puts them.
int64_t attention_cells_scratch_floats(int heads, int kv_heads, int columns);
// visible is the last column's number of visible positions (including itself), or zero when unknown.
// With a positive value, the lists must be those of index_select at those positions.
void attention_decode_cells(const float* q, const float* gate, int64_t q_stride, const uint16_t* k_cache,
                            const uint16_t* v_cache, float* out, float* scratch, const int32_t* pos, int heads,
                            int kv_heads, float scale, const IndexCells& cells, int columns, cudaStream_t stream,
                            const int32_t* pages = nullptr, int visible = 0);

// Muse Glimmer's attention (attention128.cu): heads of 128 dimensions, 16 query heads per KV head, the caches
// [max_ctx][kv_heads * 128] F16 as above (and paged the same way), a window of `columns` tokens (1 to kMaxColumns,
// column t at position *pos + t), each column bitwise its one-token result.
//
// qk_norm_rope_store_128: for each column, RMS norm with weight (eps) of its query heads (q + (t * heads + h) * 128)
// and key heads (k + (t * kv_heads + h) * 128); with rope, the rotation of the pairs (2i, 2i + 1) by theta = position *
// powf(powf(base, -2 / 128), i) (the GGUF's "normal" layout); then the key and value rows of its position into the
// caches, rounded to F16. q and k are updated in place. The norm sums as rms_norm does, so it is bitwise rms_norm.
void qk_norm_rope_store_128(float* q, const float* q_weight, float* k, const float* k_weight, const float* v,
                            uint16_t* k_cache, uint16_t* v_cache, int heads, int kv_heads, bool rope,
                            const int32_t* pos, float base, float eps, int columns, cudaStream_t stream,
                            const int32_t* pages = nullptr);

// Floats of scratch attention_128 needs for a cache of max_ctx rows and a window of `columns` tokens.
int64_t attention_128_scratch_floats(int heads, int max_ctx, int columns);

// out + (t * heads + h) * 128 = softmax(q . k * scale) v * sigmoid(gate), the gate per element, query head h of column
// t at q + (t * heads + h) * 128 (gate likewise), over cache rows lo .. *pos + t: lo = 0, or with a sliding window
// (window > 0) max(0, *pos + t - window + 1). The rows must already be in the cache (qk_norm_rope_store_128).
// Split-K over the cache's 128-row chunks in two launches: a block per (KV head, chunk) loads its rows once for all
// columns and query heads, then pass 2 merges each (column, head)'s chunks in ascending order. Every step has a fixed
// order and rounding (attention128.cu says which), depending only on the column's position, so a column's result is
// bitwise the one-token result.
void attention_128(const float* q, const float* gate, const uint16_t* k_cache, const uint16_t* v_cache, float* out,
                   float* scratch, const int32_t* pos, int heads, int kv_heads, float scale, int window, int max_ctx,
                   int columns, cudaStream_t stream, const int32_t* pages = nullptr);

}  // namespace torch::kernels

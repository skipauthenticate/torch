// Kernels of the block drafter (model/block_draft.h): the parts of a DFlash-2 draft pass that the matrix kernels do
// not cover. A pass runs `rows` block rows at positions pos0 .. pos0 + rows - 1; its attention reads a ring of the last
// ring_rows committed positions (row = position % ring_rows) and all the block's rows.
//
// Drafts are only proposals that the model verifies exactly, so these kernels never change an answer, only how many
// drafts a window keeps. They are still deterministic (fixed reduction orders), so a run repeats its drafts.
//
// Parity test: tests/parity/block_draft_test.cpp (each kernel against a CPU reference).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace torch::kernels {

inline constexpr int kBdHeadDim = 128;   // the drafter's attention head size
inline constexpr int kBdGroupSize = 16;  // channels per group of the block convolution's dynamic kernel
inline constexpr int kBdTopK = 16;       // candidates per draft row
inline constexpr int kBdRank = 256;      // the selector's rank

// The two-tap block convolution around a sublayer: for row t < rows and channel i < n,
//   c_k = base[side][k][i] + coef[t][side][k][i / 16]   (coef: per row [2 sides][2 taps][n / 16 groups])
//   y[t][i] = c_0 * x[t][i] + (t > 0 ? c_1 * x[t - 1][i] : 0)
// and with `add`, out[t][i] += y[t][i] (the residual), else out[t][i] = y[t][i]. out must not alias x.
void bd_conv(const float* x, const float* coef, const float* base, int side, float* out, bool add, int n, int rows,
             cudaStream_t stream);

// Per-head RMS norm (weight w, eps) then the NeoX rotary embedding over all 128 dimensions (base theta) of `heads`
// heads per row, row t at position pos0 + t: x + (t * heads + h) * 128, in place.
void bd_norm_rope(float* x, const float* w, int heads, int rows, int pos0, float eps, float theta, cudaStream_t stream);

// The context: rows committed at positions pos0 .. pos0 + rows - 1. k (raw projections, [rows][kv_heads][128]) is
// normed and rotated as bd_norm_rope does, then k and v are stored as F16 in ring row position % ring_rows.
void bd_store_context(const float* k, const float* v, const float* k_weight, uint16_t* k_ring, uint16_t* v_ring,
                      int kv_heads, int rows, int pos0, int ring_rows, float eps, float theta, cudaStream_t stream);

// Attention of the block's rows, not causal inside the block: query head h of row t (q + (t * heads + h) * 128,
// normed and rotated) reads KV head h / (heads / kv_heads): the ring's positions max(0, pos0 + t - window + 1) ..
// pos0 - 1 and all the block's rows (kb, vb: [rows][kv_heads][128], normed and rotated), softmax(q . k / sqrt(128)) v
// into out (same layout as q). heads = 4 * kv_heads.
void bd_attention(const float* q, const float* kb, const float* vb, const uint16_t* k_ring, const uint16_t* v_ring,
                  float* out, int heads, int kv_heads, int rows, int pos0, int ring_rows, int window, float* scratch,
                  cudaStream_t stream);
// Floats of device scratch bd_attention needs.
int64_t bd_attention_scratch_floats(int kv_heads);

// The kBdTopK largest of each column's n values (x + t * n), in decreasing order (ties: the lower index first):
// their indices into ids[t * 16 ..] and values into vals[t * 16 ..]. n <= 262,144.
void bd_top16(const float* x, int n, int columns, int32_t* ids, float* vals, float* scratch, cudaStream_t stream);
// Floats of device scratch bd_top16 needs.
int64_t bd_top16_scratch_floats(int columns);

// The selector's lattice for `rows` draft rows. Row i has candidates ids[i * 16 + c] with head logits vals[i * 16 + c]
// and gate g_i = gate + i * 256; the predecessors of row 0 are all `anchor`, those of row i > 0 the candidates of row
// i - 1. With P and S the selector's predecessor and successor codebooks (Q8_0 rows of 256 values):
//   out[(i * 16 + a) * 16 + c] = vals[i * 16 + c] + sum_r (P[pred(i, a)][r] * g_i[r]) * S[ids[i * 16 + c]][r]
// summed over r in increasing order.
void bd_lattice(const int32_t* ids, const float* vals, const float* gate, int32_t anchor, const uint8_t* P,
                const uint8_t* S, float* out, int rows, cudaStream_t stream);

}  // namespace torch::kernels

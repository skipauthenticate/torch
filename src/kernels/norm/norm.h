// Normalizations over groups of n floats, for one token. Group g reads x + g * x_stride and writes out + g *
// out_stride.
//
// rms_norm: mean = sum(x^2) / n, scale = rsqrtf(mean + eps), out = x * scale, then the multiplications by the weight
// and by sigmoid(gate) as separate roundings, left to right. The sum of squares is a fixed-order block reduction (a
// thread sums elements t, t + 256, ... in that order), so the result never depends on timing. out may equal x.
//
// `columns` (1 to 8) runs a verify window's columns in one launch: column t's groups come right after column t - 1's,
// at x + t * groups * x_stride (likewise out, gate and the Q8 output); the weight is the same for every column. Each
// column's result is bitwise that of a one-column call.
//
// Parity test: tests/parity/norm_test.cpp. Bytes moved: x read twice (the second time from L2), plus weight, gate and
// the output once.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "kernels/gemv/gemv.h"

namespace torch::kernels {

// out = (x * rsqrtf(sum(x^2) / n + eps)) * w_g[i] * sigmoid(gate_g[i]), with w_g = w + g * w_stride (w_stride 0 shares
// one weight vector; w == nullptr means no weight) and gate_g = gate + g * gate_stride (gate == nullptr means none).
void rms_norm(const float* x, int64_t x_stride, const float* w, int64_t w_stride, const float* gate,
              int64_t gate_stride, float* out, int64_t out_stride, int n, int groups, float eps, cudaStream_t stream,
              int columns = 1);

// rms_norm that also writes each group's output as n / 32 Q8 blocks, group after group, bitwise those quantize_q8
// writes: for groups that feed a quantized product. Requires n <= 256 and n % 32 == 0.
void rms_norm_q8(const float* x, int64_t x_stride, const float* w, int64_t w_stride, const float* gate,
                 int64_t gate_stride, float* out, int64_t out_stride, BlockQ8* q8, int n, int groups, float eps,
                 cudaStream_t stream, int columns = 1);

// A sandwich norm's residual add and the next pre-norm in one launch (Muse Glimmer): for each of `columns` vectors of n
// floats (column t at t * n; any count, a prefill chunk's too), res += rms_norm(x, w, eps), then next =
// rms_norm(res, next_w, next_eps). Bitwise rms_norm, the add and rms_norm.
void add_rms_norm(float* res, const float* x, const float* w, float eps, const float* next_w, float next_eps,
                  float* next, int n, int columns, cudaStream_t stream);

// out = (x * rsqrtf(sum(x^2) / n + eps / n)) * (1.0f / sqrtf(n)): the unit-length vector with eps inside the root,
// computed as an RMS norm with eps / n followed by a scale of 1 / sqrt(n), in that order of roundings.
void l2_norm(const float* x, int64_t x_stride, float* out, int64_t out_stride, int n, int groups, float eps,
             cudaStream_t stream, int columns = 1);

}  // namespace torch::kernels

// The most likely next token, on the GPU, so a token does not need its 248,320 logits copied to the host.
//
// Two launches: 64 blocks each find the largest value of a stripe of the logits, then one block reduces their
// candidates. Ties go to the lowest index, as everywhere in the engine (docs/architecture.md, "Numerics"). The result
// is the index and its logit, 8 bytes the host can read.
//
// Parity test: tests/parity/argmax_test.cpp. Bytes moved: the logits once (~1 MB).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace torch::kernels {

struct ArgmaxResult {
    int32_t index;
    float value;
};

inline constexpr int kArgmaxBlocks = 64;

// out = the largest x[i] for i < n and its lowest index. scratch holds kArgmaxBlocks results. With `columns`, a
// window's logits [T][n] in one launch: out[t] for column t, scratch [T][kArgmaxBlocks]; with `stride`, column t
// starts at x + t * stride instead (the first n of longer columns).
void argmax(const float* x, int n, ArgmaxResult* scratch, ArgmaxResult* out, cudaStream_t stream, int columns = 1,
            int stride = 0);

// The head's logit scale and tanh softcap, in place over n floats (a window's columns back to back): logits[i] =
// tanhf((logits[i] * scale) * (1 / cap)) * cap, the reference's order of roundings (Muse Glimmer: scale 0.196, cap 20).
void logit_softcap(float* logits, int64_t n, float scale, float cap, cudaStream_t stream);

// prob = 1 / (sum over i < n of expf(x[i] - best->value)): the softmax probability of the largest of n logits, as
// argmax found it. One block; a fixed-order sum, so the result never depends on timing. A best past the n logits (a
// draft head's extra row) counts once on top of them: prob = 1 / (that sum + 1).
void argmax_prob(const float* x, int n, const ArgmaxResult* best, float* prob, cudaStream_t stream);

// A constrained request's logits (include/torch_engine.h, ABI 8): x[i] = -infinity for each i < n whose bit is clear in
// allowed (bit i % 32 of allowed[i / 32]), so that argmax() and sample_columns() pick an allowed token. The allowed
// logits keep their bits.
void disallow(float* x, int n, const uint32_t* allowed, cudaStream_t stream);

// A request's logit bias (include/torch_engine.h, ABI 11): x[ids[j]] += values[j] for j < n, one thread each (the ids
// distinct).
void add_bias(float* x, const int32_t* ids, const float* values, int n, cudaStream_t stream);

// Log-probabilities (include/torch_engine.h, ABI 10): the F32 log-softmax of the raw logits over i < n, nothing
// applied to them. For each column c < columns of x (column c at x + c * stride): lse = the log of the sum of
// exp(x[i]), token = x[tokens[c]] - lse (NaN when tokens is null or tokens[c] < 0), and top[0 .. k) the k largest
// logits (larger first, the lower index at ties) as log-probabilities. One block a column; fixed-order sums.
inline constexpr int kMaxLogprobTop = 20;
struct LogprobResult {
    float lse, token;
    ArgmaxResult top[kMaxLogprobTop];
};
void logprobs(const float* x, int n, int stride, int columns, const int32_t* tokens, int k, LogprobResult* out,
              cudaStream_t stream);

}  // namespace torch::kernels

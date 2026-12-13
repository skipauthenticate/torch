// Maximum of the Qwen4 Q8_0 output matrix. Same score and tie rule as gemv_q8 followed by argmax.
// The partial scores are private scratch. An explicit request for logits uses the full calculation.
#pragma once

#include "kernels/gemv/gemv.h"
#include "kernels/sampling/argmax.h"

namespace torch::kernels {

struct OutputIndex;
inline constexpr int kOutputRows = 248320, kOutputWidth = 2048, kOutputColumns = 8;
size_t output_index_bytes();
void index_output(OutputIndex* index, const uint8_t* weights, cudaStream_t stream);
// x holds columns of kOutputWidth / 32 blocks. Each model owns one index for use on a single stream.
void bounded_argmax(OutputIndex* index, const uint8_t* weights, const BlockQ8* x, float* work, ArgmaxResult* scratch,
                    ArgmaxResult* out, int columns, cudaStream_t stream);
// Restore full scores if a caller subsequently asks to sample the last window.
void output_logits(const OutputIndex* index, const uint8_t* weights, float* logits, int first, int columns,
                   cudaStream_t stream);

}  // namespace torch::kernels

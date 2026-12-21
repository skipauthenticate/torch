// Maximum of the Qwen4 output matrix, Q8_0 or Q6_K (`type`). Same score and tie rule as gemv_q8 followed by argmax.
// The partial scores are private scratch. An explicit request for logits uses the full calculation.
#pragma once

#include "kernels/gemv/gemv.h"
#include "kernels/sampling/argmax.h"

namespace torch::kernels {

struct OutputIndex;
inline constexpr int kOutputRows = 248320, kOutputWidth = 2048, kOutputColumns = 8;
size_t output_index_bytes(Type type);
void index_output(OutputIndex* index, Type type, const uint8_t* weights, cudaStream_t stream);
// x holds columns of kOutputWidth / 32 blocks. Each model owns one index for use on a single stream.
void bounded_argmax(OutputIndex* index, Type type, const uint8_t* weights, const BlockQ8* x, float* work,
                    ArgmaxResult* scratch, ArgmaxResult* out, int columns, cudaStream_t stream);
// Restore full scores if a caller subsequently asks to sample the last window.
void output_logits(const OutputIndex* index, Type type, const uint8_t* weights, float* logits, int first, int columns,
                   cudaStream_t stream);

// The draft's head: `rows` Q8_0 rows of kOutputWidth weights, which split_head re-lays at load into the high four
// bits of every weight, the low four bits and the block scales, in the rows' bytes. head_argmax finds each column's
// winner as bounded_argmax does (the same row and score as gemv_q8 and argmax over the first `used` rows) and its
// probability as argmax_prob would give it over estimates of the first `counted` rows (counted <= used): the full
// scores of the rows that could win, and for the others their high bits' product with the low bits at their mean. The
// rows past `counted` (a head's extra rows) take part in the winner only: which rows get full scores is decided by the
// counted rows alone, so while a counted row wins, its row, score and probability are those of a head of the counted
// rows, bit for bit. work and estimates hold used x columns floats; input holds head_input_bytes(columns); scratch,
// kArgmaxBlocks per column.
size_t head_input_bytes(int columns);
void split_head(const uint8_t* q8_row, int row, int rows, uint8_t* out);
void head_argmax(const uint8_t* head, int rows, int used, int counted, const BlockQ8* x, void* input, float* work,
                 float* estimates, ArgmaxResult* scratch, ArgmaxResult* out, float* prob, int columns,
                 cudaStream_t stream);

}  // namespace torch::kernels

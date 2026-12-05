// The vision encoder's kernels (model/vision.h): an image's 16 x 16 patches through Qwen4-35B-A3B's vision
// transformer (27 blocks of 1,152 values, 16 heads of 72) and its 2 x 2 merger. The linear layers run on
// kernels::gemm_bf16_tc; these are the steps between them.
//
// Patches are in merge order, as the model numbers them: the 2 x 2 windows of the patch grid in row-major order, and
// in each window its four patches in row-major order. Patch p of an image `cols` patches wide (cols even) is at
// patch_row(p, cols), patch_col(p, cols).
//
// Parity test: tests/parity/vision_test.cpp (each kernel against a scalar double reference).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace torch::kernels {

inline constexpr int kVisionPatch = 16;         // pixels per patch side
inline constexpr int kVisionPatchValues = 768;  // 3 channels x 16 x 16
inline constexpr int kVisionHeadDim = 72;
inline constexpr int kVisionHeadPad = 80;  // a query or key head padded to a multiple of 16 (the tensor cores' K)
inline constexpr int kVisionRows = 64;     // attention_vision's rows per block; the q/k/v buffers have rows_pad rows

__host__ __device__ constexpr int patch_row(int p, int cols) {
    return (p / 4) / (cols / 2) * 2 + p % 4 / 2;
}
__host__ __device__ constexpr int patch_col(int p, int cols) {
    return (p / 4) % (cols / 2) * 2 + p % 2;
}

// out[p * 768 + c * 256 + y * 16 + x] for patch p of an rgb image (row-major, 3 bytes a pixel, width and height
// multiples of 32): channel c of pixel (y, x) of the patch, rescaled and normalized as the model's processor does,
// (v / 255 - 0.5) / 0.5.
void vision_patches(const uint8_t* rgb, int width, int height, float* out, cudaStream_t stream);

// y[n * m + j] = sum_k a[n * k_len + k] * b[j * k_len + k] + bias[j] for n < rows_a, j < m, in F32 (the patch
// embedding: k_len 768). k_len % 4 == 0.
void vision_linear_f32(const float* a, int rows_a, const float* b, int m, int k_len, const float* bias, float* y,
                       cudaStream_t stream);

// x[p * dim + d] += the learned position embedding of patch p, resampled from the side x side table (row r of
// `table` is grid cell (r / side, r % side), dim floats) to the image's rows x cols patch grid: bilinear with aligned
// corners, as the model's interpolation does.
void vision_add_positions(float* x, const float* table, int side, int rows, int cols, int dim, cudaStream_t stream);

// y[r * n + i] = (x[r * n + i] - mean) / sqrt(var + eps) * w[i] + b[i] over each row r < rows (the population
// variance).
void vision_layer_norm(const float* x, const float* w, const float* b, float* y, int rows, int n, float eps,
                       cudaStream_t stream);

enum class VisionAct { none, gelu_tanh, gelu_erf };

// y[c * rows + r] = act(y[c * rows + r] + bias[r]) + (residual ? residual[c * rows + r] : 0) for c < columns: a
// gemm_bf16_tc product's bias, activation and residual.
void vision_bias_act(float* y, const float* bias, int rows, int columns, VisionAct act, const float* residual,
                     cudaStream_t stream);

// From qkv[p * 3 * heads * 72 ..] = [q | k | v] of patch p: q and k rotated by the 2-D rotary embedding (pairs i,
// i + 36: angle row(p) * f(i) for i < 18, col(p) * f(i - 18) after, f(j) = 1 / base^(2j / 36)) and rounded to F16
// into q16 and k16 ([heads][rows_pad][80], dimensions 72-79 left as they are), v rounded to F16 into v16
// ([heads][rows_pad][72]). The image is `cols` patches wide; p < patches.
void vision_rope_split(const float* qkv, uint16_t* q16, uint16_t* k16, uint16_t* v16, int patches, int rows_pad,
                       int cols, int heads, float base, cudaStream_t stream);

// out[p * heads * 72 + h * 72 + d] = softmax(q_p . k * scale) v over all `patches` keys of head h (no mask): the
// tensor cores with F16 inputs and F32 sums, the softmax in F32 with an online maximum. q16, k16 and v16 as
// vision_rope_split writes them, with rows patches .. rows_pad - 1 and dimensions 72-79 zero.
void attention_vision(const uint16_t* q16, const uint16_t* k16, const uint16_t* v16, float* out, int patches,
                      int rows_pad, int heads, float scale, cudaStream_t stream);

}  // namespace torch::kernels

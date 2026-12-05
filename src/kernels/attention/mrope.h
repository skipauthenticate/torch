// Positions for Qwen4's multimodal rotary embedding (M-RoPE, interleaved sections): where the rotary kernels of a
// sequence with images find each token's position (kernels/attention, kernels/indexer).
//
// A position has three axes (time, height, width), and rotary pair i < n_rot / 2 turns by the position on axis
// mrope_axis(i): height when i % 3 == 1 and i < 3 * sections[1], width when i % 3 == 2 and i < 3 * sections[2], time
// otherwise (Hugging Face's interleaved recomposition). A text token at sequence index q is at q + delta on every
// axis, where delta = the sum over the images before it of max(rows, cols) - rows x cols; token j of image k (rows x
// cols tokens in row-major order, from sequence index start) is at time s, height s + j / cols and width s + j % cols,
// s = start + the delta before it. Without images (no Mrope, or count 0) every position is its index on every axis,
// which is the plain NeoX rotation, bit for bit.
#pragma once

#include <cstdint>

namespace torch::kernels {

inline constexpr int kMropeImages = 64;  // images a sequence may hold

struct MropeImage {
    int32_t start, rows, cols, delta;  // delta: the sum of the earlier images' delta terms
};

struct Mrope {
    int32_t count;        // images, in sequence order; 0: every position is its index
    int32_t end;          // the sequence index after the last image's tokens
    int32_t delta_end;    // text from `end` on is at index + delta_end
    int32_t sections[3];  // rotary pairs on the time, height and width axes
    MropeImage images[kMropeImages];
};

#if defined(__CUDACC__)
__device__ __forceinline__ int mrope_axis(const Mrope& m, int pair) {
    return pair % 3 == 1 && pair < 3 * m.sections[1] ? 1 : pair % 3 == 2 && pair < 3 * m.sections[2] ? 2 : 0;
}

// The position by which rotary pair `pair` of the token at sequence index `index` turns.
__device__ inline int mrope_position(const Mrope* m, int index, int pair) {
    if (m == nullptr || m->count == 0)
        return index;
    if (index >= m->end)
        return index + m->delta_end;
    int delta = 0;
    for (int k = 0; k < m->count; ++k) {
        const MropeImage im = m->images[k];
        if (index < im.start)
            break;
        const int n = im.rows * im.cols;
        if (index < im.start + n) {
            const int j = index - im.start, s = im.start + im.delta, axis = mrope_axis(*m, pair);
            return axis == 0 ? s : axis == 1 ? s + j / im.cols : s + j % im.cols;
        }
        delta = im.delta + max(im.rows, im.cols) - n;
    }
    return index + delta;
}
#endif

}  // namespace torch::kernels

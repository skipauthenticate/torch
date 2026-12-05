// The vision encoder of Qwen4-35B-A3B (its mmproj file): an image's pixels to the input rows of its tokens, which take
// the place of the token embedding at the prompt's image positions (docs/architecture.md, "Images").
//
// An image of width x height pixels (multiples of 32) is cut into 16 x 16 patches, which a 27-block vision transformer
// encodes with learned and 2-D rotary positions; each 2 x 2 window of patches then merges into one token of the
// language model's width. The tokens are in row-major order of the 32-pixel grid. The math is Hugging Face's
// Qwen4MoeVisionModel; tests/model/vision_reference.py computes it in numpy from the same file.
#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>

#include "core/budget.h"

struct CUstream_st;  // cudaStream_t is CUstream_st*

namespace torch::model {

class Vision {
public:
    static constexpr int kPixelsPerToken = 32;  // a token is a 32 x 32 pixel square

    // Reads the file (an mmproj file: projector qwen3vl_merger) to the GPU, with room for images of up to max_tokens
    // tokens. Throws Error when the file is not such an encoder for embd-wide tokens or cannot be read.
    Vision(const std::filesystem::path& file, int embd, int max_tokens, CUstream_st* stream);
    Vision(const Vision&) = delete;
    Vision& operator=(const Vision&) = delete;
    ~Vision();

    // The device memory Vision(file, ..., max_tokens) takes, for the model's budget. Throws Error as the constructor.
    static Reservation reservation(const std::filesystem::path& file, int max_tokens);

    int max_tokens() const noexcept;
    int embd() const noexcept;
    // The tokens of a width x height image: (width / 32) x (height / 32). Throws Error unless both are positive
    // multiples of 32 and the count is at most max_tokens().
    int tokens(int width, int height) const;
    // The input rows of the image's tokens, out[t * embd() ..] for token t (out holds tokens(width, height) * embd()
    // floats), from rgb: height rows of width pixels, 3 bytes (R, G, B) a pixel. Runs on the stream and waits for it.
    // Throws Error when the GPU fails.
    void encode(const uint8_t* rgb, int width, int height, std::span<float> out);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace torch::model

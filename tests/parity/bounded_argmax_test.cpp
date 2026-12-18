#include "kernels/sampling/bounded_argmax.h"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <random>
#include <vector>

#include "../unit/check.h"
#include "core/cuda_check.h"
#include "device.h"
#include "kernels/gemv/gemv.h"
#include "kernels/sampling/argmax.h"

using namespace torch;
using kernels::BlockQ8;
using test::DeviceBuffer;

namespace {

// Activations with the cases quantization must handle: an all-zero block, tiny and large values.
std::vector<float> activations(int n, uint32_t seed) {
    std::vector<float> x = test::random_floats(n, -2.0f, 2.0f, seed);
    std::fill_n(x.begin() + 32, 32, 0.0f);
    x[70] = 1e-30f;
    x[100] = 300.0f;
    return x;
}

// Random Q8_0 bytes with finite, signed scales in every block.
std::vector<uint8_t> random_weights(size_t size) {
    std::vector<uint8_t> weights(size);
    std::mt19937 rng(210);
    for (auto& byte : weights)
        byte = static_cast<uint8_t>(rng());
    std::uniform_real_distribution<float> scale(-0.02f, 0.02f);
    for (size_t i = 0; i < size; i += 34) {
        const uint16_t h = std::bit_cast<uint16_t>(static_cast<__fp16>(scale(rng)));
        std::memcpy(weights.data() + i, &h, sizeof(h));
    }
    return weights;
}

}  // namespace

int main() try {
    constexpr int rows = kernels::kOutputRows, width = kernels::kOutputWidth, bytes = width / 32 * 34;
    auto w = random_weights(rows * bytes);
    DeviceBuffer<uint8_t> orig(w), storage(kernels::output_index_bytes());
    auto* index = reinterpret_cast<kernels::OutputIndex*>(storage.get());
    DeviceBuffer<float> output(rows * 8), x(width * 8);
    DeviceBuffer<BlockQ8> q(8 * 64);
    DeviceBuffer<kernels::ArgmaxResult> tmp(kernels::kArgmaxBlocks * 8), top(8);
    for (int trial = 0; trial < 5; trial++) {
        const auto seed = static_cast<uint32_t>(7 + trial);
        auto a = activations(width * 8, seed);
        if (trial == 1) {
            std::fill(a.begin(), a.end(), 0);
        } else if (trial == 2) {
            std::copy_n(w.begin(), rows * bytes / 2, w.begin() + rows * bytes / 2);
        } else if (trial == 3) {
            for (int row = 1; row < rows; row++)
                std::copy_n(w.begin(), bytes, w.begin() + row * bytes);
        } else if (trial == 4) {
            // All rows use identical leading nibbles. The final byte chooses the result.
            std::fill(a.begin(), a.end(), 0);
            for (int c = 0; c < 8; c++)
                a[c * width + width - 1] = c % 2 ? -1.0f : 1.0f;
            for (int j = 0; j < rows * 64; j++) {
                w[j * 34] = 0;
                w[j * 34 + 1] = 0x3c;
                w[j * 34 + 33] = 4;
            }
            for (int row : {31, 33, rows - 2})
                w[(row + 1) * bytes - 1] = 15;
            for (int row : {32, rows - 1})
                w[(row + 1) * bytes - 1] = 0;
        }
        x.upload(a);
        orig.upload(w);
        kernels::quantize_q8(x.get(), width * 8, q.get(), nullptr);
        kernels::index_output(index, orig.get(), nullptr);
        for (int n = 1; n <= 8; n++) {
            kernels::gemv_q8(Type::Q8_0, orig.get(), rows, width, q.get(), output.get(), nullptr, n);
            kernels::argmax(output.get(), rows, tmp.get(), top.get(), nullptr, n);
            const auto ref = top.download();
            const auto scores = output.download();
            TORCH_CUDA_CHECK(cudaMemset(output.get(), 0xff, output.bytes()));
            TORCH_CUDA_CHECK(cudaMemset(top.get(), 0xff, top.bytes()));
            kernels::bounded_argmax(index, orig.get(), q.get(), output.get(), tmp.get(), top.get(), n, nullptr);
            const auto got = top.download();
            // Restore a separate range of logits for an explicit request to sample.
            const int split = n / 2;
            TORCH_CUDA_CHECK(cudaMemset(output.get(), 0xff, output.bytes()));
            if (split)
                kernels::output_logits(index, orig.get(), output.get(), 0, split, nullptr);
            kernels::output_logits(index, orig.get(), output.get() + split * rows, split, n - split, nullptr);
            const auto replay = output.download();
            CHECK(std::memcmp(replay.data(), scores.data(), sizeof(float) * n * rows) == 0);
            for (int c = 0; c < n; c++) {
                CHECK(std::memcmp(&got[c], &ref[c], sizeof(ref[c])) == 0);
                if (trial == 1 || trial == 3)
                    CHECK(got[c].index == 0);
                if (trial == 2)
                    CHECK(got[c].index < rows / 2);
                if (trial == 4)
                    CHECK(got[c].index == (c % 2 ? 32 : 31));
            }
        }
    }
    // The draft's head (split_head, head_argmax): the same winner and score as gemv_q8 and argmax over the first
    // `used` rows; with every row able to win (identical rows), argmax_prob's probability of the exact scores.
    constexpr int head_rows = 40960;
    DeviceBuffer<uint8_t> input(kernels::head_input_bytes(8));
    DeviceBuffer<float> work(head_rows * 8), estimates(head_rows * 8), prob(8), exact_prob(8);
    DeviceBuffer<kernels::ArgmaxResult> scratch(kernels::kArgmaxBlocks * 8), best(8);
    for (int trial = 0; trial < 3; trial++) {
        auto hw = random_weights(head_rows * bytes);
        if (trial == 2)
            for (int row = 1; row < head_rows; row++)
                std::copy_n(hw.begin(), bytes, hw.begin() + row * bytes);
        std::vector<uint8_t> split(hw.size());
        for (int row = 0; row < head_rows; row++)
            kernels::split_head(hw.data() + row * bytes, row, head_rows, split.data());
        DeviceBuffer<uint8_t> plain(hw), head(split);
        x.upload(activations(width * 8, static_cast<uint32_t>(30 + trial)));
        kernels::quantize_q8(x.get(), width * 8, q.get(), nullptr);
        for (const int used : {head_rows, 1003}) {
            for (int n = 1; n <= 8; n++) {
                kernels::gemv_q8(Type::Q8_0, plain.get(), used, width, q.get(), output.get(), nullptr, n);
                kernels::argmax(output.get(), used, tmp.get(), top.get(), nullptr, n);
                for (int c = 0; c < n; c++)
                    kernels::argmax_prob(output.get() + c * used, used, top.get() + c, exact_prob.get() + c, nullptr);
                const auto ref = top.download();
                const auto ref_prob = exact_prob.download();
                TORCH_CUDA_CHECK(cudaMemset(best.get(), 0xff, best.bytes()));
                kernels::head_argmax(head.get(), head_rows, used, q.get(), input.get(), work.get(), estimates.get(),
                                     scratch.get(), best.get(), prob.get(), n, nullptr);
                const auto got = best.download();
                const auto got_prob = prob.download();
                for (int c = 0; c < n; c++) {
                    CHECK(std::memcmp(&got[c], &ref[c], sizeof(ref[c])) == 0);
                    CHECK(got_prob[c] > 0.0f && got_prob[c] <= 1.0f);
                    if (trial == 2)
                        CHECK(got[c].index == 0 && got_prob[c] == ref_prob[c]);
                }
            }
        }
    }
    return test::test_exit_code();
} catch (const std::exception& e) {
    std::fprintf(stderr, "bounded_argmax_test: %s\n", e.what());
    return 1;
}

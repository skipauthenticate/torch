#include "kernels/sampling/bounded_argmax.h"

#include <algorithm>
#include <bit>
#include <cmath>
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

// Random Q6_K bytes (every scale sign, every value) with finite, signed super-block scales.
std::vector<uint8_t> random_q6k(size_t size) {
    std::vector<uint8_t> weights(size);
    std::mt19937 rng(611);
    for (auto& byte : weights)
        byte = static_cast<uint8_t>(rng());
    std::uniform_real_distribution<float> scale(-0.002f, 0.002f);
    for (size_t i = 0; i < size; i += 210) {
        const uint16_t h = std::bit_cast<uint16_t>(static_cast<__fp16>(scale(rng)));
        std::memcpy(weights.data() + i + 208, &h, sizeof(h));
    }
    return weights;
}

// The Q6_K index: the same winner and score as gemv_q8 and argmax, and output_logits' scores, at 1 to 8 columns.
void check_q6k() {
    constexpr int rows = kernels::kOutputRows, width = kernels::kOutputWidth, bytes = width / 256 * 210;
    auto w = random_q6k(size_t{rows} * bytes);
    DeviceBuffer<uint8_t> orig(w), storage(kernels::output_index_bytes(Type::Q6_K));
    auto* index = reinterpret_cast<kernels::OutputIndex*>(storage.get());
    DeviceBuffer<float> output(rows * 8), x(width * 8);
    DeviceBuffer<BlockQ8> q(8 * 64);
    DeviceBuffer<kernels::ArgmaxResult> tmp(kernels::kArgmaxBlocks * 8), top(8);
    for (int trial = 0; trial < 4; trial++) {
        auto a = activations(width * 8, static_cast<uint32_t>(50 + trial));
        if (trial == 1) {
            std::fill(a.begin(), a.end(), 0);
        } else if (trial == 2) {
            for (int row = 1; row < rows; row++)
                std::copy_n(w.begin(), bytes, w.begin() + size_t{static_cast<unsigned>(row)} * bytes);
        } else if (trial == 3) {
            // Every value's top four bits are 8 (q 32 to 35); the dropped bits of each row's last value decide.
            std::fill(a.begin(), a.end(), 0);
            for (int c = 0; c < 8; c++)
                a[c * width + width - 1] = c % 2 ? -1.0f : 1.0f;
            for (size_t b = 0; b < w.size(); b += 210) {
                std::fill_n(w.begin() + b, 128, 0);          // ql: low bits 0
                std::fill_n(w.begin() + b + 128, 64, 0xaa);  // qh: high bits 2, so q = 32
                std::fill_n(w.begin() + b + 192, 16, 1);     // scales
                w[b + 208] = 0, w[b + 209] = 0x3c;           // d = 1
            }
            auto last = [&](int row, int value) {  // ql[127]'s high nibble: the low bits of the row's last value
                w[size_t{static_cast<unsigned>(row + 1)} * bytes - 210 + 127] = static_cast<uint8_t>(value % 16 << 4);
            };
            for (int row = 0; row < rows; row++)
                last(row, 33);
            for (int row : {31, 33, rows - 2})
                last(row, 35);
            for (int row : {32, rows - 1})
                last(row, 32);
        }
        x.upload(a);
        orig.upload(w);
        kernels::quantize_q8(x.get(), width * 8, q.get(), nullptr);
        kernels::index_output(index, Type::Q6_K, orig.get(), nullptr);
        for (int n = 1; n <= 8; n++) {
            kernels::gemv_q8(Type::Q6_K, orig.get(), rows, width, q.get(), output.get(), nullptr, n);
            kernels::argmax(output.get(), rows, tmp.get(), top.get(), nullptr, n);
            const auto ref = top.download();
            const auto scores = output.download();
            TORCH_CUDA_CHECK(cudaMemset(output.get(), 0xff, output.bytes()));
            TORCH_CUDA_CHECK(cudaMemset(top.get(), 0xff, top.bytes()));
            kernels::bounded_argmax(index, Type::Q6_K, orig.get(), q.get(), output.get(), tmp.get(), top.get(), n,
                                    nullptr);
            const auto got = top.download();
            TORCH_CUDA_CHECK(cudaMemset(output.get(), 0xff, output.bytes()));
            kernels::output_logits(index, Type::Q6_K, orig.get(), output.get(), 0, n, nullptr);
            const auto replay = output.download();
            CHECK(std::memcmp(replay.data(), scores.data(), sizeof(float) * n * rows) == 0);
            for (int c = 0; c < n; c++) {
                CHECK(std::memcmp(&got[c], &ref[c], sizeof(ref[c])) == 0);
                if (trial == 1 || trial == 2)
                    CHECK(got[c].index == 0);
                if (trial == 3)
                    CHECK(got[c].index == (c % 2 ? 32 : 31));
            }
        }
    }
}

}  // namespace

int main() try {
    constexpr int rows = kernels::kOutputRows, width = kernels::kOutputWidth, bytes = width / 32 * 34;
    auto w = random_weights(rows * bytes);
    DeviceBuffer<uint8_t> orig(w), storage(kernels::output_index_bytes(Type::Q8_0));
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
        kernels::index_output(index, Type::Q8_0, orig.get(), nullptr);
        for (int n = 1; n <= 8; n++) {
            kernels::gemv_q8(Type::Q8_0, orig.get(), rows, width, q.get(), output.get(), nullptr, n);
            kernels::argmax(output.get(), rows, tmp.get(), top.get(), nullptr, n);
            const auto ref = top.download();
            const auto scores = output.download();
            TORCH_CUDA_CHECK(cudaMemset(output.get(), 0xff, output.bytes()));
            TORCH_CUDA_CHECK(cudaMemset(top.get(), 0xff, top.bytes()));
            kernels::bounded_argmax(index, Type::Q8_0, orig.get(), q.get(), output.get(), tmp.get(), top.get(), n,
                                    nullptr);
            const auto got = top.download();
            // Restore a separate range of logits for an explicit request to sample.
            const int split = n / 2;
            TORCH_CUDA_CHECK(cudaMemset(output.get(), 0xff, output.bytes()));
            if (split)
                kernels::output_logits(index, Type::Q8_0, orig.get(), output.get(), 0, split, nullptr);
            kernels::output_logits(index, Type::Q8_0, orig.get(), output.get() + split * rows, split, n - split,
                                   nullptr);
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
                kernels::head_argmax(head.get(), head_rows, used, used, q.get(), input.get(), work.get(),
                                     estimates.get(), scratch.get(), best.get(), prob.get(), n, nullptr);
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
    // Extra rows (counted < used: a head's rows past its list's): a counted winner has the row, score and probability
    // of a head of the counted rows alone, bit for bit; an extra winner is the exact winner, and its probability counts
    // it once on top of the counted rows' estimates.
    {
        const auto hw = random_weights(head_rows * bytes);
        std::vector<uint8_t> split(hw.size());
        for (int row = 0; row < head_rows; row++)
            kernels::split_head(hw.data() + row * bytes, row, head_rows, split.data());
        DeviceBuffer<uint8_t> plain(hw), head(split);
        x.upload(activations(width * 8, 40u));
        kernels::quantize_q8(x.get(), width * 8, q.get(), nullptr);
        constexpr int n = 8;
        kernels::gemv_q8(Type::Q8_0, plain.get(), head_rows, width, q.get(), output.get(), nullptr, n);
        kernels::argmax(output.get(), head_rows, tmp.get(), top.get(), nullptr, n);
        const auto ref = top.download();
        std::vector<int> winners;
        for (int c = 0; c < n; c++)
            winners.push_back(ref[c].index);
        std::sort(winners.begin(), winners.end());
        const int counted = std::max(1, winners[n / 2]);  // about half the columns won by an extra row
        std::vector<uint8_t> split_counted(static_cast<size_t>(counted) * bytes);  // a head of the counted rows only
        for (int row = 0; row < counted; row++)
            kernels::split_head(hw.data() + row * bytes, row, counted, split_counted.data());
        DeviceBuffer<uint8_t> head_counted(split_counted);
        kernels::head_argmax(head_counted.get(), counted, counted, counted, q.get(), input.get(), work.get(),
                             estimates.get(), scratch.get(), best.get(), prob.get(), n, nullptr);
        const auto alone = best.download();
        const auto alone_prob = prob.download();
        kernels::head_argmax(head.get(), head_rows, head_rows, counted, q.get(), input.get(), work.get(),
                             estimates.get(), scratch.get(), best.get(), prob.get(), n, nullptr);
        const auto got = best.download();
        const auto got_prob = prob.download();
        const auto est = estimates.download();
        int extra = 0;
        for (int c = 0; c < n; c++) {
            CHECK(std::memcmp(&got[c], &ref[c], sizeof(ref[c])) == 0);
            if (got[c].index < counted) {
                CHECK(std::memcmp(&got[c], &alone[c], sizeof(got[c])) == 0 && got_prob[c] == alone_prob[c]);
                continue;
            }
            double sum = 1.0;
            for (int i = 0; i < counted; i++)
                sum += std::exp(double{est[static_cast<size_t>(c * head_rows + i)]} - double{got[c].value});
            CHECK(std::abs(double{got_prob[c]} - 1.0 / sum) <= 1e-4 / sum);
            extra++;
        }
        CHECK(extra > 0 && extra < n);
    }
    check_q6k();
    return test::test_exit_code();
} catch (const std::exception& e) {
    std::fprintf(stderr, "bounded_argmax_test: %s\n", e.what());
    return 1;
}

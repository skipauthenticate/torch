#include <cstdint>
#include <cstdio>
#include <cstring>
#include <span>
#include <stdexcept>
#include <vector>

#include "model/model.h"

namespace {
void require(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}
}  // namespace

// Compare one chunk with short chunks that use neither repeated inputs nor partial table reads.
int main(int argc, char** argv) try {
    if (argc != 2) {
        std::fprintf(stderr, "usage: repeat_prefill_test MODEL.gguf\n");
        return 2;
    }
    torch::model::Options options;
    options.model = argv[1];
    options.context = 8192;
    options.prefill_columns = 4096;
    options.logits = true;
    options.fast_prefill = false;
    torch::model::Model model(options);
    const auto initial = model.expert_stats();
    require(initial.resident == initial.experts, "The test requires all experts in memory.");
    const auto feed = [&](std::span<const int32_t> tokens) {
        if (!model.prefill(tokens))
            throw std::runtime_error(model.error());
    };
    const auto capture = [&] {
        const auto row = model.logits(0);
        require(!row.empty(), "Missing prediction scores.");
        return std::vector<float>(row.begin(), row.end());
    };
    const auto advance = [&] {
        const int32_t token = 456;
        if (!model.verify(std::span(&token, 1)))
            throw std::runtime_error(model.error());
        return capture();
    };
    const auto same = [](const std::vector<float>& a, const std::vector<float>& b) {
        return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
    };
    for (const size_t distinct : {1u, 4u, 74u, 257u, 512u, 513u, 1024u, 4096u}) {
        const size_t width = distinct == 4096 ? 4096 : 1024;
        // Repeat the first 32 tokens, then add new tokens. At 512 and 513,
        // the first 256 inputs have repeats on both sides of the cutoff.
        std::vector<int32_t> tokens(width);
        for (size_t t = 0; t < width; ++t) {
            size_t key = t;
            if (distinct <= 513)
                key = t < 256 ? t % 32 : t - 256;
            tokens[t] = static_cast<int32_t>(100 + key % distinct);
        }
        // Include repeated groups that cross the table's end marker.
        if (distinct == 74 && model.config().ple_eos < static_cast<uint32_t>(model.config().n_vocab)) {
            const auto end = static_cast<int32_t>(model.config().ple_eos);
            for (auto& token : tokens)
                if (token == 120)
                    token = end;
        }
        const std::vector<int32_t> prefix{9, 8, 7};
        const auto text = std::span(tokens);
        model.reset();
        feed(prefix);
        feed(text.first(511));
        auto tail = text.subspan(511);
        while (tail.size() > 513) {
            feed(tail.first(512));
            tail = tail.subspan(512);
        }
        feed(tail);
        const auto ref = capture();
        const auto next = advance();
        model.reset();
        feed(prefix);
        feed(text);
        require(same(ref, capture()), "Prompt scores changed.");
        require(same(next, advance()), "Next position changed.");
        model.rewind();
        require(same(next, advance()), "Replayed position changed.");
        std::printf("%zu positions with a vocabulary of %zu passed.\n", width, distinct);
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "kernels/sampling/sample.h"
#include "model/model.h"

using torch::model::Model;

namespace {
void expect(bool ok, const std::string& message) {
    if (!ok)
        throw std::runtime_error(message);
}
}  // namespace

int main(int argc, char** argv) try {
    if (argc != 2) {
        std::fprintf(stderr, "usage: copy_window_test MODEL.gguf\n");
        return 2;
    }
    torch::model::Options options;
    options.model = argv[1];
    options.context = options.prefill_columns = 4096;
    options.logits = false;
    options.resident = 128;
    Model model(options);
    constexpr int prefix = 2050, width = 128;
    expect(model.copy_window_limit() >= width, "The test window must fit in the prompt workspace.");
    std::vector<int32_t> prompt(prefix);
    for (int i = 0; i < prefix; ++i)
        prompt[static_cast<size_t>(i)] = 100 + i % 61;
    expect(model.prefill(prompt), model.error());
    // Two reference sequences, a token at a time: the argmax, and a sampled request's draws (same seed, no penalties;
    // a temperature far above any request's, so that the draws leave this periodic prompt's argmax).
    torch::kernels::SamplingParams sampling;
    sampling.temperature = 100.0f, sampling.seed = 7;
    sampling.vocab_used = model.config().n_vocab_used;
    const int32_t first[2] = {model.argmax(0), model.sample(sampling, 0, 1)[0]};
    std::array<int32_t, width> predictions{};
    std::vector<int32_t> greedy;
    const torch::kernels::SamplingParams* const modes[] = {nullptr, &sampling};
    for (const auto* draws : modes) {
        const auto next = [&](int t) { return draws ? model.sample(*draws, t, 1)[0] : model.argmax(t); };
        std::vector<int32_t> gold{first[draws != nullptr]};
        model.rewind();
        for (int i = 0; i < width + 16; ++i) {
            expect(model.verify(std::span(gold).last(1)), model.error());
            gold.push_back(next(0));
        }
        if (draws)
            expect(gold != greedy, "The draws equal the argmax everywhere: the test compares nothing sampled.");
        greedy = gold;
        // A chunk of copied tokens keeps the ones before the first wrong token (all without one), as windows would,
        // and none after a predicted end of sequence (the generator accepts no draft after one).
        const auto eos =
            std::find(gold.begin() + 8, gold.begin() + 8 + width, static_cast<int32_t>(model.config().eos_token));
        const int before_eos = static_cast<int>(eos - gold.begin()) - 7;  // the columns up to the one predicting it
        for (const int bad : {-1, 1, 79, width - 1}) {
            model.rewind();
            expect(model.verify(std::span(gold).first(7)), model.error());
            model.lend_chunk();
            std::vector<int32_t> proposal(gold.begin() + 7, gold.begin() + 7 + width);
            if (bad >= 0)
                proposal[static_cast<size_t>(bad)] = (proposal[static_cast<size_t>(bad)] + 1) % 10000;
            expect(model.prefill(proposal, predictions, {}, draws), model.error());
            expect(model.prefill_end() == prefix, "Checking copied tokens replaced the prompt checkpoint.");
            const int kept = std::min(bad < 0 ? width : bad, before_eos), fed = 7 + kept;
            expect(std::equal(predictions.begin(), predictions.begin() + kept, gold.begin() + 8),
                   "A target prediction differs from single-token generation.");
            expect(model.position() == prefix + fed, "The chunk did not keep the tokens before the wrong one.");
            expect(model.verify(std::span(gold).subspan(static_cast<size_t>(fed), 8)), model.error());
            for (int t = 0; t < 8; ++t)
                expect(next(t) == gold[static_cast<size_t>(fed + t + 1)], "The next window used incorrect state.");
        }
    }
    std::puts(
        "Greedy and sampled: the accepted copy and three cut copies kept the right tokens, the prompt checkpoint "
        "and the next tokens.");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}

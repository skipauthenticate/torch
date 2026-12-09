// Batching (Options::slots) on the real model: sequences in slots of one model, their windows run together, give
// each the very results it gets alone.
//
//   batch_test windows MODEL CONTEXT STEPS PROMPT.tokens...
//       One slot per prompt, each prompt prefilled alone. Then STEPS one-token windows of every slot at once, each slot
//       on a thread of its own (the argmax fed back), against the same windows of each slot alone (rewound to its
//       prompt): every window's logits must be byte-identical.
//   batch_test requests MODEL CONTEXT DRAFT VOCAB PROMPT.tokens...
//       One slot per prompt, requests as the server runs them (speculative, the draft layer of each slot, wide copy
//       checks): greedy, then sampled with a seed (the last prompt also with penalties). Each request alone, one after
//       another, then all of them at once, each on a thread of its own started 0.4 s after the one before and
//       generating a different number of tokens: every request's tokens must equal its tokens alone.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "core/sha256.h"
#include "model/draft.h"
#include "model/model.h"
#include "runtime/generator.h"

using namespace torch;

namespace {

void expect(bool ok, const std::string& message) {
    if (!ok)
        throw std::runtime_error(message);
}

std::vector<int32_t> read_tokens(const char* path) {
    std::ifstream in(path);
    std::vector<int32_t> ids;
    std::string item;
    while (std::getline(in, item, ','))
        ids.push_back(static_cast<int32_t>(std::stol(item)));
    expect(!ids.empty(), std::string("no token ids in ") + path);
    return ids;
}

// The model with a slot per prompt; options as the C API sets them, apart from `logits`.
struct Slots {
    std::vector<std::unique_ptr<model::Model>> models;
    Slots(const char* path, int context, int n, bool logits, const std::vector<Reservation>& reserve = {}) {
        model::Options o;
        o.model = path;
        o.context = context;
        o.prefill_columns = 4096;
        o.logits = logits;
        o.slots = n;
        o.reserve = reserve;
        models.push_back(std::make_unique<model::Model>(o));
        for (int i = 1; i < n; ++i)
            models.push_back(std::make_unique<model::Model>(*models[0], i));
    }
};

// Runs f(slot) on a thread per slot at once (with a start delay of `stagger` ms per slot), rethrowing a failure.
template <class F>
void at_once(int n, int stagger, F&& f) {
    std::vector<std::thread> threads;
    std::vector<std::string> failures(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i)
        threads.emplace_back([&, i] {
            std::this_thread::sleep_for(std::chrono::milliseconds(stagger * i));
            try {
                f(i);
            } catch (const std::exception& e) {
                failures[static_cast<size_t>(i)] = e.what();
            }
        });
    for (std::thread& t : threads)
        t.join();
    for (const std::string& failure : failures)
        expect(failure.empty(), failure);
}

int windows(int argc, char** argv) {
    const int context = std::stoi(argv[3]), steps = std::stoi(argv[4]), n = argc - 5;
    std::vector<std::vector<int32_t>> prompts;
    for (int i = 0; i < n; ++i)
        prompts.push_back(read_tokens(argv[5 + i]));
    Slots s(argv[2], context, n, true);
    const size_t vocab = static_cast<size_t>(s.models[0]->config().n_vocab);
    std::vector<int32_t> first(static_cast<size_t>(n));  // each prompt's next token
    for (int i = 0; i < n; ++i) {
        model::Model& m = *s.models[static_cast<size_t>(i)];
        const std::vector<int32_t>& p = prompts[static_cast<size_t>(i)];
        for (size_t at = 0; at < p.size(); at += 4096)
            expect(m.prefill(std::span(p).subspan(at, std::min<size_t>(4096, p.size() - at))), m.error());
        first[static_cast<size_t>(i)] = m.argmax(0);
    }
    // a slot's windows from its prompt's end: the SHA-256 of each window's logits, and its tokens
    const auto run = [&](int i, std::vector<std::string>& digests) {
        model::Model& m = *s.models[static_cast<size_t>(i)];
        m.rewind();
        int32_t next = first[static_cast<size_t>(i)];
        for (int t = 0; t < steps; ++t) {
            expect(m.verify(std::span(&next, 1)), m.error());
            const std::span<const float> logits = m.logits(0);
            expect(logits.size() == vocab, "no logits");
            const auto d =
                Sha256().add({reinterpret_cast<const uint8_t*>(logits.data()), logits.size_bytes()}).digest();
            digests.emplace_back(reinterpret_cast<const char*>(d.data()), d.size());
            next = m.argmax(0);
        }
        m.leave();
    };
    std::vector<std::vector<std::string>> alone(static_cast<size_t>(n)), together(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i)
        run(i, alone[static_cast<size_t>(i)]);
    at_once(n, 0, [&](int i) { run(i, together[static_cast<size_t>(i)]); });
    for (int i = 0; i < n; ++i)
        for (int t = 0; t < steps; ++t)
            expect(alone[static_cast<size_t>(i)][static_cast<size_t>(t)] ==
                       together[static_cast<size_t>(i)][static_cast<size_t>(t)],
                   "slot " + std::to_string(i) + ": the logits of window " + std::to_string(t) +
                       " differ from the slot's alone");
    std::printf("windows: %d slots x %d one-token windows together, every logit byte equal to each alone\n", n, steps);
    return 0;
}

int requests(int argc, char** argv) {
    const int context = std::stoi(argv[3]), n = argc - 6;
    const char* draft_file = argv[4];
    std::vector<std::vector<int32_t>> prompts;
    for (int i = 0; i < n; ++i)
        prompts.push_back(read_tokens(argv[6 + i]));
    std::vector<int32_t> vocab;
    {
        std::ifstream in(argv[5]);
        for (long id; in >> id;)
            vocab.push_back(static_cast<int32_t>(id));
    }
    std::vector<model::DraftVariant> variants(1);
    variants[0].head_rows = std::min<int>(81920, static_cast<int>(vocab.size()));
    Slots s(argv[2], context, n, false, {model::Draft::reservation(argv[2], draft_file, variants, context, n)});
    std::vector<std::unique_ptr<model::Draft>> drafts;
    std::vector<std::unique_ptr<runtime::Generator>> generators;
    for (int i = 0; i < n; ++i) {
        model::Model& m = *s.models[static_cast<size_t>(i)];
        drafts.push_back(i == 0 ? std::make_unique<model::Draft>(m, draft_file, variants, vocab, context)
                                : std::make_unique<model::Draft>(*drafts[0], m));
        generators.push_back(std::make_unique<runtime::Generator>(m, drafts.back().get(), 1, 4096));
    }
    const int copy = s.models[0]->copy_window_limit() - 1;
    for (const bool sampled : {false, true}) {
        const auto request = [&](int i) {
            runtime::Request r;
            r.prompt = prompts[static_cast<size_t>(i)];
            r.max_tokens = 96 + 48 * i;
            r.spec = 5, r.draft_depth = 5, r.window = model::kMaxColumns, r.rewind_only = true;
            r.copy_depth = std::max(model::kMaxColumns - 1, copy);
            if ((r.sample = sampled)) {
                r.sampling.temperature = 1.0f, r.sampling.top_k = 20, r.sampling.top_p = 0.95f;
                r.sampling.repetition_penalty = i == n - 1 ? 1.1f : 1.0f;
                r.seed = 1000 + static_cast<uint64_t>(i);
            }
            generators[static_cast<size_t>(i)]->forget();
            return generators[static_cast<size_t>(i)]->generate(r).sequence;
        };
        std::vector<std::vector<int32_t>> alone(static_cast<size_t>(n)), together(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i)
            alone[static_cast<size_t>(i)] = request(i);
        const auto start = std::chrono::steady_clock::now();
        at_once(n, 400, [&](int i) { together[static_cast<size_t>(i)] = request(i); });
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        size_t generated = 0;
        for (int i = 0; i < n; ++i) {
            const auto& a = alone[static_cast<size_t>(i)];
            expect(a == together[static_cast<size_t>(i)], std::string(sampled ? "sampled" : "greedy") + " request " +
                                                              std::to_string(i) +
                                                              ": the tokens together differ from the tokens alone");
            generated += a.size() - prompts[static_cast<size_t>(i)].size();
        }
        std::printf("requests %s: %d at once, %zu tokens equal to each alone (%.1f s together)\n",
                    sampled ? "sampled" : "greedy", n, generated, seconds);
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) try {
    if (argc >= 6 && std::strcmp(argv[1], "windows") == 0)
        return windows(argc, argv);
    if (argc >= 7 && std::strcmp(argv[1], "requests") == 0)
        return requests(argc, argv);
    std::fprintf(stderr,
                 "usage: batch_test windows MODEL CONTEXT STEPS PROMPT.tokens...\n"
                 "       batch_test requests MODEL CONTEXT DRAFT VOCAB PROMPT.tokens...\n");
    return 2;
} catch (const std::exception& e) {
    std::fprintf(stderr, "batch_test: %s\n", e.what());
    return 1;
}

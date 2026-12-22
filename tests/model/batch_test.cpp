// Batching (Options::slots) on the real model: sequences in slots of one model, their windows run together, give
// each the very results it gets alone. CONTEXT is every slot's size, or one per slot separated by commas (slots of
// different sizes: model::Options::contexts).
//
//   batch_test windows MODEL CONTEXT STEPS PROMPT.tokens...
//       One slot per prompt, each prompt prefilled alone. Then STEPS windows of every slot at once, each slot on a
//       thread of its own, against the same windows of each slot alone (rewound to its prompt): every column's logits
//       must be byte-identical. Window t of slot i has 1 + (t + i) % (8 / slots) columns (the argmax fed back, then
//       prompt tokens as drafts) and keeps 1 + (3 t + i) % width of them (accept() cuts the rest), so cut windows of
//       several widths share passes.
//   batch_test requests MODEL CONTEXT DRAFT VOCAB PROMPT.tokens...
//       One slot per prompt, requests as the server runs them (speculative, the draft layer of each slot, wide copy
//       checks): greedy, then sampled with a seed (the last prompt also with penalties). Each request alone, one after
//       another, then all of them at once, each on a thread of its own started 0.4 s after the one before and
//       generating a different number of tokens: every request's tokens must equal its tokens alone.
//   batch_test alone MODEL CONTEXT DRAFT VOCAB PROMPT.tokens...
//       The requests mode's requests on one slot, one after another, printing their tokens as the requests mode
//       does: run it at another context to compare (for example the requests at 65,536 tokens a slot, alone at
//       262,144).
//   batch_test prefix MODEL CONTEXT DRAFT VOCAB A.tokens B.tokens
//       Two slots sharing a prefix cache, a block checkpoint at 3,000 tokens: A on slot 0; A's first 3,000 tokens and
//       1,000 of B's on slot 1, which copies the block's rows from slot 0's KV cache; B on slot 0, which shares no
//       block and parks A's rows; A on slot 0 again, which copies the block back from slot 1. Every request's tokens
//       must equal its run without saved prefixes, and the second and fourth must reuse the block.
//   batch_test block MODEL CONTEXT DRAFT VOCAB X Y Z
//       One slot with saved prefixes (2 GiB): the prompts X, Y and Z (X.tokens and X.meta, its stable length and then
//       its block checkpoints: board_gates.py agents-dry), which share their blocks. X (greedy) and Z (sampled) fully
//       prefilled on an empty cache; then Y, X and Z in turn, where X and Z restore the longest block Y saved: their
//       tokens must equal the fully prefilled ones.
//   batch_test draft-chunk MODEL CONTEXT DRAFT PROMPT.tokens
//       Check a prompt's draft cache against the original one-token pass for both normalization modes.
//   batch_test budget MODEL CONTEXT DRAFT VOCAB PROMPT.tokens
//       Short requests must use only the draft positions that can affect the output.
//   batch_test speed MODEL CONTEXT DRAFT VOCAB TOKENS PROMPT.tokens...
//       One slot per prompt: each takes its prompt and one token (one after another), then every slot decodes TOKENS
//       more at once from there (greedy, the server's speculation): the tokens per second of all slots together, and
//       of each.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <span>
#include <sstream>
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

const auto started = std::chrono::steady_clock::now();

// A line on stderr with the seconds since the start, to see where a run spends its time (or stops).
void progress(const std::string& what) {
    std::fprintf(stderr, "%7.1f s %s\n",
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count(), what.c_str());
}

// CONTEXT: one size for every slot, or one per slot separated by commas (Options::contexts); the largest.
std::vector<int> contexts_of(const char* text) {
    std::vector<int> out;
    std::string item;
    for (std::istringstream in(text); std::getline(in, item, ',');)
        out.push_back(std::stoi(item));
    expect(!out.empty(), "no context");
    return out;
}
int largest(const char* text) {
    const std::vector<int> c = contexts_of(text);
    return *std::max_element(c.begin(), c.end());
}

// The model with a slot per prompt; options as the C API sets them, apart from `logits`.
struct Slots {
    std::vector<std::unique_ptr<model::Model>> models;
    Slots(const char* path, const char* context, int n, bool logits, const std::vector<Reservation>& reserve = {}) {
        model::Options o;
        o.model = path;
        o.context = largest(context);
        if (const std::vector<int> each = contexts_of(context); each.size() > 1)
            o.contexts = each;
        o.prefill_columns = 4096;
        o.logits = logits;
        o.slots = n;
        o.reserve = reserve;
        if (const char* pool = std::getenv("BATCH_KV_TOKENS"))  // paged KV, as torch_server --kv-tokens
            o.kv_tokens = std::atoi(pool);
        if (const char* placement = std::getenv("BATCH_PLACEMENT"))  // a model whose experts do not all fit
            o.placement = placement;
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
    const char* context = argv[3];
    const int steps = std::stoi(argv[4]), n = argc - 5;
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
        m.leave();  // the prefill chunk is the next slot's
    }
    progress("prompts in");
    // a slot's windows from its prompt's end: the SHA-256 of each window's logits, and its tokens
    const auto run = [&](int i, std::vector<std::string>& digests) {
        model::Model& m = *s.models[static_cast<size_t>(i)];
        m.rewind();
        const std::vector<int32_t>& p = prompts[static_cast<size_t>(i)];
        std::vector<int32_t> win{first[static_cast<size_t>(i)]};
        for (int t = 0; t < steps; ++t) {
            const int width = 1 + (t + i) % std::max(1, model::kMaxColumns / n), keep = 1 + (3 * t + i) % width;
            for (int j = 1; j < width; ++j)
                win.push_back(p[static_cast<size_t>(t * 7 + j) % p.size()]);
            expect(m.verify(win), m.error());
            Sha256 h;
            for (int c = 0; c < width; ++c) {
                const std::span<const float> logits = m.logits(c);
                expect(logits.size() == vocab, "no logits");
                h.add({reinterpret_cast<const uint8_t*>(logits.data()), logits.size_bytes()});
            }
            const auto d = h.digest();
            digests.emplace_back(reinterpret_cast<const char*>(d.data()), d.size());
            win.assign(1, m.argmax(keep - 1));
            if (keep < width)
                expect(m.accept(keep), m.error());
        }
        m.leave();
    };
    std::vector<std::vector<std::string>> alone(static_cast<size_t>(n)), together(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i)
        run(i, alone[static_cast<size_t>(i)]);
    progress("alone done");
    at_once(n, 0, [&](int i) { run(i, together[static_cast<size_t>(i)]); });
    for (int i = 0; i < n; ++i)
        for (int t = 0; t < steps; ++t)
            expect(alone[static_cast<size_t>(i)][static_cast<size_t>(t)] ==
                       together[static_cast<size_t>(i)][static_cast<size_t>(t)],
                   "slot " + std::to_string(i) + ": the logits of window " + std::to_string(t) +
                       " differ from the slot's alone");
    std::printf(
        "windows: %d slots x %d windows (1 to %d columns, cut) together, every logit byte equal to each alone\n", n,
        steps, std::max(1, model::kMaxColumns / n));
    return 0;
}

// Slots with a draft layer and a generator each, as the C API opens them.
struct Engine {
    std::vector<model::DraftVariant> variants{1};
    std::vector<int32_t> vocab;
    std::unique_ptr<Slots> s;
    std::vector<std::unique_ptr<model::Draft>> drafts;
    std::vector<std::unique_ptr<runtime::Generator>> generators;
    Engine(const char* path, const char* context, const char* draft_file, const char* vocab_file, int n,
           const runtime::PrefixOptions& prefix = {}) {
        const model::DraftVocab list = model::read_draft_vocab(vocab_file);
        variants[0].head_rows = std::min<int>(81920, static_cast<int>(list.ids.size()));
        vocab = model::head_ids(variants, list);  // as the C API: the list's rows, then its extra ones
        std::vector reserve{model::Draft::reservation(path, draft_file, variants, largest(context), n)};
        prefix.reserve(reserve);
        s = std::make_unique<Slots>(path, context, n, false, reserve);
        for (int i = 0; i < n; ++i) {
            model::Model& m = *s->models[static_cast<size_t>(i)];
            drafts.push_back(i == 0 ? std::make_unique<model::Draft>(m, draft_file, variants, vocab, m.context())
                                    : std::make_unique<model::Draft>(*drafts[0], m));
            generators.push_back(
                i == 0 ? std::make_unique<runtime::Generator>(m, drafts.back().get(), 1, 4096, prefix)
                       : std::make_unique<runtime::Generator>(m, drafts.back().get(), 1, 4096, *generators[0]));
        }
    }
    // Runs a request on slot i; paged, its pages are taken as it grows and the ones past its sequence given back after,
    // as the C API does (without taking idle slots' pages: the pool must hold every slot's requests).
    runtime::Result generate(int i, const runtime::Request& r) {
        model::Model& m = *s->models[static_cast<size_t>(i)];
        runtime::Observer o;
        if (m.paged())
            o.on_rows = [&m](int rows) { return m.hold(rows); };
        runtime::Result out = generators[static_cast<size_t>(i)]->generate(r, o);
        m.release(m.position());
        return out;
    }
    // A request as the C API makes it (speculative, wide copy checks, sessions).
    runtime::Request request(const std::vector<int32_t>& prompt, int tokens) const {
        runtime::Request r;
        r.prompt = prompt;
        r.max_tokens = tokens;
        r.spec = 5, r.draft_depth = 5, r.window = model::kMaxColumns, r.rewind_only = true;
        r.copy_depth = std::max(model::kMaxColumns - 1, s->models[0]->copy_window_limit() - 1);
        if (const char* swaps = std::getenv("BATCH_SWAPS"))  // swaps after the prompt, as torch_server --swaps
            r.swaps_after_prompt = std::atoi(swaps);
        return r;
    }
};

int draft_chunk(char** argv) {
    const auto prompt = read_tokens(argv[5]);
    expect(prompt.size() >= 4096, "draft-chunk needs at least 4096 input tokens");
    const std::vector<model::DraftVariant> variants{{false, 0}, {false, 0}, {true, 0}, {true, 0}};
    const int context = largest(argv[3]);
    expect(context >= 8192, "draft-chunk needs a context of at least 8192");
    Slots slots(argv[2], argv[3], 1, false, {model::Draft::reservation(argv[2], argv[4], variants, context)});
    auto& m = *slots.models[0];
    model::Draft draft(m, argv[4], variants, {}, context);
    std::vector<model::Drafted> scratch;
    int first = 0;
    for (int length : {256, 257, 321, 4096}) {
        const auto input = std::span(prompt).first(static_cast<size_t>(length));
        expect(m.prefill(input), m.error());
        for (int v : {0, 2}) {
            const int done = draft.prefill(v, first, length);
            const int expected = length <= 256 ? 0 : (length - 1) / 64 * 64;
            expect(done == expected, "unexpected number of draft K/V rows");
            for (int i = 0; i < done; ++i) {
                m.stage_residuals(i, 1);
                draft.run(v + 1, first + i, input.subspan(static_cast<size_t>(i + 1), 1), 0, scratch);
            }
            if (done > 0)
                expect(draft.first_kv_difference(v, v + 1, done, first) < 0,
                       "draft chunk differs from single positions");
        }
        first += length;
    }
    std::printf("draft-chunk: all keys and values equal one position at a time, pooled and per stream\n");
    return 0;
}

int budget(char** argv) {
    Engine e(argv[2], argv[3], argv[4], argv[5], 1);
    auto prompt = read_tokens(argv[6]);
    prompt.resize(std::min<size_t>(prompt.size(), 129));
    for (bool sample : {false, true}) {
        runtime::Request r = e.request(prompt, 12);
        r.sample = sample;
        r.sampling.temperature = 1.0f;
        r.sampling.top_k = 20;
        r.sampling.top_p = 0.95f;
        r.seed = 77;
        r.spec = r.draft_depth = 0;
        e.generators[0]->forget();
        const auto reference = e.generate(0, r).sequence;
        expect(reference.size() == prompt.size() + 12, "short reference");
        r.spec = r.draft_depth = 5;
        for (const char* policy : {"fixed", "adaptive-stop"}) {
            r.policy = policy;
            r.carry_policy = true;
            for (int n : {12, 1, 2, 3, 4, 6, 7, 8}) {
                r.max_tokens = n;
                e.generators[0]->forget();
                const auto out = e.generate(0, r);
                expect(out.sequence.size() == prompt.size() + static_cast<size_t>(n) &&
                           std::equal(out.sequence.begin(), out.sequence.end(), reference.begin()),
                       "short request differs from direct generation");
                expect(out.window_tokens == n - 1, "verification passed the output limit");
                const auto& drafts = out.variants.at(0).drafts.at(0);
                expect(static_cast<int>(drafts.size()) == std::clamp(n - 2, 0, r.spec), "initial draft depth");
                if (n <= 2)
                    expect(out.verified_drafts == 0, "verified unused drafts");
            }
        }
    }
    progress("budget: all short requests matched direct generation");
    return 0;
}

int prefix(char** argv) {
    constexpr size_t kBlock = 3000;
    const char* context = argv[3];
    const std::vector<int32_t> a = read_tokens(argv[6]), other = read_tokens(argv[7]);
    expect(a.size() > kBlock + 100 && other.size() > 1100, "the prompts are too short");
    std::vector<int32_t> b(a.begin(), a.begin() + kBlock);
    b.insert(b.end(), other.begin() + 100, other.begin() + 1100);
    runtime::PrefixOptions cache;
    cache.memory_bytes = uint64_t{1} << 30;
    Engine e(argv[2], context, argv[4], argv[5], 2, cache);
    const auto run = [&](int slot, const std::vector<int32_t>& prompt) {
        runtime::Request r = e.request(prompt, 64);
        r.checkpoints = {{kBlock, PrefixKind::block}};
        return e.generators[static_cast<size_t>(slot)]->generate(r);
    };
    const auto forget = [&] {
        for (auto& g : e.generators)
            g->forget();
    };
    const std::vector<std::pair<int, const std::vector<int32_t>*>> plan{{0, &a}, {1, &b}, {0, &other}, {0, &a}};
    std::vector<std::vector<int32_t>> fresh;
    for (const auto& [slot, prompt] : plan) {  // without saved prefixes
        forget();
        fresh.push_back(run(slot, *prompt).sequence);
    }
    progress("prefix: fresh runs");
    forget();
    const size_t want[] = {0, kBlock, 0, kBlock};  // the tokens each request reuses
    for (size_t i = 0; i < plan.size(); ++i) {
        const runtime::Result r = run(plan[i].first, *plan[i].second);
        expect(r.sequence == fresh[i], "prefix request " + std::to_string(i) + ": the tokens differ from a fresh run");
        expect(r.resume.at == want[i], "prefix request " + std::to_string(i) + " reused " +
                                           std::to_string(r.resume.at) + " tokens, not " + std::to_string(want[i]));
    }
    std::printf("prefix: 4 requests on 2 slots, the block reused from the other slot's rows, tokens equal\n");
    return 0;
}

int block(char** argv) {
    struct Prompt {
        std::vector<int32_t> ids;
        size_t stable = 0;
        std::vector<std::pair<size_t, PrefixKind>> blocks;
    };
    std::vector<Prompt> p(3);
    for (int i = 0; i < 3; ++i) {
        p[static_cast<size_t>(i)].ids = read_tokens((std::string(argv[6 + i]) + ".tokens").c_str());
        std::ifstream meta(std::string(argv[6 + i]) + ".meta");
        meta >> p[static_cast<size_t>(i)].stable;
        for (size_t at; meta >> at;)
            p[static_cast<size_t>(i)].blocks.emplace_back(at, PrefixKind::block);
        expect(!p[static_cast<size_t>(i)].blocks.empty(), std::string("no block checkpoints in ") + argv[6 + i]);
    }
    runtime::PrefixOptions cache;
    cache.memory_bytes = uint64_t{2} << 30;
    Engine e(argv[2], argv[3], argv[4], argv[5], 1, cache);
    const auto run = [&](const Prompt& q, bool sampled) {
        runtime::Request r = e.request(q.ids, 128);
        r.stable = q.stable, r.checkpoints = q.blocks;
        if ((r.sample = sampled)) {
            r.sampling.temperature = 1.0f, r.sampling.top_k = 20, r.sampling.top_p = 0.95f;
            r.seed = 77;
        }
        return e.generators[0]->generate(r);
    };
    const Prompt &x = p[0], &y = p[1], &z = p[2];
    e.generators[0]->forget();
    const std::vector<int32_t> fresh_x = run(x, false).sequence;
    e.generators[0]->forget();
    const std::vector<int32_t> fresh_z = run(z, true).sequence;
    progress("block: fresh runs");
    e.generators[0]->forget();
    run(y, false);
    const runtime::Result rx = run(x, false), rz = run(z, true);
    const size_t longest = x.blocks.back().first;
    expect(rx.resume.at == longest && rz.resume.at == longest, "X and Z reused " + std::to_string(rx.resume.at) +
                                                                   " and " + std::to_string(rz.resume.at) +
                                                                   " tokens, not " + std::to_string(longest));
    expect(rx.sequence == fresh_x, "X restored from the block differs from X fully prefilled");
    expect(rz.sequence == fresh_z, "Z restored from the block differs from Z fully prefilled");
    std::printf(
        "block: X greedy and Z sampled restored from the %zu-token block, tokens equal to fully prefilled "
        "(%zu and %zu generated)\n",
        longest, fresh_x.size() - x.ids.size(), fresh_z.size() - z.ids.size());
    return 0;
}

int speed(int argc, char** argv) {
    const char* context = argv[3];
    const int tokens = std::stoi(argv[6]), n = argc - 7;
    std::vector<std::vector<int32_t>> prompts;
    for (int i = 0; i < n; ++i)
        prompts.push_back(read_tokens(argv[7 + i]));
    Engine e(argv[2], context, argv[4], argv[5], n);
    progress("loaded");
    const Budget& budget = e.s->models[0]->budget();
    std::printf("memory: %d of %d experts resident, %.2f GiB available after loading\n", budget.resident + budget.added,
                budget.experts, static_cast<double>(budget.available_after_load) / static_cast<double>(kGiB));
    for (int i = 0; i < n; ++i)  // the prompt and one token; the next request rewinds to the prompt's end
        prompts[static_cast<size_t>(i)] = e.generate(i, e.request(prompts[static_cast<size_t>(i)], 1)).sequence;
    progress("speed: prompts in");
    std::vector<double> seconds(static_cast<size_t>(n));
    std::vector<size_t> made(static_cast<size_t>(n));
    std::vector<runtime::Result> results(static_cast<size_t>(n));
    const model::DecodeTimes before = e.s->models[0]->decode_times();
    const auto start = std::chrono::steady_clock::now();
    at_once(n, 0, [&](int i) {
        const auto& p = prompts[static_cast<size_t>(i)];
        const auto began = std::chrono::steady_clock::now();
        results[static_cast<size_t>(i)] = e.generate(i, e.request(p, tokens));
        made[static_cast<size_t>(i)] = results[static_cast<size_t>(i)].sequence.size() - p.size();
        seconds[static_cast<size_t>(i)] =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
    });
    const double all = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    size_t total = 0;
    std::string each;
    for (int i = 0; i < n; ++i) {
        total += made[static_cast<size_t>(i)];
        each +=
            " " + std::to_string(static_cast<double>(made[static_cast<size_t>(i)]) / seconds[static_cast<size_t>(i)])
                      .substr(0, 5);
    }
    const model::DecodeTimes after = e.s->models[0]->decode_times();
    std::printf(
        "speed: %d slots, %zu tokens in %.2f s: %.1f tok/s together (each:%s); windows %.0f ms, of which "
        "PLE reads %.0f ms and the GPU %.0f ms\n",
        n, total, all, static_cast<double>(total) / all, each.c_str(), after.total - before.total,
        after.ple - before.ple, after.gpu - before.gpu);
    for (int i = 0; i < n; ++i) {
        const runtime::Result& r = results[static_cast<size_t>(i)];
        const double w = std::max(1, r.windows);
        std::printf(
            "  slot %d: %d windows, %d drafts verified, %.2f tokens, %.1f ms verifying, %.1f ms drafting a window\n", i,
            r.windows, r.verified_drafts, r.window_tokens / w, r.verify_ms / w, r.extend_ms / w);
    }
    return 0;
}

// Request i of n of the requests mode: 96 + 48 i tokens; sampled with the seed 1000 + i, the last with a repetition
// penalty.
runtime::Request numbered(const Engine& e, const std::vector<int32_t>& prompt, int i, int n, bool sampled) {
    runtime::Request r = e.request(prompt, 96 + 48 * i);
    if ((r.sample = sampled)) {
        r.sampling.temperature = 1.0f, r.sampling.top_k = 20, r.sampling.top_p = 0.95f;
        r.sampling.repetition_penalty = i == n - 1 ? 1.1f : 1.0f;
        r.seed = 1000 + static_cast<uint64_t>(i);
    }
    return r;
}

void print_ids(bool sampled, int i, const std::vector<int32_t>& sequence, size_t prompt) {
    std::printf("%s %d generated tokens:", sampled ? "sampled" : "greedy", i);
    for (size_t t = prompt; t < sequence.size(); ++t)
        std::printf("%s%d", t == prompt ? " " : ",", sequence[t]);
    std::printf("\n");
}

int alone(int argc, char** argv) {
    const char* context = argv[3];
    const int n = argc - 6;
    Engine e(argv[2], context, argv[4], argv[5], 1);
    for (const bool sampled : {false, true})
        for (int i = 0; i < n; ++i) {
            const std::vector<int32_t> prompt = read_tokens(argv[6 + i]);
            e.generators[0]->forget();
            print_ids(sampled, i, e.generate(0, numbered(e, prompt, i, n, sampled)).sequence, prompt.size());
        }
    return 0;
}

int requests(int argc, char** argv) {
    const char* context = argv[3];
    const int n = argc - 6;
    std::vector<std::vector<int32_t>> prompts;
    for (int i = 0; i < n; ++i)
        prompts.push_back(read_tokens(argv[6 + i]));
    Engine e(argv[2], context, argv[4], argv[5], n);
    progress("loaded");
    auto& generators = e.generators;
    for (const bool sampled : {false, true}) {
        const auto request = [&](int i) {
            generators[static_cast<size_t>(i)]->forget();
            return e.generate(i, numbered(e, prompts[static_cast<size_t>(i)], i, n, sampled)).sequence;
        };
        std::vector<std::vector<int32_t>> alone(static_cast<size_t>(n)), together(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i)
            alone[static_cast<size_t>(i)] = request(i);
        progress(std::string(sampled ? "sampled" : "greedy") + " requests alone");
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
        for (int i = 0; i < n; ++i)  // for comparisons with other runs (the alone mode)
            print_ids(sampled, i, together[static_cast<size_t>(i)], prompts[static_cast<size_t>(i)].size());
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) try {
    // A run that has not ended after this many seconds (BATCH_TEST_SECONDS, default 300) waits on itself: it stops,
    // so a check under a time limit reports the hang instead of losing the rest.
    const int limit = std::getenv("BATCH_TEST_SECONDS") ? std::atoi(std::getenv("BATCH_TEST_SECONDS")) : 300;
    std::thread([limit] {
        std::this_thread::sleep_for(std::chrono::seconds(limit));
        progress("no end after " + std::to_string(limit) + " s: stopped (a deadlock?)");
        std::_Exit(3);
    }).detach();
    if (argc >= 6 && std::strcmp(argv[1], "windows") == 0)
        return windows(argc, argv);
    if (argc >= 7 && std::strcmp(argv[1], "requests") == 0)
        return requests(argc, argv);
    if (argc >= 8 && std::strcmp(argv[1], "speed") == 0)
        return speed(argc, argv);
    if (argc == 6 && std::strcmp(argv[1], "draft-chunk") == 0)
        return draft_chunk(argv);
    if (argc == 7 && std::strcmp(argv[1], "budget") == 0)
        return budget(argv);
    if (argc == 8 && std::strcmp(argv[1], "prefix") == 0)
        return prefix(argv);
    if (argc >= 7 && std::strcmp(argv[1], "alone") == 0)
        return alone(argc, argv);
    if (argc == 9 && std::strcmp(argv[1], "block") == 0)
        return block(argv);
    std::fprintf(stderr,
                 "usage: batch_test windows MODEL CONTEXT STEPS PROMPT.tokens...\n"
                 "       batch_test requests MODEL CONTEXT DRAFT VOCAB PROMPT.tokens...\n"
                 "       batch_test speed MODEL CONTEXT DRAFT VOCAB TOKENS PROMPT.tokens...\n"
                 "       batch_test draft-chunk MODEL CONTEXT DRAFT PROMPT.tokens\n"
                 "       batch_test budget MODEL CONTEXT DRAFT VOCAB PROMPT.tokens\n"
                 "       batch_test prefix MODEL CONTEXT DRAFT VOCAB A.tokens B.tokens\n"
                 "       batch_test alone MODEL CONTEXT DRAFT VOCAB PROMPT.tokens...\n"
                 "       batch_test block MODEL CONTEXT DRAFT VOCAB X Y Z\n");
    return 2;
} catch (const std::exception& e) {
    std::fprintf(stderr, "batch_test: %s\n", e.what());
    return 1;
}

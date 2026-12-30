// The C API (include/torch_engine.h) over Model, Draft and runtime::Generator. No exception leaves these functions:
// each catches, records the message on the handle and returns a status.
#include "torch_engine.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "core/error.h"
#include "model/block_draft.h"
#include "model/draft.h"
#include "model/model.h"
#include "model/vision.h"
#include "runtime/generator.h"

using namespace torch;

struct torch_engine {
    model::Options options;
    // per slot (options.slots): its sequence (models[0] loads the model), its draft layer (none without one) and the
    // generator that runs its requests
    std::vector<std::unique_ptr<model::Model>> models;
    std::vector<std::unique_ptr<model::Draft>> drafts;
    std::unique_ptr<model::Vision> vision;
    std::vector<std::unique_ptr<runtime::Generator>> generators;
    int swaps = 0;
    mutable std::mutex mutex;       // the fields below
    std::condition_variable freed;  // a slot finished its request
    std::vector<char> busy;         // the slots running a request
    std::vector<uint64_t> used;     // when each slot last took a request
    uint64_t clock = 0;
    std::atomic<uint64_t> cancels{0};  // torch_engine_cancel()s: read after each window and chunk, and before a pass
    std::map<std::thread::id, std::string> errors;  // the last failure of each thread's calls
    std::map<std::thread::id, torch_engine_stats> last;
};

namespace {

// The calling thread's last failure on e (torch_engine_error).
void fail(torch_engine* e, std::string message) {
    const std::lock_guard lock(e->mutex);
    e->errors[std::this_thread::get_id()] = std::move(message);
}

// The free slot whose sequence the prompt resumes furthest (the end of its last prefill, when the prompt starts with
// its tokens up to there: Generator::generate), else the one least recently used; -1 when no free slot holds the
// prompt. With slots of different contexts, those that also hold `tokens` more come first, and at equal reach the
// smaller. Holds e->mutex.
int pick_slot(const torch_engine& e, std::span<const int32_t> prompt, int64_t tokens, bool continues) {
    int best = -1;
    size_t reach = 0;
    bool room = false;
    for (size_t i = 0; i < e.busy.size(); ++i) {
        const int64_t context = e.models[i]->context(), n = static_cast<int64_t>(prompt.size());
        if (e.busy[i] || n >= context)
            continue;
        const bool fits = n + tokens <= context;
        const std::vector<int32_t>& seq = e.generators[i]->sequence();
        const int end = e.models[i]->prefill_end();
        const auto reaches = [&](size_t k) {
            return k > 0 && k <= seq.size() && k < prompt.size() &&
                   std::equal(seq.begin(), seq.begin() + static_cast<std::ptrdiff_t>(k), prompt.begin());
        };
        // a continuing request reaches as far as the slot has read (Request::extend), others to its last prefill
        const size_t fed = static_cast<size_t>(e.models[i]->position());
        const size_t at = continues && reaches(fed)                      ? fed
                          : end > 0 && reaches(static_cast<size_t>(end)) ? static_cast<size_t>(end)
                                                                         : 0;
        const size_t b = static_cast<size_t>(best);
        if (best < 0 || fits > room ||
            (fits == room &&
             (at > reach || (at == reach && (context < e.models[b]->context() ||
                                             (context == e.models[b]->context() && e.used[i] < e.used[b]))))))
            best = static_cast<int>(i), reach = at, room = fits;
    }
    return best;
}

// Paged KV: makes `slot` hold positions [0, n), taking the pages of idle slots, least recently used first, when too
// few are free (Generator::release parks their prefixes); false when the busy slots hold too many. Holds e.mutex.
bool take_rows(torch_engine& e, size_t slot, int n) {
    while (!e.models[slot]->hold(n)) {
        size_t victim = slot;
        for (size_t i = 0; i < e.busy.size(); ++i)
            if (i != slot && !e.busy[i] && e.models[i]->rows() > 0 && (victim == slot || e.used[i] < e.used[victim]))
                victim = i;
        if (victim == slot)
            return false;
        e.generators[victim]->release();
    }
    return true;
}

// Each ABI's struct size differs from the next one's, padding included: the size tells them apart.
static_assert(sizeof(torch_engine_options) != offsetof(torch_engine_options, kv_tokens));
static_assert(sizeof(torch_engine_params) != offsetof(torch_engine_params, allowed));

constexpr int kSpecDrafts = 5;
constexpr int kVisionTokens = 1024;  // torch_engine_options::vision_max_tokens 0
constexpr size_t kOldParams = offsetof(torch_engine_params, checkpoints);
constexpr size_t kAbi3Params = offsetof(torch_engine_params, images);
constexpr size_t kAbi4Params = offsetof(torch_engine_params, allowed);
constexpr size_t kAbi8Params = offsetof(torch_engine_params, continues);
constexpr size_t kAbi9Params = offsetof(torch_engine_params, on_logprobs);
constexpr size_t kAbi10Params = offsetof(torch_engine_params, logit_bias_ids);
static_assert(sizeof(torch_engine_params) != kAbi10Params);
static_assert(sizeof(torch_engine_logprob) == sizeof(runtime::Logprob) &&
              offsetof(torch_engine_logprob, logprob) == offsetof(runtime::Logprob, logprob));
constexpr size_t kOldStats = offsetof(torch_engine_stats, restored_tier);
bool stats_size(uint32_t size) {
    return size == sizeof(torch_engine_stats) || size == kOldStats;
}
void write_stats(torch_engine_stats* out, const torch_engine_stats& s) {
    const auto n = out->struct_size;
    std::memcpy(out, &s, n);
    out->struct_size = n;
}

void copy_error(const std::string& message, char* out, size_t size) {
    if (out && size > 0) {
        const size_t n = std::min(message.size(), size - 1);
        std::memcpy(out, message.data(), n);
        out[n] = '\0';
    }
}

}  // namespace

extern "C" {

uint32_t torch_engine_abi_version(void) {
    return TORCH_ENGINE_ABI_VERSION;
}

torch_engine_status torch_engine_open(const torch_engine_options* o, torch_engine** engine, char* error,
                                      size_t error_size) {
    if (engine)
        *engine = nullptr;
    // ABI 1 callers end the struct before fast_prefill
    const bool abi1 = o && o->struct_size == offsetof(torch_engine_options, fast_prefill);
    const bool abi2 = o && o->struct_size == offsetof(torch_engine_options, prefix_memory_bytes);
    const bool abi3 = o && o->struct_size == offsetof(torch_engine_options, vision);
    const bool abi4 = o && o->struct_size == offsetof(torch_engine_options, slots);
    const bool abi5 = o && o->struct_size == offsetof(torch_engine_options, slot_contexts);
    const bool abi6 = o && o->struct_size == offsetof(torch_engine_options, kv_tokens);
    if (!o || !engine ||
        (o->struct_size != sizeof(torch_engine_options) && !abi1 && !abi2 && !abi3 && !abi4 && !abi5 && !abi6) ||
        !o->model) {
        copy_error("Pass torch_engine_options with struct_size = sizeof(torch_engine_options) and a model path.", error,
                   error_size);
        return TORCH_ENGINE_INVALID;
    }
    try {
        auto e = std::make_unique<torch_engine>();
        model::Options& opt = e->options;
        runtime::PrefixOptions prefix;
        if (!abi1 && !abi2) {
            prefix.memory_bytes = o->prefix_memory_bytes;
            if (o->prefix_disk_dir)
                prefix.directory = o->prefix_disk_dir;
            prefix.disk_bytes = o->prefix_disk_bytes;
        }
        prefix.reserve(opt.reserve);
        opt.model = o->model;
        opt.context = o->context;
        opt.slots =
            abi1 || abi2 || abi3 || abi4 ? 1 : static_cast<int>(std::clamp<int64_t>(o->slots, 1, 9));  // 9: refused
        if (!abi1 && !abi2 && !abi3 && !abi4 && !abi5 && o->slot_contexts && opt.slots <= 8) {
            opt.contexts.assign(o->slot_contexts, o->slot_contexts + opt.slots);
            opt.context = *std::max_element(opt.contexts.begin(), opt.contexts.end());  // the draft's reservation
        }
        if (!abi1 && !abi2 && !abi3 && !abi4 && !abi5 && !abi6)
            opt.kv_tokens = static_cast<int>(std::clamp<int64_t>(o->kv_tokens, 0, INT32_MAX));
        opt.prefill_columns = o->prefill_columns;
        if (opt.prefill_columns < 1)
            throw Error("The C API prefills prompts: give prefill_columns of 1 to 4,096.");
        if (o->placement)
            opt.placement = o->placement;
        opt.lend_from = o->lend_kv ? 16384 : 0;
        opt.fast_prefill = !abi1 && o->fast_prefill != 0;
        opt.swaps_per_window = 0;  // a prompt's windows swap nothing; generated ones up to swaps_per_window
        opt.logits = false;        // only the drawn tokens leave the GPU
        e->swaps = o->swaps_per_window;
        std::vector<model::DraftVariant> variants(1);
        std::vector<int32_t> vocab;
        if (o->draft) {
            variants[0].head_rows = o->draft_head_rows;
            if (o->draft_vocab)  // the list's rows, then its extra ones (model::DraftVocab)
                vocab = model::head_ids(variants, model::read_draft_vocab(o->draft_vocab));
            opt.reserve.push_back(model::Draft::reservation(opt.model, o->draft, variants, opt.context, opt.slots));
            opt.taps = model::Draft::taps(o->draft);
        }
        const char* vision = !abi1 && !abi2 && !abi3 ? o->vision : nullptr;
        const int vision_tokens = vision && o->vision_max_tokens > 0 ? o->vision_max_tokens : kVisionTokens;
        if (vision) {
            opt.images = true;
            opt.reserve.push_back(model::Vision::reservation(vision, vision_tokens));
        }
        e->models.push_back(std::make_unique<model::Model>(opt));
        for (int i = 1; i < opt.slots; ++i)
            e->models.push_back(std::make_unique<model::Model>(*e->models[0], i));
        for (int i = 0; o->draft && i < opt.slots; ++i)
            e->drafts.push_back(
                i == 0
                    ? std::make_unique<model::Draft>(*e->models[0], o->draft, variants, vocab, e->models[0]->context())
                    : std::make_unique<model::Draft>(*e->drafts[0], *e->models[static_cast<size_t>(i)]));
        if (vision)
            e->vision = std::make_unique<model::Vision>(vision, e->models[0]->config().n_embd, vision_tokens,
                                                        e->models[0]->stream());
        for (size_t i = 0; i < e->models.size(); ++i) {  // the slots share the first's prefix cache
            model::Draft* d = e->drafts.empty() ? nullptr : e->drafts[i].get();
            e->generators.push_back(
                i == 0 ? std::make_unique<runtime::Generator>(*e->models[i], d, 1, opt.prefill_columns, prefix)
                       : std::make_unique<runtime::Generator>(*e->models[i], d, 1, opt.prefill_columns,
                                                              *e->generators[0]));
            e->generators.back()->set_vision(e->vision.get());
        }
        e->busy.assign(e->models.size(), 0);
        e->used.assign(e->models.size(), 0);
        *engine = e.release();
        return TORCH_ENGINE_OK;
    } catch (const std::exception& x) {
        copy_error(x.what(), error, error_size);
        return TORCH_ENGINE_ERROR;
    }
}

torch_engine_status torch_engine_generate(torch_engine* e, const int32_t* ids, int32_t n_ids, int32_t stable,
                                          const torch_engine_params* p, torch_engine_on_tokens on_tokens,
                                          torch_engine_on_progress on_progress, void* user, torch_engine_stats* stats) {
    if (!e)
        return TORCH_ENGINE_INVALID;
    fail(e, "");
    const bool abi11 = p && p->struct_size == sizeof(torch_engine_params);
    const bool abi10 = abi11 || (p && p->struct_size == kAbi10Params);
    const bool abi9 = abi10 || (p && p->struct_size == kAbi9Params);
    const bool abi8 = abi9 || (p && p->struct_size == kAbi8Params);
    const bool continues = abi9 && p->continues != 0;
    const bool abi4 = abi8 || (p && p->struct_size == kAbi4Params);
    const bool extended = abi4 || (p && p->struct_size == kAbi3Params);
    if (!ids || n_ids < 1 || stable < 0 || stable > n_ids || !p || (!extended && p->struct_size != kOldParams) ||
        p->max_tokens < 1 || (stats && !stats_size(stats->struct_size)) || (p->n_stop_ids > 0 && !p->stop_ids) ||
        (p->speculative && e->drafts.empty())) {
        fail(e,
             "Pass ids, a stable length of 0 to n_ids, torch_engine_params and torch_engine_stats with their "
             "struct_size, max_tokens of at least 1, and speculative only with a draft file.");
        return TORCH_ENGINE_INVALID;
    }
    if (extended) {
        if (p->n_checkpoints < 0 || p->n_checkpoints > n_ids ||
            (p->n_checkpoints && (!p->checkpoints || !p->checkpoint_kinds))) {
            fail(e, "Give one position and kind per checkpoint.");
            return TORCH_ENGINE_INVALID;
        }
        for (int i = 0; i < p->n_checkpoints; ++i) {
            if (p->checkpoints[i] < 1 || p->checkpoints[i] > (stable ? stable : n_ids) ||
                (p->checkpoint_kinds[i] != 1 && p->checkpoint_kinds[i] != 2)) {
                fail(e, "The checkpoint position or kind is outside the stable prompt.");
                return TORCH_ENGINE_INVALID;
            }
        }
    }
    const torch_engine_on_logprobs on_logprobs = abi10 ? p->on_logprobs : nullptr;
    if (on_logprobs && (p->top_logprobs < 0 || p->top_logprobs > TORCH_ENGINE_MAX_TOP_LOGPROBS ||
                        (p->logprobs_from != 0 && p->logprobs_from != n_ids &&
                         (p->logprobs_from <= (stable ? stable : n_ids) || p->logprobs_from > n_ids)))) {
        fail(e, "Pass top_logprobs of 0 to " + std::to_string(TORCH_ENGINE_MAX_TOP_LOGPROBS) +
                    " and logprobs_from of 0, n_ids or an index after the stable length.");
        return TORCH_ENGINE_INVALID;
    }
    const int n_bias = abi11 ? p->n_logit_bias : 0;
    if (n_bias != 0) {
        const auto& cfg = e->models[0]->config();
        const int vocab = cfg.n_vocab_used ? cfg.n_vocab_used : cfg.n_vocab;  // never a padding id
        std::vector<bool> seen(static_cast<size_t>(vocab));
        bool valid = n_bias > 0 && p->logit_bias_ids && p->logit_bias_values;
        for (int i = 0; valid && i < n_bias; ++i) {
            const int32_t id = p->logit_bias_ids[i];
            valid = id >= 0 && id < vocab && !seen[static_cast<size_t>(id)] && std::isfinite(p->logit_bias_values[i]);
            if (valid)
                seen[static_cast<size_t>(id)] = true;
        }
        if (!valid) {
            fail(e, "Give each logit bias a distinct token id below " + std::to_string(vocab) +
                        " and a finite value, with their count.");
            return TORCH_ENGINE_INVALID;
        }
    }
    const int n_images = abi4 ? p->n_images : 0;
    if (n_images != 0 && (n_images < 0 || !p->images || !e->vision)) {
        fail(e, e->vision ? "Give the images with their count." : "This engine was opened without a vision encoder.");
        return TORCH_ENGINE_INVALID;
    }
    // Each image: a size the encoder takes, and its tokens inside the stable prompt, after the previous image's,
    // each the image token.
    for (int i = 0, end = 0; i < n_images; ++i) {
        const torch_engine_image& im = p->images[i];
        int n = 0;
        try {
            n = im.rgb ? e->vision->tokens(im.width, im.height) : 0;
        } catch (const std::exception& x) {
            fail(e, x.what());
            return TORCH_ENGINE_INVALID;
        }
        const int32_t image_token = e->models[0]->config().image_token;
        if (!im.rgb || im.start < end || int64_t{im.start} + n > (stable ? stable : n_ids) ||
            std::any_of(ids + im.start, ids + im.start + n, [&](int32_t id) { return id != image_token; })) {
            fail(e, "Image " + std::to_string(i) + " needs its pixels and its " + std::to_string(n) + " tokens (each " +
                        std::to_string(image_token) + ") inside the stable prompt, after the previous image's.");
            return TORCH_ENGINE_INVALID;
        }
        end = im.start + n;
    }
    int slot = -1;
    {
        std::unique_lock lock(e->mutex);
        const auto prompt = std::span(ids, static_cast<size_t>(n_ids));
        if (std::none_of(e->models.begin(), e->models.end(), [&](const auto& m) { return n_ids < m->context(); })) {
            lock.unlock();
            fail(e, "The prompt of " + std::to_string(n_ids) + " tokens leaves no room in any slot's context.");
            return TORCH_ENGINE_INVALID;
        }
        if (e->options.kv_tokens > 0 && n_ids > e->options.kv_tokens) {
            lock.unlock();
            fail(e, "The prompt of " + std::to_string(n_ids) + " tokens is longer than the KV pool.");
            return TORCH_ENGINE_INVALID;
        }
        // a free slot that holds the prompt and, paged, its pages (idle slots give theirs up); else wait for a busy one
        while ((slot = pick_slot(*e, prompt, p->max_tokens, continues)) < 0 ||
               !take_rows(*e, static_cast<size_t>(slot), static_cast<int>(n_ids))) {
            if (std::all_of(e->busy.begin(), e->busy.end(), [](char b) { return b != 0; }))
                return TORCH_ENGINE_BUSY;
            e->freed.wait(lock);
        }
        e->busy[static_cast<size_t>(slot)] = 1;
    }
    struct Free {  // the slot takes the next request once this one returns, however it ends
        torch_engine* e;
        size_t slot;
        ~Free() {
            {
                const std::lock_guard lock(e->mutex);
                e->busy[slot] = 0, e->used[slot] = ++e->clock;
                // paged KV: positions past the sequence only held rejected drafts
                e->models[slot]->release(e->models[slot]->position());
            }
            e->freed.notify_all();
        }
    } const free_slot{e, static_cast<size_t>(slot)};
    model::Model& model = *e->models[static_cast<size_t>(slot)];
    const uint64_t cancels = e->cancels.load();  // a cancel before this request does not stop it
    try {
        runtime::Request r;
        r.prompt.assign(ids, ids + n_ids);
        for (int i = 0; i < n_images; ++i) {
            const torch_engine_image& im = p->images[i];
            r.images.push_back({im.rgb, im.width, im.height, static_cast<size_t>(im.start)});
        }
        r.max_tokens = std::min(p->max_tokens, model.context() - n_ids);  // a smaller slot's room (pick_slot)
        if (p->n_stop_ids > 0)
            r.stop_ids.assign(p->stop_ids, p->stop_ids + p->n_stop_ids);
        if (extended)
            for (int i = 0; i < p->n_checkpoints; ++i)
                r.checkpoints.emplace_back(static_cast<size_t>(p->checkpoints[i]),
                                           static_cast<PrefixKind>(p->checkpoint_kinds[i]));
        const torch_engine_on_allowed allowed = abi8 ? p->allowed : nullptr;  // one token at a time
        const bool block = !e->drafts.empty() && e->drafts[0]->block();
        r.spec = p->speculative && !allowed && !n_bias ? (block ? model::BlockDraft::kDrafts : kSpecDrafts) : 0;
        r.copy_depth = r.spec ? model::kMaxColumns - 1 : 0;
        // Long copied passages, checked up to copy_window_limit() positions at once (the generator decides when), for
        // every speculative request of an ABI 3 caller: TORCH_ENGINE_SPECULATIVE_BUFFERED no longer differs.
        if (extended && r.spec)
            r.copy_depth = std::max(r.copy_depth, model.copy_window_limit() - 1);
        r.draft_depth = r.spec;  // without speculation the draft layer only keeps its K/V rows
        r.swaps_after_prompt = e->swaps;
        r.window = model::kMaxColumns;
        r.stable = static_cast<size_t>(stable);
        r.rewind_only = true;
        r.extend = continues;
        if (n_bias) {  // one token a window (r.spec 0)
            r.bias_ids.assign(p->logit_bias_ids, p->logit_bias_ids + n_bias);
            r.bias_values.assign(p->logit_bias_values, p->logit_bias_values + n_bias);
        }
        if ((r.logprobs = on_logprobs != nullptr)) {
            r.top_logprobs = p->top_logprobs;
            r.logprobs_from = p->logprobs_from ? static_cast<size_t>(p->logprobs_from) : r.prompt.size();
        }
        if ((r.sample = p->sample != 0)) {
            r.sampling.temperature = p->temperature;
            r.sampling.top_k = p->top_k;
            r.sampling.top_p = p->top_p;
            r.sampling.min_p = p->min_p;
            r.sampling.repetition_penalty = p->repetition_penalty;
            r.sampling.presence_penalty = p->presence_penalty;
            r.sampling.frequency_penalty = p->frequency_penalty;
            if (p->has_seed)
                r.seed = p->seed;
        }
        runtime::Observer o;
        if (on_tokens)
            o.on_tokens = [&](std::span<const int32_t> t) {
                return on_tokens(user, t.data(), static_cast<int32_t>(t.size())) == 0;
            };
        o.on_progress = [&](size_t fed, size_t prompt) {
            return e->cancels.load() == cancels &&
                   !(on_progress && on_progress(user, static_cast<int32_t>(fed), static_cast<int32_t>(prompt)) != 0);
        };
        o.cancelled = [&] { return e->cancels.load() != cancels; };
        if (allowed)
            o.on_allowed = [&](std::span<uint32_t> bits, int32_t unmasked) {
                return allowed(user, bits.data(), static_cast<int32_t>(bits.size()), unmasked) == 0;
            };
        if (on_logprobs)
            o.on_logprobs = [&](size_t index, std::span<const runtime::Logprob> entries) {
                on_logprobs(user, static_cast<int32_t>(index),
                            reinterpret_cast<const torch_engine_logprob*>(entries.data()),
                            static_cast<int32_t>(entries.size() / static_cast<size_t>(1 + r.top_logprobs)));
            };
        if (model.paged())
            o.on_rows = [&](int rows) {
                if (rows <= model.rows())
                    return true;
                const std::lock_guard lock(e->mutex);
                return take_rows(*e, static_cast<size_t>(slot), rows);
            };
        const runtime::Result res = e->generators[static_cast<size_t>(slot)]->generate(r, o);
        const model::ExpertStats x = model.expert_stats();
        torch_engine_stats s{};
        s.struct_size = sizeof(torch_engine_stats);
        s.prompt_tokens = n_ids;
        s.cached_tokens = static_cast<int32_t>(res.resume.at);  // restored, rewound to or read in place
        s.generated_tokens =
            res.sequence.size() > r.prompt.size() ? static_cast<int32_t>(res.sequence.size() - r.prompt.size()) : 0;
        s.finish = res.cancelled ? TORCH_ENGINE_FINISH_CANCELLED
                   : res.stopped ? TORCH_ENGINE_FINISH_STOP
                                 : TORCH_ENGINE_FINISH_LENGTH;
        s.seed = res.seed;
        s.prompt_seconds = res.prompt_s;
        s.decode_seconds =
            (r.spec > 0 ? res.spec_ms + (res.variants.empty() ? 0.0 : res.variants[0].draft_ms) : res.decode_ms) /
            1000.0;
        s.tokens_per_window = res.windows > 0 ? static_cast<double>(res.window_tokens) / res.windows : 1.0;
        s.resident_experts = x.resident, s.total_experts = x.experts;
        s.expert_hits = x.hits, s.expert_misses = x.misses;
        s.restored_tier = static_cast<int32_t>(res.prefix.tier);
        s.restore_seconds = res.prefix.restore_seconds;
        s.parked_bytes = res.prefix.parked_bytes;
        s.checkpoints_memory = res.prefix.in_memory;
        s.checkpoints_disk = res.prefix.on_disk;
        if (stats)
            write_stats(stats, s);
        {
            const std::lock_guard lock(e->mutex);
            e->last[std::this_thread::get_id()] = s;
        }
        return res.cancelled ? TORCH_ENGINE_CANCELLED : TORCH_ENGINE_OK;
    } catch (const std::exception& x) {
        fail(e, x.what());
        return TORCH_ENGINE_ERROR;
    }
}

void torch_engine_cancel(torch_engine* e) {
    if (e)
        ++e->cancels;
}

torch_engine_status torch_engine_reset(torch_engine* e) {
    if (!e)
        return TORCH_ENGINE_INVALID;
    const std::lock_guard lock(e->mutex);  // no request starts meanwhile
    if (std::any_of(e->busy.begin(), e->busy.end(), [](char b) { return b != 0; }))
        return TORCH_ENGINE_BUSY;
    try {
        for (const auto& g : e->generators)
            g->forget();
        return TORCH_ENGINE_OK;
    } catch (const std::exception& x) {
        e->errors[std::this_thread::get_id()] = x.what();
        return TORCH_ENGINE_ERROR;
    }
}

torch_engine_status torch_engine_forget(torch_engine* e) {
    return torch_engine_reset(e);
}

const char* torch_engine_error(const torch_engine* e) {
    if (!e)
        return "";
    const std::lock_guard lock(e->mutex);  // the thread's string stays until its next call
    const auto at = e->errors.find(std::this_thread::get_id());
    return at == e->errors.end() ? "" : at->second.c_str();
}

torch_engine_status torch_engine_last_stats(const torch_engine* e, torch_engine_stats* stats) {
    if (!e || !stats || !stats_size(stats->struct_size))
        return TORCH_ENGINE_INVALID;
    const std::lock_guard lock(e->mutex);
    const auto at = e->last.find(std::this_thread::get_id());
    write_stats(stats, at == e->last.end() ? torch_engine_stats{} : at->second);
    return TORCH_ENGINE_OK;
}

void torch_engine_close(torch_engine* e) {
    delete e;
}

}  // extern "C"

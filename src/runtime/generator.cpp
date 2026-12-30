#include "runtime/generator.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <future>
#include <random>
#include <utility>

#include "core/error.h"
#include "core/sha256.h"
#include "kernels/sampling/argmax.h"
#include "model/block_draft.h"
#include "model/vision.h"
#include "model/window_policy.h"

namespace torch::runtime {
namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// While other slots decode, a prompt goes in chunks of at most this many tokens, so their windows wait for one such
// chunk at most (the model shares the GPU's time between them: Model::prefill). Any chunk size gives the same state.
// Not when experts are not all resident: a chunk this wide already routes nearly all of them, and reads every missing
// one, so narrower chunks would read them several times over.
constexpr int kSharedChunk = 512;

// The ids that stand for an image's tokens in the sequence the generator matches and saves: negative, so never a
// vocabulary id, and drawn from SHA-256 of the image's size and pixels and the token's place, so two prompts agree
// at an image's positions only when the images are the same (a prefix is then shared up to the first that differs).
void image_ids(const Image& im, int n, std::span<int32_t> out) {
    Sha256 h;
    const uint32_t size[2] = {static_cast<uint32_t>(im.width), static_cast<uint32_t>(im.height)};
    h.add({reinterpret_cast<const uint8_t*>(size), sizeof size});
    h.add({im.rgb, static_cast<size_t>(im.width) * static_cast<size_t>(im.height) * 3});
    const std::array<uint8_t, 32> digest = h.digest();
    for (int j = 0; j < n; ++j) {
        const uint32_t at = static_cast<uint32_t>(j);
        const std::array<uint8_t, 32> d =
            Sha256().add(digest).add({reinterpret_cast<const uint8_t*>(&at), sizeof at}).digest();
        const uint32_t bits = uint32_t{d[0]} | uint32_t{d[1]} << 8 | uint32_t{d[2]} << 16 | uint32_t{d[3]} << 24;
        out[static_cast<size_t>(j)] = static_cast<int32_t>(bits | 0x80000000u);
    }
}

}  // namespace

Generator::Generator(model::Model& model, model::Draft* draft, int variants, int prefill_columns,
                     const PrefixOptions& options)
    : m_(model), draft_(draft), variants_(draft ? variants : 0), prefill_columns_(prefill_columns) {
    if (options.enabled()) {
        if (prefill_columns < 1)
            throw Error("Prefix checkpoints need prompt prefill.");
        prefix_ = std::make_unique<PrefixCache>(model, draft, variants_, options);
    }
}

Generator::Generator(model::Model& model, model::Draft* draft, int variants, int prefill_columns, Generator& first)
    : m_(model), draft_(draft), variants_(draft ? variants : 0), prefill_columns_(prefill_columns) {
    if (first.prefix_)
        prefix_ = std::make_unique<PrefixCache>(*first.prefix_, model, draft);
}

void Generator::forget() {
    if (prefix_)
        prefix_->clear();
    sequence_.clear();
    m_.reset();
}

void Generator::release() {
    if (prefix_)
        prefix_->evict();
    sequence_.clear();
    m_.reset();
    m_.release(0);
}

Result Generator::generate(const Request& r, const Observer& o) {
    std::vector<int32_t>& sequence = sequence_;
    Result out;
    struct Leave {  // however the request ends, the other slots stop waiting for this one: its windows, its blocks
        model::Model& m;
        PrefixCache* prefix;
        ~Leave() {
            if (prefix)
                prefix->finish();
            m.leave();
        }
    } const leave{m_, prefix_.get()};
    const auto request_start = Clock::now();
    const size_t prefilled = r.stable > 0 ? std::min(r.stable, r.prompt.size()) : r.prompt.size();
    // The prompt as it is matched and saved: each image's tokens hold its own ids (image_ids), which the model reads
    // as the image token, with the encoder's rows (made when a chunk first needs them) as their input.
    std::vector<int32_t> keyed;
    std::vector<model::ImageSpan> spans;
    std::vector<std::vector<float>> encoded(r.images.size());
    if (!r.images.empty()) {
        if (!vision_ || prefill_columns_ < 1)
            throw Error("Images need the vision encoder and prompt prefill.");
        keyed = r.prompt;
        size_t end = 0;
        for (const Image& im : r.images) {
            const int n = vision_->tokens(im.width, im.height);
            const int cols = im.width / model::Vision::kPixelsPerToken;
            if (!im.rgb || im.start < end || im.start + static_cast<size_t>(n) > prefilled ||
                im.start + static_cast<size_t>(n) > static_cast<size_t>(INT32_MAX))
                throw Error("Images must be in prompt order, apart, and inside the prompt's prefilled part.");
            const auto tokens = std::span(r.prompt).subspan(im.start, static_cast<size_t>(n));
            if (std::any_of(tokens.begin(), tokens.end(), [&](int32_t t) { return t != m_.config().image_token; }))
                throw Error("Each of an image's " + std::to_string(n) + " positions must hold the image token (" +
                            std::to_string(m_.config().image_token) + ").");
            image_ids(im, n, std::span(keyed).subspan(im.start, static_cast<size_t>(n)));
            spans.push_back({static_cast<int32_t>(im.start), n / cols, cols});
            end = im.start + static_cast<size_t>(n);
        }
    }
    const std::vector<int32_t>& prompt = r.images.empty() ? r.prompt : keyed;
    if (!r.bias_ids.empty() && (r.spec > 0 || r.bias_ids.size() != r.bias_values.size()))
        throw Error("A logit bias needs one value per token and one token a window.");
    m_.set_images(spans);  // before anything runs: a restored prefix's draft pass rotates at these positions
    std::vector<std::pair<size_t, PrefixKind>> boundaries;
    if (prefix_) {
        if (prompt.empty())
            throw Error("A prompt must have at least one token.");
        boundaries = r.checkpoints;
        boundaries.emplace_back(prefilled, PrefixKind::turn);
        for (const auto& [at, kind] : boundaries)
            if (!at || at > prefilled || (kind != PrefixKind::block && kind != PrefixKind::turn))
                throw Error("A checkpoint must be a block or turn inside the stable prompt.");
        std::erase_if(boundaries, [&](const auto& v) { return v.first > static_cast<size_t>(m_.context()); });
        std::sort(boundaries.begin(), boundaries.end());
        boundaries.erase(std::unique(boundaries.begin(), boundaries.end()), boundaries.end());
    }
    // A request whose prompt extends the sequence so far (the tokens fed to the model) feeds only its new tokens; any
    // other prompt starts a new sequence. Sessions, option B: with prefill, back to the end of the last prefill, so the
    // tokens fed since (generated ones, and a speculative window's columns past the sequence) are prefilled again with
    // the new ones, as a fresh prefill of the whole prompt would feed them. With rewind_only (chat) a request rewinds
    // or starts again, never extends: generated ids rarely equal the history a template renders.
    Resume& resume = out.resume;
    resume.fed = static_cast<size_t>(m_.position());
    // Log-probabilities of prompt tokens from lp_from on need the logits before each: windows from lp_from - 1 on, or
    // the row the last request kept for lp_from (it ended at a stop id a window had fed).
    const size_t lp_from = r.logprobs ? std::min(r.logprobs_from, prompt.size()) : prompt.size();
    if (lp_from < prompt.size() && lp_from <= prefilled)
        throw Error("Log-probabilities of prompt tokens start after the stable prompt.");
    const bool kept_row = kept_for_ == resume.fed;
    kept_for_.reset();
    const bool in_place =
        r.extend && resume.fed > 0 && resume.fed <= sequence.size() && resume.fed < prompt.size() &&
        std::equal(sequence.begin(), sequence.begin() + static_cast<std::ptrdiff_t>(resume.fed), prompt.begin()) &&
        (lp_from > resume.fed || (lp_from == resume.fed && kept_row));
    if (in_place) {
        resume.at = resume.fed;  // the saved prefixes this slot holds are inside the stable prompt, before this
    } else if (prefix_) {
        size_t block = 0;  // the end of the longest block it saves
        for (const auto& [at, kind] : boundaries)
            block = kind == PrefixKind::block ? std::max(block, at) : block;
        resume.at = prefix_->resume(prompt, prefilled, out.prefix, block);
        resume.rewound = resume.at > 0;
        resume.reset = !resume.at && resume.fed > 0;
    } else {
        const bool back = prefill_columns_ > 0 && m_.prefill_end() >= 0;
        const size_t from = back ? static_cast<size_t>(m_.prefill_end()) : r.rewind_only ? 0 : resume.fed;
        if (from <= sequence.size() && from < prompt.size() &&
            std::equal(sequence.begin(), sequence.begin() + static_cast<std::ptrdiff_t>(from), prompt.begin()))
            resume.at = from;
        if (resume.at == 0 && resume.fed > 0)
            m_.reset(), resume.reset = true;
        if (resume.at > 0 && back) {
            const auto start = Clock::now();
            m_.rewind();
            resume.rewound = true;
            out.prefix.tier = PrefixTier::arena;
            out.prefix.restore_seconds = ms_since(start) / 1000.0;
        }
    }
    if (lp_from < prompt.size() && resume.at >= lp_from && !in_place) {  // a later prefill end: read it all again
        m_.reset();
        resume.at = 0, resume.rewound = false, resume.reset = true;
    }
    if (o.on_start)
        o.on_start(resume);
    sequence = prompt;  // until the prompt is in: a cancel then leaves only what was fed (below)

    // Sampling: the request's seed, the padding ids masked, and the penalties' history counts of this request's
    // generated tokens only, from zero (also after a rewind).
    kernels::SamplingParams params = r.sampling;
    if (r.sample) {
        out.seed = r.seed ? *r.seed : (uint64_t{std::random_device{}()} << 32) | std::random_device{}();
        params.seed = out.seed;
        params.vocab_used = m_.config().n_vocab_used;
    }
    const bool counting = r.sample && (params.repetition_penalty != 1.0f || params.presence_penalty != 0.0f ||
                                       params.frequency_penalty != 0.0f);
    const std::span<int32_t> counts = m_.history_counts();
    if (counting)
        std::fill(counts.begin(), counts.end(), 0);
    const auto generated = [&](std::span<const int32_t> tokens) {
        if (counting)
            for (const int32_t t : tokens)
                ++counts[static_cast<size_t>(t)];
    };

    const size_t n_variants = static_cast<size_t>(variants_);
    out.variants.resize(n_variants);
    std::vector<model::Drafted> scratch;
    size_t total = prompt.size() + static_cast<size_t>(r.max_tokens);  // lowered when a stop id or the caller stops
    // Each verification also predicts the token after the accepted drafts. The prompt already predicts
    // token one, so at most max_tokens - 2 draft positions can help the first window.
    const int first_depth = r.spec > 0 ? std::min(r.draft_depth, std::max(0, r.max_tokens - 2)) : r.draft_depth;
    // Request::logprobs: the entries of the prompt's tokens from lp_from, and of generated tokens from index lp_at on
    // (one window's), each 1 + top_logprobs of them; a generated token's go out just before on_tokens gets it.
    const size_t lp_size = 1 + static_cast<size_t>(std::clamp(r.top_logprobs, 0, kernels::kMaxLogprobTop));
    m_.set_logprobs(r.logprobs ? static_cast<int>(lp_size) - 1 : -1);  // checked chunks take them too
    std::vector<Logprob> prompt_lp, lp;
    size_t lp_at = 0;
    const auto add_lp = [&](std::vector<Logprob>& to, std::span<const kernels::LogprobResult> got,
                            std::span<const int32_t> tokens) {
        for (size_t c = 0; c < got.size(); ++c) {
            to.push_back({tokens[c], got[c].token});
            for (size_t k = 1; k < lp_size; ++k)
                to.push_back({got[c].top[k - 1].index, got[c].top[k - 1].value});
        }
    };
    const auto send_lp = [&](std::span<const int32_t> tokens) {
        const size_t index = static_cast<size_t>(tokens.data() - sequence.data());
        if (r.logprobs && o.on_logprobs && index >= lp_at && (index - lp_at + tokens.size()) * lp_size <= lp.size())
            o.on_logprobs(index, std::span(lp).subspan((index - lp_at) * lp_size, tokens.size() * lp_size));
    };
    // How many of the new tokens count when generation must stop after them (a stop id, which counts, or the caller's
    // on_tokens returning false); 0 to go on.
    const auto stops = [&](std::span<const int32_t> tokens) {
        for (size_t k = 0; k < tokens.size(); ++k)
            if (std::find(r.stop_ids.begin(), r.stop_ids.end(), tokens[k]) != r.stop_ids.end()) {
                send_lp(tokens.first(k + 1));
                if (o.on_tokens)
                    o.on_tokens(tokens.first(k + 1));
                return k + 1;
            }
        send_lp(tokens);
        return o.on_tokens && !o.on_tokens(tokens) ? tokens.size() : size_t{0};
    };
    if (in_place && lp_from == resume.at) {  // the kept row is the logits before lp_from
        const int32_t token = prompt[lp_from];
        add_lp(prompt_lp, m_.logprobs(0, 1, std::span(&token, 1), r.top_logprobs, true), std::span(&token, 1));
    }
    int prompt_steps = 0;
    // The prompt's positions [0, prefilled) go as prefill chunks, the last one ending exactly there, and the rest as
    // windows: with a caller's stable length, the end of the last prefill is where the next turn rewinds to.
    bool cancel_now = false;  // the caller's on_progress asked to stop: no window after the current one
    const auto progress = [&] {
        if (o.on_progress && !o.on_progress(static_cast<size_t>(m_.position()), prompt.size()))
            cancel_now = true;
    };
    const auto prompt_start = prefix_ ? request_start : Clock::now();
    const bool block = draft_ && draft_->block();
    // A block drafter's windows are trees of candidates (Draft::run), but narrow chains with penalties.
    const bool trees = block && !counting && r.spec > 0;
    std::vector<int32_t> tree;  // the drafts' parents when they are a tree
    if (block) {  // the positions a block drafter reads: the last kWindow before each checkpoint and the prompt's end
        size_t first = prompt.size();
        for (const auto& mark : boundaries)
            if (mark.first > resume.at)
                first = std::min(first, mark.first);
        m_.set_taps_from(static_cast<int>(first) - model::BlockDraft::kWindow);
    }
    auto boundary =
        std::find_if(boundaries.begin(), boundaries.end(), [&](const auto& mark) { return mark.first > resume.at; });
    for (size_t i = resume.at; i < sequence.size();) {
        // Prompt tokens are known, so they go `window` at a time, keeping `keep` of each window (or in prefill chunks
        // of up to prefill_columns tokens, kept whole); generated tokens go one at a time.
        if (cancel_now) {
            out.cancelled = true;
            break;
        }
        const bool chunked = prefill_columns_ > 0 && i < prefilled;
        const auto& budget = m_.budget();
        const bool resident = budget.resident + budget.added >= budget.experts;
        const int columns =
            chunked && m_.shared() && resident ? std::min(prefill_columns_, kSharedChunk) : prefill_columns_;
        const size_t width = chunked
                                 ? std::min<size_t>(static_cast<size_t>(columns),
                                                    (boundary != boundaries.end() ? boundary->first : prefilled) - i)
                             : i < prompt.size() ? std::min<size_t>(static_cast<size_t>(r.window), prompt.size() - i)
                                                 : 1;
        const size_t kept = chunked || i < static_cast<size_t>(r.accept_from)
                                ? width
                                : std::min<size_t>(width, static_cast<size_t>(r.keep));
        const auto start = Clock::now();
        const std::span<const int32_t> tokens = std::span<const int32_t>(sequence).subspan(i, width);
        std::vector<const float*> rows;  // a chunk's image rows: the encoder's, encoded at the image's first chunk
        for (size_t k = 0; k < r.images.size() && chunked; ++k) {
            const Image& im = r.images[k];
            const size_t n = static_cast<size_t>(spans[k].rows) * static_cast<size_t>(spans[k].cols);
            if (im.start >= i + width || im.start + n <= i)
                continue;
            if (encoded[k].empty()) {
                encoded[k].resize(n * static_cast<size_t>(vision_->embd()));
                const auto on = m_.stream_lock();
                vision_->encode(im.rgb, im.width, im.height, encoded[k]);
            }
            rows.resize(width, nullptr);
            for (size_t t = std::max(i, im.start); t < std::min(i + width, im.start + n); ++t)
                rows[t - i] = encoded[k].data() + (t - im.start) * static_cast<size_t>(vision_->embd());
        }
        if (o.on_rows && !o.on_rows(static_cast<int>(i + width)))
            throw Error("The KV pages for the prompt ran out.");
        if (!(chunked ? m_.prefill(tokens, {}, rows) : m_.verify(tokens))) {
            if (!m_.cancelled())
                throw Error(m_.error());
            out.cancelled = true;
            break;
        }
        const double ms = ms_since(start);
        if (i >= prompt.size()) {  // generated tokens only: the speed of decoding, not of feeding the prompt
            out.decode_ms += ms;
            if (++out.decoded == r.cancel_after)
                m_.cancel();
        } else if (++prompt_steps == r.cancel_prompt_after) {
            m_.cancel();
        }
        progress();
        if (o.on_window)
            o.on_window(i, kept, width, chunked, ms);
        if (!chunked && i + kept >= lp_from && i + 1 < prompt.size()) {  // column t: the logits before token i + t + 1
            const size_t first = std::max(i + 1, lp_from), end = std::min(i + kept + 1, prompt.size());
            if (first < end) {
                const auto fed = std::span(prompt).subspan(first, end - first);
                add_lp(prompt_lp,
                       m_.logprobs(static_cast<int>(first - i - 1), static_cast<int>(fed.size()), fed, r.top_logprobs),
                       fed);
            }
        }
        int32_t next = -1;
        for (size_t t = chunked ? kept - 1 : 0; t < kept; ++t)  // a chunk has its last position's results
            if (i + t + 1 == sequence.size()) {                 // greedy: the GPU's argmax, ties to the lowest id
                const int column = chunked ? 0 : static_cast<int>(t);
                // a constrained request draws from the tokens the caller allows, who sees the token it would draw
                // without them (a sampled draw is a function of the position: drawing twice changes nothing); that
                // counts in the decode time
                bool masked = false;
                if (!r.bias_ids.empty() && sequence.size() < total) {
                    const auto bias_start = Clock::now();
                    if ((masked = r.logprobs))
                        m_.keep_logits(column);  // the model's own logits, before the bias
                    m_.bias(column, r.bias_ids, r.bias_values);
                    if (i >= prompt.size())
                        out.decode_ms += ms_since(bias_start);
                }
                if (o.on_allowed && sequence.size() < total) {
                    const auto mask_start = Clock::now();
                    const int32_t unmasked = r.sample ? m_.sample(params, column, 1)[0] : m_.argmax(column);
                    if (o.on_allowed(m_.allowed(), unmasked)) {
                        if (r.logprobs && !masked)
                            masked = true, m_.keep_logits(column);  // the model's own logits, before the mask
                        m_.constrain(column);
                    } else {
                        total = sequence.size(), out.stopped = true;
                    }
                    if (i >= prompt.size())
                        out.decode_ms += ms_since(mask_start);
                }
                next = r.sample ? m_.sample(params, column, 1)[0] : m_.argmax(column);
                if (r.logprobs && sequence.size() < total) {
                    lp.clear(), lp_at = sequence.size();
                    add_lp(lp, m_.logprobs(masked ? 0 : column, 1, std::span(&next, 1), r.top_logprobs, masked),
                           std::span(&next, 1));
                }
            }
        // The prompt's last prefill chunk: the chunk buffer's lend (Model::lend_chunk) reads its experts from the SSD
        // while the draft's KV-only passes over the chunk run, and is joined before anything else uses the model.
        std::future<int> early;
        // A fully resident model has no experts to bring in. Its single draft can instead
        // reuse the chunk's scratch space and the text embeddings before lending the buffer.
        const bool draft_chunk =
            chunked && n_variants > 0 && m_.slot_count() == 1 && rows.empty() && (block || (resident && kept > 256));
        if (chunked && i + kept == prefilled && sequence.size() < total && !draft_chunk)
            early = std::async(std::launch::async, [this] { return m_.lend_chunk(true); });
        // The draft layer over the window's kept positions i .. i + kept - 1: the KV-only pass at prompt positions
        // whose next token is known, then drafts from the argmax at the last position while tokens are still to be
        // generated (the KV-only pass at the window's other positions in the same call). A chunk's positions go
        // kMaxColumns at a time after any rows handled directly from the chunk.
        const bool checkpoint = chunked && boundary != boundaries.end() && boundary->first == i + kept;
        // The final speculative pass can overwrite the oldest ring rows. Save them before that pass.
        const bool last_checkpoint = checkpoint && i + kept == prompt.size() && draft_ && !block;
        const size_t before_save = kept - static_cast<size_t>(last_checkpoint);
        for (size_t v = 0; v < n_variants; ++v) {
            DraftStats& st = out.variants[v];
            int done = 0;
            if (draft_chunk) {
                const auto start_kv = Clock::now();
                done = draft_->prefill(static_cast<int>(v), static_cast<int>(i), static_cast<int>(kept));
                st.kv_positions += done;
                st.kv_ms += ms_since(start_kv);
            }
            for (size_t g = static_cast<size_t>(done); g < before_save; g += static_cast<size_t>(model::kMaxColumns)) {
                const size_t at = i + g, count = std::min<size_t>(before_save - g, model::kMaxColumns);
                const bool kv_only = at + count < prompt.size();
                if (!kv_only && sequence.size() >= total)
                    break;
                if (chunked && !block)
                    m_.stage_residuals(static_cast<int>(g), static_cast<int>(count));
                const auto draft_start = Clock::now();
                const int position = static_cast<int>(at);
                if (kv_only) {
                    draft_->run(static_cast<int>(v), position, std::span(&prompt[at + 1], count), 0, scratch);
                } else {
                    std::vector<int32_t> after(sequence.begin() + static_cast<std::ptrdiff_t>(at + 1),
                                               sequence.begin() + static_cast<std::ptrdiff_t>(at + count));
                    after.push_back(next);
                    draft_->run(static_cast<int>(v), position, after, first_depth, st.drafts.emplace_back(), {},
                                trees ? &tree : nullptr);
                    out.extended = position + static_cast<int>(count) - 1;
                }
                (kv_only ? st.kv_ms : st.draft_ms) += ms_since(draft_start);
                if (kv_only)
                    st.kv_positions += static_cast<int>(count);
                else
                    ++st.draft_steps;
            }
        }
        if (checkpoint) {
            if (draft_ && !block)
                m_.stage_residuals(static_cast<int>(kept) - 1, 1);
            while (boundary != boundaries.end() && boundary->first == i + kept) {
                prefix_->save(std::span(prompt).first(i + kept), boundary->second);
                ++boundary;
            }
            if (last_checkpoint && sequence.size() < total) {
                for (size_t v = 0; v < n_variants; ++v) {
                    auto& st = out.variants[v];
                    const auto began = Clock::now();
                    draft_->run(static_cast<int>(v), static_cast<int>(i + kept) - 1, std::span(&next, 1), first_depth,
                                st.drafts.emplace_back());
                    out.extended = static_cast<int>(i + kept) - 1;
                    st.draft_ms += ms_since(began);
                    ++st.draft_steps;
                }
            }
        }
        if (early.valid())
            early.get();
        if (kept < width && !m_.accept(static_cast<int>(kept)))
            throw Error(m_.error());
        i += kept;
        if (i == prompt.size()) {  // the prompt is in (once): the caller counts the generation's misses from here
            if (!prompt_lp.empty() && o.on_logprobs)
                o.on_logprobs(lp_from, prompt_lp);
            if (sequence.size() < total)
                m_.lend_chunk();  // its reads count in the prompt's time
            out.prompt_s = ms_since(prompt_start) / 1000.0;
            if (o.on_prompt_end)
                o.on_prompt_end();
            if (r.swaps_after_prompt >= 0)
                m_.set_swaps_per_window(r.swaps_after_prompt);
        }
        if (next >= 0 && i == sequence.size() && sequence.size() >= prompt.size() && sequence.size() < total) {
            sequence.push_back(next);
            generated(std::span(&sequence.back(), 1));
            if (stops(std::span(&sequence.back(), 1)) > 0)
                total = sequence.size(), out.stopped = true, out.stop_window = 1, out.stop_column = 0;
        }
        if (r.spec > 0 && i >= prompt.size())
            break;  // the speculative loop below generates the rest
    }
    if (out.cancelled && static_cast<size_t>(m_.position()) < prompt.size())
        sequence.resize(static_cast<size_t>(m_.position()));  // cancelled mid-prompt: the sequence is what was fed

    // Speculative greedy decoding: a window of the last token and the drafts, keeping its first n tokens, where n - 1
    // drafts equal the model's own argmax before them (stopping at an end of sequence); the window's n argmaxes are the
    // new tokens. The draft layer then extends over the kept positions (KV-only but the last) and drafts again from
    // the last one.
    if (r.spec > 0 && sequence.size() > prompt.size() && !out.cancelled) {
        const auto spec_start = Clock::now();
        // A block drafter's windows verify every draft whatever the policy (it makes them in one pass, and a window's
        // cost hardly grows with its width); the adaptive policies still check copied passages.
        const bool adaptive = r.policy != "fixed", tight = r.policy == "adaptive-tight",
                   stop_early = r.policy == "adaptive-stop" || tight;
        // Seed costs of a window of d drafts (milliseconds, drafting included): about 16 ms per verified column after
        // ~50 ms (measured with D = 3 on the review prompts, 96 ms a window); the policy follows the observed times.
        std::vector<double> seed_costs;
        for (int k = 0; k <= r.spec; ++k)
            seed_costs.push_back(50.0 + 16.0 * k);
        if (!r.carry_policy || !policy_ || policy_->max_drafts() != r.spec || policy_->tight() != tight)
            policy_.emplace(r.spec, seed_costs, tight);
        model::WindowPolicy& policy = *policy_;
        const std::function<bool(int, float)> more = [&](int drafted, float prob) {
            return policy.more(drafted, prob);
        };
        std::vector<model::Drafted> d = out.variants[0].drafts.back();
        // With other slots decoding: drafts in a pass of kMaxColumns columns, one each at least (batching phase 2),
        // drafted while their chance stays above what a pass of two windows takes (Model::verify's allocation).
        const auto shared_drafts = [&] { return std::min(r.spec, model::kMaxColumns / (m_.others() + 1) - 1); };
        constexpr double kSharedChance = 0.35;
        double chance = 1.0;
        const std::function<bool(int, float)> likely = [&](int drafted, float prob) {
            return (chance *= policy.acceptance(prob, drafted)) >= kSharedChance;
        };
        // Copied passages: a request checks up to copy_depth tokens (wide windows past kMaxColumns), one with
        // penalties up to kMaxColumns - 1, since their history counts follow one window's columns.
        // shortcut: no wide checks with penalties, upgrade when a client sends penalties with long copies
        const int limit = !adaptive  ? r.spec
                          : counting ? std::max(r.spec, std::min(r.copy_depth, model::kMaxColumns - 1))
                                     : std::max(r.spec, r.copy_depth);
        out.depth_tried.assign(static_cast<size_t>(limit), 0), out.depth_accepted.assign(static_cast<size_t>(limit), 0);
        std::vector<int32_t> win, a(static_cast<size_t>(limit) + 1);
        std::vector<int32_t> copy;  // the next window's copied tokens: a copy, since `sequence` grows meanwhile
        // Wide checks (one chunk of the last token and up to copy_depth copied ones) start once a passage has given
        // kCopyGate tokens, at kCopyFirst tokens, and double after each one that is right throughout. A passage has
        // given the tokens of the windows in a row that continue it, a draft window's too (one runs where earlier
        // matches of the last eight tokens disagree), and ends before a stop id. A check that meets an edit keeps the
        // tokens before it but costs the whole pass (~0.3 s at 64 columns, ~0.6 s at 256, on the Orin), so the gate
        // doubles for the rest of the request when that was under half of the pass.
        constexpr size_t kCopyGate = 24;
        constexpr int kCopyFirst = 63;
        size_t run = 0, gate = kCopyGate;  // `run`: tokens the current passage has given, window after window
        size_t from = 0;                   // where in `sequence` the passage continues (0: none)
        int reach = kCopyFirst;
        // a copied continuation stops before an image's tokens, whose ids no window takes
        const auto text = [](std::span<const int32_t> s) {
            return s.first(
                static_cast<size_t>(std::find_if(s.begin(), s.end(), [](int32_t t) { return t < 0; }) - s.begin()));
        };
        const auto next_copy = [&]() -> std::span<const int32_t> {
            const int depth = static_cast<int>(std::min<size_t>(limit, total - sequence.size() - 1));
            const auto short_copy =
                text(model::matching_continuation(sequence, std::min(depth, model::kMaxColumns - 1)));
            if (!short_copy.empty() && depth >= kCopyFirst && run >= gate) {
                const auto stop = [&](int32_t id) {
                    return id == static_cast<int32_t>(m_.config().eos_token) ||
                           std::find(r.stop_ids.begin(), r.stop_ids.end(), id) != r.stop_ids.end();
                };
                // A greedy reply that has copied from its first token can finish in one check. Require
                // room for the whole remaining output and keep the usual ramp for edits or a stop token.
                const size_t generated_count = sequence.size() - prompt.size();
                if (!r.sample && depth > reach && static_cast<size_t>(depth) == total - sequence.size() - 1) {
                    const auto tail = text(model::matching_reply_tail(sequence, depth, generated_count));
                    if (tail.size() == static_cast<size_t>(depth) && std::none_of(tail.begin(), tail.end(), stop))
                        return tail;
                }
                const auto passage =
                    text(model::matching_continuation(sequence, std::min(depth, reach), generated_count));
                // a passage that ends sooner goes in short windows: a narrow chunk costs more a token
                const auto end = std::find_if(passage.begin(), passage.end(), stop);
                if (end - passage.begin() >= kCopyFirst)
                    return passage.first(static_cast<size_t>(end - passage.begin()));
            }
            return short_copy;
        };
        while (sequence.size() < total && !(out.cancelled = cancel_now || (o.cancelled && o.cancelled()))) {
            const int p = m_.position();           // the window's first position, that of sequence.back()
            int use = static_cast<int>(d.size());  // drafts to verify
            // Other slots decode too: their windows share the pass's columns. This one offers its drafts, at most
            // kMaxColumns / slots - 1, with their chances, and the pass takes those most likely accepted.
            const bool shared = m_.shared();
            const bool used_copy = !copy.empty() && !shared;
            std::vector<float> gains;
            if (shared) {
                use = std::min(use, shared_drafts());
                for (int j = 0; j < use; ++j)
                    policy.more(j + 1, d[static_cast<size_t>(j)].prob);  // records the probabilities
                gains = policy.chances(use);
            } else if (used_copy)
                use = static_cast<int>(copy.size());
            else if (adaptive && !block && !d.empty()) {  // a zero-depth pass left no new probabilities
                for (size_t j = 0; j < d.size(); ++j)
                    policy.more(static_cast<int>(j) + 1, d[j].prob);  // records the probabilities
                use = policy.width();
            }
            if (counting && !used_copy)  // penalties count one window's columns: no wide window (a chunk draws without)
                use = std::min(use, model::kMaxColumns - 1);
            if (trees && !used_copy && use != static_cast<int>(tree.size()))  // one run made both
                throw Error("A block drafter's drafts and their tree disagree; this is a bug.");
            const bool is_tree = !tree.empty() && !used_copy;  // its columns' parents: -1, then each draft's
            std::vector<int32_t> parents;
            win.assign(1, sequence.back());
            if (used_copy)
                win.insert(win.end(), copy.begin(), copy.end());
            else
                for (int j = 0; j < use; ++j)
                    win.push_back(d[static_cast<size_t>(j)].token);
            if (is_tree) {
                parents.assign(1, -1);
                for (const int32_t up : tree)
                    parents.push_back(up + 1);
            }
            copy.clear();
            const bool wide = use >= model::kMaxColumns || is_tree;
            if (a.size() < win.size())
                a.resize(win.size());
            if (o.on_rows && !o.on_rows(p + static_cast<int>(win.size()))) {
                total = sequence.size();  // no pages for the window: the request ends as at max_tokens
                break;
            }
            const auto verify_start = Clock::now();
            if (!(wide ? m_.prefill(win, std::span(a).first(win.size()), {}, r.sample ? &params : nullptr, parents)
                       : m_.verify(win, gains))) {
                if (!m_.cancelled())
                    throw Error(m_.error());
                out.cancelled = true;
                break;
            }
            if (shared)
                use = m_.window_columns() - 1;  // the drafts the pass took
            int n = 1;
            // accept_drafts: the drafts equal to the drawn tokens, then the first that differs
            if (is_tree) {  // the window kept the path its predictions accept, and a holds those predictions
                n = m_.position() - p;
            } else if (r.sample && !wide) {
                const std::vector<int32_t> drawn = m_.sample(params, 0, use + 1);
                n = static_cast<int>(drawn.size());
                std::copy(drawn.begin(), drawn.end(), a.begin());
            } else {
                if (!wide)
                    for (int t = 0; t <= use; ++t)
                        a[static_cast<size_t>(t)] = m_.argmax(t);
                while (n <= use && win[static_cast<size_t>(n)] == a[static_cast<size_t>(n - 1)] &&
                       a[static_cast<size_t>(n - 1)] != static_cast<int32_t>(m_.config().eos_token))
                    ++n;
            }
            if (r.logprobs) {  // the kept columns' tokens: a window's before accept(), a chunk's as it kept them
                const size_t before = sequence.size(),
                             counted = std::min<size_t>(static_cast<size_t>(n), total - before);
                lp.clear(), lp_at = before;
                const auto tokens = std::span(a).first(counted);
                add_lp(lp,
                       wide ? m_.chunk_logprobs().first(std::min(counted, m_.chunk_logprobs().size()))
                            : m_.logprobs(0, static_cast<int>(counted), tokens, r.top_logprobs),
                       tokens);
                // a stop id before the window's last kept token: the window feeds it, and its last kept column holds
                // the logits a request continuing in place there needs (a chunk set them aside)
                const auto stop =
                    std::find_first_of(tokens.begin(), tokens.end(), r.stop_ids.begin(), r.stop_ids.end());
                if (stop != tokens.end() && stop - tokens.begin() == n - 2) {
                    if (!wide)
                        m_.keep_logits(n - 1);
                    kept_for_ = before + static_cast<size_t>(n - 1);
                }
            }
            for (int j = 0; j < std::min({use, n, limit}); ++j)  // draft j verified with every earlier one accepted
                ++out.depth_tried[static_cast<size_t>(j)], out.depth_accepted[static_cast<size_t>(j)] += j < n - 1;
            if (!wide && !m_.accept(n))  // a whole window too: its commit then runs beside the drafting
                throw Error(m_.error());
            const double this_verify_ms = ms_since(verify_start);
            out.verify_ms += this_verify_ms;
            if (++out.windows == r.cancel_after)
                m_.cancel();
            progress();
            out.verified_drafts += use;
            if (wide && m_.position() != p + n)  // the chunk kept its first n tokens
                throw Error("A checked chunk kept other tokens than the generator accepts; this is a bug.");
            if (wide && used_copy) {
                if (n <= use && 2 * n <= use)
                    gate *= 2;
                reach = n <= use ? kCopyFirst : std::min(2 * reach + 1, limit);
            }
            const bool continues =
                from > 0 && from + static_cast<size_t>(n) <= sequence.size() &&
                std::equal(a.begin(), a.begin() + n, sequence.begin() + static_cast<std::ptrdiff_t>(from));
            run = continues ? run + static_cast<size_t>(n) : 0;
            from = continues ? from + static_cast<size_t>(n) : 0;
            out.window_tokens += n;
            const size_t before = sequence.size();
            sequence.insert(sequence.end(), a.begin(), a.begin() + n);
            const size_t counted = std::min<size_t>(static_cast<size_t>(n), total - before);
            generated(std::span(sequence.data() + before, counted));
            // Keep callbacks as responsive to stop IDs and caller stops as the ordinary windows.
            for (size_t at = 0; at < counted; at += model::kMaxColumns) {
                const auto group =
                    std::span(sequence.data() + before + at, std::min<size_t>(model::kMaxColumns, counted - at));
                if (const size_t stop = stops(group); stop > 0) {
                    total = before + at + stop;
                    out.stopped = true;
                    out.stop_window = n;
                    out.stop_column = static_cast<int>(at + stop) - 1;
                    break;
                }
            }
            const auto extend_start = Clock::now();
            const bool continuing = sequence.size() < total, alone = !m_.shared();
            if (continuing && adaptive && alone) {
                const auto next = next_copy();  // points into `sequence`: copied before it can grow
                copy.assign(next.begin(), next.end());
                if (!copy.empty())
                    from = static_cast<size_t>(next.data() - sequence.data());
                if (block && copy.size() < static_cast<size_t>(kCopyFirst))
                    copy.clear();  // a block drafter's window beats a short copy; the passage still counts its tokens
            }
            const int extend = wide ? static_cast<int>(std::min<size_t>(n, total - before)) : n;
            const int group = block ? extend : model::kMaxColumns;  // a block drafter's commit reads its fc once
            for (int g = 0; g < extend; g += group) {
                const int count = std::min(extend - g, group);
                const bool last = g + count == extend;
                const int depth =
                    !continuing || !last || !copy.empty()
                        ? 0
                        : std::min(alone ? r.spec : shared_drafts(), static_cast<int>(total - sequence.size() - 1));
                chance = 1.0;
                if (wide && !block)
                    m_.stage_residuals(g, count);
                draft_->run(0, p + g, std::span(a).subspan(static_cast<size_t>(g), static_cast<size_t>(count)), depth,
                            continuing && last ? d : scratch,
                            !depth                 ? std::function<bool(int, float)>()
                            : !alone               ? likely
                            : stop_early && !block ? more
                                                   : std::function<bool(int, float)>(),
                            trees && continuing && last ? &tree : nullptr);
            }
            if (continuing)
                out.extended = p + n - 1;
            const double this_extend_ms = ms_since(extend_start);
            out.extend_ms += this_extend_ms;
            if (adaptive && !used_copy && copy.empty() && !shared)
                policy.observe(use, n - 1, this_verify_ms + this_extend_ms);
            else if (shared)
                policy.observe(use, n - 1, 0.0);  // the acceptance only: the pass's time is not this window's
        }
        sequence.resize(std::min(sequence.size(), total));
        out.spec_ms = ms_since(spec_start);
    }
    if (prefix_)
        prefix_->counts(out.prefix);
    out.sequence = sequence;
    return out;
}

}  // namespace torch::runtime

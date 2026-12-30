// The generation loop (milestone M7): requests over one Model and its draft layer, greedy.
//
// A request's prompt goes as prefill chunks (Options::prefill_columns) or as windows; generated tokens go one at a
// time, or speculatively as windows of the last token and the draft layer's drafts, keeping the longest prefix the
// model's own argmax agrees with, so the tokens are the same either way. A request whose prompt extends the sequence so
// far reuses it (sessions): with prefill it goes back to the end of the last prefill chunk (Model::rewind) and prefills
// the tokens fed since with its new ones; without, it feeds only its new tokens. A configured prefix cache can instead
// restore the deepest saved boundary across requests. Generation stops after max_tokens, after a stop id, or when the
// caller's on_tokens returns false; Model::cancel() stops it between windows from any thread. Tokens are the greedy
// argmax, or sampled (kernels/sampling/sample.h): a sampled request draws each token at its position with its seed, so
// speculation gives the same tokens as one token at a time, and its penalties count only the tokens this request
// generated. A constrained request (Observer::on_allowed) draws each token, one at a time, from the tokens its caller
// allows next. With several slots (model::Options::slots) each runs a generator on a thread of its own; while other
// slots decode (Model::shared), a request drafts at most kMaxColumns / slots - 1 tokens a window and the pass verifies
// those most likely accepted across the slots (Model::verify's gains), and its prompt goes in chunks of at most 512
// tokens, so the windows of all of them share the GPU's passes.
//
// `torch run` (tools/run.cpp) is a command line over this class; tests/model and the M6 checks drive it there.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "kernels/sampling/sample.h"
#include "model/draft.h"
#include "model/model.h"
#include "model/window_policy.h"
#include "runtime/prefix_cache.h"

namespace torch::model {
class Vision;  // model/vision.h
}

namespace torch::runtime {

// An image in a request's prompt: its pixels, and where its tokens are.
struct Image {
    const uint8_t* rgb = nullptr;  // height rows of width pixels, 3 bytes (R, G, B) each; read during generate()
    int width = 0, height = 0;     // multiples of 32 pixels (model/vision.h)
    size_t start = 0;  // the prompt index of its first token; (width / 32) x (height / 32) image tokens from there
};

struct Request {
    std::vector<int32_t> prompt;
    // The prompt's images, in prompt order, inside its prefilled part (`stable`); their positions in `prompt` hold
    // the image token (Config::image_token). Needs a generator with a vision encoder (set_vision).
    std::vector<Image> images;
    int max_tokens = 16;
    std::vector<int32_t> stop_ids;  // generation stops after any of these (the stop id is kept)
    // Speculation: up to `spec` drafts per verify window (0: one token at a time; needs the draft layer) and how many a
    // window verifies: "fixed" (all), "adaptive", "adaptive-stop" or "adaptive-tight" (model/window_policy.h).
    int spec = 0;
    int copy_depth = 0;  // A server request can verify more copied tokens than the draft layer predicts.
    std::string policy = "adaptive-stop";
    // The adaptive policy keeps what it learned (acceptance by draft probability, window costs) from the last request
    // with the same spec on this generator, instead of starting from its seeds.
    bool carry_policy = false;
    int draft_depth = 3;          // drafts per generated token without speculation (acceptance measurements)
    int swaps_after_prompt = -1;  // Model::set_swaps_per_window once the prompt is in (-1: unchanged)
    // Sampling instead of the argmax: the parameters (their seed is ignored), and the seed (a random one when absent,
    // returned in Result::seed). The vocabulary's padding ids are never drawn.
    bool sample = false;
    kernels::SamplingParams sampling;
    std::optional<uint64_t> seed;
    // Without prefill the prompt goes in windows of `window` tokens; tests keep only `keep` of each window from
    // position `accept_from` on (Model::accept).
    int window = 1, keep = model::kMaxColumns, accept_from = 0;
    // Sessions for chat (M7 review 1.1-1.2): the prompt's first `stable` tokens go as prefill chunks ending exactly
    // there (0: the whole prompt), the rest as windows; a turn that renders the history the same way rewinds to it.
    // rewind_only: a request rewinds to the end of the last prefill or starts again, never extends.
    size_t stable = 0;
    std::vector<std::pair<size_t, PrefixKind>> checkpoints;
    bool rewind_only = false;
    // The prompt continues this generator's sequence (its last prompt and generated tokens, then new ones): feed only
    // the tokens after the ones the model has read, in place, rather than going back to the last prefill or a saved
    // prefix. The model's state is then the one reading them in again gives, bit for bit. When the sequence does not
    // continue that far, the request goes as without it.
    bool extend = false;
    // Log-probabilities (Model::logprobs, Observer::on_logprobs): each generated token's, and each prompt token's from
    // index logprobs_from on (after the stable length; the prompt's size: none), with the top_logprobs most likely
    // tokens (at most kernels::kMaxLogprobTop): a window's columns', or a checked chunk's kept columns'.
    bool logprobs = false;
    int top_logprobs = 0;
    // A logit bias (Model::bias): added to each generated token's logits before the argmax or the draw (and before
    // on_allowed's mask); log-probabilities stay the raw logits'. Needs spec 0 (one token a window).
    std::vector<int32_t> bias_ids;
    std::vector<float> bias_values;
    size_t logprobs_from = SIZE_MAX;
    int cancel_after = 0;         // tests: Model::cancel() after this many generated windows (0: never)
    int cancel_prompt_after = 0;  // tests: Model::cancel() after this many prompt windows or chunks (0: never)
};

// A token and its log-probability (Observer::on_logprobs); the layout of include/torch_engine.h's torch_engine_logprob.
struct Logprob {
    int32_t token;
    float logprob;
};

// Where a request started: the first position it fed, the model's position before it, and whether it went back to
// the end of the last prefill (rewound) or started a new sequence (reset).
struct Resume {
    size_t at = 0, fed = 0;
    bool rewound = false, reset = false;
};

// One draft variant's passes over a request: the KV-only pass at prompt positions and the drafts made at generated
// ones without speculation (drafts[s] after the window of step s).
struct DraftStats {
    double kv_ms = 0, draft_ms = 0;
    int kv_positions = 0, draft_steps = 0;
    std::vector<std::vector<model::Drafted>> drafts;
};

struct Result {
    std::vector<int32_t> sequence;  // the prompt and the generated tokens
    Resume resume;
    PrefixStats prefix;
    bool cancelled = false;                 // Model::cancel() stopped the request between windows
    bool stopped = false;                   // a stop id or the caller's on_tokens ended it
    int stop_window = 0, stop_column = -1;  // the tokens of the window it stopped in, and the stop token's place
    uint64_t seed = 0;                      // a sampled request's seed
    double prompt_s = 0;                    // the prompt's windows, the draft layer's passes over them included
    double decode_ms = 0;                   // one token at a time: the generated tokens' windows
    int decoded = 0;
    // The speculative loop: its windows, their verify-and-accept and draft times, the tokens they kept, the drafts they
    // verified, and the last position the draft layer extended over (-1: none).
    double verify_ms = 0, extend_ms = 0, spec_ms = 0;
    int windows = 0, window_tokens = 0, verified_drafts = 0, extended = -1;
    // By draft depth j: the windows that verified draft j with every earlier draft accepted, and that accepted it.
    std::vector<int> depth_tried, depth_accepted;
    std::vector<DraftStats> variants;
};

// Callbacks during a request, on the calling thread.
struct Observer {
    std::function<void(const Resume&)> on_start;  // before the first window
    // After each prompt window or chunk and each one-token window, while Model::logits and argmax hold its results:
    // positions first .. first + kept - 1 of sequence(), of a window `width` wide (a chunk has its last position's).
    std::function<void(size_t first, size_t kept, size_t width, bool chunked, double ms)> on_window;
    std::function<void()> on_prompt_end;                      // once, when the prompt is in
    std::function<bool(std::span<const int32_t>)> on_tokens;  // new generated tokens; false stops the request
    // After each window and prefill chunk: the positions fed so far and the prompt's length; false cancels the request
    // before its next window.
    std::function<bool(size_t fed, size_t prompt)> on_progress;
    // A cancel from another thread, also read before each speculative window's pass: once the drafts (a chain or a
    // block drafter's tree) are made, true ends the request without the pass. Null: on_progress only.
    std::function<bool()> cancelled;
    // Paged KV (Model::paged): before each window or chunk, the positions the model must hold (Model::rows) for it;
    // false when they cannot be had: the request ends there, as at max_tokens (a prompt's chunk throws Error). Null:
    // the model holds them already.
    std::function<bool(int rows)> on_rows;
    // A constrained request (include/torch_engine.h, ABI 8): before each generated token is drawn, fills the bits of
    // the tokens it may be (Model::allowed), given the token it would draw without them; false stops the request
    // there. Needs Request::spec 0: one token a window.
    std::function<bool(std::span<uint32_t>, int32_t unmasked)> on_allowed;
    // Request::logprobs: the entries of the tokens at sequence() indices index, index + 1, ...: for each, the token and
    // its log-probability, then the top_logprobs most likely tokens and theirs. The prompt's at once, before the first
    // generated token's; each generated token's just before on_tokens gets it.
    std::function<void(size_t index, std::span<const Logprob> entries)> on_logprobs;
};

class Generator {
public:
    // `draft` may be null (no speculation); its first `variants` variants run after every window (the caller may keep
    // more for its own checks). prefill_columns is the model's Options::prefill_columns.
    Generator(model::Model& model, model::Draft* draft, int variants, int prefill_columns,
              const PrefixOptions& options = {});
    // Another slot's generator (model::Options::slots), sharing first's prefix cache when it has one.
    Generator(model::Model& model, model::Draft* draft, int variants, int prefill_columns, Generator& first);
    void forget();
    // Paged KV: gives the slot's pages back to the pool, its prefixes parked first (PrefixCache::evict). Only while it
    // runs no request.
    void release();
    // The vision encoder for requests with images (null: none); it runs on the model's stream.
    void set_vision(model::Vision* vision) noexcept { vision_ = vision; }

    // Runs one request. Throws Error when the model fails; a cancel returns with Result::cancelled.
    Result generate(const Request& request, const Observer& observer = {});

    // The sequence of the request running or last run: its prompt and the tokens generated so far.
    const std::vector<int32_t>& sequence() const noexcept { return sequence_; }

private:
    model::Model& m_;
    model::Draft* draft_;
    model::Vision* vision_ = nullptr;
    int variants_, prefill_columns_;
    std::vector<int32_t> sequence_;
    std::unique_ptr<PrefixCache> prefix_;
    std::optional<model::WindowPolicy> policy_;  // the last request's, for Request::carry_policy
    // Request::logprobs: the sequence index of the token whose row Model::keep_logits set aside at the end of the last
    // request (a stop id that a window fed past), for a request that continues it in place there.
    std::optional<size_t> kept_for_;
};

}  // namespace torch::runtime

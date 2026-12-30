// The model on the GPU: weights, the state of its sequences (one per slot), and the forward pass (milestone M2).
//
// decode() runs a token as one replayed CUDA graph (or kernel by kernel) and waits once, at the end. After each layer's
// router a gate kernel places the routed experts on the GPU; an expert that is not resident is read by the expert
// store's I/O thread while the gate waits (architecture decision 6), so the host never synchronizes inside a token.
// The layer math is docs/architecture.md's "The model"; tests/model/parity.py checks the result against a second
// implementation of the model.
#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "core/budget.h"
#include "core/placement.h"
#include "model/config.h"

namespace torch::kernels {
struct SamplingParams;  // kernels/sampling/sample.h
struct Mrope;           // kernels/attention/mrope.h
struct LogprobResult;   // kernels/sampling/argmax.h
}  // namespace torch::kernels

struct CUstream_st;  // cudaStream_t is CUstream_st*

namespace torch::model {

class Weights;
class DraftWeights;

// The widest verify window: tokens run through the model in one pass (architecture decision 2).
inline constexpr int kMaxColumns = 8;
// The most positions of one prefill chunk whose taps (Options::taps) it keeps: the block drafter's window.
inline constexpr int kTapRows = 2048;
// The widest prefill chunk (Options::prefill_columns).
inline constexpr int kMaxPrefillColumns = 4096;

struct Options {
    std::filesystem::path model;  // shard 1 of the model; the others are found next to it (gguf::File::open_model)
    // Tokens the KV cache holds, up to 262,144, allocated at start; above indexer_top_k attention is sparse.
    int context = 2048;
    std::optional<int> resident;  // experts 0 to resident - 1 of every layer resident, exactly, with no top-up (tests)
    // With `placement`: the placement and the top-up after loading stop at this many experts in total, in the same
    // order, so two runs compare at equal bytes whatever memory the board has free (measurements).
    std::optional<int> resident_total;
    // Route counts (core/placement.h) ranking which experts to keep resident; without them, and without `resident`,
    // as many of every layer's first experts as the budget allows.
    std::filesystem::path placement;
    // Memory the caller allocates once the model is built (the draft layer, draft.h): budget lines, and room the
    // top-up after loading leaves free.
    std::vector<Reservation> reserve;
    // The block drafter's inputs (model/block_draft.h), on a dense model with one slot: every window and prefill
    // chunk copies the residual entering these layers, 0-based and in this order, into taps(). Empty: none.
    // Copies only; the output does not change.
    std::vector<int> taps;
    // After each window, up to this many of the experts it read from the SSD take the slots of the least recently
    // routed resident experts of their layers (core/swaps.h); 0: residency stays as placed. Output does not change.
    int swaps_per_window = 0;
    // When a window's misses fill the staging, the ones held so far are swapped in then, within the window's swap
    // budget, instead of being dropped: a wide window's early layers can still be kept (M8: code review -3% to -6%
    // decode time with 128 swaps a window). The CPU copies those swaps, so it is off with lend_from (tenants are
    // device memory), and TORCH_SWAP_WHEN_FULL=0 turns it off. Output does not change.
    bool swap_when_full = true;
    // Between a prompt's end and the next prefill, the prefill chunk's device buffer (1.47 GiB at 4,096 columns) holds
    // the experts the prompt routed most that are not resident (then the placement's ranking), read when the prompt is
    // in (its time to first token, ~0.4 s); prefill() takes the buffer back first. M8: code review -4.1% decode time,
    // prose -1.6%, repetition -1.4% in one process. TORCH_LEND_CHUNK=0 turns it off. Output does not change.
    bool lend_chunk = true;
    // Prefill's BF16 products (the hyper-connection mixers, the router and the other BF16 projections) on the tensor
    // cores with the activations rounded to BF16 (kernels::gemm_bf16_tc): time to the first token -22% on a 4,096-token
    // code review prompt, but the prompt is then not computed bitwise as the default path computes it, so a greedy
    // answer can differ from the default's. Deterministic and independent of the chunk size either way. Off by default;
    // TORCH_FAST_PREFILL=1 turns it on.
    bool fast_prefill = false;
    // Positions from which the KV cache's unused tail holds more experts (0: none). Before a window writes K/V rows
    // there, the experts in the next lend_from positions' bytes stop being resident. Output does not change.
    int lend_from = 0;
    bool logits = true;  // copy every token's 248,320 logits to the host (per-step output, parity tests)
    // The widest prefill chunk (prefill()), 1 to kMaxPrefillColumns; 0: no prefill, prompts go through windows.
    int prefill_columns = 0;
    // Experts each of the two read-ahead pools holds (chunks of 256 tokens and more read every layer's non-resident
    // experts ahead, in passes of this many); 0: each layer waits for its reads.
    int prefill_staging = 64;
    // Prompts may hold images (set_images, prefill's rows): the rotary kernels then read each token's M-RoPE
    // position from device memory (kernels/attention/mrope.h). Off, they compute the position as before.
    bool images = false;
    // Sequences the model holds at once, 1 to kMaxColumns, each with a KV cache of `context` tokens: the first
    // Model is slot 0, Model(first, slot) the others (docs/architecture.md, batching).
    int slots = 1;
    // Each slot's context instead (`slots` values, each 1 to kMaxContext; empty: `context` each), for example one long
    // slot and three shorter ones. Slots of different sizes must all be above the indexer's top-k (Config) or none.
    std::vector<int> contexts;
    // Paged KV: the slots' K and V rows come from one pool of this many positions (a multiple of 256), a page of 256
    // positions at a time, as hold() gives them; 0: each slot's rows are its own, allocated whole. Needs contexts that
    // are multiples of 256 and above the indexer's top-k, and no lend_from. Each slot's pooled indexer keys stay its
    // own (a 32nd of its K/V bytes).
    int kv_tokens = 0;
    // Single-slot greedy generation may reserve an extra index for the output weights when all experts fit.
    // A later sample() still gets full scores. Ignored when logits are requested.
    bool prefer_argmax = false;
};

// An image's tokens in the sequence: rows x cols of them, row by row, from sequence index start.
struct ImageSpan {
    int32_t start, rows, cols;
};

struct ExpertStats {
    int resident;     // experts resident, over all layers
    int experts;      // experts in the model, over all layers
    uint64_t hits;    // routed experts found resident
    uint64_t misses;  // routed experts read from the SSD
    uint64_t hedged;  // miss reads issued a second time because the first was late (expert_store.h)
    int tenants;      // of the resident ones, those in the KV cache's tail now (Options::lend_from)
    // experts read from the SSD for prefill chunks' grouped experts: each non-resident one once per chunk and layer
    // (all of a layer's when read ahead); their routes count in hits and misses as a window's do
    uint64_t prefill_reads;
};

// Where decode time went, summed over every decode() call (host wall-clock, milliseconds).
struct DecodeTimes {
    double total = 0;
    double ple = 0;                // reading and dequantizing the PLE rows
    double ple_max = 0;            // the slowest token's PLE rows
    uint64_t ple_slow = 0;         // tokens whose PLE rows took over 5 ms
    uint64_t ple_hedged = 0;       // PLE row reads issued a second time (hedged_reads.h)
    double gpu = 0;                // waiting for the GPU after the last launch: the work not yet done, including misses
    double expert_reads = 0;       // the I/O thread reading non-resident experts (overlaps `gpu`)
    uint64_t swaps = 0;            // experts made resident after windows (Options::swaps_per_window)
    uint64_t swaps_when_full = 0;  // of those, swapped in when the staging filled (Options::swap_when_full)
    double swap_ms = 0;            // choosing them and queueing their copies, between windows
};

class Model {
public:
    // Plans the memory budget, then loads the weights. Throws Error when a file is missing or not the supported
    // model, or when memory is short. This Model is the sequence of slot 0.
    explicit Model(const Options& options);
    // The sequence of slot `slot` (1 to Options::slots - 1) of `first`'s model: its own state, the same weights and
    // buffers. Every call below is about this slot's sequence, except where it says otherwise.
    Model(Model& first, int slot);
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;
    ~Model();

    const Config& config() const noexcept;
    const Budget& budget() const noexcept;
    ExpertStats expert_stats() const;  // waits for the GPU
    DecodeTimes decode_times() const noexcept;
    RouteCounts route_counts() const;  // how often each (layer, expert) was routed so far (waits for the GPU)
    int position() const noexcept;     // tokens in the sequence so far
    int context() const noexcept;      // tokens this slot's KV cache holds (Options::context or contexts)
    // Paged KV (Options::kv_tokens). paged(): whether the model's slots use it. rows(): the positions this slot's pages
    // hold, from 0 (its context without paging). hold(n): makes them at least min(n, context()), taking free pages;
    // false, taking none, when too few are free. release(n): gives back the pages past position n (rounded up to a
    // page). free_rows(): the pool's free positions. A window or chunk must not write past rows(). hold and release
    // only while the slot runs no window, chunk or checkpoint copy.
    bool paged() const noexcept;
    int rows() const noexcept;
    bool hold(int n);
    void release(int n);
    int free_rows() const noexcept;

    // Appends `token` to the sequence and runs it through the model. The decode loop does not throw
    // (CONTRIBUTING.md): when the token is out of range, the context is full, or the GPU or a read fails, it returns
    // false and error() says why. After a GPU or read failure the sequence state is undefined; reset() before
    // decoding again. A token runs as one replayed CUDA graph, recorded at the first token; TORCH_EAGER=1 launches
    // kernel by kernel instead (the result is the same, bit for bit).
    bool decode(int32_t token) noexcept;
    // Runs 1 to kMaxColumns tokens at the next positions as one window (milestone M4): afterwards argmax(t) and
    // logits(t) are the results after tokens[0..t], equal bit for bit to decoding the tokens one at a time. All of
    // them join the sequence until accept() keeps fewer. decode(token) is a window of one. Errors as decode().
    // With other slots' windows in the pass (Options::slots), gains (one per token after the first: the chance that it
    // and every earlier draft are accepted) let the pass verify fewer of the tokens, so that the pass's columns go to
    // the drafts most likely accepted: window_columns() then says how many ran. Without gains the window runs whole.
    bool verify(std::span<const int32_t> tokens, std::span<const float> gains = {}) noexcept;
    int window_columns() const noexcept;  // the tokens the last verify() ran
    // Keeps the first n tokens of the last window (1 <= n <= its width), as if only they had been decoded. The
    // window's results are not valid afterwards: read them first.
    bool accept(int n) noexcept;
    // Runs 1 to Options::prefill_columns prompt tokens at the next positions as one prefill chunk (milestone M6) and
    // keeps them all; every token's state is bitwise what feeding them in windows gives. Afterwards argmax(0) and
    // logits(0) are the last token's. Errors as decode().
    // A nonempty predictions span (up to copy_window_limit() tokens) checks each position: token t + 1 against
    // prediction t. The chunk keeps its tokens up to the first wrong one (all of them when none is; none after a
    // predicted end of sequence), bitwise the state a chunk of just those leaves. The preceding prompt checkpoint
    // stays. With draws, a prediction is the request's own draw at its position (sample()'s, without penalties: their
    // history counts follow one window's columns), otherwise the argmax.
    // With Options::images, a nonempty rows span (one pointer per token) marks image tokens: column t with rows[t] set
    // takes the n_embd floats there (the vision encoder's, host memory) instead of the token embedding, and the
    // n-gram embedding reads Config::image_token at its position, whatever tokens[t] holds.
    // A dense model's checked chunk may be a tree of candidates (parent, one per token, as kernels::window_tree takes
    // it: up to 64 tokens, each after its parent, token 0 the root): token t runs at the position after its parent's,
    // and the chunk keeps the path from token 0 whose every token is its parent's prediction, as consecutive positions
    // (its K/V rows and taps moved there); predictions[i] becomes the path's i-th token's prediction.
    bool prefill(std::span<const int32_t> tokens, std::span<int32_t> predictions = {},
                 std::span<const float* const> rows = {}, const kernels::SamplingParams* draws = nullptr,
                 std::span<const int32_t> parent = {}) noexcept;
    // Options::images: the images of the sequence from now on, in sequence order (an empty span: none). Their tokens
    // take M-RoPE positions in every later window, chunk and draft pass, and the text after them is shifted by their
    // delta (kernels/attention/mrope.h). A request sets it before feeding; tokens already fed keep their positions.
    // Throws Error for images out of order, overlapping or past the context, or without Options::images.
    void set_images(std::span<const ImageSpan> images);
    // The M-RoPE positions on the device for the draft layer's rotary kernels, or null without Options::images.
    const kernels::Mrope* mrope() const noexcept;
    int copy_window_limit() const noexcept;  // largest proposal that fits the existing prompt workspace
    // Copies the 4-stream residual of columns first .. first + n - 1 (n <= kMaxColumns) of the last prefill chunk to
    // residual(0 .. n - 1), for the draft layer's passes over the chunk. Throws Error when out of range.
    void stage_residuals(int first, int n);
    // Column t's next-token logits after the last window (n_vocab floats), or empty when Options::logits is false.
    std::span<const float> logits(int column = 0) const noexcept;
    // Column t's most likely next token after the last window, computed on the GPU; ties go to the lowest id.
    int32_t argmax(int column = 0) const noexcept;
    // Sampling (kernels/sampling/sample.h): draws the next tokens of columns first .. first + n - 1 of the last window
    // (a prefill chunk: column 0, its last token's), the later columns conditional on the window's inputs after column
    // `first` as drafts, and returns the accepted tokens: the drafts that equal the drawn tokens, then the first drawn
    // token that differs, or the last column's. Column first draws at the position after its input token, so a request
    // draws the same tokens however its windows are cut. Penalties read history_counts(). Call before accept(); throws
    // Error when the GPU fails.
    std::vector<int32_t> sample(const kernels::SamplingParams& params, int first, int n);
    // The history counts the sampler's penalties read, n_vocab of them, in memory the GPU reads directly: the caller
    // keeps them, between windows.
    std::span<int32_t> history_counts() noexcept;
    // A constrained request (include/torch_engine.h, ABI 8): the tokens allowed next, one bit each (token t: bit t % 32
    // of word t / 32), in memory the GPU reads directly, made at the slot's first call. constrain(column) then gives
    // column `column` of the last window's other tokens the logit -infinity and takes its argmax again, so that
    // argmax() and sample() pick an allowed token. Call it before them; it throws Error when the GPU fails or no token
    // is allowed.
    std::span<uint32_t> allowed();
    void constrain(int column);
    // A logit bias (include/torch_engine.h, ABI 11): adds values[j] to column `column`'s logit of token ids[j] (ids
    // distinct, each below the vocabulary's size) and takes its argmax again, so that argmax() and sample() draw from
    // the biased logits. Call it before them, and before constrain(); throws Error when the GPU fails.
    void bias(int column, std::span<const int32_t> ids, std::span<const float> values);
    // Log-probabilities (include/torch_engine.h, ABI 10; kernels::logprobs over the used vocabulary) of columns
    // first .. first + n - 1 of the last window (1 <= n <= kMaxColumns): the log-probability of tokens[c] (-1: none),
    // the log of the sum, and the `top` most likely tokens. Read only: call it before accept(), and before constrain()
    // changes the column. kept: of the row keep_logits() set aside instead (first 0, n 1). Valid until the next call;
    // throws Error when the GPU fails.
    std::span<const kernels::LogprobResult> logprobs(int first, int n, std::span<const int32_t> tokens, int top,
                                                     bool kept = false);
    // Sets column `column`'s logits of the last window aside, for logprobs(..., kept) until the next keep_logits().
    void keep_logits(int column);
    // With top >= 0 (at most kernels::kMaxLogprobTop; -1: off), a checked prefill chunk also takes the
    // log-probabilities of the columns it keeps, each of its prediction, in the kept path's order (chunk_logprobs(),
    // valid until the next chunk), and sets the last kept column's logits aside as keep_logits() does.
    void set_logprobs(int top) noexcept;
    std::span<const kernels::LogprobResult> chunk_logprobs() const noexcept;
    const std::string& error() const noexcept;

    // Changes Options::swaps_per_window from the next window on (for example fewer during a prompt's one-token
    // windows).
    void set_swaps_per_window(int n) noexcept;
    // Options::lend_chunk: lends the prefill chunk's idle device buffer to experts; call when the prompt is in (the
    // reads count in its time). prefill() takes the buffer back before it writes there. Swaps never pick these experts,
    // so nothing else writes into the buffer. Returns how many; 0 when off, without prefill, or already lent.
    // With early, after the prompt's last prefill chunk and from another thread, while the draft layer's KV-only
    // passes over the chunk run (nothing else may use the model meanwhile): only the buffer after the chunk's
    // residuals, which those passes read; the call when the prompt is in then lends the residuals' part.
    int lend_chunk(bool early = false);

    // For the draft layer (draft.h), which runs on the model's stream and reads these, never writes them: the
    // weights (the token embedding and the output head), the stream every window runs on, and column t's 4-stream
    // residual after the last window on the GPU (hc x n_embd floats: the hidden state after the head mixer's
    // combine), valid until the next window.
    const Weights& weights() const noexcept;
    CUstream_st* stream() const noexcept;
    const float* residual(int column = 0) const noexcept;
    // Options::taps on the GPU: what the last window or prefill chunk copied. Row r (of taps_count()) is position
    // taps_position() + r, Options::taps.size() x n_embd floats, the layers side by side. A window copies all its
    // columns; a chunk only those at set_taps_from()'s position and later, the last kTapRows of them. Valid until
    // the next window or chunk.
    const float* taps() const noexcept;
    int taps_position() const noexcept;
    int taps_count() const noexcept;
    void set_taps_from(int position) noexcept;

    // Starts a new, empty sequence; with Options::lend_from, the KV cache's tail holds experts again from there.
    void reset();
    // Sessions (milestone M6, option B): the position after the last prefill chunk, whose sequence state is kept, or
    // -1 (none since reset(), or the last prefill failed).
    int prefill_end() const noexcept;
    // Goes back to prefill_end(): the tokens after it leave the sequence, so a request that extends the sequence
    // prefills the generated tokens again with its new ones, as a fresh prefill of the whole prompt would. Throws
    // Error when there is no prefill to go back to.
    void rewind();
    // Checkpoint data on the model stream. Only complete index blocks have a pooled key.
    // With Options::lend_from: positions [0, n) of the KV cache become the sequence's again (the experts lent there
    // stop being resident), so a checkpoint's rows can be written there.
    void reclaim(int n);
    std::span<uint8_t> checkpoint_state() const noexcept;
    std::span<uint8_t> checkpoint_residual() const noexcept;
    void checkpoint_rows(int first, int end, std::vector<std::span<uint8_t>>& out) const;
    // A negative id stands for an image token (the n-gram embedding reads Config::image_token there).
    void restore_checkpoint(std::span<const int32_t> ids);
    // From any thread: the next verify() or decode() returns false without running a window, error() says the request
    // was cancelled and cancelled() is true. The sequence is unchanged, so a later request can extend it.
    void cancel() noexcept;
    bool cancelled() const noexcept;  // the last verify() or decode() was cancelled

    // Batching (Options::slots; docs/architecture.md): the slots' threads call these at once. verify() is a meeting
    // point: the windows of the slots that wait in it run together, one segment of columns each (at most kMaxColumns in
    // all, first come first), once every slot of the last window has called verify(), prefill() or leave() again (its
    // columns of the shared buffers are read until then: logits(), sample(), accept(), residual()). A prefill()
    // waits while another slot's prompt holds the chunk (until that slot's next verify() or leave()), and while other
    // slots decode, until their windows have had as much time as the chunks before it took. Each call's results are
    // its slot's, as if it ran alone.
    // The request on this slot is over: its last window is kept whole (as the next verify() would), and the other
    // slots' windows stop waiting for it.
    void leave() noexcept;
    // Another slot takes part in windows (from its first verify() to its leave()).
    bool shared() const;
    int others() const;               // how many other slots take part in windows
    int slot_count() const noexcept;  // Options::slots
    // Work the slots share after a pass (the draft layer's: Draft::run). Each slot of the last pass calls it with its
    // job; once every one of them has a job waiting, has had one run since that pass, or has gone on to verify(),
    // prefill() or leave(), one of the threads runs `run` over the waiting jobs (in slot order) with the stream's lock
    // held, and each call returns after it. A slot that was not in the last pass waits for no one. Throws Error when
    // `run` failed.
    void gather(void* job, const std::function<void(std::span<void* const>)>& run) const;
    int slot() const noexcept { return slot_; }
    // The stream's lock, which the calls above take themselves: work on stream() outside them (the draft layer, the
    // vision encoder) holds it.
    std::unique_lock<std::mutex> stream_lock() const;
    // stream_lock() for the draft layer's passes, which may run beside accept()'s replay of the DeltaNet state: they
    // read none of the state it writes.
    std::unique_lock<std::mutex> draft_lock() const;

private:
    friend class Draft;
    // After a text prefill, before lending its workspace. Write n draft rows from the last
    // chunk's residuals and the next tokens' embeddings. Decline unsupported shapes.
    bool draft_chunk(const DraftWeights& w, bool pooled, int position, int n, uint16_t* keys, uint16_t* values) const;
    struct Impl;
    std::shared_ptr<Impl> impl_;  // shared by the slots' Models
    int slot_ = 0;
};

}  // namespace torch::model

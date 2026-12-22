// The draft layer (architecture decision 12), one column at a time after the trunk's windows, as CUDA graphs: the
// drafter of milestone M4's speculative loop (torch run --spec) and of its acceptance measurement (R3).
//
// Draft owns everything it runs on: the draft file's weights in an arena of their own with all routed experts resident
// (DraftWeights), the output-head rows its variants score, a K/V cache per variant and its own activations. From the
// trunk it reads only the 4-stream residual after the head mixer's combine (H, Model::residual), the token embedding
// and the output head (Model::weights), and it runs on the trunk's stream, so the trunk's state is never written.
//
// The pass for (H_t, x_{t+1}) at position t, as the model's MTP layer defines it: S_s = fc_hidden(hnorm(H_t)_s) +
// fc_embedding(enorm(embedding of x_{t+1})) for each stream s, then one attention + mixture-of-experts block with its
// hyper-connection mixers, the head's mixer and the shared output head. Depth j >= 2 runs the same pass from the
// block's own state S' and the previous draft at position t + j - 1; those rows of the K/V cache are rewritten before
// they are read. At prompt positions the KV-only pass writes row t from S's attention mixer and K/V projections only.
//
// The draft's attention is dense over the last kDraftWindow positions at most: each K/V cache is a ring of
// min(context, kDraftWindow) rows (row = position % rows). Below kDraftWindow positions that is every earlier
// position, exactly as a full cache. Past it, a ring row may still hold a draft written ahead of the last accepted
// position (the oldest position of the window loses its row) until that position is computed again; drafts are
// verified, so only acceptance can change.
//
// A block drafter file (architecture `dflash`, BlockDraft) runs instead of the draft layer: the trunk then copies its
// taps (Options::taps = Draft::taps(file)), run() commits the taps of the positions it extends over (all of them
// before any draft) and drafts BlockDraft::kDrafts tokens in one pass, and prefill() commits all of a prompt chunk's
// positions but the last.
// One slot and one variant.
#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <vector>

#include "core/budget.h"

namespace torch::model {

inline constexpr int kDraftWindow = 16384;  // positions the draft layer attends to at most

class Model;
class BlockDraft;

// How the draft layer runs: how hnorm normalizes the 4-stream hidden state, and which rows of the output head the
// draft argmax scores. Each variant keeps its own K/V cache.
struct DraftVariant {
    bool pooled_hnorm = false;  // one RMS over all hc x n_embd values, instead of one per stream
    int head_rows = 0;          // the first head_rows ids of the draft vocabulary; 0: the full head
    // The drafts' probability counts the first counted_rows head rows (0: all head_rows) and the drafted row: rows
    // past them can win a draft, but leave the probability of every other draft as a head without them gives it.
    int counted_rows = 0;
};

// A draft vocabulary file (calibration/<model>/draft-vocab.txt): one token id a line, most frequent first, then
// optionally the line "+" and extra ids, one a line. A variant with head rows scores the first head_rows ids, then the
// extra ones, and counts the first head_rows only (counted_rows): an extra row can win a draft, and the probability of
// every other draft is the one a head without the extra rows gives.
struct DraftVocab {
    std::vector<int32_t> ids, extra;
};
// Throws Error when the file cannot be read or holds any other line (a sign, a second "+", a blank line).
DraftVocab read_draft_vocab(const std::filesystem::path& path);
// The head's ids for `variants` (Draft's vocab argument): with extra ids, each variant with head rows gets them on top
// and counts its own; those variants must then share one head_rows. Throws Error otherwise.
std::vector<int32_t> head_ids(std::vector<DraftVariant>& variants, const DraftVocab& vocab);

// A drafted token and the draft layer's softmax probability for it (over the rows its variant counts).
struct Drafted {
    int32_t token;
    float prob;
};

class Draft {
public:
    // The memory a Draft of these variants takes, as a budget line: pass it in Options::reserve so the trunk's top-up
    // leaves room for it. With `slots`, the drafts of that many slots (one set of weights). Throws Error when a file
    // cannot be read or is not the supported one.
    static Reservation reservation(const std::filesystem::path& model, const std::filesystem::path& file,
                                   const std::vector<DraftVariant>& variants, int context, int slots = 1);
    // The trunk blocks whose input a block drafter file reads, for Options::taps; empty for a draft layer file.
    static std::vector<int> taps(const std::filesystem::path& file);

    // Loads the draft file for `trunk`, whose sequence it drafts from. vocab: token ids, most frequent first, at least
    // as many as the largest head_rows. Throws Error when the file or the vocabulary is not usable, or memory is short.
    Draft(const Model& trunk, const std::filesystem::path& file, std::vector<DraftVariant> variants,
          std::vector<int32_t> vocab, int context);
    // The draft layer of another slot of first's trunk (Options::slots), drafting from `trunk`, that slot's Model:
    // first's weights and head rows, its own K/V caches (for `trunk`'s context) and activations. The slots' run() calls
    // after a pass meet (Model::gather): their full passes run at once, one column each, the weights and head rows read
    // once.
    Draft(const Draft& first, const Model& trunk);
    Draft(const Draft&) = delete;
    Draft& operator=(const Draft&) = delete;
    ~Draft();

    // Extends over the n = next.size() positions t to t + n - 1 that the trunk's last window computed in its columns
    // 0 to n - 1 (H_{t+i} is Model::residual(i)), next[i] being the token at t + i + 1. Depth 0: the KV-only pass at
    // every one of them, which writes the variant's K/V rows t to t + n - 1 and nothing else. Depth D >= 1: the KV-only
    // pass at the first n - 1, then the full pass at the last and D - 1 more from the block's own state, at positions
    // t + n - 1 to t + n + D - 2, returning the D drafted tokens. Rows above t + n - 1 hold drafts until a later call
    // at those positions rewrites them. Waits for the GPU. Throws Error on failure.
    // more(drafted, prob), when given, is called after each draft (drafted counts from 1) and ends the drafting by
    // returning false: fewer drafts are returned, and the K/V rows of the positions not reached keep their old
    // contents (a later call at those positions rewrites them).
    // A block drafter given `parent` drafts a tree instead (BlockDraft::Lattice::tree): out holds up to
    // BlockDraft::kTreeColumns - 1 drafts within D positions, and parent[i] the index in out of the draft before draft
    // i, or -1 for the first position's.
    void run(int variant, int position, std::span<const int32_t> next, int depth, std::vector<Drafted>& out,
             const std::function<bool(int, float)>& more = nullptr, std::vector<int32_t>* parent = nullptr);

    // A single slot, text only, before the model lends its chunk. Write the draft K/V of the
    // positions whose next token is in this chunk. Return the number written, zero for the
    // ordinary run() path. Leave at least the final position to run().
    int prefill(int variant, int position, int columns);

    // The first of the first `rows` K/V ring rows (at most min(context, kDraftWindow)) in which variants a and b
    // differ (keys or values, bitwise), or -1 when they are equal: for tests. Waits for the GPU.
    int first_kv_difference(int a, int b, int rows, int first = 0) const;
    // The ring rows before position end-1. The last row depends on the next request's first new token. A block
    // drafter's: those of every position before end, all committed, so a restored prefix needs no run().
    void checkpoint_rows(int end, int variants, std::vector<std::span<uint8_t>>& out) const;

    bool block() const noexcept { return block_ != nullptr; }  // a block drafter

private:
    void commit(int position, int n);  // a block drafter's positions from the trunk's taps

    struct Impl;
    std::unique_ptr<Impl> impl_;
    const Model* trunk_ = nullptr;  // a block drafter's
    size_t tap_floats_ = 0;         // a position's taps
    std::unique_ptr<BlockDraft> block_;
};

}  // namespace torch::model

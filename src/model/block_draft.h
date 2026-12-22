// The block drafter: Muse Glimmer 1.5's DFlash-2 drafter, the shipped GGUF read as it is (architecture `dflash`),
// which proposes the 15 tokens after a window's last one in a single pass, with the alternatives a tree can use.
//
// Context: for every committed position, the target's residual entering five of its blocks (target_layers, copied by
// the target's windows and prompt chunks) is fused into one row (fc, then an RMS norm), and each of the drafter's five
// layers keeps that row's keys and values (normed, rotated) in a ring of the last kWindow positions.
//
// A draft is one block of 16 rows at positions p .. p + 15: the target's token embedding of the anchor (the token at p,
// the next window's first, which the target has not run yet), then that of the mask token. Each layer runs attention
// over the ring and all the block's rows (not causal inside the block), then a SwiGLU MLP, each sublayer wrapped in a
// two-tap convolution along the block whose kernel is projected from the sublayer's input. Rows 1 .. 15 are scored by
// the target's output head, and the 16 best candidates of each row are joined by a rank-256 selector into a lattice:
// the score of candidate c after candidate a of the row before (the anchor for the first row) is
// z(c) + <P[a] * G h, S[c]>. A walk through the lattice gives the drafts.
//
// Every draft is verified exactly by the model, so the drafter changes how many tokens a window keeps, never which.
#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

#include "core/budget.h"
#include "kernels/block_draft/block_draft.h"
#include "model/draft.h"
#include "model/weights.h"

namespace torch::model {

class BlockDraft {
public:
    static constexpr int kBlock = 16;  // rows: the anchor and kDrafts proposals
    static constexpr int kDrafts = kBlock - 1;
    static constexpr int kTop = kernels::kBdTopK;
    static constexpr int kWindow = 2048;  // positions the drafter's attention reads at most (its sliding window)
    // A tree window's columns, the last token and its drafts: on the Orin, 32 columns of UD-Q4_K_XL's products took
    // 85.1 ms against 85.7 at 16, and the attention 8.1 ms against 5.9.
    static constexpr int kTreeColumns = 32;

    // One block's selector lattice: cand[i * kTop + c] is candidate c of draft row i (the token at position p + 1 + i),
    // score[(i * kTop + a) * kTop + c] the score of that candidate after candidate a of row i - 1 (for row 0, after the
    // anchor: the same for every a).
    struct Lattice {
        std::array<int32_t, kDrafts * kTop> cand{};
        std::array<float, kDrafts * kTop * kTop> score{};
        // The reference implementation's walk: row by row, the best-scoring candidate after the previous pick, with its
        // probability among the row's candidates after that pick (softmax of their scores).
        std::vector<Drafted> greedy() const;
        // A tree of up to `nodes` drafts in rows 0 .. depth - 1: the most probable paths through the lattice, best
        // first, a path's probability the product of its steps' (each a softmax of the row's scores after the previous
        // pick, as greedy()'s, but at temperature kTreeTemperature). out[i] is node i and parent[i] the index of its
        // parent in out, or -1 for a node of row 0 (after the anchor); parents come before their children, and of two
        // equally probable nodes the one found first.
        void tree(int nodes, int depth, std::vector<Drafted>& out, std::vector<int32_t>& parent) const;
    };
    // Lattice::tree's temperature. On Muse Glimmer 1.5's six reference prompts, 32-column trees kept more drafts at 1.4
    // than at 1: +1.6% (Q8_0, greedy) and +4.5% (UD-Q4_K_XL, sampled) where it was chosen, +3.6% on a later greedy run
    // of UD-Q4_K_XL.
    static constexpr float kTreeTemperature = 1.4f;

    // The target blocks whose input the drafter reads, in the order its fc takes them (the file's target_layers).
    // Throws Error when the file is not a drafter Torch runs.
    static std::vector<int> taps(const std::filesystem::path& file);
    // The memory a BlockDraft takes, as a budget line for Options::reserve.
    static Reservation reservation(const std::filesystem::path& file);

    // From the target the drafter was made for: its token embedding (rows read on the CPU) and output head (read on
    // the GPU), and the stream the drafter runs on.
    BlockDraft(const Matrix& token_embd, const Matrix& output, cudaStream_t stream, const std::filesystem::path& file);
    BlockDraft(const BlockDraft&) = delete;
    BlockDraft& operator=(const BlockDraft&) = delete;
    ~BlockDraft();

    // Commits positions pos0 .. pos0 + n - 1 from `taps` on the GPU: n rows of taps().size() x n_embd floats, the
    // blocks side by side. Positions older than the newest kWindow are never read again.
    void commit(const float* taps, int pos0, int n);
    // The block from `anchor`, the token at `position`, all earlier positions committed. Waits for the GPU.
    void draft(int32_t anchor, int position, Lattice& out);
    // The ring rows of positions max(0, end - kWindow) .. end - 1 (device memory), for a prefix checkpoint.
    void checkpoint_rows(int end, std::vector<std::span<uint8_t>>& out) const;

    double draft_ms = 0, commit_ms = 0;  // host wall-clock, summed
    int64_t passes = 0, committed = 0;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace torch::model

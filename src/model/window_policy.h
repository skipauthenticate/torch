// The adaptive width of a verify window: how many drafts to propose before verifying.
//
// A window of d drafts has d + 1 columns (the last accepted token and the drafts) and yields 1 + (accepted drafts)
// tokens. The policy picks the d that maximises expected tokens per millisecond:
//   q_i = a(p_1, 1) * ... * a(p_i, i)   the chance that the first i drafts are all accepted, with p_j the drafter's
//                                       probability for draft j and a(p, j) the learned acceptance rate of drafts in
//                                       p's bucket at depth j
//   E(d) = 1 + q_1 + ... + q_d          expected tokens of a window of d drafts
//   choose d maximising E(d) / cost(d), cost(d) the milliseconds of a window of d drafts, drafting included.
// a(p, j) is learned per probability bucket (8 buckets over [0, 1]) and depth (the first draft, the second, the third
// and later: a confident third draft is accepted less often than a confident first one) from every verified window:
// each draft the target accepted is a success, the draft it rejected is a failure, and later drafts were never tested
// so they teach nothing. The first draft's rates start from priors (about 30% below p = 0.5, 93% from p = 0.875 up)
// worth 20 observations; a deeper draft's rate starts from the rate one depth shallower, with the same weight, so it
// follows what the shallower drafts learned until its own trials say otherwise.
// cost(d) is a line, base + step * d, fitted to the times of recent windows of every width, so a width the policy has
// not tried lately is priced from the ones it has. Before the first window it is the seed costs; from the first window
// on, the seed line scaled to that window's time takes part in the fit with the weight of half a window.
//
// A policy that has stopped drafting would stop learning too, so after 32 windows without drafts it verifies one draft.
// The policy is deterministic and only decides how many drafts are verified, so greedy output never depends on it.
//
// Use: after each draft step call more(); when it returns false (or max_drafts is reached) read width(), verify that
// many drafts, then call observe().
//
// Test: tests/unit/window_policy_test.cpp.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace torch::model {

// Propose a continuation only when every complete earlier match of the last eight tokens agrees.
// With a generated suffix, skip a passage that the output has already started to edit.
std::span<const int32_t> matching_continuation(std::span<const int32_t> history, int depth, size_t generated = 0);

// Only propose the rest of a reply when a single passage of the prompt accounts for all the output so far.
std::span<const int32_t> matching_reply_tail(std::span<const int32_t> history, int depth, size_t generated);

class WindowPolicy {
public:
    static constexpr int kBuckets = 8;
    static constexpr int kDepths = 3;      // acceptance is learned for the first draft, the second, the third and later
    static constexpr int kMaxDrafts = 15;  // a block drafter's (BlockDraft::kDrafts); the draft layer's windows take 7

    // seed_costs[d] is the expected milliseconds of a window of d drafts, for d = 0 .. max_drafts (one more than
    // max_drafts entries, all positive); max_drafts is at most kMaxDrafts. With `tight`,
    // more() also stops once width() would not verify every draft so far (a draft that is drafted and then not
    // verified costs a full draft pass for nothing).
    WindowPolicy(int max_drafts, std::vector<double> seed_costs, bool tight = false);

    // The drafter has produced draft number `drafted` (1 for the first of a window) with probability p_last. Returns
    // true when another draft is worth drafting: fewer than max_drafts so far and one or two more drafts, accepted as
    // often as the best bucket at their depth accepts, could still beat the best expected tokens per millisecond of
    // this window.
    bool more(int drafted, float p_last);

    // The number of drafts to verify for the drafts of the current window: the d in 0 .. drafted that maximises
    // E(d) / cost(d); the smaller d on a tie. Remembers the probabilities of the drafts it chose, so observe() may be
    // called after the next window's drafting has begun.
    int width();

    // With other requests in the pass (batching): for the first `drafts` drafts of the current window, the chance
    // that each and every one before it are accepted (q_1 .. q_drafts above), and they count as verified for
    // observe(), which then learns from the ones the pass ran.
    std::vector<float> chances(int drafts);

    // After a window verified `drafts` drafts and the target accepted `accepted` of them (0 .. drafts), which took
    // window_ms in all: updates the acceptance rates (from the current window's draft probabilities) and the cost line.
    void observe(int drafts, int accepted, double window_ms);

    // The learned acceptance rate for a draft of probability p at depth `depth` (1 for a window's first draft), and
    // the current cost estimate of d drafts.
    double acceptance(float p, int depth = 1) const;
    double cost(int drafts) const;
    int max_drafts() const { return max_drafts_; }
    bool tight() const { return tight_; }

private:
    static int bucket(float p);
    static int depth_class(int depth) { return depth < kDepths ? depth - 1 : kDepths - 1; }
    double top_acceptance(int depth) const;  // the best bucket's rate at a depth
    // E(d) / cost(d) for the current window's drafts; with `extrapolate`, drafts past the recorded ones are assumed
    // accepted at the best bucket's rate for their depth, otherwise there are none.
    double expected_per_ms(int drafts, bool extrapolate) const;
    void fit_costs();

    int max_drafts_;
    bool tight_;
    std::vector<double> seed_;        // the seed costs, used as they are until the first window
    bool timed_ = false;              // a window has been observed: cost(d) is the fitted line
    std::array<double, 5> prior_{};   // the scaled seed line's sums: weight, d, d^2, t, d * t
    std::array<double, 5> recent_{};  // the same sums over observed windows, decaying
    double base_ = 0.0, step_ = 0.0;  // the fitted line
    std::array<std::array<double, kBuckets>, kDepths> accepted_{}, trials_{};  // observations, without the priors
    std::vector<float> verified_;       // probabilities of the drafts width() chose, for observe()
    std::vector<float> probabilities_;  // of the current window's drafts, in order
    int idle_windows_ = 0;              // consecutive windows that verified no draft
};

}  // namespace torch::model

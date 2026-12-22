#include "model/window_policy.h"

#include <algorithm>
#include <cmath>

#include "core/error.h"

namespace torch::model {
namespace {

// The first draft's acceptance rate per probability bucket before any observation, and the weight of every prior
// (that one, and for a deeper draft the rate one depth shallower) in observations.
constexpr std::array<double, WindowPolicy::kBuckets> kPrior = {0.30, 0.30, 0.30, 0.30, 0.50, 0.65, 0.80, 0.93};
constexpr double kPriorWeight = 20.0;
constexpr double kMaxTrials = 2000.0;  // beyond this the counts are halved, so old behaviour fades
constexpr double kCostForget = 0.05;   // each window's weight in the cost line decays by this per later window
constexpr double kCostPrior = 0.5;     // the weight of the scaled seed line in the fit, in windows
constexpr int kProbeEvery = 32;  // windows of no drafts after which one draft is verified anyway, to keep learning

}  // namespace

std::span<const int32_t> matching_continuation(std::span<const int32_t> history, int depth, size_t generated) {
    constexpr size_t suffix = 8;
    const auto recent = history;  // the whole prompt: an agent copies from files it read many turns before
    if (depth <= 0 || recent.size() < suffix + static_cast<size_t>(depth))
        return {};
    const auto key = recent.last(suffix);
    const auto past = recent.first(recent.size() - static_cast<size_t>(depth));
    std::span<const int32_t> result;
    auto start = past.begin();
    while (start != past.end()) {
        const auto match = std::search(start, past.end(), key.begin(), key.end());
        if (match == past.end())
            break;
        const auto next =
            recent.subspan(static_cast<size_t>(match - past.begin()) + suffix, static_cast<size_t>(depth));
        if (!result.empty() && !std::equal(result.begin(), result.end(), next.begin()))
            return {};
        result = next;
        start = match + 1;
    }
    if (generated && !result.empty()) {
        const size_t from = static_cast<size_t>(result.data() - history.data());
        const size_t lookback = std::min({generated, from, size_t{128}});
        const auto earlier = history.subspan(from - lookback, lookback);
        const auto output = history.last(lookback);
        size_t equal = 0;
        for (size_t i = 0; i < lookback; ++i) {
            if (output[i] == earlier[i])
                ++equal;
            else if (equal >= suffix)
                return {};  // an established copy already diverged
            else
                equal = 0;
        }
    }
    return result;
}

std::span<const int32_t> matching_reply_tail(std::span<const int32_t> history, int depth, size_t generated) {
    if (!generated || generated > history.size())
        return {};
    const auto next = matching_continuation(history, depth);
    if (next.empty())
        return {};
    const size_t from = static_cast<size_t>(next.data() - history.data());
    if (from < generated || from + next.size() > history.size() - generated)
        return {};  // the entire source, including the continuation, must be in the prompt
    const auto before = history.subspan(from - generated, generated);
    return std::equal(before.begin(), before.end(), history.last(generated).begin()) ? next
                                                                                     : std::span<const int32_t>{};
}

WindowPolicy::WindowPolicy(int max_drafts, std::vector<double> seed_costs, bool tight)
    : max_drafts_(max_drafts), tight_(tight), seed_(std::move(seed_costs)) {
    if (max_drafts < 0 || max_drafts > kMaxDrafts)
        throw Error("A window has at most 15 drafts; lower max_drafts.");
    if (seed_.size() != static_cast<size_t>(max_drafts) + 1)
        throw Error("Give one seed cost per window width, from 0 to max_drafts drafts.");
    for (double c : seed_)
        if (!(c > 0.0))
            throw Error("Seed costs must be positive milliseconds.");
}

int WindowPolicy::bucket(float p) {
    if (!(p > 0.0f))
        return 0;  // also NaN
    return std::min(kBuckets - 1, static_cast<int>(p * kBuckets));
}

double WindowPolicy::acceptance(float p, int depth) const {
    const size_t b = static_cast<size_t>(bucket(p));
    double rate = kPrior[b];
    for (int c = 0; c <= depth_class(std::max(depth, 1)); ++c)
        rate = (accepted_[static_cast<size_t>(c)][b] + kPriorWeight * rate) /
               (trials_[static_cast<size_t>(c)][b] + kPriorWeight);
    return rate;
}

double WindowPolicy::top_acceptance(int depth) const {
    double top = 0.0;
    for (int b = 0; b < kBuckets; ++b)
        top = std::max(top, acceptance((static_cast<float>(b) + 0.5f) / kBuckets, depth));
    return top;
}

double WindowPolicy::cost(int drafts) const {
    if (!timed_)
        return seed_[static_cast<size_t>(drafts)];
    return std::max(base_ + step_ * drafts, 1e-3);
}

double WindowPolicy::expected_per_ms(int drafts, bool extrapolate) const {
    double chance = 1.0, expected = 1.0;
    for (int i = 0; i < drafts; ++i) {
        chance *= static_cast<size_t>(i) < probabilities_.size()
                      ? acceptance(probabilities_[static_cast<size_t>(i)], i + 1)
                      : (extrapolate ? top_acceptance(i + 1) : 0.0);
        expected += chance;
    }
    return expected / cost(drafts);
}

bool WindowPolicy::more(int drafted, float p_last) {
    if (drafted <= 1)
        probabilities_.clear();
    probabilities_.resize(static_cast<size_t>(drafted) - 1);  // a repeated call replaces the draft
    probabilities_.push_back(p_last);
    if (drafted >= max_drafts_)
        return false;
    double best = 0.0, optimistic = 0.0;
    int best_d = 0;
    for (int d = 0; d <= drafted; ++d)
        if (const double v = expected_per_ms(d, false); v > best)
            best = v, best_d = d;
    if (tight_ && best_d < drafted)
        return false;
    for (int extra = 1; extra <= 2 && drafted + extra <= max_drafts_; ++extra)
        optimistic = std::max(optimistic, expected_per_ms(drafted + extra, true));
    return optimistic > best;
}

int WindowPolicy::width() {
    int best_d = 0;
    double best = 0.0;
    const int most = std::min(static_cast<int>(probabilities_.size()), max_drafts_);
    for (int d = 0; d <= most; ++d) {
        const double value = expected_per_ms(d, false);
        if (value > best) {
            best = value;
            best_d = d;
        }
    }
    // With no drafts verified nothing is learned, so a rate that fell too low would never recover.
    if (best_d == 0 && most >= 1 && idle_windows_ >= kProbeEvery)
        best_d = 1;
    verified_.assign(probabilities_.begin(), probabilities_.begin() + best_d);
    return best_d;
}

std::vector<float> WindowPolicy::chances(int drafts) {
    drafts = std::clamp(drafts, 0, static_cast<int>(probabilities_.size()));
    verified_.assign(probabilities_.begin(), probabilities_.begin() + drafts);
    std::vector<float> out;
    double chance = 1.0;
    for (int i = 0; i < drafts; ++i)
        out.push_back(static_cast<float>(chance *= acceptance(probabilities_[static_cast<size_t>(i)], i + 1)));
    return out;
}

// Weighted least squares over the scaled seed line and the recent windows; the step is kept from going negative
// (a wider window never costs less).
void WindowPolicy::fit_costs() {
    std::array<double, 5> s{};
    for (size_t i = 0; i < s.size(); ++i)
        s[i] = prior_[i] + recent_[i];
    const double den = s[0] * s[2] - s[1] * s[1];
    step_ = den > 1e-9 ? std::max(0.0, (s[0] * s[4] - s[1] * s[3]) / den) : 0.0;
    base_ = (s[3] - step_ * s[1]) / s[0];
}

void WindowPolicy::observe(int drafts, int accepted, double window_ms) {
    drafts = std::clamp(drafts, 0, max_drafts_);
    idle_windows_ = drafts == 0 ? idle_windows_ + 1 : 0;
    accepted = std::clamp(accepted, 0, drafts);
    // Draft j (0-based) was accepted for j < accepted, rejected for j == accepted, and untested after.
    const int tested = std::min(drafts, accepted + 1);
    for (int j = 0; j < tested && static_cast<size_t>(j) < verified_.size(); ++j) {
        const size_t c = static_cast<size_t>(depth_class(j + 1)),
                     b = static_cast<size_t>(bucket(verified_[static_cast<size_t>(j)]));
        trials_[c][b] += 1.0;
        accepted_[c][b] += j < accepted ? 1.0 : 0.0;
        if (trials_[c][b] > kMaxTrials) {
            trials_[c][b] *= 0.5;
            accepted_[c][b] *= 0.5;
        }
    }
    if (window_ms > 0.0 && std::isfinite(window_ms)) {
        const double d = drafts;
        if (!timed_) {  // the seed line (least squares over the seeds), scaled so it passes through this window
            double n = 0.0, sd = 0.0, sdd = 0.0, st = 0.0, sdt = 0.0;
            for (size_t k = 0; k < seed_.size(); ++k) {
                const double x = static_cast<double>(k);
                n += 1.0, sd += x, sdd += x * x, st += seed_[k], sdt += x * seed_[k];
            }
            const double den = n * sdd - sd * sd;
            const double step = den > 1e-9 ? (n * sdt - sd * st) / den : 0.0, base = (st - step * sd) / n;
            const double scale = window_ms / std::max(base + step * d, 1e-3);
            // two points of the scaled line, at no drafts and at max_drafts, half the prior weight each
            const double far = std::max(1, max_drafts_), w = kCostPrior / 2.0;
            const double t0 = scale * base, t1 = scale * (base + step * far);
            prior_ = {2.0 * w, w * far, w * far * far, w * (t0 + t1), w * far * t1};
            timed_ = true;
        }
        for (double& v : recent_)
            v *= 1.0 - kCostForget;
        recent_[0] += 1.0, recent_[1] += d, recent_[2] += d * d, recent_[3] += window_ms, recent_[4] += d * window_ms;
        fit_costs();
    }
    verified_.clear();
}

}  // namespace torch::model

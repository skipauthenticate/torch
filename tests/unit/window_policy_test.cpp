// Checks the window policy with synthetic acceptance and costs: wide windows for confident drafts, narrow ones for
// weak drafts or steeply rising costs, learning of the acceptance rates (per depth) and of the cost line, and
// determinism.
#include "model/window_policy.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

#include "check.h"
#include "core/error.h"

using namespace torch;
using model::WindowPolicy;

namespace {

bool throws(auto&& f) {
    try {
        f();
        return false;
    } catch (const Error&) {
        return true;
    }
}

// Seed costs of a window of d drafts: base + step * d milliseconds.
std::vector<double> linear_costs(int max_drafts, double base, double step) {
    std::vector<double> c;
    for (int d = 0; d <= max_drafts; ++d)
        c.push_back(base + step * d);
    return c;
}

// Drafts every draft with probability p while the policy asks for more, and returns the width it chooses.
int width_for(WindowPolicy& policy, float p, int max_drafts) {
    int drafted = 0;
    while (drafted < max_drafts) {
        ++drafted;
        if (!policy.more(drafted, p))
            break;
    }
    return policy.width();
}

void check_validation() {
    CHECK(throws([] { WindowPolicy(16, linear_costs(16, 30, 5)); }));  // more than 15 drafts
    CHECK(!throws([] { WindowPolicy(15, linear_costs(15, 30, 5)); }));
    CHECK(throws([] { WindowPolicy(3, linear_costs(2, 30, 5)); }));  // too few seed costs
    CHECK(throws([] { WindowPolicy(3, {30, 35, 0, 45}); }));         // a cost that is not positive
    CHECK(!throws([] { WindowPolicy(0, {30}); }));
    WindowPolicy none(0, {30});
    CHECK(!none.more(1, 0.99f) && none.width() == 0);
}

void check_shapes() {
    // confident drafts at a modest cost per column: the widest window
    WindowPolicy confident(7, linear_costs(7, 37, 7.5));
    CHECK(width_for(confident, 0.995f, 7) == 7);
    // weak drafts: at most one
    WindowPolicy weak(7, linear_costs(7, 37, 7.5));
    CHECK(width_for(weak, 0.1f, 7) <= 1);
    // steeply rising costs: no drafts even when they are confident
    std::vector<double> steep;
    for (int d = 0; d <= 7; ++d)
        steep.push_back(10 * std::pow(3.0, d));
    WindowPolicy expensive(7, steep);
    CHECK(width_for(expensive, 0.995f, 7) == 0);
    // free columns: width follows acceptance only, so even mediocre drafts go to the maximum
    WindowPolicy cheap(7, linear_costs(7, 37, 0.01));
    CHECK(width_for(cheap, 0.5f, 7) == 7);
    // a confident run followed by a weak draft: the window stops at the weak one
    WindowPolicy mixed(7, linear_costs(7, 37, 7.5));
    int drafted = 0;
    bool keep_going = true;
    for (float p : {0.995f, 0.995f, 0.995f, 0.05f}) {
        ++drafted;
        keep_going = mixed.more(drafted, p);
    }
    CHECK(mixed.width() == 3);
    (void)keep_going;
    // tight: drafting stops at the weak draft that width() leaves out, and goes on while every draft is kept
    WindowPolicy tight(7, linear_costs(7, 37, 7.5), true);
    CHECK(tight.more(1, 0.995f) && tight.more(2, 0.995f) && tight.more(3, 0.995f) && !tight.more(4, 0.05f));
    CHECK(tight.width() == 3);
}

void check_learning() {
    // drafts of probability 0.95 that the target always rejects: the rate falls, windows narrow to nothing
    WindowPolicy rejected(7, linear_costs(7, 37, 7.5));
    const double before = rejected.acceptance(0.95f);
    int first_width = -1;
    for (int w = 0; w < 300; ++w) {
        const int width = width_for(rejected, 0.95f, 7);
        if (first_width < 0)
            first_width = width;
        rejected.observe(width, 0, 37 + 7.5 * width);
    }
    CHECK(first_width >= 6);
    CHECK(before > 0.9);
    CHECK(rejected.acceptance(0.95f) < 0.25);
    CHECK(width_for(rejected, 0.95f, 7) <= 1);  // 0, or the one draft verified now and then so it keeps learning
    // drafts of probability 0.2 that the target always accepts: the rate rises and windows widen
    WindowPolicy accepted(7, linear_costs(7, 37, 7.5));
    const int narrow = width_for(accepted, 0.2f, 7);
    for (int w = 0; w < 300; ++w) {
        const int width = width_for(accepted, 0.2f, 7);
        accepted.observe(width, width, 37 + 7.5 * width);
    }
    CHECK(accepted.acceptance(0.2f) > 0.9);
    CHECK(width_for(accepted, 0.2f, 7) > narrow);
    // only the tested drafts teach: a window that rejected its first draft says nothing about the second
    WindowPolicy tested(7, linear_costs(7, 37, 7.5));
    width_for(tested, 0.99f, 7);
    const double second = tested.acceptance(0.99f);
    tested.observe(7, 0, 90);  // one rejected draft, six untested ones in the same bucket
    const double after = tested.acceptance(0.99f);
    CHECK(after < second);
    CHECK(std::fabs(after - second * 20.0 / 21.0) < 1e-12);  // exactly one more trial, no success
}

void check_next_window_overlap() {
    // observe() after the next window's drafting began still learns from the window it describes
    WindowPolicy policy(7, linear_costs(7, 37, 7.5));
    policy.more(1, 0.99f);
    policy.more(2, 0.99f);
    const int width = policy.width();
    CHECK(width >= 1);
    policy.more(1, 0.05f);  // the next window's first draft
    const double low_before = policy.acceptance(0.05f), high_before = policy.acceptance(0.99f);
    policy.observe(width, 0, 80.0);  // rejected: a failure for the 0.99 bucket, nothing for the 0.05 bucket
    CHECK(policy.acceptance(0.05f) == low_before);
    CHECK(policy.acceptance(0.99f) < high_before);
}

void check_costs() {
    // before any window: the seed costs as given
    WindowPolicy policy(7, linear_costs(7, 50, 16));
    CHECK(policy.cost(3) == 50 + 16 * 3);
    // windows that cost 30 + 6 d ms, observed at widths 1 and 3 only: every width follows that line, also width 7
    for (int i = 0; i < 200; ++i) {
        const int d = i % 2 ? 1 : 3;
        width_for(policy, 0.9f, 7);
        policy.observe(d, d, 30 + 6.0 * d);
    }
    CHECK(std::fabs(policy.cost(1) - 36) < 1.0 && std::fabs(policy.cost(3) - 48) < 1.0);
    CHECK(std::fabs(policy.cost(7) - 72) < 3.0);  // the seed line (50 + 16 d, 162 at 7) keeps half a window's weight
    const double before = policy.cost(5);
    policy.observe(3, 3, -5.0);  // a nonsense time changes nothing
    CHECK(policy.cost(5) == before);
    // one width only: it costs what was observed, and the slope comes from the seed line scaled to it
    WindowPolicy single(7, linear_costs(7, 50, 16));
    for (int i = 0; i < 50; ++i) {
        width_for(single, 0.9f, 7);
        single.observe(2, 2, 41.0);
    }
    CHECK(std::fabs(single.cost(2) - 41) < 0.5);
    CHECK(std::fabs(single.cost(5) - 41 * (50 + 16 * 5) / (50 + 16 * 2.0)) < 0.5);
}

void check_depths() {
    // confident drafts (0.95) whose first two are always accepted and the rest always rejected: the rates split by
    // depth and windows settle at two drafts (one rate for every depth would keep paying for a third); the third
    // depth's rate stops falling once windows no longer test it
    WindowPolicy policy(7, linear_costs(7, 37, 7.5));
    for (int w = 0; w < 300; ++w) {
        const int width = width_for(policy, 0.95f, 7);
        policy.observe(width, std::min(width, 2), 37 + 7.5 * width);
    }
    CHECK(policy.acceptance(0.95f, 1) > 0.9 && policy.acceptance(0.95f, 2) > 0.9);
    CHECK(policy.acceptance(0.95f, 3) < 0.5 && policy.acceptance(0.95f, 7) == policy.acceptance(0.95f, 3));
    CHECK(policy.acceptance(0.95f) == policy.acceptance(0.95f, 1));
    CHECK(width_for(policy, 0.95f, 7) == 2);
    // a deeper depth follows a shallower one it has not been tested against: first drafts of probability 0.2 that are
    // always accepted (windows of one) lift the second draft's rate as well
    WindowPolicy shallow(7, linear_costs(7, 37, 7.5));
    const double second_before = shallow.acceptance(0.2f, 2);
    for (int w = 0; w < 50; ++w) {
        shallow.more(1, 0.2f);
        shallow.width();
        shallow.observe(1, 1, 44.5);
    }
    CHECK(shallow.acceptance(0.2f, 2) > second_before + 0.3);
}

void check_deterministic() {
    WindowPolicy a(5, linear_costs(5, 40, 6)), b(5, linear_costs(5, 40, 6));
    bool same = true;
    for (int w = 0; w < 200; ++w) {
        const float p = 0.05f + 0.9f * static_cast<float>((w * 37) % 100) / 100.0f;
        const int wa = width_for(a, p, 5), wb = width_for(b, p, 5);
        same = same && wa == wb;
        const int accepted = (w * 7) % (wa + 1);
        a.observe(wa, accepted, 40 + 6.0 * wa + (w % 5));
        b.observe(wb, accepted, 40 + 6.0 * wb + (w % 5));
    }
    CHECK(same);
}

}  // namespace

int main() {
    const std::vector<int32_t> same = {1, 2, 3, 4, 5,  6,  7, 8, 31, 32, 1, 2, 3, 4,
                                       5, 6, 7, 8, 31, 32, 1, 2, 3,  4,  5, 6, 7, 8};
    const auto next = model::matching_continuation(same, 2);
    CHECK(next.size() == 2 && next[0] == 31 && next[1] == 32);
    auto ambiguous = same;
    ambiguous[9] = 33;
    CHECK(model::matching_continuation(ambiguous, 2).empty());
    CHECK(model::matching_continuation(std::span(same).first(8), 2).empty());
    CHECK(model::matching_continuation(same, 0).empty());
    std::vector<int32_t> passage(180);
    std::iota(passage.begin(), passage.end(), 100);
    auto reply = passage;
    reply.insert(reply.end(), passage.begin(), passage.begin() + 36);
    CHECK(model::matching_continuation(reply, 128, 36).size() == 128);
    const auto tail = model::matching_reply_tail(reply, 144, 36);
    CHECK(tail.size() == 144 && tail.front() == passage[36] && tail.back() == passage.back());
    CHECK(model::matching_reply_tail(reply, 145, 36).empty());  // would copy output as well as prompt
    CHECK(model::matching_reply_tail(reply, 128, 0).empty());
    CHECK(model::matching_reply_tail(reply, 128, reply.size() + 1).empty());
    CHECK(model::matching_reply_tail(ambiguous, 2, 8).empty());
    reply[passage.size() + 15] = -1;  // an edit after copying the first 15 tokens
    CHECK(model::matching_continuation(reply, 128).size() == 128);
    CHECK(model::matching_continuation(reply, 128, 36).empty());
    std::fill_n(reply.begin() + static_cast<std::ptrdiff_t>(passage.size()), 16, -1);  // a different introduction
    CHECK(model::matching_continuation(reply, 128, 36).size() == 128);
    CHECK(model::matching_reply_tail(reply, 128, 36).empty());  // the introduction differs
    check_validation();
    check_shapes();
    check_learning();
    check_next_window_overlap();
    check_costs();
    check_depths();
    check_deterministic();
    return test::test_exit_code();
}

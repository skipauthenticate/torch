// Parity of the GPU argmax with a scalar scan: random logits, ties (the lowest index must win), the largest value at
// the first and the last index, and a NaN that must never win. And argmax_prob against a double softmax, and disallow:
// a mask's clear bits become -infinity, its set bits keep their logits' bits. And logprobs against a double
// log-softmax: the token's, and the top k in order (ties to the lower index) over the first n of longer columns.
#include "kernels/sampling/argmax.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "../unit/check.h"
#include "device.h"

using namespace torch;
using kernels::ArgmaxResult;
using test::DeviceBuffer;

namespace {

int want(const std::vector<float>& x) {
    int best = 0;
    for (int i = 1; i < static_cast<int>(x.size()); ++i)
        if (x[i] > x[best])
            best = i;
    return best;
}

int got(const std::vector<float>& x) {
    DeviceBuffer<float> dx(x);
    DeviceBuffer<ArgmaxResult> scratch(kernels::kArgmaxBlocks), out(1);
    kernels::argmax(dx.get(), static_cast<int>(x.size()), scratch.get(), out.get(), nullptr);
    return out.download()[0].index;
}

// The softmax probability of the largest logit, against the double reference.
void check_prob(const std::vector<float>& x) {
    DeviceBuffer<float> dx(x), prob(1);
    DeviceBuffer<ArgmaxResult> scratch(kernels::kArgmaxBlocks), best(1);
    kernels::argmax(dx.get(), static_cast<int>(x.size()), scratch.get(), best.get(), nullptr);
    kernels::argmax_prob(dx.get(), static_cast<int>(x.size()), best.get(), prob.get(), nullptr);
    double sum = 0;
    for (float v : x)
        sum += std::exp(static_cast<double>(v) - x[static_cast<size_t>(want(x))]);
    CHECK(std::fabs(prob.download()[0] / (1.0 / sum) - 1.0) < 1e-5);
}

// disallow with a mask allowing every `every`-th token (all of them at 1): the masked logits and their argmax.
void check_disallow(const std::vector<float>& x, int every) {
    const size_t n = x.size();
    std::vector<uint32_t> mask((n + 31) / 32, 0);
    std::vector<float> want_x(x);
    for (size_t i = 0; i < n; ++i) {
        if (i % static_cast<size_t>(every) == 0)
            mask[i / 32] |= 1u << (i % 32);
        else
            want_x[i] = -INFINITY;
    }
    DeviceBuffer<float> dx(x);
    DeviceBuffer<uint32_t> dmask(mask);
    DeviceBuffer<ArgmaxResult> scratch(kernels::kArgmaxBlocks), out(1);
    kernels::disallow(dx.get(), static_cast<int>(n), dmask.get(), nullptr);
    kernels::argmax(dx.get(), static_cast<int>(n), scratch.get(), out.get(), nullptr);
    const std::vector<float> got_x = dx.download();
    CHECK(std::memcmp(got_x.data(), want_x.data(), n * sizeof(float)) == 0);
    CHECK(out.download()[0].index == want(want_x));
}

// logprobs over `columns` columns of `stride` floats, the first n of each, with tokens and the top k.
void check_logprobs(const std::vector<float>& x, int n, int stride, int columns, int k) {
    std::vector<int32_t> tokens(static_cast<size_t>(columns));
    for (int c = 0; c < columns; ++c)
        tokens[static_cast<size_t>(c)] = c == 1 ? -1 : (c * 7919) % n;
    DeviceBuffer<float> dx(x);
    DeviceBuffer<int32_t> dt(tokens);
    DeviceBuffer<kernels::LogprobResult> out(static_cast<size_t>(columns));
    kernels::logprobs(dx.get(), n, stride, columns, dt.get(), k, out.get(), nullptr);
    const std::vector<kernels::LogprobResult> got = out.download();
    for (int c = 0; c < columns; ++c) {
        const float* col = x.data() + static_cast<size_t>(c) * static_cast<size_t>(stride);
        double peak = -INFINITY, sum = 0;
        for (int i = 0; i < n; ++i)
            peak = std::max(peak, static_cast<double>(col[i]));
        for (int i = 0; i < n; ++i)
            sum += std::exp(col[i] - peak);
        const double lse = peak + std::log(sum);
        const kernels::LogprobResult& g = got[static_cast<size_t>(c)];
        CHECK(std::fabs(g.lse - lse) < 1e-4);
        const int32_t t = tokens[static_cast<size_t>(c)];
        CHECK(t < 0 ? std::isnan(g.token) : std::fabs(g.token - (col[t] - lse)) < 1e-4);
        std::vector<int> order(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i)
            order[static_cast<size_t>(i)] = i;
        std::partial_sort(order.begin(), order.begin() + k, order.end(),
                          [&](int a, int b) { return col[a] > col[b] || (col[a] == col[b] && a < b); });
        for (int j = 0; j < k; ++j) {
            CHECK(g.top[j].index == order[static_cast<size_t>(j)]);
            CHECK(std::fabs(g.top[j].value - (col[order[static_cast<size_t>(j)]] - lse)) < 1e-4);
        }
    }
}

}  // namespace

int main() {
    try {
        const int n = 248320;
        std::vector<float> x = test::random_floats(n, -20, 20, 1);
        CHECK(got(x) == want(x));
        x[100] = x[200000] = 50.0f;  // a tie: the lower index wins
        CHECK(got(x) == 100);
        x[0] = 60.0f;
        CHECK(got(x) == 0);
        x[n - 1] = 70.0f;
        CHECK(got(x) == n - 1);
        x[n - 1] = NAN;  // a NaN never wins
        CHECK(got(x) == 0);
        std::vector<float> same(n, 1.0f);  // every logit equal: index 0
        CHECK(got(same) == 0);
        check_prob(test::random_floats(n, -20, 20, 2));  // a flat-ish distribution
        check_prob(test::random_floats(40960, -5, 5, 3));
        std::vector<float> peaked = test::random_floats(n, -20, 0, 4);
        peaked[1234] = 30.0f;  // probability ~1
        check_prob(peaked);
        check_disallow(test::random_floats(n, -20, 20, 5), 1);      // all allowed: the logits keep every bit
        check_disallow(test::random_floats(n, -20, 20, 6), 97);     // a few allowed: the best of them
        check_disallow(test::random_floats(n - 4, -20, 20, 7), 3);  // a vocabulary that is not a multiple of 32
        std::vector<float> columns = test::random_floats(3 * static_cast<size_t>(n), -20, 20, 8);
        columns[17] = columns[90000] = columns[n - 1] = 25.0f;  // ties in the top: the lower index first
        check_logprobs(columns, n, n, 3, kernels::kMaxLogprobTop);
        check_logprobs(columns, n - 64, n, 2, 1);  // the used vocabulary of longer columns
        check_logprobs(test::random_floats(40960, -5, 5, 9), 40960, 40960, 1, 0);
        std::printf("argmax: random, ties, ends and NaN, argmax_prob, disallow and logprobs %s\n",
                    test::failures == 0 ? "ok" : "FAIL");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "argmax_test: %s\n", e.what());
        return 1;
    }
    return test::test_exit_code();
}

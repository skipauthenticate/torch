// Parity of the per-layer embedding kernels (src/kernels/ple) with a scalar double reference: ple_gate (including the
// sign(0) and floor cases), ple_gated_value, and ple_conv over 12 consecutive positions so the 9-row history ring
// wraps and the first positions read zero taps.
#include "kernels/ple/ple.h"

#include <algorithm>
#include <array>
#include <deque>
#include <string>

#include "../unit/check.h"
#include "device.h"
#include "reference.h"

using namespace torch;
using test::DeviceBuffer;

namespace {

constexpr int kN = 2560, kHc = 4;
constexpr double kTolerance = 1e-5;

void check_gate() {
    std::vector<float> key = test::random_floats(static_cast<size_t>(kHc) * kN, -1, 1, 1);
    const std::vector<float> query = test::random_floats(static_cast<size_t>(kHc) * kN, -1, 1, 2);
    std::fill_n(key.begin() + 2 * kN, kN, 0.0f);  // stream 2: v = 0 exactly, so sign(0) = 0 and the gate is 0.5
    std::fill_n(key.begin() + 3 * kN, kN, 1e-9f);
    // stream 3: |v| ~ 1e-9 < 1e-6, so the floor makes the magnitude sqrt(1e-6) = 1e-3
    std::vector<double> want(kHc), mag(kHc);
    for (int s = 0; s < kHc; ++s) {
        double dot = 0;
        for (int i = 0; i < kN; ++i)
            dot += double{key[s * kN + i]} * query[s * kN + i];
        const double v = dot / std::sqrt(double{kN});
        const double sign = v > 0 ? 1.0 : (v < 0 ? -1.0 : 0.0);
        want[s] = test::sigmoid(sign * std::sqrt(std::max(std::fabs(v), 1e-6)));
        mag[s] = want[s];
    }
    DeviceBuffer<float> dkey(key), dquery(query), dgate(kHc);
    kernels::ple_gate(dkey.get(), dquery.get(), dgate.get(), kN, kHc, nullptr);
    // sqrt amplifies the error of v near zero, so the tolerance is looser than for a plain product
    CHECK(test::report("ple_gate", test::worst_relative(dgate.download(), want, mag), 2e-5));
}

void check_gated_value() {
    const std::vector<float> value = test::random_floats(kN, -2, 2, 3), gate = test::random_floats(kHc, 0, 1, 4);
    std::vector<double> want(static_cast<size_t>(kHc) * kN), mag(want.size());
    for (int s = 0; s < kHc; ++s)
        for (int e = 0; e < kN; ++e) {
            want[s * kN + e] = value[e] * gate[s];  // one float product: exact
            mag[s * kN + e] = std::fabs(want[s * kN + e]) + 1e-30;
        }
    DeviceBuffer<float> dvalue(value), dgate(gate), dgated(want.size());
    kernels::ple_gated_value(dvalue.get(), dgate.get(), dgated.get(), kN, kHc, nullptr);
    CHECK(test::report("ple_gated_value (single product)", test::worst_relative(dgated.download(), want, mag), 0));
}

// Several columns in one launch (a window or a prefill chunk) are bitwise one launch a column.
void check_columns() {
    constexpr int kCols = 5;
    const size_t hcn = static_cast<size_t>(kHc) * kN;
    const std::vector<float> key = test::random_floats(kCols * hcn, -1, 1, 7),
                             query = test::random_floats(kCols * hcn, -1, 1, 8),
                             value = test::random_floats(kCols * static_cast<size_t>(kN), -2, 2, 9);
    DeviceBuffer<float> dkey(key), dquery(query), dvalue(value), gate_all(kCols * kHc), gated_all(kCols * hcn),
        gate_one(kCols * kHc), gated_one(kCols * hcn);
    kernels::ple_gate(dkey.get(), dquery.get(), gate_all.get(), kN, kHc, nullptr, kCols);
    kernels::ple_gated_value(dvalue.get(), gate_all.get(), gated_all.get(), kN, kHc, nullptr, kCols);
    for (int t = 0; t < kCols; ++t) {
        kernels::ple_gate(dkey.get() + t * hcn, dquery.get() + t * hcn, gate_one.get() + t * kHc, kN, kHc, nullptr);
        kernels::ple_gated_value(dvalue.get() + t * kN, gate_one.get() + t * kHc, gated_one.get() + t * hcn, kN, kHc,
                                 nullptr);
    }
    const bool ok = gate_all.download() == gate_one.download() && gated_all.download() == gated_one.download();
    CHECK(ok);
    std::printf("%-40s %s\n", "ple_gate, ple_gated_value: 5 columns bitwise", ok ? "ok" : "FAIL");
}

void check_conv() {
    const int channels = kHc * kN, steps = 12, ring = 9;
    const std::vector<float> w = test::random_floats(static_cast<size_t>(4) * channels, -1, 1, 5);
    std::vector<float> res = test::random_floats(channels, -1, 1, 6);
    std::vector<double> res_want(res.begin(), res.end());
    std::vector<std::vector<float>> xs;  // x of every position so far, for the reference taps
    DeviceBuffer<float> dres(res), dgated(channels), dx(channels), dhist(static_cast<size_t>(ring) * channels), dw(w);
    dhist.upload(
        std::vector<float>(static_cast<size_t>(ring) * channels, 7.0f));  // stale values: the kernel must not read them
    DeviceBuffer<int32_t> dpos(1);
    double worst = 0;
    for (int pos = 0; pos < steps; ++pos) {
        xs.push_back(test::random_floats(channels, -2, 2, 50 + pos));
        const std::vector<float> gated = test::random_floats(channels, -1, 1, 80 + pos);
        dgated.upload(gated);
        dx.upload(xs[pos]);
        dpos.upload({pos});
        kernels::ple_conv(dres.get(), dgated.get(), dx.get(), dhist.get(), dw.get(), channels, dpos.get(), nullptr);
        std::vector<double> mag(channels);
        for (int c = 0; c < channels; ++c) {
            const auto back = [&](int b) { return pos - b < 0 ? 0.0 : double{xs[pos - b][c]}; };
            const double taps[4] = {back(9), back(6), back(3), xs[pos][c]};
            double pre = 0, abs_sum = 0;
            for (int j = 0; j < 4; ++j) {
                pre += w[4 * c + j] * taps[j];
                abs_sum += std::fabs(w[4 * c + j] * taps[j]);
            }
            const double add = gated[c] + test::silu(pre);
            res_want[c] += add;
            mag[c] = std::fabs(res_want[c]) + std::fabs(gated[c]) + abs_sum + 1e-30;
        }
        worst = std::max(worst, test::worst_relative(dres.download(), res_want, mag));
    }
    CHECK(test::report("ple_conv 10240 channels, positions 0-11", worst, kTolerance));
}

// Windows that accept only some of their columns, one after another, against one-token ple_conv over the accepted
// tokens: the rejected columns' x (junk here) must never reach a later window's taps, including tap 9, whose ring row
// is the one a rejected column would have overwritten. Each window's accepted columns are compared bit for bit.
void check_windows() {
    const int channels = kHc * kN, ring = 9;
    // (columns run, columns accepted) per window, positions following on from each other; 8 columns wrap the ring
    const std::vector<std::pair<int, int>> plan{{8, 2}, {8, 3}, {4, 4}, {8, 8}, {8, 1}, {3, 3}, {8, 5}, {2, 1}, {8, 8}};
    int total = 0;
    for (auto [run, accepted] : plan)
        total += accepted;
    const std::vector<float> w = test::random_floats(static_cast<size_t>(4) * channels, -1, 1, 15);
    std::vector<std::vector<float>> xs, gateds, ress;  // the true token at each position
    for (int p = 0; p < total; ++p) {
        xs.push_back(test::random_floats(channels, -2, 2, 200 + p));
        gateds.push_back(test::random_floats(channels, -1, 1, 300 + p));
        ress.push_back(test::random_floats(channels, -1, 1, 400 + p));
    }
    // one token at a time
    DeviceBuffer<float> dw(w), hist_ref(static_cast<size_t>(ring) * channels), res_ref(channels), gated_ref(channels),
        x_ref(channels);
    DeviceBuffer<int32_t> pos_ref(1);
    std::vector<std::vector<float>> want;
    for (int p = 0; p < total; ++p) {
        res_ref.upload(ress[p]);
        gated_ref.upload(gateds[p]);
        x_ref.upload(xs[p]);
        pos_ref.upload({p});
        kernels::ple_conv(res_ref.get(), gated_ref.get(), x_ref.get(), hist_ref.get(), dw.get(), channels,
                          pos_ref.get(), nullptr);
        want.push_back(res_ref.download());
    }
    // windows
    DeviceBuffer<float> hist(std::vector<float>(static_cast<size_t>(ring) * channels, 7.0f));  // stale: never read
    DeviceBuffer<int32_t> pos(1);
    int p = 0;
    bool same = true;
    for (auto [run, accepted] : plan) {
        std::vector<float> x, gated, res;
        for (int t = 0; t < run; ++t) {
            const bool real = t < accepted;
            const std::vector<float> junk = test::random_floats(channels, -2, 2, 900 + 20 * p + t);
            const std::vector<float>& xt = real ? xs[p + t] : junk;
            x.insert(x.end(), xt.begin(), xt.end());
            const std::vector<float>& gt = real ? gateds[p + t] : junk;
            gated.insert(gated.end(), gt.begin(), gt.end());
            const std::vector<float>& rt = real ? ress[p + t] : junk;
            res.insert(res.end(), rt.begin(), rt.end());
        }
        DeviceBuffer<float> dx(x), dgated(gated), dres(res);
        pos.upload({p});
        kernels::ple_conv_window(dres.get(), dgated.get(), dx.get(), hist.get(), dw.get(), channels, pos.get(), run,
                                 nullptr);
        const std::vector<float> got = dres.download();
        for (int t = 0; t < accepted; ++t)
            same = same && std::equal(got.begin() + static_cast<size_t>(t) * channels,
                                      got.begin() + static_cast<size_t>(t + 1) * channels, want[p + t].begin());
        if (p % 2 == 0)
            kernels::ple_commit(hist.get(), dx.get(), channels, pos.get(), accepted, nullptr);
        else {  // the count in device memory
            DeviceBuffer<int32_t> count(std::vector<int32_t>{accepted});
            kernels::ple_commit(hist.get(), dx.get(), channels, pos.get(), count.get(), nullptr);
        }
        p += accepted;
    }
    CHECK(same);
    std::printf("%-40s %s\n", "ple_conv windows with rejections", same ? "ok" : "FAIL");
}

// Sequences in one window (batching), as Model runs a window of several slots: segment i is sequence i's `width`
// columns at positions p_i.., from column first_i of the window's buffers, with its own ring; then each keeps
// `accepted` columns (ple_commit of its columns). Outputs and rings must be bitwise each sequence's window run alone.
void check_segments(const std::vector<std::array<int, 3>>& layout, uint32_t seed) {  // position, width, accepted
    const int channels = kHc * kN, ring = 9;
    const size_t cs = static_cast<size_t>(channels);
    size_t total = 0;
    std::vector<int32_t> pos;  // every column's position, as the window's array holds them
    for (const auto& [p, width, accepted] : layout)
        for (int t = 0; t < width; ++t, ++total)
            pos.push_back(p + t);
    const std::vector<float> w = test::random_floats(4 * cs, -1, 1, seed),
                             x = test::random_floats(cs * total, -2, 2, seed + 1),
                             gated = test::random_floats(cs * total, -1, 1, seed + 2),
                             res = test::random_floats(cs * total, -1, 1, seed + 3);
    DeviceBuffer<float> dw(w), dx(x), dgated(gated), dres(res);
    DeviceBuffer<int32_t> dpos(pos);
    std::deque<DeviceBuffer<float>> hist;
    std::vector<std::vector<float>> hist0;
    size_t first = 0;
    for (size_t i = 0; i < layout.size(); ++i) {
        const int width = layout[i][1];
        hist0.push_back(
            test::random_floats(static_cast<size_t>(ring) * cs, -1, 1, seed + 10 + static_cast<uint32_t>(i)));
        hist.emplace_back(hist0[i]);
        kernels::ple_conv_window(dres.get() + first * cs, dgated.get() + first * cs, dx.get() + first * cs,
                                 hist[i].get(), dw.get(), channels, dpos.get() + first, width, nullptr);
        first += static_cast<size_t>(width);
    }
    const std::vector<float> res_got = dres.download();
    first = 0;
    for (size_t i = 0; i < layout.size(); ++i) {  // the commits, one sequence after another
        kernels::ple_commit(hist[i].get(), dx.get() + first * cs, channels, dpos.get() + first, layout[i][2], nullptr);
        first += static_cast<size_t>(layout[i][1]);
    }
    bool ok = true;
    first = 0;
    for (size_t i = 0; i < layout.size(); ++i) {  // each sequence alone
        const auto [p, width, accepted] = layout[i];
        const auto slice = [&](const std::vector<float>& v) {
            return std::vector<float>(
                v.begin() + static_cast<std::ptrdiff_t>(first * cs),
                v.begin() + static_cast<std::ptrdiff_t>((first + static_cast<size_t>(width)) * cs));
        };
        DeviceBuffer<float> h(hist0[i]), x1(slice(x)), g1(slice(gated)), r1(slice(res));
        DeviceBuffer<int32_t> p1(std::vector<int32_t>{p});
        kernels::ple_conv_window(r1.get(), g1.get(), x1.get(), h.get(), dw.get(), channels, p1.get(), width, nullptr);
        kernels::ple_commit(h.get(), x1.get(), channels, p1.get(), accepted, nullptr);
        ok = ok && r1.download() == slice(res_got) && h.download() == hist[i].download();
        first += static_cast<size_t>(width);
    }
    CHECK(ok);
    if (!ok) {
        std::string name = "segments";
        for (const auto& [p, width, accepted] : layout)
            name += " " + std::to_string(p) + ":" + std::to_string(width) + "/" + std::to_string(accepted);
        std::printf("%-40s FAIL\n", name.c_str());
    }
}

}  // namespace

int main() {
    try {
        check_gate();
        check_gated_value();
        check_columns();
        check_conv();
        check_windows();
        // windows of sequences: every width and cut of two (one near the start, one past a ring's wrap), and some of
        // three and four
        uint32_t seed = 5000;
        for (int a = 1; a < 8; ++a)
            for (int b = 1; a + b <= 8; ++b)
                for (int ka = 1; ka <= a; ++ka)
                    for (int kb = 1; kb <= b; ++kb)
                        check_segments({{3, a, ka}, {20, b, kb}}, seed += 31);
        for (const auto& layout :
             std::vector<std::vector<std::array<int, 3>>>{{{0, 1, 1}, {9, 1, 1}, {100, 1, 1}},
                                                          {{7, 1, 1}, {0, 1, 1}, {8, 1, 1}, {1, 1, 1}},
                                                          {{5, 2, 1}, {17, 3, 3}, {0, 3, 2}},
                                                          {{2, 1, 1}, {40, 4, 2}, {9, 1, 1}, {3, 2, 2}}})
            check_segments(layout, seed += 31);
        std::printf("%-40s %s\n", "windows of 2 to 4 sequences bitwise", test::failures == 0 ? "ok" : "FAIL");
        TORCH_CUDA_CHECK(cudaDeviceSynchronize());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ple_test: %s\n", e.what());
        return 1;
    }
    return test::test_exit_code();
}

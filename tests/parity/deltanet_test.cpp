// Parity of the Gated DeltaNet kernels (src/kernels/deltanet) with a scalar double reference: conv_silu_l2 and gdn_step
// (with its gates) over consecutive tokens, so state carries over.
#include "kernels/deltanet/deltanet.h"

#include <algorithm>
#include <cstring>
#include <deque>
#include <string>

#include "../unit/check.h"
#include "device.h"
#include "reference.h"

using namespace torch;
using test::DeviceBuffer;

namespace {

// Each output is a sum of up to 128 (or 4) products rounded in float, then one expf: a few 1e-7 of the sum of the
// absolute terms; 1e-5 leaves room for the state error that carries over several tokens.
constexpr double kTolerance = 1e-5;

void check_conv(int tokens) {
    const int normed = 16 * 128 * 2, channels = normed + 48 * 128;  // q, k and v of the model
    constexpr float kEps = 1e-6f;
    std::vector<float> state = test::random_floats(static_cast<size_t>(3) * channels, -1, 1, 1);
    const std::vector<float> w = test::random_floats(static_cast<size_t>(4) * channels, -1, 1, 2);
    DeviceBuffer<float> dstate(state), dw(w), dx(channels), dout(channels);
    std::vector<double> state_want(state.begin(), state.end());
    double worst = 0;
    for (int t = 0; t < tokens; ++t) {
        const std::vector<float> x = test::random_floats(channels, -2, 2, 10 + t);
        dx.upload(x);
        kernels::conv_silu_l2(dstate.get(), dx.get(), dw.get(), dout.get(), channels, normed, kEps, nullptr);
        std::vector<double> want(channels), mag(channels);
        for (int c = 0; c < channels; ++c) {
            const double taps[4] = {state_want[c], state_want[channels + c], state_want[2 * channels + c], x[c]};
            double pre = 0, abs_sum = 0;
            for (int j = 0; j < 4; ++j) {
                pre += w[4 * c + j] * taps[j];
                abs_sum += std::fabs(w[4 * c + j] * taps[j]);
            }
            want[c] = test::silu(pre);
            mag[c] = abs_sum + 1e-30;  // |silu'| <= 1.1: the error of pre bounds the error of out
            state_want[c] = taps[1];
            state_want[channels + c] = taps[2];
            state_want[2 * channels + c] = taps[3];
        }
        // q and k: each head of 128 divided by its L2 norm; an input's error carries over scaled by 1 / norm, and the
        // norm's own rounding is relative to the output.
        for (int head = 0; head < normed / 128; ++head) {
            double sum = 0;
            for (int i = 0; i < 128; ++i)
                sum += want[head * 128 + i] * want[head * 128 + i];
            const double norm = std::sqrt(sum + kEps);
            for (int i = 0; i < 128; ++i) {
                const int c = head * 128 + i;
                want[c] /= norm;
                mag[c] = mag[c] / norm + std::fabs(want[c]) + 1e-30;
            }
        }
        worst = std::max(worst, test::worst_relative(dout.download(), want, mag));
    }
    CHECK(test::report("conv_silu_l2 10240 channels, 6 tokens", worst, kTolerance));
    const std::vector<float> got = dstate.download();
    bool same = true;
    for (size_t i = 0; i < got.size(); ++i)
        same = same && got[i] == static_cast<float>(state_want[i]);
    CHECK(same);
    std::printf("%-40s %s\n", "  conv state shifted exactly", same ? "ok" : "FAIL");
}

void check_step(int tokens) {
    constexpr int kD = 128, kKeyHeads = 16, kValueHeads = 48;
    const float scale = 1.0f / std::sqrt(static_cast<float>(kD));
    std::vector<float> state = test::random_floats(static_cast<size_t>(kValueHeads) * kD * kD, -0.5f, 0.5f, 7);
    std::vector<double> want_state(state.begin(), state.end());
    DeviceBuffer<float> dstate(state), dq(static_cast<size_t>(kKeyHeads) * kD), dk(static_cast<size_t>(kKeyHeads) * kD),
        dv(static_cast<size_t>(kValueHeads) * kD), dalpha(kValueHeads), dbeta(kValueHeads), ddt(kValueHeads),
        da(kValueHeads), dout(static_cast<size_t>(kValueHeads) * kD);
    const std::vector<float> dt = test::random_floats(kValueHeads, -1, 0, 5),
                             a = test::random_floats(kValueHeads, -1, -0.1f, 6);
    ddt.upload(dt);
    da.upload(a);
    double worst_gates = 0;
    double worst = 0;
    for (int t = 0; t < tokens; ++t) {
        const uint32_t seed = 100 + 10 * t;
        const std::vector<float> q = test::random_floats(static_cast<size_t>(kKeyHeads) * kD, -0.1f, 0.1f, seed);
        const std::vector<float> k = test::random_floats(static_cast<size_t>(kKeyHeads) * kD, -0.1f, 0.1f, seed + 1);
        const std::vector<float> v = test::random_floats(static_cast<size_t>(kValueHeads) * kD, -1, 1, seed + 2);
        // Raw gates: g = softplus(alpha + dt) * a lands in [-0.7, -0.01], beta = sigmoid(raw) in [0.12, 0.88].
        const std::vector<float> alpha = test::random_floats(kValueHeads, -1, 0, seed + 3);
        const std::vector<float> beta_raw = test::random_floats(kValueHeads, -2, 2, seed + 4);
        dq.upload(q);
        dk.upload(k);
        dv.upload(v);
        dalpha.upload(alpha);
        dbeta.upload(beta_raw);
        kernels::gdn_step(dstate.get(), dq.get(), dk.get(), dv.get(), dalpha.get(), dbeta.get(), ddt.get(), da.get(),
                          dout.get(), kKeyHeads, kValueHeads, scale, nullptr);
        std::vector<double> g(kValueHeads), beta(kValueHeads), g_mag(kValueHeads);
        for (int h = 0; h < kValueHeads; ++h) {
            g[h] = test::softplus(double{alpha[h]} + dt[h]) * a[h];
            beta[h] = test::sigmoid(beta_raw[h]);
            g_mag[h] = std::fabs(g[h]);
        }
        worst_gates = std::max({worst_gates, test::worst_relative(dalpha.download(), g, g_mag),
                                test::worst_relative(dbeta.download(), beta, beta)});

        std::vector<double> want(static_cast<size_t>(kValueHeads) * kD), mag(want.size());
        for (int h = 0; h < kValueHeads; ++h) {
            const float* qh = q.data() + (h % kKeyHeads) * kD;  // tiled, not interleaved
            const float* kh = k.data() + (h % kKeyHeads) * kD;
            double* s = want_state.data() + static_cast<size_t>(h) * kD * kD;
            const double eg = std::exp(g[h]);
            for (int j = 0; j < kD; ++j) {
                double kv = 0;
                for (int i = 0; i < kD; ++i)
                    kv += s[i * kD + j] * kh[i];
                const double d = (v[h * kD + j] - eg * kv) * beta[h];
                double acc = 0, abs_sum = 0;
                for (int i = 0; i < kD; ++i) {
                    s[i * kD + j] = eg * s[i * kD + j] + kh[i] * d;
                    acc += s[i * kD + j] * qh[i];
                    abs_sum += std::fabs(s[i * kD + j] * qh[i]);
                }
                want[h * kD + j] = acc * scale;
                mag[h * kD + j] = abs_sum * scale + 1e-30;
            }
        }
        worst = std::max(worst, test::worst_relative(dout.download(), want, mag));
    }
    CHECK(test::report("gdn_step gates stored back", worst_gates, kTolerance));
    CHECK(test::report("gdn_step 48 x 128 x 128, 4 tokens", worst, kTolerance));
    // the state is compared against the largest magnitude of its head: its entries are sums of cancelling terms
    const std::vector<float> got = dstate.download();
    std::vector<double> mag(got.size());
    for (size_t h = 0; h < kValueHeads; ++h) {
        double peak = 0;
        for (size_t i = 0; i < static_cast<size_t>(kD) * kD; ++i)
            peak = std::max(peak, std::fabs(want_state[h * kD * kD + i]));
        std::fill_n(mag.begin() + h * kD * kD, kD * kD, peak);
    }
    CHECK(test::report("  gdn_step state after 4 tokens", test::worst_relative(got, want_state, mag), kTolerance));
}

// A window of T columns then a cut after `accepted` of them must equal `accepted` one-token steps, bit for bit: the
// conv outputs and gdn outputs of every column, the gates, the state after all T columns, and after the replay (the
// same window kernel over the first `accepted` columns from the same input state) the state and the committed conv
// history.
void check_window(int columns, int accepted) {
    constexpr int kD = 128, kKeyHeads = 16, kValueHeads = 48;
    const int normed = kKeyHeads * kD * 2, channels = normed + kValueHeads * kD, qk = kKeyHeads * kD;
    const size_t cs = static_cast<size_t>(channels), state_floats = static_cast<size_t>(kValueHeads) * kD * kD;
    const size_t n = static_cast<size_t>(columns);
    const float scale = 1.0f / std::sqrt(static_cast<float>(kD)), eps = 1e-6f;
    const uint32_t seed = 1000 + 17 * static_cast<uint32_t>(columns) + static_cast<uint32_t>(accepted);
    const std::vector<float> conv0 = test::random_floats(3 * cs, -1, 1, seed),
                             w = test::random_floats(4 * cs, -1, 1, seed + 1),
                             x = test::random_floats(cs * n, -2, 2, seed + 2),
                             state0 = test::random_floats(state_floats, -0.5f, 0.5f, seed + 3),
                             alpha = test::random_floats(static_cast<size_t>(kValueHeads) * n, -1, 0, seed + 4),
                             beta = test::random_floats(static_cast<size_t>(kValueHeads) * n, -2, 2, seed + 5),
                             dt = test::random_floats(kValueHeads, -1, 0, seed + 6),
                             a = test::random_floats(kValueHeads, -1, -0.1f, seed + 7);
    DeviceBuffer<float> dw(w), dx(x), ddt(dt), da(a);

    // one token at a time
    DeviceBuffer<float> conv_ref(conv0), state_ref(state0), conv_out(cs),
        gdn_out(static_cast<size_t>(kValueHeads) * kD), galpha(kValueHeads), gbeta(kValueHeads);
    std::vector<float> ref_conv_out(cs * n), ref_gdn_out(static_cast<size_t>(kValueHeads) * kD * n),
        ref_gates(static_cast<size_t>(kValueHeads) * n * 2), conv_after_accepted, state_after_accepted;
    for (size_t t = 0; t < n; ++t) {
        DeviceBuffer<float> xt(std::vector<float>(x.begin() + t * cs, x.begin() + (t + 1) * cs));
        kernels::conv_silu_l2(conv_ref.get(), xt.get(), dw.get(), conv_out.get(), channels, normed, eps, nullptr);
        const std::vector<float> co = conv_out.download();
        std::copy(co.begin(), co.end(), ref_conv_out.begin() + t * cs);
        galpha.upload(std::vector<float>(alpha.begin() + t * kValueHeads, alpha.begin() + (t + 1) * kValueHeads));
        gbeta.upload(std::vector<float>(beta.begin() + t * kValueHeads, beta.begin() + (t + 1) * kValueHeads));
        kernels::gdn_step(state_ref.get(), conv_out.get(), conv_out.get() + qk, conv_out.get() + 2 * qk, galpha.get(),
                          gbeta.get(), ddt.get(), da.get(), gdn_out.get(), kKeyHeads, kValueHeads, scale, nullptr);
        const std::vector<float> go = gdn_out.download(), ga = galpha.download(), gb = gbeta.download();
        std::copy(go.begin(), go.end(), ref_gdn_out.begin() + t * kValueHeads * kD);
        for (int h = 0; h < kValueHeads; ++h)
            ref_gates[(t * kValueHeads + h) * 2] = gb[h], ref_gates[(t * kValueHeads + h) * 2 + 1] = ga[h];
        if (static_cast<int>(t) + 1 == accepted)
            conv_after_accepted = conv_ref.download(), state_after_accepted = state_ref.download();
    }
    const std::vector<float> state_after_all = state_ref.download();

    // the window
    DeviceBuffer<float> conv_w(conv0), state_a(state0), state_b(state_floats), window_conv(cs * n),
        window_gdn(static_cast<size_t>(kValueHeads) * kD * n), gates(static_cast<size_t>(kValueHeads) * n * 2),
        dalpha(alpha), dbeta(beta);
    kernels::conv_silu_l2_window(conv_w.get(), dx.get(), dw.get(), window_conv.get(), channels, normed, eps, columns,
                                 nullptr);
    kernels::gdn_window(state_a.get(), state_b.get(), window_conv.get(), window_conv.get() + qk,
                        window_conv.get() + 2 * qk, channels, dalpha.get(), dbeta.get(), ddt.get(), da.get(),
                        gates.get(), window_gdn.get(), kKeyHeads, kValueHeads, scale, columns, nullptr);
    const bool outputs =
        window_conv.download() == ref_conv_out && window_gdn.download() == ref_gdn_out && gates.download() == ref_gates;
    const bool untouched = conv_w.download() == conv0 && state_a.download() == state0 && dalpha.download() == alpha &&
                           dbeta.download() == beta;
    const bool all_state = state_b.download() == state_after_all;
    // the cut: replay over the first `accepted` columns, then commit the history
    DeviceBuffer<float> state_c(state_floats);
    kernels::gdn_window(state_a.get(), state_c.get(), window_conv.get(), window_conv.get() + qk,
                        window_conv.get() + 2 * qk, channels, dalpha.get(), dbeta.get(), ddt.get(), da.get(), nullptr,
                        window_gdn.get(), kKeyHeads, kValueHeads, scale, accepted, nullptr);
    kernels::conv_commit(conv_w.get(), dx.get(), channels, accepted, nullptr);
    const bool replay = state_c.download() == state_after_accepted;
    const bool history = conv_w.download() == conv_after_accepted;
    // the same cut with the count in device memory
    DeviceBuffer<int32_t> count(std::vector<int32_t>{accepted});
    DeviceBuffer<float> state_d(std::vector<float>(state_floats, -1.0f)), conv_d(conv0);  // -1: a sentinel
    kernels::gdn_window(state_a.get(), state_d.get(), window_conv.get(), window_conv.get() + qk,
                        window_conv.get() + 2 * qk, channels, dalpha.get(), dbeta.get(), ddt.get(), da.get(), nullptr,
                        window_gdn.get(), kKeyHeads, kValueHeads, scale, count.get(), columns, nullptr);
    kernels::conv_commit(conv_d.get(), dx.get(), channels, count.get(), nullptr);
    // a fully accepted window skips the replay and leaves the sentinel; otherwise it replays
    const bool device_count =
        state_d.download() == (accepted == columns ? std::vector<float>(state_floats, -1.0f) : state_after_accepted) &&
        conv_d.download() == conv_after_accepted;
    const bool ok = outputs && untouched && all_state && replay && history && device_count;
    CHECK(ok);
    std::printf("%-40s %s\n",
                ("window T=" + std::to_string(columns) + ", accepted " + std::to_string(accepted) + " bitwise").c_str(),
                ok ? "ok" : "FAIL");
    if (!ok)
        std::printf("  outputs %d untouched %d all_state %d replay %d history %d\n", outputs, untouched, all_state,
                    replay, history);
}

// Sequences in one window (batching): segment i is sequence i's `width` columns from column first_i of the window's
// buffers, each with its own convolution history and state, as Model runs a window of several slots; then each keeps
// `accepted` of its columns (the replay from its state before the window, its output into column 0 of the window's,
// and conv_commit). Every output, state and history must be bitwise that sequence's window run alone.
void check_segments(const std::vector<std::pair<int, int>>& layout, uint32_t seed) {
    constexpr int kD = 128, kKeyHeads = 16, kValueHeads = 48;
    const int normed = kKeyHeads * kD * 2, channels = normed + kValueHeads * kD, qk = kKeyHeads * kD;
    const size_t cs = static_cast<size_t>(channels), hv = kValueHeads, os = hv * kD, state_floats = os * kD;
    const float scale = 1.0f / std::sqrt(static_cast<float>(kD)), eps = 1e-6f;
    const std::vector<float> w = test::random_floats(4 * cs, -1, 1, seed),
                             dt = test::random_floats(hv, -1, 0, seed + 1),
                             a = test::random_floats(hv, -1, -0.1f, seed + 2);
    DeviceBuffer<float> dw(w), ddt(dt), da(a);
    size_t total = 0;
    for (const auto& [width, accepted] : layout)
        total += static_cast<size_t>(width);
    const std::vector<float> x = test::random_floats(cs * total, -2, 2, seed + 3),
                             alpha = test::random_floats(hv * total, -1, 0, seed + 4),
                             beta = test::random_floats(hv * total, -2, 2, seed + 5);
    DeviceBuffer<float> dx(x), dalpha(alpha), dbeta(beta), conv(cs * total), out(os * total);
    std::deque<DeviceBuffer<float>> history, before, after;  // per sequence, in the window
    std::vector<std::vector<float>> history0, state0;
    size_t first = 0;
    for (size_t i = 0; i < layout.size(); ++i) {
        const int width = layout[i].first;
        history0.push_back(test::random_floats(3 * cs, -1, 1, seed + 10 + static_cast<uint32_t>(i)));
        state0.push_back(test::random_floats(state_floats, -0.5f, 0.5f, seed + 20 + static_cast<uint32_t>(i)));
        history.emplace_back(history0[i]), before.emplace_back(state0[i]), after.emplace_back(state_floats);
        kernels::conv_silu_l2_window(history[i].get(), dx.get() + first * cs, dw.get(), conv.get() + first * cs,
                                     channels, normed, eps, width, nullptr);
        kernels::gdn_window(before[i].get(), after[i].get(), conv.get() + first * cs, conv.get() + first * cs + qk,
                            conv.get() + first * cs + 2 * qk, channels, dalpha.get() + first * hv,
                            dbeta.get() + first * hv, ddt.get(), da.get(), nullptr, out.get() + first * os, kKeyHeads,
                            kValueHeads, scale, width, nullptr);
        first += static_cast<size_t>(width);
    }
    const std::vector<float> conv_got = conv.download(), out_got = out.download();
    std::vector<std::vector<float>> after_got;
    for (const auto& b : after)
        after_got.push_back(b.download());
    first = 0;
    for (size_t i = 0; i < layout.size(); ++i) {  // the commits, one sequence after another
        const auto [width, accepted] = layout[i];
        if (accepted < width)
            kernels::gdn_window(before[i].get(), after[i].get(), conv.get() + first * cs, conv.get() + first * cs + qk,
                                conv.get() + first * cs + 2 * qk, channels, dalpha.get() + first * hv,
                                dbeta.get() + first * hv, ddt.get(), da.get(), nullptr, out.get(), kKeyHeads,
                                kValueHeads, scale, accepted, nullptr);
        kernels::conv_commit(history[i].get(), dx.get() + first * cs, channels, accepted, nullptr);
        first += static_cast<size_t>(width);
    }
    bool ok = true;
    first = 0;
    for (size_t i = 0; i < layout.size(); ++i) {  // each sequence alone
        const auto [width, accepted] = layout[i];
        const size_t n = static_cast<size_t>(width);
        const auto slice = [&](const std::vector<float>& v, size_t per) {
            return std::vector<float>(v.begin() + static_cast<std::ptrdiff_t>(first * per),
                                      v.begin() + static_cast<std::ptrdiff_t>((first + n) * per));
        };
        DeviceBuffer<float> h(history0[i]), sa(state0[i]), sb(state_floats), x1(slice(x, cs)), a1(slice(alpha, hv)),
            b1(slice(beta, hv)), c1(cs * n), o1(os * n);
        kernels::conv_silu_l2_window(h.get(), x1.get(), dw.get(), c1.get(), channels, normed, eps, width, nullptr);
        kernels::gdn_window(sa.get(), sb.get(), c1.get(), c1.get() + qk, c1.get() + 2 * qk, channels, a1.get(),
                            b1.get(), ddt.get(), da.get(), nullptr, o1.get(), kKeyHeads, kValueHeads, scale, width,
                            nullptr);
        ok = ok && c1.download() == slice(conv_got, cs) && o1.download() == slice(out_got, os) &&
             sb.download() == after_got[i];
        if (accepted < width)
            kernels::gdn_window(sa.get(), sb.get(), c1.get(), c1.get() + qk, c1.get() + 2 * qk, channels, a1.get(),
                                b1.get(), ddt.get(), da.get(), nullptr, o1.get(), kKeyHeads, kValueHeads, scale,
                                accepted, nullptr);
        kernels::conv_commit(h.get(), x1.get(), channels, accepted, nullptr);
        ok = ok && sb.download() == after[i].download() && h.download() == history[i].download();
        first += n;
    }
    CHECK(ok);
    if (!ok) {
        std::string name = "segments";
        for (const auto& [width, accepted] : layout)
            name += " " + std::to_string(width) + "/" + std::to_string(accepted);
        std::printf("%-40s FAIL\n", name.c_str());
    }
}

// Qwen4's 32 value heads. The gate-output variant uses the original two dot products.
// The no-gate variant must reproduce every bit of the outputs and final state.
void check_qwen4(int columns) {
    constexpr int kHeads = 16, vHeads = 32, head = 128;
    constexpr int width = (2 * kHeads + vHeads) * head;
    const size_t n = static_cast<size_t>(columns) * vHeads;
    DeviceBuffer<float> input(test::random_floats(static_cast<size_t>(columns) * width, -0.125f, 0.125f, 40)),
        state(test::random_floats(vHeads * head * head, -0.5f, 0.5f, 41)), alpha(test::random_floats(n, -1, 1, 42)),
        beta(test::random_floats(n, -1, 1, 43)), dt(test::random_floats(vHeads, -1, 0, 44)),
        a(test::random_floats(vHeads, -1, -0.1f, 45)), gates(2 * n), next(vHeads * head * head), output(n * head);
    const auto run = [&](float* g) {
        kernels::gdn_window(state.get(), next.get(), input.get(), input.get() + kHeads * head,
                            input.get() + 2 * kHeads * head, width, alpha.get(), beta.get(), dt.get(), a.get(), g,
                            output.get(), kHeads, vHeads, 1.0f / std::sqrt(static_cast<float>(head)), columns, nullptr);
    };
    run(gates.get());
    const auto ref = output.download(), end = next.download();
    TORCH_CUDA_CHECK(cudaMemset(output.get(), 0xff, output.bytes()));
    TORCH_CUDA_CHECK(cudaMemset(next.get(), 0xff, next.bytes()));
    run(nullptr);
    CHECK(std::memcmp(ref.data(), output.download().data(), output.bytes()) == 0);
    CHECK(std::memcmp(end.data(), next.download().data(), next.bytes()) == 0);
}

void check_commit() {
    constexpr int layers = kernels::Qwen4Commit::kLayers, stride = 8192, width = 8, head = 128, heads = 32;
    constexpr int one = head * head * heads;
    const auto values = [](int count, uint32_t seed) {
        return test::random_floats(static_cast<size_t>(count), -0.2f, 0.2f, seed);
    };
    const auto history = values(layers * 3 * stride, 81);
    DeviceBuffer<float> inputs(values(layers * width * stride, 82)), conv(values(layers * width * stride, 83)),
        alpha(values(layers * width * heads, 84)), beta(values(layers * width * heads, 85)),
        dt(values(layers * heads, 86)), rate(test::random_floats(layers * heads, -1.0f, -0.1f, 87)),
        state(values(layers * one, 88)), next(layers * one), expected(layers * one), before(history), after(history),
        out(width * heads * head);
    const auto untouched = state.download();
    kernels::Qwen4Commit batch{};
    for (int i = 0; i < layers; ++i) {
        const float* v = conv.get() + i * width * stride;
        batch.layers[i] = {state.get() + i * one,
                           v + 2048,
                           v + 4096,
                           alpha.get() + i * width * heads,
                           beta.get() + i * width * heads,
                           dt.get() + i * heads,
                           rate.get() + i * heads,
                           next.get() + i * one,
                           inputs.get() + i * width * stride,
                           after.get() + i * 3 * stride};
    }
    for (int n = 1; n <= width; ++n) {
        before.upload(history);
        for (int i = 0; i < layers; ++i) {
            const auto& l = batch.layers[i];
            kernels::conv_commit(before.get() + i * 3 * stride, l.inputs, stride, n, nullptr);
            kernels::gdn_window(l.state, expected.get() + i * one, l.keys - 2048, l.keys, l.values, stride, l.alpha,
                                l.beta, l.dt_bias, l.a, nullptr, out.get(), 16, heads,
                                1.0f / std::sqrt(static_cast<float>(head)), n, nullptr);
        }
        const auto hs = before.download(), ss = expected.download();
        for (bool replay : {true, false}) {
            after.upload(history);
            if (replay)
                TORCH_CUDA_CHECK(cudaMemset(next.get(), 0xff, next.bytes()));
            else
                next.upload(untouched);
            kernels::qwen4_commit(batch, n, replay, nullptr);
            CHECK(std::memcmp((replay ? ss : untouched).data(), next.download().data(), next.bytes()) == 0);
            CHECK(std::memcmp(hs.data(), after.download().data(), after.bytes()) == 0);
        }
    }
}

}  // namespace

int main() {
    try {
        check_conv(6);
        check_step(4);
        check_commit();
        for (int n : {2, 3, 4, 5, 6, 7, 8, 9, 11, 64, 127, 128, 129, 219, 255, 256, 257, 4096})
            check_qwen4(n);
        for (auto [columns, accepted] :
             std::vector<std::pair<int, int>>{{1, 1},
                                              {2, 1},
                                              {2, 2},
                                              {3, 2},
                                              {4, 4},
                                              {5, 3},
                                              {6, 1},
                                              {7, 5},
                                              {8, 1},
                                              {8, 2},
                                              {8, 8},
                                              {33, 33},
                                              {300, 299},
                                              {1024, 1024}})  // the last three: prefill chunks
            check_window(columns, accepted);
        // windows of sequences: every width and cut of two, and some of three and four
        uint32_t seed = 5000;
        for (int a = 1; a < 8; ++a)
            for (int b = 1; a + b <= 8; ++b)
                for (int ka = 1; ka <= a; ++ka)
                    for (int kb = 1; kb <= b; ++kb)
                        check_segments({{a, ka}, {b, kb}}, seed += 31);
        for (const auto& layout : std::vector<std::vector<std::pair<int, int>>>{{{1, 1}, {1, 1}, {1, 1}},
                                                                                {{1, 1}, {1, 1}, {1, 1}, {1, 1}},
                                                                                {{2, 1}, {3, 3}, {3, 2}},
                                                                                {{1, 1}, {4, 2}, {1, 1}, {2, 2}},
                                                                                {{2, 2}, {2, 1}, {2, 2}, {2, 1}}})
            check_segments(layout, seed += 31);
        std::printf("%-40s %s\n", "windows of 2 to 4 sequences bitwise", test::failures == 0 ? "ok" : "FAIL");
        TORCH_CUDA_CHECK(cudaDeviceSynchronize());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "deltanet_test: %s\n", e.what());
        return 1;
    }
    return test::test_exit_code();
}

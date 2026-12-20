// Parity of Muse Glimmer's attention kernels (src/kernels/attention/attention128.cu) with a scalar double reference:
// qk_norm_rope_store_128 (the norm, the rotation of the pairs (2i, 2i + 1), the F16 rows) and attention_128 over the
// whole cache or a sliding window, at positions around the 128-row chunks and the window's edges. Windows of 1 to 8
// columns bit for bit against one column at a time, and a paged cache bit for bit against a contiguous one. Then the
// dense forward pass's other new kernels: add_rms_norm and logit_softcap.
#include <algorithm>
#include <bit>
#include <cmath>
#include <numeric>
#include <random>
#include <string>

#include "../unit/check.h"
#include "device.h"
#include "kernels/attention/attention.h"
#include "kernels/norm/norm.h"
#include "kernels/sampling/argmax.h"
#include "reference.h"

using namespace torch;
using test::DeviceBuffer;

namespace {

constexpr int kHeads = 32, kKvHeads = 2, kD = 128, kMaxCtx = 4096, kWindow = 2048;
constexpr int kRowLen = kKvHeads * kD;
constexpr float kBase = 500000.0f, kEps = 1e-5f;

uint16_t to_f16(float x) {
    return std::bit_cast<uint16_t>(static_cast<__fp16>(x));
}
double from_f16(uint16_t bits) {
    return static_cast<double>(std::bit_cast<__fp16>(bits));
}

std::vector<uint16_t> random_cache(uint32_t seed) {
    const std::vector<float> x = test::random_floats(static_cast<size_t>(kMaxCtx) * kRowLen, -1, 1, seed);
    std::vector<uint16_t> c(x.size());
    std::transform(x.begin(), x.end(), c.begin(), to_f16);
    return c;
}

// The norm with weight, then (rope) the rotation of pairs (2i, 2i + 1) by p * base^(-2i / 128), in double.
std::vector<double> reference_norm_rope(const float* x, const std::vector<float>& w, int p, bool rope) {
    double sum = 0;
    for (int d = 0; d < kD; ++d)
        sum += double{x[d]} * x[d];
    const double scale = 1.0 / std::sqrt(sum / kD + kEps);
    std::vector<double> y(kD);
    for (int d = 0; d < kD; ++d)
        y[static_cast<size_t>(d)] = x[d] * scale * w[static_cast<size_t>(d)];
    for (int i = 0; rope && i < kD / 2; ++i) {
        const double theta = p * std::pow(double{kBase}, -2.0 * i / kD);
        const double x0 = y[2 * static_cast<size_t>(i)], x1 = y[2 * static_cast<size_t>(i) + 1];
        y[2 * static_cast<size_t>(i)] = x0 * std::cos(theta) - x1 * std::sin(theta);
        y[2 * static_cast<size_t>(i) + 1] = x0 * std::sin(theta) + x1 * std::cos(theta);
    }
    return y;
}

// The angle is a float product with a float powf, so its error grows with the position (as rope_neox's test).
void check_norm_rope(int p, bool rope) {
    const std::vector<float> q = test::random_floats(kHeads * kD, -2, 2, 10 + p),
                             k = test::random_floats(kRowLen, -2, 2, 11 + p),
                             v = test::random_floats(kRowLen, -2, 2, 12 + p);
    const std::vector<float> wq = test::random_floats(kD, 0.5f, 4.0f, 13), wk = test::random_floats(kD, 0.5f, 1.5f, 14);
    DeviceBuffer<float> dq(q), dk(k), dv(v), dwq(wq), dwk(wk);
    DeviceBuffer<uint16_t> kc(static_cast<size_t>(kMaxCtx) * kRowLen), vc(kc.bytes() / 2);
    DeviceBuffer<int32_t> dpos(std::vector<int32_t>{p});
    kernels::qk_norm_rope_store_128(dq.get(), dwq.get(), dk.get(), dwk.get(), dv.get(), kc.get(), vc.get(), kHeads,
                                    kKvHeads, rope, dpos.get(), kBase, kEps, 1, nullptr);
    const std::vector<float> gq = dq.download(), gk = dk.download();
    std::vector<float> got(gq);
    got.insert(got.end(), gk.begin(), gk.end());
    std::vector<double> want, mag;
    for (int h = 0; h < kHeads + kKvHeads; ++h) {
        const bool is_q = h < kHeads;
        const float* x = is_q ? q.data() + h * kD : k.data() + (h - kHeads) * kD;
        const std::vector<double> y = reference_norm_rope(x, is_q ? wq : wk, p, rope);
        want.insert(want.end(), y.begin(), y.end());
        for (int d = 0; d < kD; ++d)
            mag.push_back(std::fabs(y[static_cast<size_t>(d)]) + std::fabs(y[static_cast<size_t>(d ^ 1)]) + 1e-30);
    }
    const std::string what = "qk_norm_rope_store_128 pos " + std::to_string(p) + (rope ? " rope" : "");
    CHECK(test::report(what.c_str(), test::worst_relative(got, want, mag), 4e-6 + 4e-7 * p));
    const std::vector<uint16_t> kg = kc.download(), vg = vc.download();
    bool same = true;
    for (int i = 0; i < kRowLen; ++i)
        same = same && kg[static_cast<size_t>(p) * kRowLen + i] == to_f16(gk[static_cast<size_t>(i)]) &&
               vg[static_cast<size_t>(p) * kRowLen + i] == to_f16(v[static_cast<size_t>(i)]);
    CHECK(same);
    std::printf("%-40s %s\n", ("  K/V rows F16 bits, pos " + std::to_string(p)).c_str(), same ? "ok" : "FAIL");
}

// Error against the sum of |weight * v| times the gate: the output is a weighted sum that can cancel.
void check_attention(int p, int window, const std::vector<uint16_t>& kc, const std::vector<uint16_t>& vc) {
    const std::vector<float> q = test::random_floats(kHeads * kD, -1, 1, 40 + p),
                             gate = test::random_floats(kHeads * kD, -3, 3, 41 + p);
    const float scale = 1.0f / std::sqrt(static_cast<float>(kD));
    DeviceBuffer<float> dq(q), dg(gate), dout(kHeads * kD);
    DeviceBuffer<uint16_t> dkc(kc), dvc(vc);
    DeviceBuffer<float> scratch(static_cast<size_t>(kernels::attention_128_scratch_floats(kHeads, kMaxCtx, 1)));
    DeviceBuffer<int32_t> dpos(std::vector<int32_t>{p});
    kernels::attention_128(dq.get(), dg.get(), dkc.get(), dvc.get(), dout.get(), scratch.get(), dpos.get(), kHeads,
                           kKvHeads, scale, window, kMaxCtx, 1, nullptr);
    const int lo = window > 0 ? std::max(0, p - window + 1) : 0;
    std::vector<double> want(kHeads * kD), mag(want.size());
    for (int h = 0; h < kHeads; ++h) {
        const int kv = h / (kHeads / kKvHeads);
        std::vector<double> s(static_cast<size_t>(p + 1));
        double peak = -INFINITY;
        for (int r = lo; r <= p; ++r) {
            double dot = 0;
            for (int d = 0; d < kD; ++d)
                dot += double{q[static_cast<size_t>(h * kD + d)]} *
                       from_f16(kc[static_cast<size_t>(r) * kRowLen + kv * kD + d]);
            s[static_cast<size_t>(r)] = dot * scale;
            peak = std::max(peak, s[static_cast<size_t>(r)]);
        }
        double sum = 0;
        for (int r = lo; r <= p; ++r)
            sum += s[static_cast<size_t>(r)] = std::exp(s[static_cast<size_t>(r)] - peak);
        for (int d = 0; d < kD; ++d) {
            double acc = 0, abs = 0;
            for (int r = lo; r <= p; ++r) {
                const double x =
                    s[static_cast<size_t>(r)] * from_f16(vc[static_cast<size_t>(r) * kRowLen + kv * kD + d]);
                acc += x, abs += std::fabs(x);
            }
            const double g = test::sigmoid(gate[static_cast<size_t>(h * kD + d)]);
            want[static_cast<size_t>(h * kD + d)] = acc / sum * g;
            mag[static_cast<size_t>(h * kD + d)] = abs / sum * g + 1e-30;
        }
    }
    const std::string what = "attention_128 pos " + std::to_string(p) + " window " + std::to_string(window);
    CHECK(test::report(what.c_str(), test::worst_relative(dout.download(), want, mag), 2e-5));
}

// A window of `columns` tokens from position `first` (the raw q, k and v of each column, and caches holding rows
// before it): every output, normed query and key and both caches bit for bit what one column at a time gives. With
// `paged`, the window runs on a paged copy of the caches (pages in reverse order) instead.
void check_window(int first, int columns, int window, bool paged) {
    const bool rope = window > 0;
    const size_t n = static_cast<size_t>(columns);
    const uint32_t seed = 100u + static_cast<uint32_t>(first * 9 + columns + window);
    const std::vector<float> q = test::random_floats(n * kHeads * kD, -2, 2, seed),
                             gate = test::random_floats(n * kHeads * kD, -3, 3, seed + 1),
                             k = test::random_floats(n * kRowLen, -2, 2, seed + 2),
                             v = test::random_floats(n * kRowLen, -2, 2, seed + 3);
    const std::vector<float> wq = test::random_floats(kD, 0.5f, 4.0f, 13), wk = test::random_floats(kD, 0.5f, 1.5f, 14);
    const std::vector<uint16_t> kc0 = random_cache(seed + 4), vc0 = random_cache(seed + 5);
    const float scale = 1.0f / std::sqrt(static_cast<float>(kD));
    DeviceBuffer<float> dwq(wq), dwk(wk), dgate(gate);
    DeviceBuffer<float> scratch(
        static_cast<size_t>(kernels::attention_128_scratch_floats(kHeads, kMaxCtx, kernels::kMaxColumns)));
    std::vector<int32_t> pos(n);
    std::iota(pos.begin(), pos.end(), first);
    DeviceBuffer<int32_t> dpos(pos);
    // one column at a time
    DeviceBuffer<float> q1(q), k1(k), v1(v), out1(n * kHeads * kD);
    DeviceBuffer<uint16_t> kc1(kc0), vc1(vc0);
    for (size_t t = 0; t < n; ++t) {
        const size_t qt = t * kHeads * kD;
        kernels::qk_norm_rope_store_128(q1.get() + qt, dwq.get(), k1.get() + t * kRowLen, dwk.get(),
                                        v1.get() + t * kRowLen, kc1.get(), vc1.get(), kHeads, kKvHeads, rope,
                                        dpos.get() + t, kBase, kEps, 1, nullptr);
        kernels::attention_128(q1.get() + qt, dgate.get() + qt, kc1.get(), vc1.get(), out1.get() + qt, scratch.get(),
                               dpos.get() + t, kHeads, kKvHeads, scale, window, kMaxCtx, 1, nullptr);
    }
    // the window, its caches contiguous or paged: position r in pool row pages[r / 256] * 256 + r % 256
    constexpr int kPages = kMaxCtx / kernels::kKvPageRows;
    std::vector<int32_t> pages(kPages);
    for (int j = 0; j < kPages; ++j)
        pages[static_cast<size_t>(j)] = kPages - 1 - j;
    const auto to_pool = [&](const std::vector<uint16_t>& c) {
        std::vector<uint16_t> pool(c.size());
        for (int r = 0; r < kMaxCtx; ++r) {
            const int row =
                pages[static_cast<size_t>(r / kernels::kKvPageRows)] * kernels::kKvPageRows + r % kernels::kKvPageRows;
            std::copy_n(c.begin() + static_cast<std::ptrdiff_t>(r) * kRowLen, kRowLen,
                        pool.begin() + static_cast<std::ptrdiff_t>(row) * kRowLen);
        }
        return pool;
    };
    DeviceBuffer<float> qw(q), kw(k), vw(v), outw(n * kHeads * kD);
    DeviceBuffer<uint16_t> kcw(paged ? to_pool(kc0) : kc0), vcw(paged ? to_pool(vc0) : vc0);
    DeviceBuffer<int32_t> dpages(pages);
    const int32_t* table = paged ? dpages.get() : nullptr;
    kernels::qk_norm_rope_store_128(qw.get(), dwq.get(), kw.get(), dwk.get(), vw.get(), kcw.get(), vcw.get(), kHeads,
                                    kKvHeads, rope, dpos.get(), kBase, kEps, columns, nullptr, table);
    kernels::attention_128(qw.get(), dgate.get(), kcw.get(), vcw.get(), outw.get(), scratch.get(), dpos.get(), kHeads,
                           kKvHeads, scale, window, kMaxCtx, columns, nullptr, table);
    const std::vector<uint16_t> kcs = kc1.download(), vcs = vc1.download();
    const bool same = outw.download() == out1.download() && qw.download() == q1.download() &&
                      kw.download() == k1.download() && (paged ? to_pool(kcs) : kcs) == kcw.download() &&
                      (paged ? to_pool(vcs) : vcs) == vcw.download();
    CHECK(same);
    if (!same)
        std::printf("%-40s FAIL\n", ("window T=" + std::to_string(columns) + " at " + std::to_string(first) +
                                     " window " + std::to_string(window) + (paged ? " paged" : ""))
                                        .c_str());
}

// res += rms(x, eps) * w, then next = rms(res, next_eps) * next_w, in double; and each column bitwise its own. Errors
// are relative to the terms' magnitudes: where res and the add cancel, the add's rounding dominates the small sum.
void check_add_rms_norm() {
    constexpr int kN = 6656, kColumns = 3;
    const std::vector<float> res = test::random_floats(kN * kColumns, -4, 4, 60),
                             x = test::random_floats(kN * kColumns, -0.01f, 0.01f, 61),
                             w = test::random_floats(kN, 0.5f, 1.5f, 62), nw = test::random_floats(kN, -5, 5, 63);
    DeviceBuffer<float> dres(res), dx(x), dw(w), dnw(nw), next(kN * kColumns);
    kernels::add_rms_norm(dres.get(), dx.get(), dw.get(), 1e-8f, dnw.get(), kEps, next.get(), kN, kColumns, nullptr);
    std::vector<double> want_res, want_next, mag_res, mag_next;
    for (int c = 0; c < kColumns; ++c) {
        double sx = 0, sr = 0;
        for (int i = 0; i < kN; ++i)
            sx += double{x[static_cast<size_t>(c * kN + i)]} * x[static_cast<size_t>(c * kN + i)];
        const double ax = 1.0 / std::sqrt(sx / kN + 1e-8);
        std::vector<double> r(kN), mag_r(kN);
        for (int i = 0; i < kN; ++i) {
            const size_t at = static_cast<size_t>(c * kN + i);
            const double add = x[at] * ax * w[static_cast<size_t>(i)];
            r[static_cast<size_t>(i)] = res[at] + add;
            mag_r[static_cast<size_t>(i)] = std::fabs(res[at]) + std::fabs(add);
            want_res.push_back(r[static_cast<size_t>(i)]);
            mag_res.push_back(mag_r[static_cast<size_t>(i)] + 1e-30);
            sr += r[static_cast<size_t>(i)] * r[static_cast<size_t>(i)];
        }
        const double ar = 1.0 / std::sqrt(sr / kN + kEps);
        for (int i = 0; i < kN; ++i) {
            want_next.push_back(r[static_cast<size_t>(i)] * ar * nw[static_cast<size_t>(i)]);
            mag_next.push_back(mag_r[static_cast<size_t>(i)] * ar * std::fabs(nw[static_cast<size_t>(i)]) + 1e-30);
        }
    }
    CHECK(test::report("add_rms_norm residual", test::worst_relative(dres.download(), want_res, mag_res), 1e-6));
    CHECK(test::report("add_rms_norm next norm", test::worst_relative(next.download(), want_next, mag_next), 2e-6));
    DeviceBuffer<float> one_res(res), one_next(kN * kColumns);
    for (int c = 0; c < kColumns; ++c)
        kernels::add_rms_norm(one_res.get() + c * kN, dx.get() + c * kN, dw.get(), 1e-8f, dnw.get(), kEps,
                              one_next.get() + c * kN, kN, 1, nullptr);
    const bool same = one_res.download() == dres.download() && one_next.download() == next.download();
    CHECK(same);
    std::printf("%-40s %s\n", "add_rms_norm columns bitwise", same ? "ok" : "FAIL");
}

void check_softcap() {
    constexpr int kN = 202048 * 2;
    const float scale = 0.19611613f, cap = 20.0f;
    const std::vector<float> z = test::random_floats(kN, -300, 300, 70);
    DeviceBuffer<float> dz(z);
    kernels::logit_softcap(dz.get(), kN, scale, cap, nullptr);
    std::vector<double> want(kN), mag(kN);
    for (int i = 0; i < kN; ++i) {
        want[static_cast<size_t>(i)] = std::tanh(z[static_cast<size_t>(i)] * double{scale} / cap) * cap;
        mag[static_cast<size_t>(i)] = std::fabs(want[static_cast<size_t>(i)]) + 1e-30;
    }
    CHECK(test::report("logit_softcap", test::worst_relative(dz.download(), want, mag), 1e-6));
}

}  // namespace

int main() {
    try {
        for (const int p : {0, 7, 3000})
            for (const bool rope : {false, true})
                check_norm_rope(p, rope);
        const std::vector<uint16_t> kc = random_cache(30), vc = random_cache(31);
        // 127-129 and 255-257 straddle chunks; 299-301 a 300-row window's edge; 2047-2049, 2175 and 2176 the edge of
        // a 2,048-row one; 4095 is the cache's last row
        for (const int window : {0, kWindow, 300})
            for (const int p :
                 {0, 1, 127, 128, 129, 255, 256, 257, 299, 300, 301, 777, 2047, 2048, 2049, 2175, 2176, kMaxCtx - 1})
                check_attention(p, window, kc, vc);
        const int failed = test::failures;
        for (const int window : {0, kWindow})
            for (const int first : {0, 5, 126, 127, 2040, 2047, 2049, 2170, kMaxCtx - 8})
                for (int columns = 1; columns <= kernels::kMaxColumns; ++columns)
                    for (const bool paged : {false, true})
                        check_window(first, columns, window, paged);
        std::printf("%-40s %s\n", "windows of 1-8 columns, paged, bitwise", test::failures == failed ? "ok" : "FAIL");
        check_add_rms_norm();
        check_softcap();
        TORCH_CUDA_CHECK(cudaDeviceSynchronize());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "attention128_test: %s\n", e.what());
        return 1;
    }
    return test::test_exit_code();
}

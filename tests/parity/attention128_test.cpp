// Parity of Muse Glimmer's attention-block kernel (src/kernels/attention/attention128.cu) with a scalar double
// reference: qk_norm_rope_store_128 (the norm, the rotation of the pairs (2i, 2i + 1), the F16 rows); windows of 1 to
// 64 columns bit for bit against one column at a time, and a paged cache bit for bit against a contiguous one; a tree
// of candidates bit for bit against each column alone at its own position, and kv_keep_path against host copies. Then
// the dense forward pass's other new kernels: add_rms_norm and logit_softcap. Its attention is kernels/window's
// (window_test.cpp).
#include <algorithm>
#include <bit>
#include <cmath>
#include <memory>
#include <numeric>
#include <string>

#include "../unit/check.h"
#include "device.h"
#include "kernels/attention/attention.h"
#include "kernels/norm/norm.h"
#include "kernels/sampling/argmax.h"
#include "kernels/window/window.h"
#include "reference.h"

using namespace torch;
using test::DeviceBuffer;

namespace {

constexpr int kHeads = 32, kKvHeads = 2, kD = 128, kMaxCtx = 4096;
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

// A window of `columns` tokens from position `first` (the raw q, k and v of each column, and caches holding rows
// before it): its normed queries and keys and both caches bit for bit what one column at a time gives. With `paged`,
// the window runs on a paged copy of the caches (pages in reverse order) instead.
void check_window(int first, int columns, bool rope, bool paged) {
    const size_t n = static_cast<size_t>(columns);
    const uint32_t seed = 100u + static_cast<uint32_t>(first * 9 + columns + (rope ? 1 : 0));
    const std::vector<float> q = test::random_floats(n * kHeads * kD, -2, 2, seed),
                             k = test::random_floats(n * kRowLen, -2, 2, seed + 2),
                             v = test::random_floats(n * kRowLen, -2, 2, seed + 3);
    const std::vector<float> wq = test::random_floats(kD, 0.5f, 4.0f, 13), wk = test::random_floats(kD, 0.5f, 1.5f, 14);
    const std::vector<uint16_t> kc0 = random_cache(seed + 4), vc0 = random_cache(seed + 5);
    DeviceBuffer<float> dwq(wq), dwk(wk);
    std::vector<int32_t> pos(n);
    std::iota(pos.begin(), pos.end(), first);
    DeviceBuffer<int32_t> dpos(pos);
    // one column at a time
    DeviceBuffer<float> q1(q), k1(k), v1(v);
    DeviceBuffer<uint16_t> kc1(kc0), vc1(vc0);
    for (size_t t = 0; t < n; ++t)
        kernels::qk_norm_rope_store_128(q1.get() + t * kHeads * kD, dwq.get(), k1.get() + t * kRowLen, dwk.get(),
                                        v1.get() + t * kRowLen, kc1.get(), vc1.get(), kHeads, kKvHeads, rope,
                                        dpos.get() + t, kBase, kEps, 1, nullptr);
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
    DeviceBuffer<float> qw(q), kw(k), vw(v);
    DeviceBuffer<uint16_t> kcw(paged ? to_pool(kc0) : kc0), vcw(paged ? to_pool(vc0) : vc0);
    DeviceBuffer<int32_t> dpages(pages);
    kernels::qk_norm_rope_store_128(qw.get(), dwq.get(), kw.get(), dwk.get(), vw.get(), kcw.get(), vcw.get(), kHeads,
                                    kKvHeads, rope, dpos.get(), kBase, kEps, columns, nullptr,
                                    paged ? dpages.get() : nullptr);
    const std::vector<uint16_t> kcs = kc1.download(), vcs = vc1.download();
    const bool same = qw.download() == q1.download() && kw.download() == k1.download() &&
                      (paged ? to_pool(kcs) : kcs) == kcw.download() && (paged ? to_pool(vcs) : vcs) == vcw.download();
    CHECK(same);
    if (!same)
        std::printf("%-40s FAIL\n", ("window T=" + std::to_string(columns) + " at " + std::to_string(first) +
                                     (rope ? " rope" : "") + (paged ? " paged" : ""))
                                        .c_str());
}

// A tree of candidates (kernels/window: column c at first + its depth, its rows in cache row first + c): each column's
// q, k and K/V rows bit for bit what the column alone at its own position gives, the other cache rows untouched.
void check_tree(int first, bool rope) {
    constexpr int kColumns = 32;
    const size_t n = kColumns;
    std::vector<int32_t> parent(n), pos(n);
    std::vector<uint64_t> anc(n);
    for (int c = 0; c < kColumns; ++c)  // a fixed shape with several branches at most depths
        parent[static_cast<size_t>(c)] = c == 0 ? -1 : (c * 7 + 3) % c;
    kernels::window_tree(parent.data(), kColumns, first, pos.data(), anc.data());
    const uint32_t seed = 300u + static_cast<uint32_t>(first) + (rope ? 1u : 0u);
    const std::vector<float> q = test::random_floats(n * kHeads * kD, -2, 2, seed),
                             k = test::random_floats(n * kRowLen, -2, 2, seed + 2),
                             v = test::random_floats(n * kRowLen, -2, 2, seed + 3);
    const std::vector<float> wq = test::random_floats(kD, 0.5f, 4.0f, 13), wk = test::random_floats(kD, 0.5f, 1.5f, 14);
    const std::vector<uint16_t> kc0 = random_cache(seed + 4), vc0 = random_cache(seed + 5);
    DeviceBuffer<float> dwq(wq), dwk(wk), qw(q), kw(k), vw(v);
    DeviceBuffer<uint16_t> kcw(kc0), vcw(vc0);
    DeviceBuffer<int32_t> dpos(pos);
    kernels::qk_norm_rope_store_128(qw.get(), dwq.get(), kw.get(), dwk.get(), vw.get(), kcw.get(), vcw.get(), kHeads,
                                    kKvHeads, rope, dpos.get(), kBase, kEps, kColumns, nullptr);
    const std::vector<float> qs = qw.download(), ks = kw.download();
    std::vector<uint16_t> want_k = kc0, want_v = vc0;
    bool same = true;
    for (size_t c = 0; c < n; ++c) {  // the column alone, its rows then copied to row first + c
        const size_t qn = static_cast<size_t>(kHeads) * kD, kn = kRowLen;
        DeviceBuffer<float> q1(std::vector<float>(q.begin() + c * qn, q.begin() + (c + 1) * qn)),
            k1(std::vector<float>(k.begin() + c * kn, k.begin() + (c + 1) * kn)),
            v1(std::vector<float>(v.begin() + c * kn, v.begin() + (c + 1) * kn));
        DeviceBuffer<uint16_t> kc1(kc0), vc1(vc0);
        DeviceBuffer<int32_t> p1(std::vector<int32_t>{pos[c]});
        kernels::qk_norm_rope_store_128(q1.get(), dwq.get(), k1.get(), dwk.get(), v1.get(), kc1.get(), vc1.get(),
                                        kHeads, kKvHeads, rope, p1.get(), kBase, kEps, 1, nullptr);
        same = same && q1.download() == std::vector<float>(qs.begin() + c * qn, qs.begin() + (c + 1) * qn) &&
               k1.download() == std::vector<float>(ks.begin() + c * kn, ks.begin() + (c + 1) * kn);
        const std::vector<uint16_t> kr = kc1.download(), vr = vc1.download();
        const size_t from = static_cast<size_t>(pos[c]) * kn, to = (static_cast<size_t>(first) + c) * kn;
        std::copy_n(kr.begin() + static_cast<std::ptrdiff_t>(from), kn,
                    want_k.begin() + static_cast<std::ptrdiff_t>(to));
        std::copy_n(vr.begin() + static_cast<std::ptrdiff_t>(from), kn,
                    want_v.begin() + static_cast<std::ptrdiff_t>(to));
    }
    same = same && kcw.download() == want_k && vcw.download() == want_v;
    CHECK(same);
    if (!same)
        std::printf("%-40s FAIL\n", ("tree at " + std::to_string(first) + (rope ? " rope" : "")).c_str());
}

// kv_keep_path on three caches, contiguous or paged (pages in reverse order): each cache bit for bit the host's copies
// of rows p + path[i] to p + i in order, rows 2 and 3 each a source of an earlier step and a destination of a later
// one.
void check_keep_path(bool paged) {
    const std::vector<int32_t> path{0, 2, 3, 7, 8, 30, 31};
    const int p = 2040, n = static_cast<int>(path.size());
    constexpr int kPages = kMaxCtx / kernels::kKvPageRows;
    std::vector<int32_t> pages(kPages);
    for (int j = 0; j < kPages; ++j)
        pages[static_cast<size_t>(j)] = kPages - 1 - j;
    const auto row = [&](int x) {
        return paged ? pages[static_cast<size_t>(x / kernels::kKvPageRows)] * kernels::kKvPageRows +
                           x % kernels::kKvPageRows
                     : x;
    };
    std::vector<std::vector<uint16_t>> want;
    std::vector<std::unique_ptr<DeviceBuffer<uint16_t>>> caches;
    std::vector<uint16_t*> pointers;
    for (uint32_t c = 0; c < 3; ++c) {
        want.push_back(random_cache(400 + c));
        caches.push_back(std::make_unique<DeviceBuffer<uint16_t>>(want.back()));
        pointers.push_back(caches.back()->get());
        for (int i = 1; i < n; ++i)
            std::copy_n(
                want.back().begin() + static_cast<std::ptrdiff_t>(row(p + path[static_cast<size_t>(i)])) * kRowLen,
                kRowLen, want.back().begin() + static_cast<std::ptrdiff_t>(row(p + i)) * kRowLen);
    }
    DeviceBuffer<int32_t> dpages(pages);
    kernels::kv_keep_path(pointers.data(), 3, paged ? dpages.get() : nullptr, p, path.data(), n, kKvHeads, nullptr);
    bool same = true;
    for (size_t c = 0; c < 3; ++c)
        same = same && caches[c]->download() == want[c];
    CHECK(same);
    std::printf("%-40s %s\n", paged ? "kv_keep_path, paged" : "kv_keep_path", same ? "ok" : "FAIL");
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
        const int failed = test::failures;
        for (const bool rope : {false, true})
            for (const int first : {0, 5, 126, 127, 2040, 2047, 2049, 2170, kMaxCtx - 64})
                for (const int columns : {1, 2, 5, 8, 9, 16, 33, 64})
                    for (const bool paged : {false, true})
                        check_window(first, columns, rope, paged);
        std::printf("%-40s %s\n", "windows of 1-64 columns, paged, bitwise", test::failures == failed ? "ok" : "FAIL");
        const int before_trees = test::failures;
        for (const bool rope : {false, true})
            for (const int first : {0, 2040, kMaxCtx - 32})
                check_tree(first, rope);
        std::printf("%-40s %s\n", "a tree of 32 columns, bitwise", test::failures == before_trees ? "ok" : "FAIL");
        check_keep_path(false);
        check_keep_path(true);
        check_add_rms_norm();
        check_softcap();
        TORCH_CUDA_CHECK(cudaDeviceSynchronize());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "attention128_test: %s\n", e.what());
        return 1;
    }
    return test::test_exit_code();
}

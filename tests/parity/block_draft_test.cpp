// Parity of the block drafter's kernels (kernels/block_draft) with CPU references in double: the block convolution,
// the head norm and rotation, the context store into the ring (wrapping past its end), the attention over the ring's
// sliding window and the whole block (at the first position, within the first window and past it), the top 16 with
// ties, and the selector lattice from Q8_0 codebooks.
#include "kernels/block_draft/block_draft.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "../unit/check.h"
#include "device.h"
#include "formats/dequant.h"
#include "model/block_draft.h"

using namespace torch;
using test::DeviceBuffer;

namespace {

constexpr int kD = kernels::kBdHeadDim, kRows = 16, kKv = 8, kHeads = 32, kRing = 2048;
constexpr float kEps = 1e-5f, kTheta = 500000.0f;

// Random halves of magnitude 2^-3 .. 2^2 with either sign.
std::vector<uint16_t> random_halves(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint16_t> v(n);
    for (uint16_t& h : v)
        h = static_cast<uint16_t>((rng() & 1) << 15 | (12 + rng() % 5) << 10 | (rng() & 0x3ff));
    return v;
}

void check_conv() {
    const int n = 6656, groups = n / kernels::kBdGroupSize;
    const auto x = test::random_floats(size_t{kRows} * n, -2, 2, 1);
    const auto coef = test::random_floats(size_t{kRows} * 4 * groups, -1, 1, 2);
    const auto base = test::random_floats(size_t{4} * n, -1, 1, 3);
    const auto prior = test::random_floats(size_t{kRows} * n, -2, 2, 4);
    DeviceBuffer<float> dx(x), dcoef(coef), dbase(base);
    for (int side : {0, 1})
        for (bool add : {false, true}) {
            DeviceBuffer<float> out(prior);
            kernels::bd_conv(dx.get(), dcoef.get(), dbase.get(), side, out.get(), add, n, kRows, nullptr);
            std::vector<double> want(prior.size()), scale(prior.size());
            for (int t = 0; t < kRows; ++t)
                for (int i = 0; i < n; ++i) {
                    const float* c = coef.data() + (size_t(t) * 4 + side * 2) * groups;
                    const double c0 = double{base[(size_t(side) * 2) * n + i]} + c[i / 16];
                    const double c1 = double{base[(size_t(side) * 2 + 1) * n + i]} + c[groups + i / 16];
                    const size_t at = size_t(t) * n + i;
                    const double y0 = c0 * x[at], y1 = t > 0 ? c1 * x[at - n] : 0.0;
                    want[at] = (add ? prior[at] : 0.0) + y0 + y1;
                    scale[at] = (add ? std::fabs(prior[at]) : 0.0) + std::fabs(y0) + std::fabs(y1);
                }
            CHECK(test::report(
                side ? (add ? "conv side 1, added" : "conv side 1") : (add ? "conv side 0, added" : "conv side 0"),
                test::worst_relative(out.download(), want, scale), 1e-6));
        }
}

// The head norm and NeoX rotation of one 128-value head at `position`, in double.
void norm_rope_ref(const float* v, const std::vector<float>& w, int position, double* out) {
    double ss = 0;
    for (int i = 0; i < kD; ++i)
        ss += double{v[i]} * v[i];
    const double r = 1.0 / std::sqrt(ss / kD + kEps);
    double s[kD];
    for (int i = 0; i < kD; ++i)
        s[i] = v[i] * r * w[size_t(i)];
    for (int j = 0; j < kD / 2; ++j) {
        const double angle = position * std::pow(double{kTheta}, -2.0 * j / kD);
        out[j] = s[j] * std::cos(angle) - s[j + kD / 2] * std::sin(angle);
        out[j + kD / 2] = s[j + kD / 2] * std::cos(angle) + s[j] * std::sin(angle);
    }
}

void check_norm_rope() {
    const int pos0 = 262000;  // angles past float's exact range
    const auto x = test::random_floats(size_t{kRows} * kHeads * kD, -3, 3, 5);
    const auto w = test::random_floats(kD, 0.5f, 1.5f, 6);
    DeviceBuffer<float> dx(x), dw(w);
    kernels::bd_norm_rope(dx.get(), dw.get(), kHeads, kRows, pos0, kEps, kTheta, nullptr);
    std::vector<double> want(x.size()), scale(x.size());
    for (int t = 0; t < kRows; ++t)
        for (int h = 0; h < kHeads; ++h) {
            const size_t at = (size_t(t) * kHeads + h) * kD;
            norm_rope_ref(x.data() + at, w, pos0 + t, want.data() + at);
            for (int i = 0; i < kD; ++i)
                scale[at + i] = std::fabs(want[at + i]) + std::fabs(want[at + (i + kD / 2) % kD]);
        }
    CHECK(test::report("norm and rotation", test::worst_relative(dx.download(), want, scale), 1e-5));
}

// Rows at positions 2040 .. 2055 wrap from the ring's end to its start.
void check_store() {
    const int pos0 = 2040;
    const auto k = test::random_floats(size_t{kRows} * kKv * kD, -3, 3, 7);
    const auto v = test::random_floats(size_t{kRows} * kKv * kD, -3, 3, 8);
    const auto w = test::random_floats(kD, 0.5f, 1.5f, 9);
    DeviceBuffer<float> dk(k), dv(v), dw(w);
    DeviceBuffer<uint16_t> kr(std::vector<uint16_t>(size_t{kRing} * kKv * kD, 0)),
        vr(std::vector<uint16_t>(size_t{kRing} * kKv * kD, 0));
    kernels::bd_store_context(dk.get(), dv.get(), dw.get(), kr.get(), vr.get(), kKv, kRows, pos0, kRing, kEps, kTheta,
                              nullptr);
    const auto gk = kr.download(), gv = vr.download();
    double worst = 0;
    for (int t = 0; t < kRows; ++t)
        for (int h = 0; h < kKv; ++h) {
            const size_t at = (size_t(t) * kKv + h) * kD, to = ((size_t(pos0 + t) % kRing) * kKv + h) * kD;
            double want[kD];
            norm_rope_ref(k.data() + at, w, pos0 + t, want);
            for (int i = 0; i < kD; ++i) {
                worst = std::fmax(worst,
                                  std::fabs(fp16_to_f32(gk[to + i]) - want[i]) / std::fmax(std::fabs(want[i]), 1e-2));
                worst = std::fmax(
                    worst, std::fabs(fp16_to_f32(gv[to + i]) - v[at + i]) / std::fmax(std::fabs(v[at + i]), 1e-2));
            }
        }
    CHECK(test::report("context store (F16)", worst, 1e-3));
}

// With a small q every key weighs about the same, so a key let in or left out by the window moves the output by about
// 1 / keys of its scale, well past the tolerance; a larger q tests the softmax.
void check_attention(int pos0, float q_scale) {
    const auto q = test::random_floats(size_t{kRows} * kHeads * kD, -q_scale, q_scale, 10);
    const auto kb = test::random_floats(size_t{kRows} * kKv * kD, -1, 1, 11);
    const auto vb = test::random_floats(size_t{kRows} * kKv * kD, -1, 1, 12);
    const auto kr = random_halves(size_t{kRing} * kKv * kD, 13), vr = random_halves(size_t{kRing} * kKv * kD, 14);
    DeviceBuffer<float> dq(q), dkb(kb), dvb(vb), out(q.size()),
        scratch(static_cast<size_t>(kernels::bd_attention_scratch_floats(kKv)));
    DeviceBuffer<uint16_t> dkr(kr), dvr(vr);
    kernels::bd_attention(dq.get(), dkb.get(), dvb.get(), dkr.get(), dvr.get(), out.get(), kHeads, kKv, kRows, pos0,
                          kRing, kRing, scratch.get(), nullptr);
    std::vector<double> want(q.size()), scale(q.size());
    for (int t = 0; t < kRows; ++t)
        for (int h = 0; h < kHeads; ++h) {
            const int g = h / (kHeads / kKv);
            const float* qq = q.data() + (size_t(t) * kHeads + h) * kD;
            std::vector<double> s;
            std::vector<std::vector<double>> vals;
            const auto key = [&](const auto& kv, const auto& vv, size_t at, auto value) {
                double d = 0;
                for (int i = 0; i < kD; ++i)
                    d += qq[i] * value(kv[at + i]);
                s.push_back(d / std::sqrt(double{kD}));
                std::vector<double> row(kD);
                for (int i = 0; i < kD; ++i)
                    row[size_t(i)] = value(vv[at + i]);
                vals.push_back(row);
            };
            for (int p = std::max(0, pos0 + t - kRing + 1); p < pos0; ++p)
                key(kr, vr, ((size_t(p) % kRing) * kKv + g) * kD, [](uint16_t x) { return double{fp16_to_f32(x)}; });
            for (int j = 0; j < kRows; ++j)
                key(kb, vb, (size_t(j) * kKv + g) * kD, [](float x) { return double{x}; });
            const double mx = *std::max_element(s.begin(), s.end());
            double l = 0;
            for (double& e : s)
                l += e = std::exp(e - mx);
            const size_t at = (size_t(t) * kHeads + h) * kD;
            for (size_t j = 0; j < s.size(); ++j)
                for (int i = 0; i < kD; ++i) {
                    want[at + i] += s[j] / l * vals[j][size_t(i)];
                    scale[at + i] += s[j] / l * std::fabs(vals[j][size_t(i)]);
                }
        }
    char what[64];
    std::snprintf(what, sizeof(what), "attention at %d, q within %g", pos0, q_scale);
    CHECK(test::report(what, test::worst_relative(out.download(), want, scale), 2e-5));
}

void check_top16() {
    const int n = 202048, columns = 3;
    auto x = test::random_floats(size_t{n} * columns, -10, 10, 15);
    for (int c = 0; c < columns; ++c) {  // ties (in one thread's values, one warp's, two warps'): the lower index first
        float* col = x.data() + size_t(c) * n;
        col[n - 1] = col[7] = col[8] = col[1000] = col[1031] = 11.0f;
        col[50] = col[n - 2] = 10.5f;
    }
    DeviceBuffer<float> dx(x), vals(size_t{columns} * kernels::kBdTopK);
    DeviceBuffer<int32_t> ids(size_t{columns} * kernels::kBdTopK);
    kernels::bd_top16(dx.get(), n, columns, ids.get(), vals.get(), nullptr);
    const auto gi = ids.download();
    const auto gv = vals.download();
    bool same = true;
    for (int c = 0; c < columns; ++c) {
        const float* col = x.data() + size_t(c) * n;
        std::vector<int> order(size_t{n});
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + kernels::kBdTopK, order.end(),
                          [&](int a, int b) { return col[a] > col[b] || (col[a] == col[b] && a < b); });
        for (int r = 0; r < kernels::kBdTopK; ++r) {
            const size_t at = size_t(c) * kernels::kBdTopK + r;
            same &= gi[at] == order[size_t(r)] && gv[at] == col[order[size_t(r)]];
        }
    }
    std::printf("%-40s %s\n", "top 16 (ties to the lower index)", same ? "ok" : "FAIL");
    CHECK(same);
}

void check_lattice() {
    const int vocab = 5000, rows = 15, k = kernels::kBdTopK, rank = kernels::kBdRank, row_bytes = rank / 32 * 34;
    std::mt19937 rng(16);
    std::vector<uint8_t> P(size_t{vocab} * row_bytes), S(P.size());
    for (auto* book : {&P, &S})
        for (int r = 0; r < vocab * rank / 32; ++r) {
            uint8_t* b = book->data() + size_t(r) * 34;
            const uint16_t d = static_cast<uint16_t>((5 + rng() % 4) << 10 | (rng() & 0x3ff));  // 2^-10 .. 2^-7
            std::memcpy(b, &d, 2);
            for (int i = 0; i < 32; ++i)
                b[2 + i] = static_cast<uint8_t>(rng());
        }
    std::vector<int32_t> ids(size_t{rows} * k);
    for (int32_t& id : ids)
        id = static_cast<int32_t>(rng() % vocab);
    const int32_t anchor = 4321;
    const auto vals = test::random_floats(size_t{rows} * k, 5, 30, 17);
    const auto gate = test::random_floats(size_t{rows} * rank, -2, 2, 18);
    DeviceBuffer<uint8_t> dP(P), dS(S);
    DeviceBuffer<int32_t> dids(ids);
    DeviceBuffer<float> dvals(vals), dgate(gate), out(size_t{rows} * k * k);
    kernels::bd_lattice(dids.get(), dvals.get(), dgate.get(), anchor, dP.get(), dS.get(), out.get(), rows, nullptr);
    const auto value = [&](const std::vector<uint8_t>& book, int32_t id, int r) {
        const uint8_t* b = book.data() + size_t(id) * row_bytes + r / 32 * 34;
        uint16_t d;
        std::memcpy(&d, b, 2);
        return double{fp16_to_f32(d)} * static_cast<int8_t>(b[2 + r % 32]);
    };
    std::vector<double> want(size_t{rows} * k * k), scale(want.size());
    for (int i = 0; i < rows; ++i)
        for (int a = 0; a < k; ++a)
            for (int c = 0; c < k; ++c) {
                const int32_t pred = i == 0 ? anchor : ids[size_t(i - 1) * k + a], cand = ids[size_t(i) * k + c];
                const size_t at = (size_t(i) * k + a) * k + c;
                want[at] = vals[size_t(i) * k + c];
                scale[at] = std::fabs(want[at]);
                for (int r = 0; r < rank; ++r) {
                    const double term = value(P, pred, r) * gate[size_t(i) * rank + r] * value(S, cand, r);
                    want[at] += term;
                    scale[at] += std::fabs(term);
                }
            }
    CHECK(test::report("selector lattice", test::worst_relative(out.download(), want, scale), 1e-5));
}

}  // namespace

// BlockDraft::Lattice::tree against a frontier scan in double: the most probable node whose parent is taken, in turn,
// in rows 0 .. depth - 1 (all 16 + 256 nodes of two rows when asked for more).
void check_tree(int nodes, int depth, size_t want) {
    constexpr int K = model::BlockDraft::kTop;
    const double temp = model::BlockDraft::kTreeTemperature;
    model::BlockDraft::Lattice lat;
    std::mt19937 rng(7);
    std::normal_distribution<float> normal(0.0f, 2.0f);
    for (float& s : lat.score)
        s = normal(rng);
    for (int i = 0; i < model::BlockDraft::kDrafts * K; ++i)
        lat.cand[static_cast<size_t>(i)] = 1000 + i;  // the token says its row and candidate
    std::vector<model::Drafted> got;
    std::vector<int32_t> parent;
    lat.tree(nodes, depth, got, parent);
    const auto step = [&](int row, int pred, int c) {
        const float* s = lat.score.data() + (row * K + pred) * K;
        double sum = 0;
        for (int j = 0; j < K; ++j)
            sum += std::exp((double(s[j]) - s[c]) / temp);
        return -std::log(sum);
    };
    struct Taken {
        int row, pick;
        double logp;
    };
    std::vector<Taken> taken;
    std::vector<char> mark(static_cast<size_t>((want + 1) * K), 0);  // (parent + 1, pick) taken
    bool same = got.size() == want;
    for (size_t n = 0; same && n < got.size(); ++n) {
        double best = -1e300;
        int best_row = 0, best_pick = 0, best_up = -1;
        for (int up = -1; up < static_cast<int>(taken.size()); ++up) {  // children of the root, then of each taken
            const int row = up < 0 ? 0 : taken[size_t(up)].row + 1;
            if (row == depth)
                continue;
            for (int c = 0; c < K; ++c) {
                const bool in = mark[static_cast<size_t>((up + 1) * K + c)];
                const double lp =
                    (up < 0 ? 0.0 : taken[size_t(up)].logp) + step(row, up < 0 ? 0 : taken[size_t(up)].pick, c);
                if (!in && lp > best)
                    best = lp, best_row = row, best_pick = c, best_up = up;
            }
        }
        same &= got[n].token == 1000 + best_row * K + best_pick && parent[n] == best_up &&
                std::abs(std::log(double(got[n].prob)) -
                         step(best_row, best_up < 0 ? 0 : taken[size_t(best_up)].pick, best_pick)) < 1e-5;
        taken.push_back({best_row, best_pick, best});
        mark[static_cast<size_t>((best_up + 1) * K + best_pick)] = 1;
    }
    std::printf("%-40s %s\n",
                ("tree of " + std::to_string(want) + " nodes in " + std::to_string(depth) + " rows").c_str(),
                same ? "ok" : "FAIL");
    CHECK(same);
}

int main() {
    try {
        check_conv();
        check_norm_rope();
        check_store();
        for (int pos0 : {0, 900, 5000})
            for (float q_scale : {0.01f, 0.3f})
                check_attention(pos0, q_scale);
        check_top16();
        check_lattice();
        check_tree(63, model::BlockDraft::kDrafts, 63);
        check_tree(300, 2, 16 + 16 * 16);
        TORCH_CUDA_CHECK(cudaDeviceSynchronize());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "block_draft_test: %s\n", e.what());
        return 1;
    }
    return test::test_exit_code();
}

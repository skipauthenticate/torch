// Parity of the vision encoder's kernels (src/kernels/vision) with scalar double references, and of the rotary
// kernels' M-RoPE positions (kernels/attention/mrope.h) with Hugging Face's rule written out on the CPU: rope_neox on
// a sequence with two images (text, image tokens, text between and after), and bitwise the plain rotation when the
// sequence has no images.
#include "kernels/vision/vision.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <string>

#include "../unit/check.h"
#include "device.h"
#include "kernels/attention/attention.h"
#include "kernels/attention/mrope.h"

using namespace torch;
using test::DeviceBuffer;

namespace {

float from_f16(uint16_t bits) {
    return static_cast<float>(std::bit_cast<_Float16>(bits));
}

// The patch values: bit for bit the processor's rescale and normalization, in merge order.
void check_patches() {
    const int w = 96, h = 64, cols = w / 16;
    std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3);
    for (size_t i = 0; i < rgb.size(); ++i)
        rgb[i] = static_cast<uint8_t>((i * 131 + 7) % 256);
    DeviceBuffer<uint8_t> d_rgb(rgb);
    const int patches = (w / 16) * (h / 16);
    DeviceBuffer<float> out(static_cast<size_t>(patches) * 768);
    kernels::vision_patches(d_rgb.get(), w, h, out.get(), nullptr);
    const std::vector<float> got = out.download();
    int wrong = 0;
    for (int p = 0; p < patches; ++p) {
        const int row = kernels::patch_row(p, cols), col = kernels::patch_col(p, cols);
        // merge order: windows of 2 x 2 row-major, then the window's patches row-major
        CHECK(row == (p / 4) / (cols / 2) * 2 + (p % 4) / 2 && col == (p / 4) % (cols / 2) * 2 + p % 2);
        for (int c = 0; c < 3; ++c)
            for (int y = 0; y < 16; ++y)
                for (int x = 0; x < 16; ++x) {
                    const uint8_t v = rgb[(static_cast<size_t>(row * 16 + y) * w + col * 16 + x) * 3 + c];
                    const float want = (static_cast<float>(v) * (1.0f / 255.0f) - 0.5f) / 0.5f;
                    wrong += std::bit_cast<uint32_t>(got[static_cast<size_t>(p) * 768 + c * 256 + y * 16 + x]) !=
                             std::bit_cast<uint32_t>(want);
                }
    }
    std::printf("%-40s %d values differ %s\n", "vision_patches (bitwise)", wrong, wrong ? "FAIL" : "ok");
    CHECK(wrong == 0);
}

void check_linear() {
    const int rows = 100, m = 136, k = 768;
    const std::vector<float> a = test::random_floats(static_cast<size_t>(rows) * k, -1, 1, 1);
    const std::vector<float> b = test::random_floats(static_cast<size_t>(m) * k, -0.1f, 0.1f, 2);
    const std::vector<float> bias = test::random_floats(static_cast<size_t>(m), -1, 1, 3);
    DeviceBuffer<float> da(a), db(b), dbias(bias), dy(static_cast<size_t>(rows) * m);
    kernels::vision_linear_f32(da.get(), rows, db.get(), m, k, dbias.get(), dy.get(), nullptr);
    std::vector<double> want(static_cast<size_t>(rows) * m), mag(want.size());
    for (int n = 0; n < rows; ++n)
        for (int j = 0; j < m; ++j) {
            double s = bias[static_cast<size_t>(j)], g = std::fabs(bias[static_cast<size_t>(j)]);
            for (int q = 0; q < k; ++q) {
                const double p = double{a[static_cast<size_t>(n) * k + q]} * b[static_cast<size_t>(j) * k + q];
                s += p, g += std::fabs(p);
            }
            want[static_cast<size_t>(n) * m + j] = s, mag[static_cast<size_t>(n) * m + j] = g;
        }
    CHECK(test::report("vision_linear_f32 100 x 136 x 768", test::worst_relative(dy.download(), want, mag), 2e-6));
}

// The bilinear resampling with aligned corners, in double from the same taps.
void check_positions() {
    const int side = 6, rows = 4, cols = 6, dim = 40;
    const std::vector<float> table = test::random_floats(static_cast<size_t>(side) * side * dim, -1, 1, 4);
    const int patches = rows * cols;
    std::vector<float> x = test::random_floats(static_cast<size_t>(patches) * dim, -1, 1, 5);
    DeviceBuffer<float> dx(x), dt(table);
    kernels::vision_add_positions(dx.get(), dt.get(), side, rows, cols, dim, nullptr);
    std::vector<double> want(x.size()), mag(x.size(), 1.0);
    for (int p = 0; p < patches; ++p) {
        const int r = kernels::patch_row(p, cols), c = kernels::patch_col(p, cols);
        const double sr = r * double(side - 1) / (rows - 1), sc = c * double(side - 1) / (cols - 1);
        const int r0 = static_cast<int>(sr), c0 = static_cast<int>(sc);
        const int r1 = std::min(r0 + 1, side - 1), c1 = std::min(c0 + 1, side - 1);
        const double fr = sr - r0, fc = sc - c0;
        for (int d = 0; d < dim; ++d) {
            const auto t = [&](int rr, int cc) { return double{table[static_cast<size_t>(rr * side + cc) * dim + d]}; };
            want[static_cast<size_t>(p) * dim + d] = x[static_cast<size_t>(p) * dim + d] +
                                                     (1 - fr) * (1 - fc) * t(r0, c0) + (1 - fr) * fc * t(r0, c1) +
                                                     fr * (1 - fc) * t(r1, c0) + fr * fc * t(r1, c1);
        }
    }
    CHECK(test::report("vision_add_positions 4 x 6 from 6 x 6", test::worst_relative(dx.download(), want, mag), 1e-6));
}

void check_layer_norm() {
    const int rows = 5, n = 1152;
    std::vector<float> x = test::random_floats(static_cast<size_t>(rows) * n, -3, 3, 6);
    x[17] = 600.0f;  // a massive activation, as the encoder's later blocks have
    const std::vector<float> w = test::random_floats(n, 0.5f, 1.5f, 7), b = test::random_floats(n, -1, 1, 8);
    DeviceBuffer<float> dx(x), dw(w), db(b), dy(x.size());
    kernels::vision_layer_norm(dx.get(), dw.get(), db.get(), dy.get(), rows, n, 1e-6f, nullptr);
    std::vector<double> want(x.size()), mag(x.size());
    for (int r = 0; r < rows; ++r) {
        double mean = 0, var = 0;
        for (int i = 0; i < n; ++i)
            mean += x[static_cast<size_t>(r) * n + i];
        mean /= n;
        for (int i = 0; i < n; ++i)
            var += std::pow(x[static_cast<size_t>(r) * n + i] - mean, 2);
        const double scale = 1 / std::sqrt(var / n + 1e-6);
        for (int i = 0; i < n; ++i) {
            const double z = (x[static_cast<size_t>(r) * n + i] - mean) * scale;
            want[static_cast<size_t>(r) * n + i] = z * w[static_cast<size_t>(i)] + b[static_cast<size_t>(i)];
            mag[static_cast<size_t>(r) * n + i] =
                std::fabs(z * w[static_cast<size_t>(i)]) + std::fabs(b[static_cast<size_t>(i)]) + 1e-3;
        }
    }
    CHECK(test::report("vision_layer_norm 5 x 1152", test::worst_relative(dy.download(), want, mag), 1e-5));
}

void check_bias_act() {
    const int rows = 72, columns = 9;
    const std::vector<float> y = test::random_floats(static_cast<size_t>(rows) * columns, -6, 6, 9);
    const std::vector<float> bias = test::random_floats(rows, -1, 1, 10),
                             res = test::random_floats(y.size(), -2, 2, 11);
    const char* names[] = {"none", "gelu_tanh", "gelu_erf"};
    for (int a = 0; a < 3; ++a) {
        const auto act = static_cast<kernels::VisionAct>(a);
        DeviceBuffer<float> dy(y), db(bias), dr(res);
        kernels::vision_bias_act(dy.get(), db.get(), rows, columns, act, a == 0 ? dr.get() : nullptr, nullptr);
        std::vector<double> want(y.size()), mag(y.size(), 1.0);
        for (size_t i = 0; i < y.size(); ++i) {
            const double v = double{y[i]} + bias[i % rows];
            want[i] = a == 0   ? v + res[i]
                      : a == 1 ? 0.5 * v * (1 + std::tanh(std::sqrt(2 / M_PI) * (v + 0.044715 * v * v * v)))
                               : 0.5 * v * (1 + std::erf(v / std::sqrt(2.0)));
        }
        CHECK(test::report((std::string("vision_bias_act ") + names[a]).c_str(),
                           test::worst_relative(dy.download(), want, mag), 2e-6));
    }
}

// The 2-D rotation in double, then F16 like the kernel's outputs.
void check_rope_split() {
    const int rows = 4, cols = 6, patches = rows * cols, heads = 3, pad = 64;
    const std::vector<float> qkv = test::random_floats(static_cast<size_t>(patches) * 3 * heads * 72, -4, 4, 12);
    DeviceBuffer<float> dqkv(qkv);
    DeviceBuffer<uint16_t> q16(static_cast<size_t>(heads) * pad * 80), k16(q16.bytes() / 2),
        v16(static_cast<size_t>(heads) * pad * 72);
    kernels::vision_rope_split(dqkv.get(), q16.get(), k16.get(), v16.get(), patches, pad, cols, heads, 10000.0f,
                               nullptr);
    const std::vector<uint16_t> gq = q16.download(), gk = k16.download(), gv = v16.download();
    double worst = 0;
    for (int p = 0; p < patches; ++p)
        for (int h = 0; h < heads; ++h)
            for (int part = 0; part < 3; ++part) {
                const float* x = &qkv[(static_cast<size_t>(p) * 3 + part) * heads * 72 + h * 72];
                for (int d = 0; d < 72; ++d) {
                    const int i = d % 36;
                    const int pos = i < 18 ? kernels::patch_row(p, cols) : kernels::patch_col(p, cols);
                    const double theta = pos * std::pow(10000.0, -2.0 * (i % 18) / 36);
                    const double x0 = x[i], x1 = x[i + 36];
                    double want = part == 2 ? x[d]
                                  : d < 36  ? x0 * std::cos(theta) - x1 * std::sin(theta)
                                            : x0 * std::sin(theta) + x1 * std::cos(theta);
                    const size_t at = static_cast<size_t>(h * pad + p) * (part == 2 ? 72 : 80) + d;
                    const float got = from_f16((part == 0 ? gq : part == 1 ? gk : gv)[at]);
                    worst = std::max(worst, std::fabs(got - want) / (std::fabs(x0) + std::fabs(x1) + 1e-3));
                }
            }
    CHECK(test::report("vision_rope_split (F16 outputs)", worst, 1.2e-3));
}

// Softmax attention in double on the kernel's F16 inputs, for a patch count that leaves a partial key tile.
void check_attention(int patches, int heads) {
    const int pad = (patches + 63) / 64 * 64;
    std::vector<uint16_t> q(static_cast<size_t>(heads) * pad * 80), k(q.size()),
        v(static_cast<size_t>(heads) * pad * 72);
    const std::vector<float> rq = test::random_floats(q.size(), -2, 2, 13),
                             rk = test::random_floats(k.size(), -2, 2, 14);
    const std::vector<float> rv = test::random_floats(v.size(), -2, 2, 15);
    const auto f16 = [](float x) { return std::bit_cast<uint16_t>(static_cast<_Float16>(x)); };
    for (int h = 0; h < heads; ++h)
        for (int p = 0; p < patches; ++p)
            for (int d = 0; d < 72; ++d) {
                const size_t a = static_cast<size_t>(h * pad + p) * 80 + d,
                             b = static_cast<size_t>(h * pad + p) * 72 + d;
                q[a] = f16(rq[a]), k[a] = f16(rk[a]), v[b] = f16(rv[b]);
            }
    DeviceBuffer<uint16_t> dq(q), dk(k), dv(v);
    DeviceBuffer<float> out(static_cast<size_t>(patches) * heads * 72);
    const float scale = 1.0f / std::sqrt(72.0f);
    kernels::attention_vision(dq.get(), dk.get(), dv.get(), out.get(), patches, pad, heads, scale, nullptr);
    std::vector<double> want(static_cast<size_t>(patches) * heads * 72), mag(want.size());
    std::vector<double> s(static_cast<size_t>(patches));
    for (int h = 0; h < heads; ++h)
        for (int i = 0; i < patches; ++i) {
            double mx = -INFINITY, sum = 0;
            for (int j = 0; j < patches; ++j) {
                double dot = 0;
                for (int d = 0; d < 72; ++d)
                    dot += double{from_f16(q[static_cast<size_t>(h * pad + i) * 80 + d])} *
                           from_f16(k[static_cast<size_t>(h * pad + j) * 80 + d]);
                s[static_cast<size_t>(j)] = dot * scale, mx = std::max(mx, dot * scale);
            }
            for (double& x : s)
                sum += (x = std::exp(x - mx));
            for (int d = 0; d < 72; ++d) {
                double o = 0, g = 0;
                for (int j = 0; j < patches; ++j) {
                    const double vj = from_f16(v[static_cast<size_t>(h * pad + j) * 72 + d]);
                    o += s[static_cast<size_t>(j)] * vj, g += s[static_cast<size_t>(j)] * std::fabs(vj);
                }
                want[(static_cast<size_t>(i) * heads + h) * 72 + d] = o / sum;
                mag[(static_cast<size_t>(i) * heads + h) * 72 + d] = g / sum;
            }
        }
    const std::string what = "attention_vision " + std::to_string(patches) + " patches";
    CHECK(test::report(what.c_str(), test::worst_relative(out.download(), want, mag), 2e-3));
}

// Hugging Face's get_rope_index on a sequence: text one position at a time, each image (t, h, w) from where it
// starts, the text after it from start + max(rows, cols).
struct Pos {
    int t, h, w;
};
std::vector<Pos> positions(int length, const std::vector<kernels::MropeImage>& images) {
    std::vector<Pos> out;
    int at = 0;
    for (int i = 0; i < length;) {
        const kernels::MropeImage* im = nullptr;
        for (const auto& m : images)
            if (m.start == i)
                im = &m;
        if (!im) {
            out.push_back({at, at, at}), ++at, ++i;
            continue;
        }
        for (int j = 0; j < im->rows * im->cols; ++j)
            out.push_back({at, at + j / im->cols, at + j % im->cols});
        at += std::max(im->rows, im->cols), i += im->rows * im->cols;
    }
    return out;
}

void check_mrope() {
    const int n_rot = 64, heads = 2, length = 70;
    const float base = 1e7f;
    // two images: 3 x 5 tokens from index 4, 4 x 2 from index 22
    kernels::Mrope m{};
    m.count = 2, m.sections[0] = 11, m.sections[1] = 11, m.sections[2] = 10;
    m.images[0] = {4, 3, 5, 0};
    m.images[1] = {22, 4, 2, 5 - 15};
    m.end = 30, m.delta_end = (5 - 15) + (4 - 8);
    const std::vector<Pos> want_pos = positions(length, {m.images[0], m.images[1]});
    DeviceBuffer<kernels::Mrope> dm(std::vector<kernels::Mrope>{m});
    kernels::Mrope none{};
    none.sections[0] = 11, none.sections[1] = 11, none.sections[2] = 10;
    DeviceBuffer<kernels::Mrope> dnone(std::vector<kernels::Mrope>{none});
    double worst = 0;
    int plain_differs = 0;
    for (int index = 0; index < length; ++index) {
        const std::vector<float> x = test::random_floats(static_cast<size_t>(heads) * 256, -2, 2, 100 + index);
        DeviceBuffer<float> dx(x), dplain(x), dzero(x);
        DeviceBuffer<int32_t> dpos(std::vector<int32_t>{index});
        kernels::rope_neox(dx.get(), 256, heads, n_rot, dpos.get(), base, nullptr, dm.get());
        kernels::rope_neox(dplain.get(), 256, heads, n_rot, dpos.get(), base, nullptr);
        kernels::rope_neox(dzero.get(), 256, heads, n_rot, dpos.get(), base, nullptr, dnone.get());
        const std::vector<float> got = dx.download(), plain = dplain.download(), zero = dzero.download();
        plain_differs += std::memcmp(plain.data(), zero.data(), plain.size() * 4) != 0;
        for (int h = 0; h < heads; ++h)
            for (int i = 0; i < n_rot / 2; ++i) {
                // interleaved sections: height for i % 3 == 1 below 33, width for i % 3 == 2 below 30, else time
                const Pos& p = want_pos[static_cast<size_t>(index)];
                const int axis = i % 3 == 1 && i < 33 ? p.h : i % 3 == 2 && i < 30 ? p.w : p.t;
                const double theta = axis * std::pow(double{base}, -2.0 * i / n_rot);
                const double x0 = x[static_cast<size_t>(h) * 256 + i], x1 = x[static_cast<size_t>(h) * 256 + i + 32];
                const double w0 = x0 * std::cos(theta) - x1 * std::sin(theta);
                const double w1 = x0 * std::sin(theta) + x1 * std::cos(theta);
                const double scale = (std::fabs(x0) + std::fabs(x1)) * (1 + axis);
                worst = std::max({worst, std::fabs(got[static_cast<size_t>(h) * 256 + i] - w0) / scale,
                                  std::fabs(got[static_cast<size_t>(h) * 256 + i + 32] - w1) / scale});
            }
    }
    CHECK(test::report("rope_neox M-RoPE, two images", worst, 1e-6));
    std::printf("%-40s %d positions differ %s\n", "rope_neox, no images = plain (bitwise)", plain_differs,
                plain_differs ? "FAIL" : "ok");
    CHECK(plain_differs == 0);
}

}  // namespace

int main() {
    check_patches();
    check_linear();
    check_positions();
    check_layer_norm();
    check_bias_act();
    check_rope_split();
    check_attention(100, 2);
    check_attention(936, 2);
    check_mrope();
    return test::test_exit_code();
}

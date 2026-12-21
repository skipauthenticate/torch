// Parity of the decode window kernels (src/kernels/window): tile_q8_0's layout byte for byte; window_q8 bit for bit
// the CPU form of the contract (window.h) for every column at widths 1 to 64, on Glimmer's row widths, with several
// parts and tile counts odd and even in one launch; window_swiglu_q8 bitwise window_q8, swiglu, quantize_q8 and
// q8_to_columns; window_q4 the same way on uniform Q4_K re-laid in place, quantize_q8_blocks bitwise its CPU form,
// tile_q4_k refusing a non-uniform matrix untouched; and window_attention within 3e-2 of an F64 softmax, every column
// bitwise the same in windows of 1 to 64 columns, a tree's columns bitwise their branches replayed as chains, paged
// bitwise unpaged, its Q8 output bitwise quantize_q8 and q8_to_columns of its F32 one, which is the same without it;
// chunk_attention bitwise window_attention in windows of 64 columns, as a prompt chunk ran before it.
#include "kernels/window/window.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "../unit/check.h"
#include "device.h"
#include "formats/dequant.h"
#include "kernels/gemm/gemm.h"
#include "kernels/gemv/gemv.h"
#include "kernels/moe/moe.h"

using namespace torch;
using kernels::BlockQ8;
using test::DeviceBuffer;

namespace {

constexpr int kWidths[] = {1, 2, 3, 7, 8, 9, 15, 16, 17, 24, 31, 32, 33, 47, 63, 64};
constexpr int kChunkWidths[] = {1, 65, 130};  // the chunk kernels': one, part of one and two column tiles of 128

// GGUF Q8_0 rows: random int8 (-128 included) and F16 scales of both signs over 2^-14 .. 2^5.
std::vector<uint8_t> random_q8_0(int rows, int cols, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> m(static_cast<size_t>(rows) * cols / 32 * 34);
    for (size_t b = 0; b < m.size(); b += 34) {
        const uint32_t r = static_cast<uint32_t>(rng());
        const auto d = static_cast<uint16_t>((r & 1) << 15 | ((r >> 1) % 20 + 1) << 10 | ((r >> 6) & 0x3ff));
        std::memcpy(&m[b], &d, 2);
        for (int k = 0; k < 32; ++k)
            m[b + 2 + static_cast<size_t>(k)] = static_cast<uint8_t>(rng());
    }
    return m;
}

// The tiled layout of window.h, written plainly.
std::vector<uint8_t> tiled(const std::vector<uint8_t>& raw, int rows, int cols) {
    const int units = cols / 32;
    const size_t row_bytes = size_t{34} * units;
    std::vector<uint8_t> out(raw.size());
    for (int T = 0; T < rows / 16; ++T)
        for (int j = 0; j < units / 4; ++j) {
            uint8_t* o = out.data() + static_cast<size_t>(T) * 544 * units + static_cast<size_t>(j) * 2176;
            const auto at = [&](int row, int u) { return raw.data() + (16 * size_t(T) + row) * row_bytes + 34 * u; };
            for (int i = 0; i < 4; ++i)
                for (int l = 0; l < 32; ++l) {
                    const int g = l / 4, t = l % 4, u = 4 * j + i;
                    uint8_t* f = o + 512 * i + 16 * l;
                    for (int k = 0; k < 4; ++k) {
                        f[k] = at(g, u)[2 + 4 * t + k], f[4 + k] = at(g + 8, u)[2 + 4 * t + k];
                        f[8 + k] = at(g, u)[18 + 4 * t + k], f[12 + k] = at(g + 8, u)[18 + 4 * t + k];
                    }
                }
            for (int g = 0; g < 8; ++g)
                for (int i = 0; i < 4; ++i) {
                    std::memcpy(o + 2048 + 16 * g + 4 * i, at(g, 4 * j + i), 2);
                    std::memcpy(o + 2048 + 16 * g + 4 * i + 2, at(g + 8, 4 * j + i), 2);
                }
        }
    return out;
}

float f16(uint16_t h) {
    return static_cast<float>(std::bit_cast<__fp16>(h));
}

// Activations as the engine makes them (quantize_q8), `columns` columns: blocks [c][u].
struct Activations {
    int columns;
    std::vector<BlockQ8> blocks;
    DeviceBuffer<BlockQ8> device;
    Activations(int cols, uint32_t seed, int n) : columns(n), device(static_cast<size_t>(cols) / 32 * n) {
        DeviceBuffer<float> x(test::random_floats(static_cast<size_t>(cols) * n, -3.0f, 3.0f, seed));
        kernels::quantize_q8(x.get(), int64_t{cols} * n, device.get(), nullptr);
        blocks = device.download();
    }
};

// The contract on the CPU: y[c][r] for all of x's columns.
std::vector<float> reference(const std::vector<uint8_t>& raw, int rows, int cols, const Activations& x) {
    const int units = cols / 32, n = x.columns;
    std::vector<float> y(static_cast<size_t>(rows) * n);
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < n; ++c) {
            float acc = 0.0f;
            for (int u = 0; u < units; ++u) {
                const uint8_t* b = raw.data() + (static_cast<size_t>(r) * units + u) * 34;
                const BlockQ8& xb = x.blocks[static_cast<size_t>(c) * units + u];
                uint16_t dw;
                std::memcpy(&dw, b, 2);
                int isum = 0;
                for (int k = 0; k < 32; ++k)
                    isum += static_cast<int8_t>(b[2 + k]) * xb.q[k];
                const float t = f16(dw) * static_cast<float>(isum);
                acc = std::fmaf(f16(xb.d), t, acc);
            }
            y[static_cast<size_t>(c) * rows + r] = acc;
        }
    return y;
}

// The first `columns` columns as Q8Columns.
struct Columns {
    DeviceBuffer<uint8_t> memory;
    kernels::Q8Columns x;
    Columns(const Activations& a, int units, int columns)
        : memory(kernels::q8_columns_bytes(units, columns)), x(kernels::q8_columns_at(memory.get(), units, columns)) {
        kernels::q8_to_columns(a.device.get(), x, nullptr);
    }
};

bool same_bits(const float* a, const float* b, size_t n) {
    return std::memcmp(a, b, n * sizeof(float)) == 0;
}

// Two Q8Columns of `units` units and n columns (downloaded) hold the same q and d in every cell.
bool same_cells(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, int units, int n) {
    const auto stride = static_cast<size_t>(kernels::gemm_padded_columns(n));
    const size_t q_bytes = size_t{32} * static_cast<size_t>(units) * stride;
    for (size_t v = 0; v < static_cast<size_t>(units); ++v)
        for (size_t c = 0; c < static_cast<size_t>(n); ++c) {
            const size_t cell = v * stride + c;
            if (std::memcmp(&a[cell * 32], &b[cell * 32], 32) != 0 ||
                std::memcmp(&a[q_bytes + 4 * cell], &b[q_bytes + 4 * cell], 4) != 0)
                return false;
        }
    return true;
}

// Parts of the given row counts sharing one input of `cols` values, re-laid through a scratch of 3 tiles: window_q8 at
// widths 1-64 and chunk_q8 at kChunkWidths.
void check_products(const std::vector<int>& rows, int cols, uint32_t seed) {
    const int units = cols / 32;
    Activations x(cols, seed, kChunkWidths[std::size(kChunkWidths) - 1]);
    std::vector<std::vector<uint8_t>> raw;
    std::vector<std::vector<float>> want;
    std::vector<std::unique_ptr<DeviceBuffer<uint8_t>>> w;
    DeviceBuffer<uint8_t> scratch(size_t{3} * 17 * cols);
    bool layout = true;
    for (size_t p = 0; p < rows.size(); ++p) {
        raw.push_back(random_q8_0(rows[p], cols, seed + 1 + static_cast<uint32_t>(p)));
        want.push_back(reference(raw[p], rows[p], cols, x));
        w.push_back(std::make_unique<DeviceBuffer<uint8_t>>(raw[p]));
        kernels::tile_q8_0(w[p]->get(), rows[p], cols, scratch.get(), scratch.bytes(), nullptr);
        layout = layout && w[p]->download() == tiled(raw[p], rows[p], cols);
    }
    CHECK(layout);
    int failed = 0, chunk_failed = 0;
    const auto check = [&](int n, bool chunk) {
        Columns xc(x, units, n);
        std::vector<std::unique_ptr<DeviceBuffer<float>>> y;
        std::vector<kernels::WindowPart> parts;
        for (size_t p = 0; p < rows.size(); ++p) {
            y.push_back(std::make_unique<DeviceBuffer<float>>(static_cast<size_t>(rows[p]) * n));
            parts.push_back({w[p]->get(), rows[p], y[p]->get()});
        }
        (chunk ? kernels::chunk_q8 : kernels::window_q8)(parts.data(), static_cast<int>(parts.size()), cols, xc.x,
                                                         nullptr);
        for (size_t p = 0; p < rows.size(); ++p)
            if (!same_bits(y[p]->download().data(), want[p].data(), static_cast<size_t>(rows[p]) * n)) {
                std::printf("  %s part %zu (%d rows) differs at %d columns\n", chunk ? "chunk_q8" : "window_q8", p,
                            rows[p], n);
                ++(chunk ? chunk_failed : failed);
            }
    };
    for (const int n : kWidths)
        check(n, false);
    for (const int n : kChunkWidths)
        check(n, true);
    std::string what = "window_q8 cols " + std::to_string(cols) + ", rows";
    for (const int r : rows)
        what += " " + std::to_string(r);
    std::printf("%-56s layout %s, widths 1-64 %s, chunks %s\n", what.c_str(), layout ? "ok" : "FAIL",
                failed ? "FAIL" : "ok", chunk_failed ? "FAIL" : "ok");
    CHECK(failed == 0);
    CHECK(chunk_failed == 0);
}

// The SwiGLU launch against its parts: window_q8 of both matrices, swiglu, quantize_q8, q8_to_columns; the chunk one
// at kChunkWidths against the same with chunk_q8.
void check_swiglu(int rows, int cols, uint32_t seed) {
    const int units = cols / 32, hu = rows / 32;
    Activations x(cols, seed, kChunkWidths[std::size(kChunkWidths) - 1]);
    DeviceBuffer<uint8_t> gate(random_q8_0(rows, cols, seed + 1)), up(random_q8_0(rows, cols, seed + 2)),
        scratch(size_t{17} * cols);
    kernels::tile_q8_0(gate.get(), rows, cols, scratch.get(), scratch.bytes(), nullptr);
    kernels::tile_q8_0(up.get(), rows, cols, scratch.get(), scratch.bytes(), nullptr);
    int failed = 0, chunk_failed = 0;
    const auto check = [&](int n, bool chunk) {
        Columns xc(x, units, n);
        const size_t cells = static_cast<size_t>(rows) * n;
        DeviceBuffer<float> g(cells), u(cells), h(cells);
        const kernels::WindowPart parts[2] = {{gate.get(), rows, g.get()}, {up.get(), rows, u.get()}};
        (chunk ? kernels::chunk_q8 : kernels::window_q8)(parts, 2, cols, xc.x, nullptr);
        kernels::swiglu(g.get(), u.get(), h.get(), static_cast<int>(cells), nullptr);
        DeviceBuffer<BlockQ8> hb(cells / 32);
        kernels::quantize_q8(h.get(), static_cast<int64_t>(cells), hb.get(), nullptr);
        DeviceBuffer<uint8_t> want_m(kernels::q8_columns_bytes(hu, n)), got_m(kernels::q8_columns_bytes(hu, n));
        const kernels::Q8Columns want = kernels::q8_columns_at(want_m.get(), hu, n),
                                 got = kernels::q8_columns_at(got_m.get(), hu, n);
        kernels::q8_to_columns(hb.get(), want, nullptr);
        (chunk ? kernels::chunk_swiglu_q8 : kernels::window_swiglu_q8)(gate.get(), up.get(), rows, cols, xc.x, got,
                                                                       nullptr);
        if (!same_cells(want_m.download(), got_m.download(), hu, n)) {
            std::printf("  %s %dx%d differs at %d columns\n", chunk ? "chunk_swiglu_q8" : "window_swiglu_q8", rows,
                        cols, n);
            ++(chunk ? chunk_failed : failed);
        }
    };
    for (const int n : kWidths)
        check(n, false);
    for (const int n : kChunkWidths)
        check(n, true);
    std::printf("%-56s widths 1-64 %s, chunks %s\n",
                ("window_swiglu_q8 " + std::to_string(rows) + "x" + std::to_string(cols)).c_str(),
                failed ? "FAIL" : "ok", chunk_failed ? "FAIL" : "ok");
    CHECK(failed == 0);
    CHECK(chunk_failed == 0);
}

// ---- 4-bit products
// --------------------------------------------------------------------------------------------------

// GGUF Q4_K rows with uniform super-blocks, as UD-Q4_K_XL's: one scale and one min (0 .. 63) for all 8 sub-blocks,
// random codes, F16 d and dmin of both signs over 2^-14 .. 2^5.
std::vector<uint8_t> random_q4_k(int rows, int cols, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> m(static_cast<size_t>(rows) * cols / 256 * 144);
    for (size_t b = 0; b < m.size(); b += 144) {
        for (int h = 0; h < 2; ++h) {
            const uint32_t r = static_cast<uint32_t>(rng());
            const auto v = static_cast<uint16_t>((r & 1) << 15 | ((r >> 1) % 20 + 1) << 10 | ((r >> 6) & 0x3ff));
            std::memcpy(&m[b + 2 * static_cast<size_t>(h)], &v, 2);
        }
        const auto sc = static_cast<uint8_t>(rng() % 64), mn = static_cast<uint8_t>(rng() % 64);
        uint8_t* q = &m[b + 4];  // k_scale_min's packing, every scale sc and every min mn
        for (int j = 0; j < 4; ++j) {
            q[j] = static_cast<uint8_t>(sc | (sc >> 4) << 6);
            q[j + 4] = static_cast<uint8_t>(mn | (mn >> 4) << 6);
            q[j + 8] = static_cast<uint8_t>((sc & 0xf) | (mn & 0xf) << 4);
        }
        for (size_t k = 0; k < 128; ++k)
            m[b + 16 + k] = static_cast<uint8_t>(rng());
    }
    return m;
}

// `columns` columns of activations and their blocks of 256 as the contract makes them, on the CPU: x and q
// [c][cols], s and e [c][cols / 256]. Column 5 starts with a block of zeros.
struct Blocks {
    int columns;
    std::vector<float> x, s, e;
    std::vector<int8_t> q;
    Blocks(int cols, uint32_t seed, int n)
        : columns(n), x(test::random_floats(static_cast<size_t>(cols) * static_cast<size_t>(n), -3.0f, 3.0f, seed)) {
        std::fill_n(x.begin() + 5 * cols, 256, 0.0f);
        for (size_t b = 0; b < x.size() / 256; ++b) {
            float amax = 0.0f;
            for (size_t k = 0; k < 256; ++k)
                amax = std::max(amax, std::fabs(x[256 * b + k]));
            const auto sb = static_cast<float>(static_cast<__fp16>(std::max(amax / 127.0f, 0x1p-24f)));
            int sum = 0;
            for (size_t k = 0; k < 256; ++k) {
                const int v = static_cast<int>(std::clamp(std::rint(x[256 * b + k] / sb), -127.0f, 127.0f));
                q.push_back(static_cast<int8_t>(v));
                sum += v;
            }
            s.push_back(sb);
            e.push_back(static_cast<float>(sum));
        }
    }
};

// The 4-bit contract on the CPU: y[c][r] for all of x's columns.
std::vector<float> reference_q4(const std::vector<uint8_t>& raw, int rows, int cols, const Blocks& x) {
    const int groups = cols / 256, n = x.columns;
    std::vector<float> y(static_cast<size_t>(rows) * n);
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < n; ++c) {
            float acc = 0.0f;
            for (int j = 0; j < groups; ++j) {
                const uint8_t* b = raw.data() + (static_cast<size_t>(r) * groups + j) * 144;
                uint16_t d, dmin;
                std::memcpy(&d, b, 2);
                std::memcpy(&dmin, b + 2, 2);
                int sc = 0, mn = 0;
                k_scale_min(b + 4, 0, sc, mn);
                const float ds = f16(d) * static_cast<float>(sc), ndm = -(f16(dmin) * static_cast<float>(mn));
                const int8_t* xq = x.q.data() + static_cast<size_t>(c) * cols + 256 * static_cast<size_t>(j);
                int i1 = 0;
                for (int k = 0; k < 256; ++k) {
                    const uint8_t byte = b[16 + 32 * (k / 64) + k % 32];
                    i1 += (k % 64 < 32 ? byte & 15 : byte >> 4) * xq[k];
                }
                const size_t blk = static_cast<size_t>(c) * groups + j;
                const auto u = static_cast<float>(static_cast<double>(ds) * i1);  // the product is exact in F64
                acc = std::fmaf(x.s[blk], std::fmaf(ndm, x.e[blk], u), acc);
            }
            y[static_cast<size_t>(c) * rows + r] = acc;
        }
    return y;
}

// A downloaded Q8Blocks of the first n columns holds the CPU's q, s and e.
bool same_blocks(const std::vector<uint8_t>& m, const Blocks& x, int cols, int n) {
    const int units = cols / 32, groups = cols / 256;
    const auto stride = static_cast<size_t>(kernels::gemm_padded_columns(n));
    const uint8_t* s = m.data() + size_t{32} * static_cast<size_t>(units) * stride;
    const uint8_t* e = s + sizeof(float) * static_cast<size_t>(groups) * stride;
    for (size_t c = 0; c < static_cast<size_t>(n); ++c) {
        for (size_t u = 0; u < static_cast<size_t>(units); ++u)
            for (size_t k = 0; k < 32; ++k) {
                const size_t w = k / 4, at = 4 * (w < 4 ? 2 * w : 2 * w - 7) + k % 4;  // words 0, 4, 1, 5, ...
                if (static_cast<int8_t>(m[(u * stride + c) * 32 + at]) != x.q[c * cols + 32 * u + k])
                    return false;
            }
        for (size_t j = 0; j < static_cast<size_t>(groups); ++j)
            if (std::memcmp(s + 4 * (j * stride + c), &x.s[c * groups + j], 4) != 0 ||
                std::memcmp(e + 4 * (j * stride + c), &x.e[c * groups + j], 4) != 0)
                return false;
    }
    return true;
}

// Parts of the given row counts sharing one input of `cols` values, re-laid in place through a scratch of 3 tiles:
// window_q4 at widths 1-64 and chunk_q4 at kChunkWidths.
void check_q4(const std::vector<int>& rows, int cols, uint32_t seed) {
    const int units = cols / 32;
    const Blocks x(cols, seed, kChunkWidths[std::size(kChunkWidths) - 1]);
    const DeviceBuffer<float> xd(x.x);
    std::vector<std::vector<float>> want;
    std::vector<std::unique_ptr<DeviceBuffer<uint8_t>>> w;
    DeviceBuffer<uint8_t> scratch(size_t{3} * 2304 * static_cast<size_t>(cols / 256));
    bool tiled = true;
    for (size_t p = 0; p < rows.size(); ++p) {
        const std::vector<uint8_t> raw = random_q4_k(rows[p], cols, seed + 1 + static_cast<uint32_t>(p));
        want.push_back(reference_q4(raw, rows[p], cols, x));
        w.push_back(std::make_unique<DeviceBuffer<uint8_t>>(raw));
        tiled = kernels::tile_q4_k(w[p]->get(), rows[p], cols, scratch.get(), scratch.bytes(), nullptr) && tiled;
    }
    CHECK(tiled);
    int failed = 0, chunk_failed = 0;
    bool quantized = true;
    const auto check = [&](int n, bool chunk) {
        DeviceBuffer<uint8_t> xm(kernels::q8_blocks_bytes(units, n));
        const kernels::Q8Blocks xb = kernels::q8_blocks_at(xm.get(), units, n);
        kernels::quantize_q8_blocks(xd.get(), nullptr, cols, n, xb, nullptr);
        quantized = same_blocks(xm.download(), x, cols, n) && quantized;
        std::vector<std::unique_ptr<DeviceBuffer<float>>> y;
        std::vector<kernels::WindowPart> parts;
        for (size_t p = 0; p < rows.size(); ++p) {
            y.push_back(std::make_unique<DeviceBuffer<float>>(static_cast<size_t>(rows[p]) * n));
            parts.push_back({w[p]->get(), rows[p], y[p]->get()});
        }
        (chunk ? kernels::chunk_q4 : kernels::window_q4)(parts.data(), static_cast<int>(parts.size()), cols, xb,
                                                         nullptr);
        for (size_t p = 0; p < rows.size(); ++p)
            if (!same_bits(y[p]->download().data(), want[p].data(), static_cast<size_t>(rows[p]) * n)) {
                std::printf("  %s part %zu (%d rows) differs at %d columns\n", chunk ? "chunk_q4" : "window_q4", p,
                            rows[p], n);
                ++(chunk ? chunk_failed : failed);
            }
    };
    for (const int n : kWidths)
        check(n, false);
    for (const int n : kChunkWidths)
        check(n, true);
    std::string what = "window_q4 cols " + std::to_string(cols) + ", rows";
    for (const int r : rows)
        what += " " + std::to_string(r);
    std::printf("%-56s tiles %s, blocks %s, widths 1-64 %s, chunks %s\n", what.c_str(), tiled ? "ok" : "FAIL",
                quantized ? "ok" : "FAIL", failed ? "FAIL" : "ok", chunk_failed ? "FAIL" : "ok");
    CHECK(quantized);
    CHECK(failed == 0);
    CHECK(chunk_failed == 0);
}

// tile_q4_k leaves a matrix with one non-uniform super-block as it was; quantize_q8_blocks with `up` is swiglu, then
// quantize_q8_blocks.
void check_q4_edges(uint32_t seed) {
    const int rows = 32, cols = 4096, n = kernels::kWindowMaxColumns, units = cols / 32;
    std::vector<uint8_t> raw = random_q4_k(rows, cols, seed);
    raw[size_t{17} * 144 + 4 + 9] ^= 1;  // super-block 17: sub-block 5's scale (k_scale_min) changes
    DeviceBuffer<uint8_t> w(raw), scratch(size_t{2304} * (cols / 256));
    const bool refused =
        !kernels::tile_q4_k(w.get(), rows, cols, scratch.get(), scratch.bytes(), nullptr) && w.download() == raw;
    const size_t cells = static_cast<size_t>(cols) * n;
    DeviceBuffer<float> g(test::random_floats(cells, -6.0f, 6.0f, seed + 1)),
        u(test::random_floats(cells, -3.0f, 3.0f, seed + 2)), h(cells);
    kernels::swiglu(g.get(), u.get(), h.get(), static_cast<int>(cells), nullptr);
    DeviceBuffer<uint8_t> want(kernels::q8_blocks_bytes(units, n)), got(kernels::q8_blocks_bytes(units, n));
    kernels::quantize_q8_blocks(h.get(), nullptr, cols, n, kernels::q8_blocks_at(want.get(), units, n), nullptr);
    kernels::quantize_q8_blocks(g.get(), u.get(), cols, n, kernels::q8_blocks_at(got.get(), units, n), nullptr);
    const bool fused = want.download() == got.download();  // 64 columns: no padding columns
    std::printf("%-56s non-uniform kept %s, swiglu blocks %s\n", "tile_q4_k, quantize_q8_blocks",
                refused ? "ok" : "FAIL", fused ? "ok" : "FAIL");
    CHECK(refused);
    CHECK(fused);
}

// ---- attention ------------------------------------------------------------------------------------------------------

constexpr int kHeads = 32, kKv = 2, kDim = 128, kHeadFloats = kHeads * kDim;

struct AttentionCase {
    int rows;                    // cache rows (max_ctx)
    std::vector<uint16_t> k, v;  // [rows][2][128] F16
    std::vector<float> q, gate;  // [64][32][128]
    DeviceBuffer<uint16_t> dk, dv;
    DeviceBuffer<float> dq, dgate, out, scratch;
    DeviceBuffer<int32_t> pos;
    DeviceBuffer<uint64_t> anc;
    bool q8_same = true;  // every run's out_q8 is bitwise quantize_q8 and q8_to_columns of its out
    explicit AttentionCase(int rows_, int columns = kernels::kWindowMaxColumns)
        : rows(rows_),
          k(static_cast<size_t>(rows_) * kKv * kDim),
          v(k.size()),
          q(static_cast<size_t>(columns) * kHeadFloats),
          gate(q.size()),
          dk(k.size()),
          dv(v.size()),
          dq(q.size()),
          dgate(q.size()),
          out(q.size()),
          scratch(
              static_cast<size_t>(kernels::window_attention_scratch_floats(rows_, 2048, kernels::kWindowMaxColumns))),
          pos(kernels::kWindowMaxColumns),
          anc(kernels::kWindowMaxColumns) {
        std::mt19937 rng(77);
        std::uniform_real_distribution<float> u(-1.0f, 1.0f);
        for (auto& x : k)
            x = std::bit_cast<uint16_t>(static_cast<__fp16>(2.0f * u(rng)));
        for (auto& x : v)
            x = std::bit_cast<uint16_t>(static_cast<__fp16>(u(rng)));
        for (auto& x : q)
            x = 4.0f * u(rng);
        for (auto& x : gate)
            x = 3.0f * u(rng);
        dq.upload(q), dgate.upload(gate);
        upload_cache(k, v);
    }
    void upload_cache(const std::vector<uint16_t>& kk, const std::vector<uint16_t>& vv) {
        dk.upload(kk), dv.upload(vv);
    }
    // chunk_attention of columns 0 .. n - 1 at p0 .. p0 + n - 1
    std::vector<float> chunk(int p0, int n, int window, const int32_t* pages = nullptr) {
        pos.upload(std::vector<int32_t>(kernels::kWindowMaxColumns, p0));
        constexpr int kUnits = kHeadFloats / 32;
        DeviceBuffer<uint8_t> got_m(kernels::q8_columns_bytes(kUnits, n)), want_m(kernels::q8_columns_bytes(kUnits, n));
        kernels::chunk_attention(dq.get(), dgate.get(), dk.get(), dv.get(), pages, pos.get(), n, window, out.get(),
                                 kernels::q8_columns_at(got_m.get(), kUnits, n), nullptr);
        DeviceBuffer<BlockQ8> blocks(static_cast<size_t>(n) * kUnits);
        kernels::quantize_q8(out.get(), int64_t{n} * kHeadFloats, blocks.get(), nullptr);
        kernels::q8_to_columns(blocks.get(), kernels::q8_columns_at(want_m.get(), kUnits, n), nullptr);
        q8_same = q8_same && same_cells(want_m.download(), got_m.download(), kUnits, n);
        std::vector<float> all = out.download();
        return {all.begin(), all.begin() + static_cast<std::ptrdiff_t>(n) * kHeadFloats};
    }
    // A window of parents.size() columns rooted at p (parent[0] = -1, parent[c] < c), q and gate from column `first`.
    std::vector<float> run(const std::vector<int32_t>& parent, int p, int first, int window,
                           const int32_t* pages = nullptr, bool q8 = true) {
        const int n = static_cast<int>(parent.size());
        std::vector<int32_t> ps(kernels::kWindowMaxColumns, 0);
        std::vector<uint64_t> as(kernels::kWindowMaxColumns, 0);
        kernels::window_tree(parent.data(), n, p, ps.data(), as.data());
        pos.upload(ps), anc.upload(as);
        const size_t at = static_cast<size_t>(first) * kHeadFloats;
        constexpr int kUnits = kHeadFloats / 32;
        DeviceBuffer<uint8_t> got_m(kernels::q8_columns_bytes(kUnits, n)), want_m(kernels::q8_columns_bytes(kUnits, n));
        kernels::window_attention(dq.get() + at, dgate.get() + at, dk.get(), dv.get(), pages, pos.get(), anc.get(), n,
                                  window, rows, scratch.get(), out.get(),
                                  q8 ? kernels::q8_columns_at(got_m.get(), kUnits, n) : kernels::Q8Columns{}, nullptr);
        if (q8) {
            DeviceBuffer<BlockQ8> blocks(static_cast<size_t>(n) * kUnits);
            kernels::quantize_q8(out.get(), int64_t{n} * kHeadFloats, blocks.get(), nullptr);
            kernels::q8_to_columns(blocks.get(), kernels::q8_columns_at(want_m.get(), kUnits, n), nullptr);
            q8_same = q8_same && same_cells(want_m.download(), got_m.download(), kUnits, n);
        }
        std::vector<float> all = out.download();
        return {all.begin(), all.begin() + static_cast<std::ptrdiff_t>(n) * kHeadFloats};
    }
};

std::vector<int32_t> chain(int n) {
    std::vector<int32_t> parent(n);
    for (int c = 0; c < n; ++c)
        parent[c] = c - 1;
    return parent;
}

// The F64 softmax of one column and head of a chain window at p0 (its rows are the cache's own).
void attention_reference(const AttentionCase& a, int p0, int col, int h, int window, double* out) {
    const int P = p0 + col, lo = window ? std::max(0, P - window + 1) : 0, kvh = h / 16;
    std::vector<double> s(static_cast<size_t>(P - lo + 1));
    double mx = -1e300;
    for (int x = lo; x <= P; ++x) {
        double acc = 0;
        for (int d = 0; d < kDim; ++d)
            acc +=
                static_cast<double>(static_cast<__fp16>(a.q[static_cast<size_t>(col) * kHeadFloats + h * kDim + d])) *
                static_cast<double>(std::bit_cast<__fp16>(a.k[(static_cast<size_t>(x) * kKv + kvh) * kDim + d]));
        s[static_cast<size_t>(x - lo)] = acc / std::sqrt(128.0);
        mx = std::max(mx, s[static_cast<size_t>(x - lo)]);
    }
    double l = 0, o[kDim] = {};
    for (int x = lo; x <= P; ++x) {
        const double p = std::exp(s[static_cast<size_t>(x - lo)] - mx);
        l += p;
        for (int d = 0; d < kDim; ++d)
            o[d] +=
                p * static_cast<double>(std::bit_cast<__fp16>(a.v[(static_cast<size_t>(x) * kKv + kvh) * kDim + d]));
    }
    for (int d = 0; d < kDim; ++d)
        out[d] = o[d] / l /
                 (1.0 + std::exp(-static_cast<double>(a.gate[static_cast<size_t>(col) * kHeadFloats + h * kDim + d])));
}

void check_attention() {
    constexpr int kRows = 33 * 256, kN = kernels::kWindowMaxColumns;
    AttentionCase a(kRows);
    // a page table that reverses the pages, and the caches laid out under it
    const int pages = kRows / 256;
    std::vector<int32_t> table(pages);
    for (int i = 0; i < pages; ++i)
        table[i] = pages - 1 - i;
    DeviceBuffer<int32_t> dtable(table);
    std::vector<uint16_t> pk(static_cast<size_t>(pages) * 256 * kKv * kDim, 0), pv(pk.size(), 0);
    for (int x = 0; x < kRows; ++x) {
        const size_t from = static_cast<size_t>(x) * kKv * kDim,
                     to = (static_cast<size_t>(table[x / 256]) * 256 + x % 256) * kKv * kDim;
        std::copy_n(a.k.begin() + static_cast<std::ptrdiff_t>(from), kKv * kDim,
                    pk.begin() + static_cast<std::ptrdiff_t>(to));
        std::copy_n(a.v.begin() + static_cast<std::ptrdiff_t>(from), kKv * kDim,
                    pv.begin() + static_cast<std::ptrdiff_t>(to));
    }
    std::mt19937 rng(91);
    int failed = 0;
    double worst = 0;
    for (const int window : {0, 2048})
        for (const int p0 : {5, 2040, 5000, 6100}) {
            const std::vector<float> wide = a.run(chain(kN), p0, 0, window);
            if (!same_bits(a.run(chain(kN), p0, 0, window, nullptr, false).data(), wide.data(), wide.size())) {
                std::printf("  window_attention window %d p0 %d: without a Q8 output differs\n", window, p0);
                ++failed;
            }
            for (int col = 0; col < kN; col += 7)
                for (int h = 0; h < kHeads; h += 5) {
                    double ref[kDim];
                    attention_reference(a, p0, col, h, window, ref);
                    for (int d = 0; d < kDim; ++d)
                        worst = std::max(
                            worst, std::fabs(wide[static_cast<size_t>(col) * kHeadFloats + h * kDim + d] - ref[d]) /
                                       (std::fabs(ref[d]) + 1e-2));
                }
            // column t of a window of n at p0 + f is column f + t of the wide window
            for (const int n : {1, 2, 3, 5, 8, 16, 17, 33})
                for (int f = 0; f + n <= kN; f += n) {
                    const std::vector<float> got = a.run(chain(n), p0 + f, f, window);
                    if (!same_bits(got.data(), wide.data() + static_cast<size_t>(f) * kHeadFloats, got.size())) {
                        std::printf("  window_attention window %d p0 %d: %d columns at +%d differ\n", window, p0, n, f);
                        ++failed;
                    }
                    if (n >= 16)
                        break;
                }
            // paged caches give the same bits
            a.upload_cache(pk, pv);
            if (!same_bits(a.run(chain(kN), p0, 0, window, dtable.get()).data(), wide.data(), wide.size())) {
                std::printf("  window_attention window %d p0 %d: paged differs\n", window, p0);
                ++failed;
            }
            a.upload_cache(a.k, a.v);
            // a random tree: each column against a one-column window over its branch replayed as a chain
            std::vector<int32_t> parent(kN);
            parent[0] = -1;
            for (int c = 1; c < kN; ++c)
                parent[c] = static_cast<int>(rng() % static_cast<unsigned>(c));
            const std::vector<float> tree = a.run(parent, p0, 0, window);
            for (int col = 0; col < kN; col += 5) {
                std::vector<int> path;
                for (int c = col; c >= 0; c = parent[c])
                    path.insert(path.begin(), c);
                std::vector<uint16_t> k2 = a.k, v2 = a.v;
                for (size_t i = 0; i < path.size(); ++i) {
                    const size_t to = (static_cast<size_t>(p0) + i) * kKv * kDim,
                                 from = (static_cast<size_t>(p0) + static_cast<size_t>(path[i])) * kKv * kDim;
                    std::copy_n(a.k.begin() + static_cast<std::ptrdiff_t>(from), kKv * kDim,
                                k2.begin() + static_cast<std::ptrdiff_t>(to));
                    std::copy_n(a.v.begin() + static_cast<std::ptrdiff_t>(from), kKv * kDim,
                                v2.begin() + static_cast<std::ptrdiff_t>(to));
                }
                a.upload_cache(k2, v2);
                const std::vector<float> got = a.run(chain(1), p0 + static_cast<int>(path.size()) - 1, col, window);
                if (!same_bits(got.data(), tree.data() + static_cast<size_t>(col) * kHeadFloats, got.size())) {
                    std::printf("  window_attention window %d p0 %d: tree column %d differs from its branch\n", window,
                                p0, col);
                    ++failed;
                }
            }
            a.upload_cache(a.k, a.v);
        }
    // a tree must list each column after its parent
    const auto throws = [](std::vector<int32_t> parent) {
        std::vector<int32_t> ps(parent.size());
        std::vector<uint64_t> as(parent.size());
        try {
            kernels::window_tree(parent.data(), static_cast<int>(parent.size()), 0, ps.data(), as.data());
        } catch (const std::exception&) {
            return true;
        }
        return false;
    };
    CHECK(throws({0, 0}) && throws({-1, 1}) && throws({-1, 0, 3, 1}) && throws({-1, -1}) && !throws({-1, 0, 0, 2}));
    std::printf("%-56s F64 error %.3g, widths, pages, trees, Q8 out %s\n", "window_attention", worst,
                failed || !a.q8_same ? "FAIL" : "ok");
    CHECK(worst < 3e-2);
    CHECK(failed == 0);
    CHECK(a.q8_same);
}

// chunk_attention, column for column, bitwise window_attention in windows of 64 (as prompt chunks ran before it): full
// and sliding blocks, chunks within one super-chunk and across them, paged, and its Q8 output
void check_chunk_attention() {
    constexpr int kRows = 26 * 256, kN = 333, kPages = kRows / 256, kPage = 256 * kKv * kDim;
    AttentionCase a(kRows, kN);
    std::vector<int32_t> table(kPages);
    std::vector<uint16_t> pk(a.k.size()), pv(a.v.size());
    for (int i = 0; i < kPages; ++i) {  // the pages reversed
        table[i] = kPages - 1 - i;
        std::copy_n(a.k.begin() + i * kPage, kPage, pk.begin() + table[i] * kPage);
        std::copy_n(a.v.begin() + i * kPage, kPage, pv.begin() + table[i] * kPage);
    }
    DeviceBuffer<int32_t> dtable(table);
    int failed = 0;
    for (const int window : {0, 2048})
        for (const auto& [p0, n] :
             {std::pair{0, kN}, std::pair{1900, 300}, std::pair{5000, 65}, std::pair{6000, 200}}) {
            std::vector<float> want;
            for (int f = 0; f < n; f += kernels::kWindowMaxColumns) {
                const std::vector<float> w =
                    a.run(chain(std::min(kernels::kWindowMaxColumns, n - f)), p0 + f, f, window);
                want.insert(want.end(), w.begin(), w.end());
            }
            const bool same = same_bits(a.chunk(p0, n, window).data(), want.data(), want.size());
            a.upload_cache(pk, pv);
            const bool paged = same_bits(a.chunk(p0, n, window, dtable.get()).data(), want.data(), want.size());
            a.upload_cache(a.k, a.v);
            if (!same || !paged) {
                std::printf("  chunk_attention window %d p0 %d, %d columns: %s differs\n", window, p0, n,
                            same ? "paged" : "unpaged");
                ++failed;
            }
        }
    std::printf("%-56s %s\n", "chunk_attention = window_attention in windows of 64",
                failed || !a.q8_same ? "FAIL" : "ok");
    CHECK(failed == 0);
    CHECK(a.q8_same);
}

}  // namespace

int main() {
    try {
        // Glimmer's row widths: q, k, v, gate (6,656), o (4,096), down (19,968); tile counts 1, 3, 7, 13 and 4 parts
        check_products({96, 16, 48, 112}, 6656, 11u);
        check_products({208}, 4096, 21u);
        check_products({64, 32}, 19968, 31u);
        check_swiglu(96, 6656, 41u);  // 6 tiles: a 4-warp block with an idle pair
        check_swiglu(128, 4096, 51u);
        check_products({2048}, 128, 91u);  // more output tiles than SMs: a block takes several
        check_swiglu(2048, 128, 111u);
        check_q4({96, 16, 48, 112}, 6656, 61u);
        check_q4({208}, 4096, 71u);
        check_q4({64, 32}, 19968, 81u);
        check_q4({2048}, 256, 101u);  // more output tiles than SMs: a block takes several
        check_q4_edges(91u);
        check_attention();
        check_chunk_attention();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return test::test_exit_code();
}

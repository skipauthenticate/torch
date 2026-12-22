// Parity of the prefill matrix products (src/kernels/gemm) with the one-column gemv_q8: every column bit for bit, for
// each dense format, at column counts that fill and leave ragged the kernel's 64-column passes and its column ranges,
// at the widths the models' dense matrices have (2,048, 2,560, 4,096 and 6,144), through the re-layout into Q8Columns;
// and the routed experts grouped by expert for each expert format, every route bit for bit, with the buckets' books.
#include "kernels/gemm/gemm.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "../unit/check.h"
#include "device.h"
#include "formats/types.h"
#include "kernels/hc/hc.h"
#include "kernels/moe/moe.h"

using namespace torch;
using kernels::BlockQ8;
using test::DeviceBuffer;

namespace {

// Random blocks with finite, moderate F16 scales where each format keeps them: (block bytes, offsets).
std::vector<uint8_t> random_matrix(Type t, int rows, int cols, uint32_t seed) {
    const TypeInfo& info = *type_info(static_cast<uint32_t>(t));
    std::vector<uint8_t> m(row_bytes(info, static_cast<uint64_t>(cols)) * static_cast<size_t>(rows));
    std::mt19937 rng(seed);
    for (uint8_t& b : m)
        b = static_cast<uint8_t>(rng());
    const size_t block = info.block_bytes;
    // IQ1_M's F16 scale is the top nibbles of four u16 words @48: set below
    const std::vector<size_t> scales = t == Type::Q6_K                      ? std::vector<size_t>{208}
                                       : t == Type::Q4_K || t == Type::Q5_K ? std::vector<size_t>{0, 2}
                                       : t == Type::IQ1_M                   ? std::vector<size_t>{}
                                                                            : std::vector<size_t>{0};
    std::uniform_real_distribution<float> scale(0.001f, 0.02f);
    for (size_t b = 0; b < m.size() / block; ++b) {
        for (const size_t at : scales) {
            const uint16_t h = std::bit_cast<uint16_t>(static_cast<__fp16>(scale(rng)));
            std::memcpy(m.data() + b * block + at, &h, 2);
        }
        if (t == Type::IQ1_M) {
            const uint16_t h = std::bit_cast<uint16_t>(static_cast<__fp16>(scale(rng)));
            for (int k = 0; k < 4; ++k) {
                uint8_t& top = m[b * block + 49 + 2 * static_cast<size_t>(k)];
                top = static_cast<uint8_t>((top & 0xf) | (h >> 4 * k & 0xf) << 4);
            }
        }
    }
    return m;
}

void check_shape(Type type, int rows, int cols, int columns, uint32_t seed) {
    const std::vector<uint8_t> w = random_matrix(type, rows, cols, seed);
    const int units = cols / 32;
    DeviceBuffer<uint8_t> dw(w);
    DeviceBuffer<float> x(test::random_floats(static_cast<size_t>(cols) * columns, -2.0f, 2.0f, seed + 1));
    DeviceBuffer<BlockQ8> xq(static_cast<size_t>(units) * columns);
    kernels::quantize_q8(x.get(), int64_t{cols} * columns, xq.get(), nullptr);
    DeviceBuffer<float> want(static_cast<size_t>(rows) * columns), got(static_cast<size_t>(rows) * columns);
    for (int c = 0; c < columns; ++c)
        kernels::gemv_q8(type, dw.get(), rows, cols, xq.get() + static_cast<size_t>(c) * units,
                         want.get() + static_cast<size_t>(c) * rows, nullptr, 1);
    DeviceBuffer<uint8_t> memory(kernels::q8_columns_bytes(units, columns));
    const kernels::Q8Columns xc = kernels::q8_columns_at(memory.get(), units, columns);
    kernels::q8_to_columns(xq.get(), xc, nullptr);
    kernels::gemm_q8(type, dw.get(), rows, cols, xc, got.get(), nullptr);
    const std::vector<float> a = want.download(), b = got.download();
    size_t differ = 0;
    for (size_t i = 0; i < a.size(); ++i)
        differ += std::memcmp(&a[i], &b[i], sizeof(float)) != 0;
    const std::string what = "gemm_q8 " + std::string(type_info(static_cast<uint32_t>(type))->name) + " " +
                             std::to_string(rows) + "x" + std::to_string(cols) + " at " + std::to_string(columns) +
                             " columns";
    std::printf("%-44s %s (%zu of %zu differ)\n", what.c_str(), differ == 0 ? "ok" : "FAIL", differ, a.size());
    CHECK(differ == 0);
}

// A mixer's up projection with the collapse (gemm_q8_collapse): mixed and its Q8 bitwise gemm_q8 then hc_collapse,
// from xn as hc_combine_norm writes it and, with `recompute`, from the residual and the scales it writes instead.
void check_collapse(int n_embd, int cols, int columns, bool recompute, uint32_t seed) {
    constexpr int kHc = 4;
    const int rows = kHc * n_embd, units = cols / 32;
    const size_t n = static_cast<size_t>(columns), streams = static_cast<size_t>(rows) * n;
    DeviceBuffer<uint8_t> dw(random_matrix(Type::Q8_0, rows, cols, seed));
    DeviceBuffer<float> x(test::random_floats(static_cast<size_t>(cols) * n, -2.0f, 2.0f, seed + 1));
    const std::vector<float> res = test::random_floats(streams, -2.0f, 2.0f, seed + 2);
    DeviceBuffer<float> res_a(res), res_b(res), xn_a(streams), xn_b(streams), scales(kHc * n),
        out(test::random_floats(n_embd * n, -1.0f, 1.0f, seed + 3)),
        inject(test::random_floats(kHc * n, -2.0f, 2.0f, seed + 4)), w(test::random_floats(rows, 0.5f, 1.5f, seed + 5));
    DeviceBuffer<BlockQ8> xnq_a(streams / 32), xnq_b(streams / 32);
    kernels::hc_combine_norm(res_a.get(), out.get(), inject.get(), w.get(), xn_a.get(), n_embd, kHc, 1e-6f, nullptr,
                             columns, xnq_a.get());
    kernels::hc_combine_norm(res_b.get(), out.get(), inject.get(), w.get(), xn_b.get(), n_embd, kHc, 1e-6f, nullptr,
                             columns, xnq_b.get(), recompute ? scales.get() : nullptr);
    DeviceBuffer<BlockQ8> xq(static_cast<size_t>(units) * n);
    kernels::quantize_q8(x.get(), int64_t{cols} * columns, xq.get(), nullptr);
    DeviceBuffer<uint8_t> memory(kernels::q8_columns_bytes(units, columns));
    const kernels::Q8Columns xc = kernels::q8_columns_at(memory.get(), units, columns);
    kernels::q8_to_columns(xq.get(), xc, nullptr);
    DeviceBuffer<float> gate(streams), want(n_embd * n), got(n_embd * n);
    DeviceBuffer<BlockQ8> want_q(n_embd / 32 * n), got_q(n_embd / 32 * n);
    kernels::gemm_q8(Type::Q8_0, dw.get(), rows, cols, xc, gate.get(), nullptr);
    kernels::hc_collapse(xn_a.get(), gate.get(), want.get(), want_q.get(), n_embd, kHc, nullptr, columns);
    CHECK(kernels::gemm_q8_collapse_supports(Type::Q8_0, cols, n_embd, kHc));
    kernels::gemm_q8_collapse(dw.get(), cols, xc, recompute ? nullptr : xn_b.get(),
                              {res_b.get(), w.get(), scales.get()}, got.get(), got_q.get(), n_embd, nullptr);
    const auto same = [](const auto& a, const auto& b) {
        return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0])) == 0;
    };
    const bool ok = same(want.download(), got.download()) && same(want_q.download(), got_q.download()) &&
                    same(xnq_a.download(), xnq_b.download()) && same(res_a.download(), res_b.download());
    const std::string what = "gemm_q8_collapse " + std::to_string(rows) + "x" + std::to_string(cols) + " at " +
                             std::to_string(columns) + " columns" + (recompute ? ", xn recomputed" : "");
    std::printf("%-44s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    CHECK(ok);
}

// Routed experts: `experts` random matrices of `type` (rows x cols), `columns` columns routing k of them each (some
// experts unrouted, one popular), grouped by expert; every route bitwise gemv_q8 of its expert on its input. For the
// gate/up shape the input is the column's (gathered by route), for the down shape each route's own (as h is), stored
// at the route's row through the slots' index. `every`: the list holds every expert, as a layer that waits for no
// route counts lists them (the unrouted ones' buckets are empty).
void check_experts(Type type, int rows, int cols, bool per_route, int columns, uint32_t seed, bool every = false,
                   bool offset = false) {
    constexpr int kExperts = 12, k = 10;
    const int units = cols / 32, routes = columns * k;
    std::vector<std::vector<uint8_t>> host;
    std::vector<std::unique_ptr<DeviceBuffer<uint8_t>>> mats;
    std::vector<const uint8_t*> table(kExperts);
    for (int e = 0; e < kExperts; ++e) {
        host.push_back(random_matrix(type, rows, cols, seed + static_cast<uint32_t>(e)));
        const size_t leading = offset ? static_cast<size_t>(2 * (e % 8)) : 0;
        host.back().insert(host.back().begin(), leading, 0);
        mats.push_back(std::make_unique<DeviceBuffer<uint8_t>>(host.back()));
        table[static_cast<size_t>(e)] = mats.back()->get() + leading;
    }
    std::mt19937 rng(seed);
    std::vector<int32_t> ids(static_cast<size_t>(routes));
    for (int t = 0; t < columns; ++t)
        for (int r = 0; r < k; ++r)  // experts 10 and 11 never routed; expert 3 often
            ids[static_cast<size_t>(t * k + r)] = r == 0 ? 3 : static_cast<int32_t>(rng() % 10);
    DeviceBuffer<int32_t> did(ids);
    DeviceBuffer<const uint8_t*> dtable(table);
    const int inputs = per_route ? routes : columns;
    DeviceBuffer<float> x(test::random_floats(static_cast<size_t>(cols) * inputs, -2.0f, 2.0f, seed + 99));
    DeviceBuffer<BlockQ8> xq(static_cast<size_t>(units) * inputs);
    kernels::quantize_q8(x.get(), int64_t{cols} * inputs, xq.get(), nullptr);
    // the window path: each route's product by gemv_q8
    DeviceBuffer<float> want(static_cast<size_t>(rows) * routes), got(static_cast<size_t>(rows) * routes);
    for (int r = 0; r < routes; ++r)
        kernels::gemv_q8(type, table[static_cast<size_t>(ids[static_cast<size_t>(r)])], rows, cols,
                         xq.get() + static_cast<size_t>(per_route ? r : r / k) * units,
                         want.get() + static_cast<size_t>(r) * rows, nullptr, 1);
    DeviceBuffer<uint8_t> bucket_memory(kernels::expert_buckets_bytes(kExperts, routes));
    const kernels::ExpertBuckets b = kernels::expert_buckets_at(bucket_memory.get(), kExperts, routes);
    DeviceBuffer<int32_t> pos(std::vector<int32_t>{100});
    DeviceBuffer<unsigned long long> counts(std::vector<unsigned long long>(kExperts, 5));
    DeviceBuffer<uint32_t> stamps(std::vector<uint32_t>(kExperts, 7));
    kernels::expert_buckets(did.get(), routes, k, kExperts, b, 0, pos.get(), counts.get(), stamps.get(), nullptr);
    if (every) {
        const int32_t all[kExperts + 1] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, kExperts};
        TORCH_CUDA_CHECK(cudaMemcpy(b.list, all, sizeof(int32_t) * kExperts, cudaMemcpyHostToDevice));
        TORCH_CUDA_CHECK(cudaMemcpy(b.n_list, all + kExperts, sizeof(int32_t), cudaMemcpyHostToDevice));
    }
    DeviceBuffer<uint8_t> columns_memory(kernels::q8_columns_bytes(units, b.slots + 64));
    kernels::Q8Columns xc = kernels::q8_columns_at(columns_memory.get(), units, b.slots + 64);
    xc.columns = b.slots;
    int active = 0;
    if (!every)
        TORCH_CUDA_CHECK(cudaMemcpy(&active, b.n_list, sizeof(active), cudaMemcpyDeviceToHost));
    if (per_route) {  // h in slot order: each slot's route's own input
        std::vector<int32_t> slot_route(static_cast<size_t>(b.slots));
        TORCH_CUDA_CHECK(
            cudaMemcpy(slot_route.data(), b.slot_route, sizeof(int32_t) * slot_route.size(), cudaMemcpyDeviceToHost));
        const std::vector<BlockQ8> hq = xq.download();
        std::vector<BlockQ8> slotted(static_cast<size_t>(b.slots) * units);
        for (int s2 = 0; s2 < b.slots; ++s2)
            if (slot_route[static_cast<size_t>(s2)] >= 0)
                std::copy_n(hq.begin() + static_cast<std::ptrdiff_t>(slot_route[static_cast<size_t>(s2)]) * units,
                            units, slotted.begin() + static_cast<std::ptrdiff_t>(s2) * units);
        DeviceBuffer<BlockQ8> dslotted(slotted);
        kernels::q8_to_columns(dslotted.get(), xc, nullptr);
        kernels::gemm_q8_experts(type, dtable.get(), b, kExperts, rows, cols, xc, b.slot_route, got.get(), nullptr,
                                 active);
    } else {
        kernels::q8_gather_columns(xq.get(), units, b, k, xc, nullptr);
        DeviceBuffer<float> slots_out(static_cast<size_t>(rows) * b.slots);
        kernels::gemm_q8_experts(type, dtable.get(), b, kExperts, rows, cols, xc, nullptr, slots_out.get(), nullptr,
                                 active);
        // scatter the slot results to route order on the host
        std::vector<int32_t> slot_route(static_cast<size_t>(b.slots));
        TORCH_CUDA_CHECK(
            cudaMemcpy(slot_route.data(), b.slot_route, sizeof(int32_t) * slot_route.size(), cudaMemcpyDeviceToHost));
        const std::vector<float> per_slot = slots_out.download();
        std::vector<float> scattered(static_cast<size_t>(rows) * routes);
        for (int s2 = 0; s2 < b.slots; ++s2)
            if (slot_route[static_cast<size_t>(s2)] >= 0)
                std::copy_n(
                    per_slot.begin() + static_cast<std::ptrdiff_t>(s2) * rows, rows,
                    scattered.begin() + static_cast<std::ptrdiff_t>(slot_route[static_cast<size_t>(s2)]) * rows);
        got.upload(scattered);
    }
    const std::vector<float> a = want.download(), g = got.download();
    size_t differ = 0;
    for (size_t i = 0; i < a.size(); ++i)
        differ += std::memcmp(&a[i], &g[i], sizeof(float)) != 0;
    const std::string what = "gemm_q8_experts " + std::string(type_info(static_cast<uint32_t>(type))->name) + " " +
                             std::to_string(rows) + "x" + std::to_string(cols) + ", " + std::to_string(routes) +
                             " routes" + (every ? ", every expert" : "");
    std::printf("%-44s %s (%zu of %zu differ)\n", what.c_str(), differ == 0 ? "ok" : "FAIL", differ, a.size());
    CHECK(differ == 0);
    // the buckets against a host count, the route counts and the window stamps
    const std::vector<unsigned long long> rc = counts.download();
    const std::vector<uint32_t> st = stamps.download();
    bool books = true;
    for (int e = 0; e < kExperts; ++e) {
        int n = 0, last = -1;
        for (int r = 0; r < routes; ++r)
            if (ids[static_cast<size_t>(r)] == e)
                ++n, last = r;
        books = books && rc[static_cast<size_t>(e)] == 5ull + static_cast<unsigned long long>(n);
        books =
            books && st[static_cast<size_t>(e)] == (n == 0 ? 7u : static_cast<uint32_t>(100 + last / k / 8 * 8 + 1));
    }
    std::printf("%-44s %s\n", "  route counts and window stamps", books ? "ok" : "FAIL");
    CHECK(books);
}

// expert_h_columns over a pass's experts: their real slots bitwise swiglu, quantize_q8 and q8_to_columns.
void check_expert_h() {
    constexpr int kExperts = 12, k = 10, columns = 37, FF = 640, units = FF / 32;
    const int routes = columns * k;
    std::mt19937 rng(77);
    std::vector<int32_t> ids(static_cast<size_t>(routes));
    for (int t = 0; t < columns; ++t)
        for (int r = 0; r < k; ++r)
            ids[static_cast<size_t>(t * k + r)] = r == 0 ? 3 : static_cast<int32_t>(rng() % 10);
    DeviceBuffer<int32_t> did(ids);
    DeviceBuffer<uint8_t> bucket_memory(kernels::expert_buckets_bytes(kExperts, routes));
    const kernels::ExpertBuckets b = kernels::expert_buckets_at(bucket_memory.get(), kExperts, routes);
    DeviceBuffer<int32_t> pos(std::vector<int32_t>{100});
    DeviceBuffer<unsigned long long> counts(std::vector<unsigned long long>(kExperts, 5));
    DeviceBuffer<uint32_t> stamps(std::vector<uint32_t>(kExperts, 7));
    kernels::expert_buckets(did.get(), routes, k, kExperts, b, 0, pos.get(), counts.get(), stamps.get(), nullptr);
    const std::vector<int32_t> pass = {1, 3, 4};  // as routed_experts writes a pass's list
    const int32_t n = static_cast<int32_t>(pass.size());
    TORCH_CUDA_CHECK(cudaMemcpy(b.list, pass.data(), sizeof(int32_t) * pass.size(), cudaMemcpyHostToDevice));
    TORCH_CUDA_CHECK(cudaMemcpy(b.n_list, &n, sizeof n, cudaMemcpyHostToDevice));
    const size_t values = static_cast<size_t>(b.slots) * FF;
    DeviceBuffer<float> g(test::random_floats(values, -4.0f, 4.0f, 78)),
        u(test::random_floats(values, -2.0f, 2.0f, 79));
    DeviceBuffer<float> h(values);
    DeviceBuffer<BlockQ8> hq(values / 32);
    const size_t bytes = kernels::q8_columns_bytes(units, b.slots + 64);
    DeviceBuffer<uint8_t> want_memory(std::vector<uint8_t>(bytes, 0)), got_memory(std::vector<uint8_t>(bytes, 0));
    kernels::Q8Columns want = kernels::q8_columns_at(want_memory.get(), units, b.slots + 64);
    kernels::Q8Columns got = kernels::q8_columns_at(got_memory.get(), units, b.slots + 64);
    want.columns = got.columns = b.slots;
    kernels::swiglu(g.get(), u.get(), h.get(), b.slots * FF, nullptr);
    kernels::quantize_q8(h.get(), static_cast<int64_t>(values), hq.get(), nullptr);
    kernels::q8_to_columns(hq.get(), want, nullptr);
    kernels::expert_h_columns(g.get(), u.get(), b, kExperts, got, nullptr);
    std::vector<int32_t> first(kExperts), count(kExperts);
    TORCH_CUDA_CHECK(cudaMemcpy(first.data(), b.first, sizeof(int32_t) * kExperts, cudaMemcpyDeviceToHost));
    TORCH_CUDA_CHECK(cudaMemcpy(count.data(), b.counts, sizeof(int32_t) * kExperts, cudaMemcpyDeviceToHost));
    const std::vector<uint8_t> a = want_memory.download(), c = got_memory.download();
    // q, d and sum of one (unit, slot), at the same offsets in both layouts
    const auto d_base = static_cast<size_t>(reinterpret_cast<const uint8_t*>(want.d) - want_memory.get());
    const auto s_base = static_cast<size_t>(reinterpret_cast<const uint8_t*>(want.sum) - want_memory.get());
    const auto cell = [&](const std::vector<uint8_t>& m, int64_t at) {
        const auto i = static_cast<size_t>(at);
        std::vector<uint8_t> v(m.begin() + static_cast<std::ptrdiff_t>(32 * i),
                               m.begin() + static_cast<std::ptrdiff_t>(32 * i + 32));
        v.insert(v.end(), m.begin() + static_cast<std::ptrdiff_t>(d_base + 4 * i),
                 m.begin() + static_cast<std::ptrdiff_t>(d_base + 4 * i + 4));
        v.insert(v.end(), m.begin() + static_cast<std::ptrdiff_t>(s_base + 2 * i),
                 m.begin() + static_cast<std::ptrdiff_t>(s_base + 2 * i + 2));
        return v;
    };
    size_t compared = 0, differ = 0;
    for (const int e : pass)
        for (int s2 = first[static_cast<size_t>(e)]; s2 < first[static_cast<size_t>(e)] + count[static_cast<size_t>(e)];
             ++s2)
            for (int unit = 0; unit < units; ++unit, ++compared)
                differ += cell(a, int64_t{unit} * want.stride + s2) != cell(c, int64_t{unit} * want.stride + s2);
    std::printf("%-44s %s (%zu of %zu cells differ)\n", "expert_h_columns over a pass's slots",
                differ == 0 && compared > 0 ? "ok" : "FAIL", differ, compared);
    CHECK(differ == 0 && compared > 0);
}

// The routed gate, up and SwiGLU in one launch (expert_swiglu_columns), on Qwen4-35B-A3B's experts (512 x 2,048) at
// offsets of 0 to 14 bytes, over a pass's experts with uneven buckets (expert 3 in every column, 10 in none): every
// real slot's h cells bitwise those of gemm_q8_experts' gate and up and expert_h_columns.
void check_swiglu(Type type, int columns, uint32_t seed) {
    constexpr int kExperts = 12, k = 10, rows = 512, cols = 2048, units = cols / 32;
    const int routes = columns * k;
    std::vector<std::unique_ptr<DeviceBuffer<uint8_t>>> mats;
    std::vector<const uint8_t*> table(2 * kExperts);  // gate matrices, then up
    for (int e = 0; e < 2 * kExperts; ++e) {
        const int offset = 2 * e % 16;
        std::vector<uint8_t> m(static_cast<size_t>(offset), 0);
        const std::vector<uint8_t> w = random_matrix(type, rows, cols, seed + static_cast<uint32_t>(e));
        m.insert(m.end(), w.begin(), w.end());
        m.resize(m.size() + 16);
        mats.push_back(std::make_unique<DeviceBuffer<uint8_t>>(m));
        table[static_cast<size_t>(e)] = mats.back()->get() + offset;
    }
    std::mt19937 rng(seed);
    std::vector<int32_t> ids(static_cast<size_t>(routes));
    for (int t = 0; t < columns; ++t)
        for (int r = 0; r < k; ++r)
            ids[static_cast<size_t>(t * k + r)] = r == 0 ? 3 : static_cast<int32_t>(rng() % 10);
    DeviceBuffer<int32_t> did(ids);
    DeviceBuffer<const uint8_t*> dtable(table);
    DeviceBuffer<float> x(test::random_floats(static_cast<size_t>(cols) * columns, -2.0f, 2.0f, seed + 99));
    DeviceBuffer<BlockQ8> xq(static_cast<size_t>(units) * columns);
    kernels::quantize_q8(x.get(), int64_t{cols} * columns, xq.get(), nullptr);
    DeviceBuffer<uint8_t> bucket_memory(kernels::expert_buckets_bytes(kExperts, routes));
    const kernels::ExpertBuckets b = kernels::expert_buckets_at(bucket_memory.get(), kExperts, routes);
    DeviceBuffer<int32_t> pos(std::vector<int32_t>{100});
    DeviceBuffer<unsigned long long> counts(std::vector<unsigned long long>(kExperts, 5));
    DeviceBuffer<uint32_t> stamps(std::vector<uint32_t>(kExperts, 7));
    kernels::expert_buckets(did.get(), routes, k, kExperts, b, 0, pos.get(), counts.get(), stamps.get(), nullptr);
    const std::vector<int32_t> pass = {0, 3, 4, 7, 10};  // as routed_experts writes a pass's list
    const int32_t n = static_cast<int32_t>(pass.size());
    TORCH_CUDA_CHECK(cudaMemcpy(b.list, pass.data(), sizeof(int32_t) * pass.size(), cudaMemcpyHostToDevice));
    TORCH_CUDA_CHECK(cudaMemcpy(b.n_list, &n, sizeof n, cudaMemcpyHostToDevice));
    DeviceBuffer<uint8_t> xg_memory(kernels::q8_columns_bytes(units, b.slots + 64));
    kernels::Q8Columns xg = kernels::q8_columns_at(xg_memory.get(), units, b.slots + 64);
    xg.columns = b.slots;
    kernels::q8_gather_columns(xq.get(), units, b, k, xg, nullptr);
    const size_t bytes = kernels::q8_columns_bytes(rows / 32, b.slots + 64);
    DeviceBuffer<uint8_t> want_memory(std::vector<uint8_t>(bytes, 0)), got_memory(std::vector<uint8_t>(bytes, 0));
    kernels::Q8Columns want = kernels::q8_columns_at(want_memory.get(), rows / 32, b.slots + 64);
    kernels::Q8Columns got = kernels::q8_columns_at(got_memory.get(), rows / 32, b.slots + 64);
    want.columns = got.columns = b.slots;
    DeviceBuffer<float> g(static_cast<size_t>(rows) * b.slots), u(static_cast<size_t>(rows) * b.slots);
    kernels::gemm_q8_experts(type, dtable.get(), b, kExperts, rows, cols, xg, nullptr, g.get(), nullptr);
    kernels::gemm_q8_experts(type, dtable.get() + kExperts, b, kExperts, rows, cols, xg, nullptr, u.get(), nullptr);
    kernels::expert_h_columns(g.get(), u.get(), b, kExperts, want, nullptr);
    CHECK(kernels::expert_swiglu_columns(type, dtable.get(), dtable.get() + kExperts, b, rows, cols, xg, got, nullptr));
    std::vector<int32_t> first(kExperts), count(kExperts);
    TORCH_CUDA_CHECK(cudaMemcpy(first.data(), b.first, sizeof(int32_t) * kExperts, cudaMemcpyDeviceToHost));
    TORCH_CUDA_CHECK(cudaMemcpy(count.data(), b.counts, sizeof(int32_t) * kExperts, cudaMemcpyDeviceToHost));
    const std::vector<uint8_t> a = want_memory.download(), c = got_memory.download();
    const auto d_base = static_cast<size_t>(reinterpret_cast<const uint8_t*>(want.d) - want_memory.get());
    const auto s_base = static_cast<size_t>(reinterpret_cast<const uint8_t*>(want.sum) - want_memory.get());
    size_t compared = 0, differ = 0;
    for (const int e : pass)
        for (int s2 = first[static_cast<size_t>(e)]; s2 < first[static_cast<size_t>(e)] + count[static_cast<size_t>(e)];
             ++s2)
            for (int unit = 0; unit < rows / 32; ++unit, ++compared) {
                const auto i = static_cast<size_t>(int64_t{unit} * want.stride + s2);
                differ += std::memcmp(&a[32 * i], &c[32 * i], 32) != 0 ||
                          std::memcmp(&a[d_base + 4 * i], &c[d_base + 4 * i], 4) != 0 ||
                          std::memcmp(&a[s_base + 2 * i], &c[s_base + 2 * i], 2) != 0;
            }
    const std::string what = "expert_swiglu_columns " + std::string(type_info(static_cast<uint32_t>(type))->name) +
                             " 512x2048, " + std::to_string(routes) + " routes";
    std::printf("%-44s %s (%zu of %zu cells differ)\n", what.c_str(), differ == 0 && compared > 0 ? "ok" : "FAIL",
                differ, compared);
    CHECK(differ == 0 && compared > 0);
}

// BF16 weights x F32 activations: every column bitwise gemv_bf16 (and gemv_bf16_pair's SiLU of a scaled sum).
void check_bf16(int rows, int cols, int columns, float silu_scale, uint32_t seed, int rows2 = 0) {
    const int total = rows + rows2;
    std::vector<uint8_t> w(static_cast<size_t>(total) * static_cast<size_t>(cols) * 2);
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0f, 0.05f);
    for (size_t i = 0; i < w.size() / 2; ++i) {
        const uint32_t bits = std::bit_cast<uint32_t>(normal(rng));
        const uint16_t h = static_cast<uint16_t>(bits >> 16);
        std::memcpy(w.data() + 2 * i, &h, 2);
    }
    DeviceBuffer<uint8_t> dw(w);
    DeviceBuffer<float> x(test::random_floats(static_cast<size_t>(cols) * columns, -3.0f, 3.0f, seed + 1));
    const uint8_t* w2 = rows2 > 0 ? dw.get() + static_cast<size_t>(rows) * cols * 2 : nullptr;
    DeviceBuffer<float> want(static_cast<size_t>(rows) * columns), got(static_cast<size_t>(rows) * columns);
    DeviceBuffer<float> want2(static_cast<size_t>(std::max(rows2, 1)) * columns),
        got2(static_cast<size_t>(std::max(rows2, 1)) * columns);
    for (int c = 0; c < columns; ++c)
        kernels::gemv_bf16_pair(dw.get(), rows, w2, rows2, cols, x.get() + static_cast<size_t>(c) * cols,
                                want.get() + static_cast<size_t>(c) * rows,
                                want2.get() + static_cast<size_t>(c) * static_cast<size_t>(rows2), nullptr, silu_scale,
                                1);
    const size_t weight_bytes = static_cast<size_t>((total + 63) / 64) * 64 * cols * 2;
    // packed rows, the tree's levels a block (an SM's: 16 x 256 KiB)
    DeviceBuffer<uint8_t> packed(columns >= 256 ? weight_bytes + (size_t{8} << 20) : 1);
    kernels::gemm_bf16(dw.get(), rows, cols, x.get(), got.get(), columns, silu_scale, nullptr, w2, rows2, got2.get(),
                       packed.get(), packed.bytes());
    std::vector<float> a = want.download(), b = got.download();
    if (rows2 > 0) {
        const std::vector<float> a2 = want2.download(), b2 = got2.download();
        a.insert(a.end(), a2.begin(), a2.end()), b.insert(b.end(), b2.begin(), b2.end());
    }
    size_t differ = 0;
    for (size_t i = 0; i < a.size(); ++i)
        differ += std::memcmp(&a[i], &b[i], sizeof(float)) != 0;
    const std::string what = "gemm_bf16 " + std::to_string(rows) + "x" + std::to_string(cols) + " at " +
                             std::to_string(columns) + " columns" + (silu_scale != 0.0f ? ", SiLU" : "") +
                             (rows2 > 0 ? " + " + std::to_string(rows2) + " paired" : "");
    std::printf("%-44s %s (%zu of %zu differ)\n", what.c_str(), differ == 0 ? "ok" : "FAIL", differ, a.size());
    CHECK(differ == 0);
}

// A chunk's BF16 up projection with the collapse (gemm_bf16_collapse): mixed and its Q8 bitwise gemv_bf16 then
// hc_collapse.
void check_bf16_collapse(int n_embd, int columns, uint32_t seed) {
    constexpr int kHc = 4, kCols = 320;
    const int rows = kHc * n_embd;
    const size_t n = static_cast<size_t>(columns), streams = static_cast<size_t>(rows) * n;
    std::vector<uint8_t> w(static_cast<size_t>(rows) * kCols * 2);
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0f, 0.05f);
    for (size_t i = 0; i < w.size() / 2; ++i) {
        const uint16_t h = static_cast<uint16_t>(std::bit_cast<uint32_t>(normal(rng)) >> 16);
        std::memcpy(w.data() + 2 * i, &h, 2);
    }
    DeviceBuffer<uint8_t> dw(w);
    DeviceBuffer<float> x(test::random_floats(kCols * n, -3.0f, 3.0f, seed + 1)),
        xn(test::random_floats(streams, -2.0f, 2.0f, seed + 2)), gate(streams), want(n_embd * n), got(n_embd * n);
    DeviceBuffer<BlockQ8> want_q(n_embd / 32 * n), got_q(n_embd / 32 * n);
    for (size_t c = 0; c < n; ++c)
        kernels::gemv_bf16_pair(dw.get(), rows, nullptr, 0, kCols, x.get() + c * kCols, gate.get() + c * rows, nullptr,
                                nullptr, 0.0f, 1);
    kernels::hc_collapse(xn.get(), gate.get(), want.get(), want_q.get(), n_embd, kHc, nullptr, columns);
    CHECK(kernels::gemm_bf16_collapse(dw.get(), n_embd, kHc, kCols, x.get(), xn.get(), got.get(), got_q.get(), columns,
                                      nullptr));
    const auto same = [](const auto& a, const auto& b) {
        return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0])) == 0;
    };
    const bool ok = same(want.download(), got.download()) && same(want_q.download(), got_q.download());
    const std::string what =
        "gemm_bf16_collapse " + std::to_string(rows) + "x320 at " + std::to_string(columns) + " columns";
    std::printf("%-44s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    CHECK(ok);
}

// gemm_bf16_tc (--fast-prefill) against the exact sum in double: every output within gemm.h's bound, 2^-8 x
// sum_k |w_k x_k| before the SiLU (after it, x 1.1 x the scale: the SiLU's slope is at most 1.0998); a second launch
// gives the same bits, and so does a launch of one column (the result does not depend on the column count).
void check_bf16_tc(int rows, int cols, int columns, float silu_scale, uint32_t seed, int rows2 = 0) {
    const int total = rows + rows2;
    std::vector<uint8_t> w(static_cast<size_t>(total) * static_cast<size_t>(cols) * 2);
    std::vector<float> wf(static_cast<size_t>(total) * static_cast<size_t>(cols));
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0f, 0.05f);
    for (size_t i = 0; i < wf.size(); ++i) {
        const uint16_t h = static_cast<uint16_t>(std::bit_cast<uint32_t>(normal(rng)) >> 16);
        std::memcpy(w.data() + 2 * i, &h, 2);
        wf[i] = std::bit_cast<float>(static_cast<uint32_t>(h) << 16);
    }
    const std::vector<float> xf = test::random_floats(static_cast<size_t>(cols) * columns, -3.0f, 3.0f, seed + 1);
    DeviceBuffer<uint8_t> dw(w);
    DeviceBuffer<float> x(xf);
    const uint8_t* w2 = rows2 > 0 ? dw.get() + static_cast<size_t>(rows) * cols * 2 : nullptr;
    const size_t n1 = static_cast<size_t>(rows) * columns, n2 = static_cast<size_t>(std::max(rows2, 1)) * columns;
    DeviceBuffer<float> got(n1), got2(n2), again(n1), again2(n2), one(rows), one2(std::max(rows2, 1));
    CHECK(kernels::gemm_bf16_tc(dw.get(), rows, cols, x.get(), got.get(), columns, silu_scale, nullptr, w2, rows2,
                                got2.get()));
    CHECK(kernels::gemm_bf16_tc(dw.get(), rows, cols, x.get(), again.get(), columns, silu_scale, nullptr, w2, rows2,
                                again2.get()));
    const int last = columns - 1;  // one column alone: the last, which a full launch puts in a partial tile
    CHECK(kernels::gemm_bf16_tc(dw.get(), rows, cols, x.get() + static_cast<size_t>(last) * cols, one.get(), 1,
                                silu_scale, nullptr, w2, rows2, one2.get()));
    const std::vector<float> a = got.download(), a2 = got2.download(), b = again.download(), b2 = again2.download();
    const std::vector<float> o = one.download(), o2 = one2.download();
    double worst = 0.0;  // the largest error as a fraction of its bound
    size_t over = 0;
    for (int c = 0; c < columns; ++c)
        for (int r = 0; r < total; ++r) {
            double sum = 0.0, mag = 0.0;
            for (int k = 0; k < cols; ++k) {
                const double p =
                    static_cast<double>(wf[static_cast<size_t>(r) * cols + k]) * xf[static_cast<size_t>(c) * cols + k];
                sum += p, mag += std::abs(p);
            }
            const bool first = r < rows;
            double want = sum, bound = mag / 256.0;
            if (first && silu_scale != 0.0f) {
                const double z = sum * silu_scale;
                want = z / (1.0 + std::exp(-z)), bound *= 1.1 * std::abs(silu_scale);
            }
            const float v =
                first ? a[static_cast<size_t>(c) * rows + r] : a2[static_cast<size_t>(c) * rows2 + r - rows];
            const double err = std::abs(v - want) / std::max(bound, 1e-30);
            worst = std::max(worst, err);
            over += err > 1.0;
        }
    const bool same = std::memcmp(a.data(), b.data(), a.size() * 4) == 0 &&
                      (rows2 == 0 || std::memcmp(a2.data(), b2.data(), a2.size() * 4) == 0);
    const bool alone = std::memcmp(o.data(), a.data() + static_cast<size_t>(last) * rows, o.size() * 4) == 0 &&
                       (rows2 == 0 || std::memcmp(o2.data(), a2.data() + static_cast<size_t>(last) * rows2,
                                                  static_cast<size_t>(rows2) * 4) == 0);
    const std::string what = "gemm_bf16_tc " + std::to_string(rows) + "x" + std::to_string(cols) + " at " +
                             std::to_string(columns) + " columns" + (silu_scale != 0.0f ? ", SiLU" : "") +
                             (rows2 > 0 ? " + " + std::to_string(rows2) + " paired" : "");
    std::printf("%-44s %s (largest error %.3f of the bound, %zu over; %s; %s)\n", what.c_str(),
                over == 0 && same && alone ? "ok" : "FAIL", worst, over, same ? "repeatable" : "NOT repeatable",
                alone ? "one column alone the same" : "one column alone DIFFERS");
    CHECK(over == 0 && same && alone);
}

}  // namespace

int main() {
    try {
        kernels::upload_iq_tables();
        for (const Type t : {Type::Q6_K, Type::Q5_K, Type::Q4_K, Type::IQ4_XS, Type::IQ4_NL, Type::Q8_0}) {
            CHECK(kernels::gemm_q8_supports(t));
            for (const int columns : {1, 7, 131, 600})
                check_shape(t, 48, 2560, columns, 11u + static_cast<uint32_t>(columns));
            for (const int columns : {65, 300})
                check_shape(t, 32, 6144, columns, 101u + static_cast<uint32_t>(columns));
        }
        for (const Type t : {Type::IQ4_NL, Type::Q8_0})  // K = 640 (the shared expert's down): a short last octet
            for (const int columns : {9, 200})
                check_shape(t, 32, 640, columns, 201u + static_cast<uint32_t>(columns));
        // Long Q8_0 mixer rows keep each canonical lane's sum across all 320 weight blocks.
        CHECK(kernels::gemm_q8_fits(6144) && !kernels::gemm_q8_fits(10240));
        CHECK(!kernels::gemm_q8_can_run(Type::Q8_0, 10240, 63) && !kernels::gemm_q8_can_run(Type::Q6_K, 10240, 64));
        for (const int columns : {16, 64, 65, 257})  // 16: the block drafter's rows (model/block_draft.cpp)
            check_shape(Type::Q8_0, 320, 10240, columns, 640u + static_cast<uint32_t>(columns));
        for (const auto& [rows, cols] : {std::pair{10240, 320}, {10240, 2560}, {2560, 2560}, {2560, 640}})
            for (const int columns : {9, 300})
                check_shape(Type::Q8_0, rows, cols, columns, 221u + static_cast<uint32_t>(rows / 32 + columns));
        for (const int columns : {9, 600})  // whole 128-row items: gemm_short_kernel's column ranges
            check_shape(Type::IQ4_NL, 256, 640, columns, 211u + static_cast<uint32_t>(columns));
        // rows that do not fill the last 16-row tile: Qwen4's 4 Q8_0 inject rows (8,192 wide), and others
        for (const int columns : {64, 300})
            check_shape(Type::Q8_0, 4, 8192, columns, 701u + static_cast<uint32_t>(columns));
        for (const Type t : {Type::Q8_0, Type::Q6_K})
            check_shape(t, 37, 2560, 131, 711u);
        // Q8_0 rows of 2,048, 4,096 and 8,192 values from 256 columns (gemm_wide_kernel): a short last item, a ragged
        // last pass and columns split into ranges; 4,096 in two halves of the canonical lanes, 18 items on 16 blocks;
        // 8,192 in halves over 32-row items (the mixers' down rows).
        check_shape(Type::Q8_0, 100, 2048, 257, 731u);
        check_shape(Type::Q8_0, 1100, 4096, 260, 732u);
        // The mixer loads one group of 16 columns per warp. Test the last partial group,
        // a second column range, a short row tile and whole warps after the last column.
        for (int count : {256, 257, 319, 384, 513, 1025, 4096})
            check_shape(Type::Q8_0, 260, 8192, count, 740u + static_cast<uint32_t>(count));
        check_shape(Type::Q8_0, 100, 8192, 300, 733u);
        // Q4_K, Q5_K, Q6_K and IQ4_XS rows of 2,560 and 6,144 values from 256 columns (gemm_wide_k_kernel): a short
        // last item, columns split into ranges with a ragged last pass, and a whole column range an item
        for (const Type t : {Type::Q6_K, Type::Q5_K, Type::Q4_K, Type::IQ4_XS}) {
            check_shape(t, 160, 2560, 300, 741u);
            check_shape(t, 96, 6144, 260, 742u);
        }
        check_shape(Type::Q6_K, 1088, 2560, 520, 743u);
        check_shape(Type::Q4_K, 1056, 6144, 300, 744u);
        // ... and of 2,048 and 4,096 values (the GSQ-RCO Qwen4 file's dense matrices): 64-row items of 32 resident
        // units, 32-row items of 64
        for (const Type t : {Type::Q6_K, Type::Q5_K, Type::Q4_K, Type::IQ4_XS}) {
            check_shape(t, 200, 2048, 300, 745u);
            check_shape(t, 100, 4096, 260, 746u);
        }
        check_shape(Type::Q5_K, 1100, 2048, 520, 747u);
        // K <= 512 in whole 128-row items (gemm_short_kernel): Qwen4's shared expert down and mixer up, and K-quants
        check_shape(Type::Q8_0, 2048, 512, 131, 721u);
        check_shape(Type::Q8_0, 8192, 256, 70, 722u);
        for (const Type t : {Type::Q6_K, Type::Q5_K, Type::Q4_K})
            check_shape(t, 256, 512, 600, 723u);
        CHECK(!kernels::gemm_q8_supports(Type::IQ3_S));
        kernels::upload_gemm_tables();
        for (const Type t : {Type::IQ2_S, Type::IQ3_XXS, Type::IQ3_S, Type::IQ4_XS})
            check_experts(t, 640, 2560, false, 37, 300u);  // gate and up: the columns' inputs
        for (const Type t : {Type::IQ4_NL, Type::Q2_0})
            check_experts(t, 2560, 640, true, 23, 400u);  // down: each route's h
        // Qwen4-35B-A3B's experts (rows 512, width 2,048) in the formats of its unsloth and ISTA files; at 1, 5 and 19
        // columns the buckets hold about 1, 5 and 19 routes (the popular expert twice that): passes of one to four
        // n-tiles
        for (const Type t : {Type::Q8_0, Type::Q6_K, Type::Q5_K, Type::Q4_K, Type::IQ4_XS, Type::IQ3_S, Type::IQ3_XXS,
                             Type::IQ2_S, Type::IQ2_XS, Type::IQ2_XXS, Type::IQ1_M})
            for (const int columns : {37, 1, 5, 19})
                for (const bool every : {false, true})
                    check_experts(t, 512, 2048, false, columns, 310u, every);
        for (const Type t : {Type::Q8_0, Type::Q6_K, Type::Q5_K, Type::Q4_K, Type::IQ4_XS, Type::IQ3_S, Type::IQ3_XXS,
                             Type::IQ2_S, Type::IQ2_XS, Type::IQ2_XXS, Type::IQ1_M})
            for (const int columns : {23, 1, 5, 19})
                for (const bool every : {false, true})
                    check_experts(t, 2048, 512, true, columns, 410u, every);
        // Exercise both small Q6_K kernels with every two-byte offset in an aligned line.
        check_experts(Type::Q6_K, 512, 2048, false, 11, 712u, false, true);
        check_experts(Type::Q6_K, 2048, 512, true, 5, 713u, false, true);
        // ... and the fetching block of the IQ formats' down projections
        check_experts(Type::IQ3_S, 2048, 512, true, 5, 714u, false, true);
        check_bf16(320, 10240, 37, 0.25f, 500u);      // a mixer's down projection, its SiLU
        check_bf16(320, 10240, 70, 0.25f, 501u, 4);   // with its inject rows paired in
        check_bf16(10240, 320, 9, 0.0f, 502u);        // up (the short-row kernel's shape)
        check_bf16(512, 2560, 130, 0.0f, 503u);       // the router
        check_bf16(512, 2560, 70, 0.0f, 505u, 1);     // with the shared expert's gate row: one row past the tiles
        check_bf16(78, 264, 257, 0.25f, 506u, 3);     // packed weights with incomplete tiles and a second matrix
        check_bf16(48, 264, 5, 0.0f, 504u);           // 33 chunks: lane 0's pass has two; rows short of a tile
        check_bf16(320, 10240, 300, 0.25f, 507u, 4);  // a chunk's down projection: an incomplete column tile
        check_bf16(10240, 320, 300, 0.0f, 508u);      // a chunk's up projection (its own kernel)
        check_bf16(100, 320, 600, 0.0f, 509u);        // the same with rows short of a tile, 5 column tiles
        check_bf16(512, 2560, 257, 0.0f, 510u, 1);    // a chunk's router
        check_bf16_collapse(2560, 300, 512u);         // a chunk's mixer up rows and collapse: a short column tile
        check_bf16_collapse(64, 600, 513u);           // two blocks, 10 column tiles
        check_bf16(2560, 2560, 300, 0.0f, 511u);      // 80 tiles: a block runs several, its tree region reused
        check_expert_h();
        for (int columns : {9, 64, 300, 4096})
            for (bool recompute : {false, true})  // Qwen4's mixer up rows
                check_collapse(2048, 256, columns, recompute, 900u + static_cast<uint32_t>(columns));
        check_collapse(512, 320, 77, true, 950u);
        for (const Type t :
             {Type::Q6_K, Type::IQ3_S, Type::IQ3_XXS, Type::IQ2_S, Type::IQ2_XS, Type::IQ2_XXS, Type::IQ1_M})
            for (const int columns : {37, 5, 300})  // buckets of 1 to 300 slots: short and several passes
                check_swiglu(t, columns, 810u + static_cast<uint32_t>(columns));
        check_bf16_tc(320, 10240, 37, 0.25f, 600u);     // --fast-prefill: a mixer's down projection, its SiLU
        check_bf16_tc(320, 10240, 70, 0.25f, 601u, 4);  // with its inject rows paired in
        check_bf16_tc(10240, 320, 9, 0.0f, 602u);       // up
        check_bf16_tc(512, 2560, 130, 0.0f, 603u);      // the router
        check_bf16_tc(37, 256, 5, 0.0f, 604u);          // rows and columns short of a tile
    } catch (const std::exception& e) {
        std::fprintf(stderr, "gemm_test: %s\n", e.what());
        return 1;
    }
    return test::test_exit_code();
}

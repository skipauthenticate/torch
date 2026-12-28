// Routed experts of one layer over a prefill chunk: the launches model.cpp's routed_experts runs when every expert is
// resident (expert_buckets, q8_gather_columns, expert_swiglu_columns, gemm_q8_experts for the down rows), on the
// model's expert shapes and formats, timed with CUDA events. Weights are random valid blocks in mapped pinned memory,
// as the engine keeps resident experts; each column routes k distinct experts drawn with popularity 1 / (rank +
// 1)^skew, so the buckets are uneven as a real prompt's are. Prints ms per launch kind and the int8 TOPS of the
// products, and digests of the first run's h and y, to compare builds bit for bit.
//
// usage: torch_bench_experts MODEL-00001-of-0000N.gguf [--columns N, default 4096] [--skew S, default 0.6]
//                            [--reps R, default 5]
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "core/cuda_check.h"
#include "formats/types.h"
#include "gguf/gguf.h"
#include "kernels/gemm/gemm.h"
#include "kernels/gemv/gemv.h"
#include "model/config.h"

namespace {

using namespace torch;

uint64_t g_seed = 0x9E3779B97F4A7C15ull;
uint64_t next() {
    g_seed ^= g_seed << 13, g_seed ^= g_seed >> 7, g_seed ^= g_seed << 17;
    return g_seed;
}
double uniform() {
    return static_cast<double>(next() >> 11) / 9007199254740992.0;
}

// Random blocks of `type` with finite, moderate F16 scales (as bench/kernels.cu fills them).
void fill(Type type, uint8_t* p, size_t bytes) {
    for (size_t i = 0; i < bytes; i += 8) {
        const uint64_t v = next();
        std::memcpy(p + i, &v, std::min<size_t>(8, bytes - i));
    }
    const size_t block = type_info(static_cast<uint32_t>(type))->block_bytes;
    const std::vector<size_t> at = type == Type::Q6_K                         ? std::vector<size_t>{208}
                                   : type == Type::Q4_K || type == Type::Q5_K ? std::vector<size_t>{0, 2}
                                                                              : std::vector<size_t>{0};
    for (size_t b = 0; b + block <= bytes; b += block)
        for (const size_t o : at) {
            const auto h = static_cast<uint16_t>(0x2000 | (next() & 0x03FF));
            std::memcpy(p + b + o, &h, 2);
        }
}

}  // namespace

int main(int argc, char** argv) {
    std::string path;
    int n = 4096, reps = 5;
    double skew = 0.6;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--columns" && i + 1 < argc)
            n = std::atoi(argv[++i]);
        else if (a == "--skew" && i + 1 < argc)
            skew = std::atof(argv[++i]);
        else if (a == "--reps" && i + 1 < argc)
            reps = std::atoi(argv[++i]);
        else
            path = a;
    }
    if (path.empty() || n < 1 || reps < 1) {
        std::fprintf(stderr,
                     "usage: torch_bench_experts MODEL-00001-of-0000N.gguf [--columns N] [--skew S] [--reps R]\n");
        return 2;
    }
    const gguf::File file = gguf::File::open_model(path, /*header_only=*/true);
    const model::Config cfg = model::Config::read(file);
    const gguf::TensorInfo* tg = file.tensor("blk.0.ffn_gate_exps.weight");
    const gguf::TensorInfo* td = file.tensor("blk.0.ffn_down_exps.weight");
    if (!tg || !td) {
        std::fprintf(stderr, "The model has no routed experts in layer 0.\n");
        return 2;
    }
    const auto gtype = static_cast<Type>(tg->type), dtype = static_cast<Type>(td->type);
    const int E = cfg.n_embd, FF = cfg.n_ff_expert, NE = cfg.n_expert, K = cfg.n_expert_used, routes = n * K;
    const size_t gbytes = tg->slice_bytes(), dbytes = td->slice_bytes();
    std::printf("%s: %d experts, %d a column, gate/up %s %dx%d, down %s %dx%d; %d columns, skew %.2f\n", path.c_str(),
                NE, K, std::string(type_info(tg->type)->name).c_str(), FF, E,
                std::string(type_info(td->type)->name).c_str(), E, FF, n, skew);

    // weights: gate, up and down slices of every expert, mapped pinned
    const size_t slice = (2 * gbytes + dbytes + 255) / 256 * 256, total = slice * static_cast<size_t>(NE);
    void* host = nullptr;
    TORCH_CUDA_CHECK(cudaHostAlloc(&host, total, cudaHostAllocMapped));
    void* dev = nullptr;
    TORCH_CUDA_CHECK(cudaHostGetDevicePointer(&dev, host, 0));
    std::vector<const uint8_t*> table(3 * static_cast<size_t>(NE));
    for (int e = 0; e < NE; ++e) {
        auto* h = static_cast<uint8_t*>(host) + slice * static_cast<size_t>(e);
        const auto* d = static_cast<const uint8_t*>(dev) + slice * static_cast<size_t>(e);
        fill(gtype, h, 2 * gbytes);
        fill(dtype, h + 2 * gbytes, dbytes);
        table[static_cast<size_t>(e)] = d;
        table[static_cast<size_t>(NE + e)] = d + gbytes;
        table[static_cast<size_t>(2 * NE + e)] = d + 2 * gbytes;
    }
    const uint8_t** dtable = nullptr;
    TORCH_CUDA_CHECK(cudaMalloc(&dtable, sizeof(void*) * table.size()));
    TORCH_CUDA_CHECK(cudaMemcpy(dtable, table.data(), sizeof(void*) * table.size(), cudaMemcpyHostToDevice));

    // routes: k distinct experts a column, popularity by a random rank
    std::vector<int> rank(static_cast<size_t>(NE));
    for (int e = 0; e < NE; ++e)
        rank[static_cast<size_t>(e)] = e;
    for (int e = NE - 1; e > 0; --e)
        std::swap(rank[static_cast<size_t>(e)], rank[next() % static_cast<uint64_t>(e + 1)]);
    std::vector<double> weight(static_cast<size_t>(NE));
    for (int e = 0; e < NE; ++e)
        weight[static_cast<size_t>(e)] = 1.0 / std::pow(rank[static_cast<size_t>(e)] + 1.0, skew);
    std::vector<int32_t> ids(static_cast<size_t>(routes));
    std::vector<int> count(static_cast<size_t>(NE));
    for (int t = 0; t < n; ++t) {
        std::vector<double> w = weight;
        for (int r = 0; r < K; ++r) {
            double sum = 0;
            for (const double v : w)
                sum += v;
            double pick = uniform() * sum;
            int e = 0;
            while (e < NE - 1 && (pick -= w[static_cast<size_t>(e)]) > 0)
                ++e;
            w[static_cast<size_t>(e)] = 0;
            ids[static_cast<size_t>(t * K + r)] = e;
            ++count[static_cast<size_t>(e)];
        }
    }
    std::vector<int> sorted = count;
    std::sort(sorted.begin(), sorted.end());
    std::printf("bucket sizes: min %d, median %d, max %d\n", sorted.front(), sorted[sorted.size() / 2], sorted.back());
    int32_t* did = nullptr;
    TORCH_CUDA_CHECK(cudaMalloc(&did, sizeof(int32_t) * ids.size()));
    TORCH_CUDA_CHECK(cudaMemcpy(did, ids.data(), sizeof(int32_t) * ids.size(), cudaMemcpyHostToDevice));

    // the chunk's input (b.mixed's Q8) and the launches' buffers, as Buffers::lay_out_chunk sizes them
    std::vector<float> xs(static_cast<size_t>(n) * E);
    for (float& v : xs)
        v = static_cast<float>(uniform() * 4.0 - 2.0);
    float* x = nullptr;
    TORCH_CUDA_CHECK(cudaMalloc(&x, sizeof(float) * xs.size()));
    TORCH_CUDA_CHECK(cudaMemcpy(x, xs.data(), sizeof(float) * xs.size(), cudaMemcpyHostToDevice));
    kernels::BlockQ8* xq = nullptr;
    TORCH_CUDA_CHECK(cudaMalloc(&xq, sizeof(kernels::BlockQ8) * xs.size() / 32));
    kernels::quantize_q8(x, static_cast<int64_t>(xs.size()), xq, nullptr);
    void *bucket_memory = nullptr, *xg_memory = nullptr, *h_memory = nullptr;
    TORCH_CUDA_CHECK(cudaMalloc(&bucket_memory, kernels::expert_buckets_bytes(NE, routes)));
    const kernels::ExpertBuckets b = kernels::expert_buckets_at(bucket_memory, NE, routes);
    TORCH_CUDA_CHECK(cudaMalloc(&xg_memory, kernels::q8_columns_bytes(E / 32, b.slots + 64)));
    TORCH_CUDA_CHECK(cudaMalloc(&h_memory, kernels::q8_columns_bytes(FF / 32, b.slots + 64)));
    kernels::Q8Columns xg = kernels::q8_columns_at(xg_memory, E / 32, b.slots + 64);
    kernels::Q8Columns hc = kernels::q8_columns_at(h_memory, FF / 32, b.slots + 64);
    xg.columns = hc.columns = b.slots;
    float *y = nullptr, *gate = nullptr, *up = nullptr;
    TORCH_CUDA_CHECK(cudaMalloc(&y, sizeof(float) * static_cast<size_t>(routes) * E));
    TORCH_CUDA_CHECK(cudaMalloc(&gate, sizeof(float) * static_cast<size_t>(b.slots) * FF));
    TORCH_CUDA_CHECK(cudaMalloc(&up, sizeof(float) * static_cast<size_t>(b.slots) * FF));
    const size_t h_bytes = kernels::q8_columns_bytes(FF / 32, b.slots + 64), y_bytes = sizeof(float) * routes * E;
    TORCH_CUDA_CHECK(cudaMemset(h_memory, 0, h_bytes));  // so the digests below cover written cells only
    TORCH_CUDA_CHECK(cudaMemset(y, 0, y_bytes));
    int32_t* pos = nullptr;
    unsigned long long* route_counts = nullptr;
    uint32_t* last_use = nullptr;
    TORCH_CUDA_CHECK(cudaMalloc(&pos, sizeof(int32_t)));
    TORCH_CUDA_CHECK(cudaMemset(pos, 0, sizeof(int32_t)));
    TORCH_CUDA_CHECK(cudaMalloc(&route_counts, sizeof(unsigned long long) * NE));
    TORCH_CUDA_CHECK(cudaMalloc(&last_use, sizeof(uint32_t) * NE));
    kernels::upload_gemm_tables();

    cudaStream_t stream = nullptr;
    TORCH_CUDA_CHECK(cudaStreamCreate(&stream));
    enum { kBuckets, kGather, kSwiglu, kDown, kSplit, kLaunches };
    const char* names[kLaunches] = {"buckets", "gather", "gate+up+swiglu", "down", "gate, up, h (3 launches)"};
    std::vector<std::vector<float>> ms(kLaunches);
    cudaEvent_t ev[kLaunches + 1];
    for (cudaEvent_t& e : ev)
        TORCH_CUDA_CHECK(cudaEventCreate(&e));
    bool fused = true;
    for (int rep = 0; rep <= reps; ++rep) {  // rep 0 warms up
        TORCH_CUDA_CHECK(cudaEventRecord(ev[0], stream));
        kernels::expert_buckets(did, routes, K, NE, b, 0, pos, route_counts, last_use, stream);
        TORCH_CUDA_CHECK(cudaEventRecord(ev[1], stream));
        kernels::q8_gather_columns(xq, E / 32, b, K, xg, stream);
        TORCH_CUDA_CHECK(cudaEventRecord(ev[2], stream));
        fused = kernels::expert_swiglu_columns(gtype, dtable, dtable + NE, b, FF, E, xg, hc, stream);
        TORCH_CUDA_CHECK(cudaEventRecord(ev[3], stream));
        kernels::gemm_q8_experts(dtype, dtable + 2 * NE, b, NE, E, FF, hc, b.slot_route, y, stream, 0);
        TORCH_CUDA_CHECK(cudaEventRecord(ev[4], stream));
        if (rep == 0) {  // digests of the fused launch's h and the down rows' y, to compare builds bit for bit
            TORCH_CUDA_CHECK(cudaStreamSynchronize(stream));
            const auto digest = [](const void* d, size_t bytes) {
                std::vector<uint8_t> v(bytes);
                TORCH_CUDA_CHECK(cudaMemcpy(v.data(), d, bytes, cudaMemcpyDeviceToHost));
                uint64_t f = 1469598103934665603ull;
                for (uint8_t c : v)
                    f = (f ^ c) * 1099511628211ull;
                return static_cast<unsigned long long>(f);
            };
            std::printf("digests: h %016llx y %016llx\n", digest(h_memory, h_bytes), digest(y, y_bytes));
        }
        kernels::gemm_q8_experts(gtype, dtable, b, NE, FF, E, xg, nullptr, gate, stream, 0);
        kernels::gemm_q8_experts(gtype, dtable + NE, b, NE, FF, E, xg, nullptr, up, stream, 0);
        kernels::expert_h_columns(gate, up, b, NE, hc, stream);
        TORCH_CUDA_CHECK(cudaEventRecord(ev[5], stream));
        TORCH_CUDA_CHECK(cudaStreamSynchronize(stream));
        if (rep == 0)
            continue;
        for (int k = 0; k < kLaunches; ++k) {
            float t = 0;
            TORCH_CUDA_CHECK(cudaEventElapsedTime(&t, ev[k], ev[k + 1]));
            ms[static_cast<size_t>(k)].push_back(t);
        }
    }
    const double macs_gu = 2.0 * routes * FF * E, macs_d = 1.0 * routes * E * FF;
    for (int k = 0; k < kLaunches; ++k) {
        std::vector<float>& v = ms[static_cast<size_t>(k)];
        std::sort(v.begin(), v.end());
        const double med = v[v.size() / 2];
        const double macs = k == kSwiglu || k == kSplit ? macs_gu : k == kDown ? macs_d : 0;
        std::printf("%-26s %8.3f ms (min %.3f)", names[k], med, v.front());
        if (macs > 0)
            std::printf("  %5.2f TOPS", 2 * macs / med / 1e9);
        if (k == kSwiglu && !fused)
            std::printf("  (not fused: no launch)");
        std::printf("\n");
    }
    const double layer = ms[kBuckets][reps / 2] + ms[kGather][reps / 2] + ms[kSwiglu][reps / 2] + ms[kDown][reps / 2];
    std::printf("layer (buckets, gather, fused gate+up, down) %.3f ms; x %d layers %.1f ms\n", layer, cfg.n_layer,
                layer * cfg.n_layer);
    return 0;
}

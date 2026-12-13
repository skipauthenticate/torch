// Check every restored Qwen4 prompt vector. A wrong embedding can affect only
// the draft layer, so equal output scores alone cannot check this copy.
#include <cstdint>
#include <cstring>
#include <exception>
#include <vector>

#include "../unit/check.h"
#include "device.h"
#include "kernels/hc/hc.h"
#include "kernels/ple/ple.h"

using torch::test::DeviceBuffer;
namespace kernels = torch::kernels;

int main() try {
    constexpr int group = 37, n = 129, width = 2048, streams = 4;
    std::vector<int32_t> index(n);
    for (int i = 0; i < n; ++i)
        index[i] = (i * 19 + 5) % group;
    const auto x = torch::test::random_floats(group * width, -1, 1, 128);
    const auto packed = torch::test::random_floats(group * 12356, -1, 1, 129);
    DeviceBuffer<int32_t> map(index);
    DeviceBuffer<float> input(x), projections(packed), emb(n * width), res(n * width * streams);
    DeviceBuffer<float> qkv(n * 8192), z(n * 4096), beta(n * 32), alpha(n * 32), inject(n * 4);
    kernels::expand_initial(input.get(), map.get(), projections.get(), group, n, emb.get(), res.get(), qkv.get(),
                            z.get(), beta.get(), alpha.get(), inject.get(), nullptr);
    const auto check = [&](const DeviceBuffer<float>& result, const float* src, int size, int copies = 1) {
        const auto host = result.download();
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < copies; ++j)
                CHECK(std::memcmp(host.data() + (i * copies + j) * size, src + index[i] * size,
                                  sizeof(float) * static_cast<size_t>(size)) == 0);
    };
    check(emb, x.data(), width);
    check(res, x.data(), width, streams);
    const float* next = packed.data();
    for (auto* result : {&qkv, &z, &beta, &alpha, &inject}) {
        const int size = static_cast<int>(result->bytes() / (n * sizeof(float)));
        check(*result, next, size);
        next += size * group;
    }
    CHECK(next == packed.data() + packed.size());
    // Reuse the buffers for normalized keys and values.
    kernels::ple_expand(projections.get(), input.get(), map.get(), res.get(), emb.get(), width, streams, n, nullptr);
    check(res, packed.data(), width * streams);
    check(emb, x.data(), width);
    return torch::test::test_exit_code();
} catch (const std::exception& e) {
    std::fprintf(stderr, "expand_test: %s\n", e.what());
    return 1;
}

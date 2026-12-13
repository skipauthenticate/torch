// Compare a table read in one pass with a read that exposes the first complete columns early.
#include <algorithm>
#include <filesystem>
#include <future>
#include <utility>
#include <vector>

#include "check.h"
#include "gguf_writer.h"
#include "runtime/ple_rows.h"

using namespace torch;

int main(int argc, char** argv) {
    if (argc != 2)
        return 2;
    constexpr int dim = 8, count = 640, heads = 2;
    model::Config cfg;
    cfg.ple_ngram = 3;
    cfg.ple_heads_per_ngram = 1;
    cfg.ple_dim = dim;
    cfg.ple_eos = 999;
    cfg.ple_multipliers = {1, 0, 0};
    cfg.ple_head_vocab = {512, 512};
    cfg.ple_head_offsets = {0, 512};
    const auto path = std::filesystem::path(argv[1]) / "ple_stream_test.gguf";
    test::Writer writer;
    writer.header(1, 0)
        .tensor("per_layer_token_embd.weight", {dim, 1024}, static_cast<uint32_t>(Type::F32), 0)
        .data({});
    for (int i = 0; i < 1024 * dim; ++i)
        writer.put<float>(static_cast<float>(i));
    writer.save(path);
    {
        const auto model_file = gguf::File::open_model(path);
        const runtime::DirectFile source(model_file);
        runtime::PleRows rows(cfg, model_file, source, 16);
        // Each fifth position repeats an earlier row. The final 128 positions also
        // refer to rows that the first part has already read.
        std::vector<int32_t> history{9, 8, 7};
        for (int t = 0; t < count; ++t)
            history.push_back(t % 5 == 4 ? (t / 5) % 32 : t - t / 5);
        std::vector<float> ref(count * heads * dim), actual(ref.size(), -1);
        CHECK(rows.read_tokens(history, 3, count, ref.data()) == 0);
        std::promise<int> signal;
        auto ready = signal.get_future();
        auto task = std::async(std::launch::async, [&, out = std::move(signal)]() mutable {
            auto notify = std::move(out);
            return rows.read_tokens(history, 3, count, actual.data(), &notify);
        });
        const int first = ready.get();
        CHECK(first == 384);
        if (first == 384)
            CHECK(std::equal(ref.begin(), ref.begin() + first * heads * dim, actual.begin()));
        CHECK(task.get() == first);
        CHECK(ref == actual);
        std::fill(history.begin(), history.end(), 7);
        std::promise<int> unused;
        CHECK(rows.read_tokens(history, 3, count, actual.data(), &unused) == 0);
        CHECK(actual[0] == 7 * dim);
        CHECK(actual.back() == (512 + 7) * dim + dim - 1);
    }
    std::filesystem::remove(path);
    return test::test_exit_code();
}

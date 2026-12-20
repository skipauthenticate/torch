// Config::read on the metadata of the supported shapes, written as in-memory headers: Qwen3.8-Flash-Next (48 layers,
// no multi-token-prediction block), Qwen4-35B-A3B (40 layers and blk.40, 8 query heads per KV head) and Muse Glimmer
// 1.5 (dense, sliding-window blocks), and the files it must refuse.
#include "model/config.h"

#include <cstdint>
#include <string>
#include <vector>

#include "check.h"
#include "core/error.h"
#include "gguf_writer.h"

using namespace torch;
using gguf::ValueType;

namespace {

struct Shape {
    int blocks, nextn, embd, heads, kv_heads, k_heads, v_heads, experts, used, ff, rank, ple_dim;
    bool list_recurrent = false;  // write attention.recurrent_layers as Qwen4's files do
    int flip_recurrent = -1;      // a layer whose listed kind contradicts full_attention_interval
};

const Shape kQwen38{48, 0, 2560, 24, 2, 16, 48, 512, 10, 640, 320, 160};
const Shape kQwen4{41, 1, 2048, 16, 2, 16, 32, 256, 8, 512, 256, 128, true};

gguf::File header(const Shape& s) {
    constexpr int kVocab = 248320;
    const auto u32 = [](test::Writer& w, const std::string& k, uint32_t v) { w.key_u32("qwen4exp." + k, v); };
    test::Writer w;
    const int keys = 33 + (s.nextn > 0) + s.list_recurrent;
    w.header(1, static_cast<uint64_t>(keys)).key_string("general.architecture", "qwen4exp");
    u32(w, "block_count", static_cast<uint32_t>(s.blocks));
    if (s.nextn > 0)
        u32(w, "nextn_predict_layers", static_cast<uint32_t>(s.nextn));
    u32(w, "embedding_length", static_cast<uint32_t>(s.embd));
    u32(w, "context_length", 262144);
    w.key_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    u32(w, "full_attention_interval", 4);
    u32(w, "attention.head_count", static_cast<uint32_t>(s.heads));
    u32(w, "attention.head_count_kv", static_cast<uint32_t>(s.kv_heads));
    u32(w, "attention.key_length", 256);
    u32(w, "rope.dimension_count", 64);
    w.key_f32("qwen4exp.rope.freq_base", 1e7f);
    u32(w, "attention.indexer.top_k", 2048);
    u32(w, "ssm.group_count", static_cast<uint32_t>(s.k_heads));
    u32(w, "ssm.time_step_rank", static_cast<uint32_t>(s.v_heads));
    u32(w, "ssm.state_size", 128);
    u32(w, "ssm.conv_kernel", 4);
    u32(w, "expert_count", static_cast<uint32_t>(s.experts));
    u32(w, "expert_used_count", static_cast<uint32_t>(s.used));
    u32(w, "expert_feed_forward_length", static_cast<uint32_t>(s.ff));
    u32(w, "expert_shared_feed_forward_length", static_cast<uint32_t>(s.ff));
    u32(w, "hyper_connection.count", 4);
    u32(w, "hyper_connection.low_rank", static_cast<uint32_t>(s.rank));
    w.key_array("qwen4exp.ple.layers", ValueType::I32, std::vector<int32_t>{1});
    u32(w, "ple.ngram_size", 3);
    u32(w, "ple.heads_per_ngram", 8);
    u32(w, "embedding_length_per_layer_input", static_cast<uint32_t>(s.ple_dim));
    u32(w, "ple.conv_kernel", 4);
    u32(w, "ple.eos_token_id", 248044);
    w.key_array("qwen4exp.ple.layer_multipliers", ValueType::U64, std::vector<uint64_t>{3, 5, 7});
    w.key_array("qwen4exp.ple.head_offsets", ValueType::U64, std::vector<uint64_t>(16, 0));
    w.key_array("qwen4exp.ple.head_vocab_sizes", ValueType::U64, std::vector<uint64_t>(16, 11));
    w.key_array("qwen4exp.rope.dimension_sections", ValueType::I32, std::vector<int32_t>{11, 11, 10, 0});
    if (s.list_recurrent) {
        std::vector<uint8_t> recurrent;
        for (int il = 0; il < s.blocks; ++il)  // the multi-token-prediction block after the trunk is attention
            recurrent.push_back(il < s.blocks - s.nextn && (il + 1) % 4 != 0 ? (il != s.flip_recurrent)
                                                                             : (il == s.flip_recurrent));
        w.key_array("qwen4exp.attention.recurrent_layers", ValueType::Bool, recurrent);
    }
    w.key_u32("tokenizer.ggml.eos_token_id", 248046);
    w.tensor("token_embd.weight", {s.embd, kVocab}, static_cast<uint32_t>(Type::Q8_0), 0);
    return gguf::File::parse(std::move(w.bytes));
}

// Muse Glimmer 1.5's keys; `heads` query heads over 2 KV heads.
gguf::File glimmer_header(int heads = 32) {
    const auto u32 = [](test::Writer& w, const std::string& k, uint32_t v) { w.key_u32("muse-glimmer." + k, v); };
    test::Writer w;
    w.header(1, 17).key_string("general.architecture", "muse-glimmer");
    u32(w, "block_count", 52);
    u32(w, "context_length", 1048576);
    u32(w, "embedding_length", 6656);
    u32(w, "feed_forward_length", 19968);
    u32(w, "attention.head_count", static_cast<uint32_t>(heads));
    u32(w, "attention.head_count_kv", 2);
    u32(w, "attention.key_length", 128);
    u32(w, "attention.value_length", 128);
    u32(w, "attention.sliding_window", 2048);
    w.key_f32("muse-glimmer.rope.freq_base", 500000.0f);
    w.key_f32("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5f);
    w.key_f32("muse-glimmer.final_logit_softcapping", 20.0f);
    w.key_f32("muse-glimmer.logit_scale", 0.19611613f);
    std::vector<uint8_t> sliding;
    for (int il = 0; il < 52; ++il)
        sliding.push_back(il % 4 != 3);
    w.key_array("muse-glimmer.attention.sliding_window_pattern", ValueType::Bool, sliding);
    w.key_u32("tokenizer.ggml.eos_token_id", 200001);
    w.key_array("tokenizer.ggml.token_type", ValueType::I32, std::vector<int32_t>(202048, 1));
    // four dimensions, the unused ones 1, as the published file stores every tensor
    w.tensor("token_embd.weight", {6656, 202048, 1, 1}, static_cast<uint32_t>(Type::Q8_0), 0);
    return gguf::File::parse(std::move(w.bytes));
}

bool refused(const Shape& s) {
    try {
        model::Config::read(header(s));
    } catch (const Error&) {
        return true;
    }
    return false;
}

}  // namespace

int main() {
    try {
        const model::Config a = model::Config::read(header(kQwen38));
        CHECK(a.n_layer == 48 && a.n_nextn == 0 && a.n_embd == 2560 && a.n_head / a.n_head_kv == 12);
        CHECK(a.ssm_v_heads == 48 && a.n_expert == 512 && a.n_expert_used == 10 && a.ple_dim == 160);

        const model::Config b = model::Config::read(header(kQwen4));
        CHECK(b.n_layer == 40 && b.n_nextn == 1 && b.n_embd == 2048 && b.n_head / b.n_head_kv == 8);
        CHECK(b.ssm_v_heads == 32 && b.n_expert == 256 && b.n_expert_used == 8 && b.ple_dim == 128);
        CHECK(b.hc_rank == 256 && b.recurrent(0) && !b.recurrent(3) && !b.recurrent(39));

        const model::Config g = model::Config::read(glimmer_header());
        CHECK(g.dense() && g.n_layer == 52 && g.n_ff == 19968 && g.n_head == 32 && g.head_dim == 128 && g.hc == 1);
        CHECK(g.sliding_window == 2048 && g.sliding[0] && !g.sliding[3] && !g.sliding[51] && !g.recurrent(0));
        CHECK(g.n_vocab == 202048 && g.eos_token == 200001 && g.softcap == 20.0f && g.post_eps == 1e-8f);
        bool group8 = false;  // 8 query heads per KV head: attention128.cu takes 16
        try {
            model::Config::read(glimmer_header(16));
        } catch (const Error&) {
            group8 = true;
        }
        CHECK(group8);

        Shape two_blocks = kQwen4;
        two_blocks.nextn = 2;
        CHECK(refused(two_blocks));
        Shape group10 = kQwen4;
        group10.heads = 20;  // 10 query heads per KV head: the attention kernels take 8 or 12
        CHECK(refused(group10));
        Shape flipped = kQwen4;
        flipped.flip_recurrent = 5;
        CHECK(refused(flipped));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "config_test: %s\n", e.what());
        return 1;
    }
    return test::test_exit_code();
}

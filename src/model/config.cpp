#include "model/config.h"

#include <algorithm>
#include <climits>
#include <numeric>
#include <string>

#include "core/error.h"

namespace torch::model {
namespace {

constexpr std::string_view kArch = "qwen4exp", kGlimmer = "muse-glimmer";

std::string key(std::string_view name, std::string_view arch = kArch) {
    return std::string(arch) + "." + std::string(name);
}

template <class T>
T required(const gguf::File& f, const std::string& name) {
    const std::optional<T> v = f.get<T>(name);
    if (!v)
        throw Error("The model file has no usable " + name + "; use a model file docs/model-files.md lists.");
    return *v;
}

int count(const gguf::File& f, std::string_view name, std::string_view arch = kArch) {
    const uint32_t v = required<uint32_t>(f, key(name, arch));
    if (v == 0 || v > (1u << 24))
        throw Error("The model file's " + key(name, arch) + " is " + std::to_string(v) +
                    ", which this engine does not support.");
    return static_cast<int>(v);
}

// The kernels are written for the shapes of Qwen3.8-Flash-Next and Qwen4-35B-A3B.
void expect(bool ok, std::string_view what) {
    if (!ok)
        throw Error("The model file's " + std::string(what) +
                    " is not one this engine supports; use a model file docs/model-files.md lists.");
}

// n_vocab from the token embedding's rows; n_vocab_used without the trailing unused ids.
void read_vocab(const gguf::File& f, Config& c) {
    const gguf::TensorInfo* embd = f.tensor("token_embd.weight");
    // Muse Glimmer's file stores every tensor with four dimensions, the unused ones 1.
    expect(embd != nullptr && embd->n_dims >= 2 && embd->shape[2] == 1 && embd->shape[3] == 1 &&
               embd->shape[0] == c.n_embd,
           "token_embd.weight");
    c.n_vocab = static_cast<int>(embd->shape[1]);
    c.n_vocab_used = c.n_vocab;
    if (const auto types = f.get<std::vector<int32_t>>("tokenizer.ggml.token_type"))
        for (size_t v = std::min(types->size(), static_cast<size_t>(c.n_vocab)); v > 0 && (*types)[v - 1] == 5; --v)
            c.n_vocab_used = static_cast<int>(v - 1);
}

// Muse Glimmer 1.5: the shape kernels/attention/attention128.cu and the dense forward pass are written for.
Config read_glimmer(const gguf::File& f) {
    const auto number = [&](std::string_view name) { return count(f, name, kGlimmer); };
    Config c;
    c.n_layer = number("block_count");
    c.n_embd = number("embedding_length");
    c.n_ff = number("feed_forward_length");
    c.context_length = number("context_length");
    c.eps = required<float>(f, key("attention.layer_norm_rms_epsilon", kGlimmer));
    c.post_eps = 1e-8f;  // not in the file: the reference implementation's constant for the norms after each block
    c.full_attention_interval = 1;
    c.n_head = number("attention.head_count");
    c.n_head_kv = number("attention.head_count_kv");
    c.head_dim = number("attention.key_length");
    c.n_rot = c.head_dim;
    c.rope_base = required<float>(f, key("rope.freq_base", kGlimmer));
    c.indexer_top_k = INT_MAX;  // attention is never sparse
    c.sliding_window = number("attention.sliding_window");
    c.sliding = required<std::vector<bool>>(f, key("attention.sliding_window_pattern", kGlimmer));
    c.logit_scale = required<float>(f, key("logit_scale", kGlimmer));
    c.softcap = required<float>(f, key("final_logit_softcapping", kGlimmer));
    c.hc = 1;
    c.eos_token = required<uint32_t>(f, "tokenizer.ggml.eos_token_id");
    read_vocab(f, c);
    expect(c.head_dim == 128 && number("attention.value_length") == 128 && c.n_head == 16 * c.n_head_kv,
           "attention shape");
    expect(c.n_embd % 256 == 0 && c.n_ff % 32 == 0, "FFN shape");
    expect(static_cast<int>(c.sliding.size()) == c.n_layer, "attention.sliding_window_pattern");
    expect(c.logit_scale > 0 && c.softcap > 0, "logit scale and softcap");
    return c;
}

}  // namespace

Config Config::read(const gguf::File& f) {
    if (f.get<std::string>("general.architecture") == std::string(kGlimmer))
        return read_glimmer(f);
    expect(f.get<std::string>("general.architecture") == std::string(kArch), "general.architecture");
    Config c;
    // block_count includes the multi-token-prediction block a file may carry after the trunk (Qwen4: blk.40); the
    // draft layer reads it as blk.<n_layer>.
    c.n_nextn = static_cast<int>(f.get<uint32_t>(key("nextn_predict_layers")).value_or(0));
    expect(c.n_nextn == 0 || c.n_nextn == 1, "nextn_predict_layers");
    c.n_layer = count(f, "block_count") - c.n_nextn;
    c.n_embd = count(f, "embedding_length");
    c.context_length = count(f, "context_length");
    c.eps = required<float>(f, key("attention.layer_norm_rms_epsilon"));

    c.full_attention_interval = count(f, "full_attention_interval");
    c.n_head = count(f, "attention.head_count");
    c.n_head_kv = count(f, "attention.head_count_kv");
    c.head_dim = count(f, "attention.key_length");
    c.n_rot = count(f, "rope.dimension_count");
    c.rope_base = required<float>(f, key("rope.freq_base"));
    c.indexer_top_k = count(f, "attention.indexer.top_k");

    c.ssm_k_heads = count(f, "ssm.group_count");
    c.ssm_v_heads = count(f, "ssm.time_step_rank");
    c.ssm_head_dim = count(f, "ssm.state_size");
    c.ssm_conv = count(f, "ssm.conv_kernel");

    c.n_expert = count(f, "expert_count");
    c.n_expert_used = count(f, "expert_used_count");
    c.n_ff_expert = count(f, "expert_feed_forward_length");
    c.n_ff_shared = count(f, "expert_shared_feed_forward_length");

    c.hc = count(f, "hyper_connection.count");
    c.hc_rank = count(f, "hyper_connection.low_rank");

    const auto ple_layers = required<std::vector<int32_t>>(f, key("ple.layers"));
    expect(ple_layers.size() == 1, "ple.layers");
    c.ple_layer = ple_layers[0];
    c.ple_ngram = count(f, "ple.ngram_size");
    c.ple_heads_per_ngram = count(f, "ple.heads_per_ngram");
    c.ple_dim = count(f, "embedding_length_per_layer_input");
    c.ple_conv = count(f, "ple.conv_kernel");
    c.ple_eos = required<uint32_t>(f, key("ple.eos_token_id"));
    c.ple_multipliers = required<std::vector<uint64_t>>(f, key("ple.layer_multipliers"));
    c.ple_head_offsets = required<std::vector<uint64_t>>(f, key("ple.head_offsets"));
    c.ple_head_vocab = required<std::vector<uint64_t>>(f, key("ple.head_vocab_sizes"));
    c.eos_token = required<uint32_t>(f, "tokenizer.ggml.eos_token_id");

    read_vocab(f, c);

    // The shapes the kernels are written for (src/kernels/*/ headers).
    const int group = c.n_head / c.n_head_kv;  // query heads per KV head: kernels/attention takes 8 or 12
    expect(c.head_dim == 256 && c.n_head % c.n_head_kv == 0 && (group == 8 || group == 12) && c.n_rot % 2 == 0 &&
               c.n_rot <= c.head_dim,
           "attention shape");
    expect(c.ssm_head_dim == 128 && c.ssm_conv == 4 && c.ssm_v_heads % c.ssm_k_heads == 0, "DeltaNet shape");
    expect(c.n_expert <= 1024 && c.n_expert_used <= 16 && c.n_embd % 256 == 0 && c.n_ff_expert % 32 == 0 &&
               c.n_ff_shared % 32 == 0,
           "expert shape");
    expect(c.ple_ngram == 3 && c.ple_conv == 4 && c.ple_heads() * c.ple_dim == c.n_embd, "PLE shape");
    expect(c.n_layer > 0 && c.ple_layer >= 0 && c.ple_layer < c.n_layer && c.recurrent(c.ple_layer), "ple.layers");
    // A file that lists its recurrent layers must list the ones full_attention_interval implies.
    if (const auto recurrent = f.get<std::vector<bool>>(key("attention.recurrent_layers"))) {
        expect(static_cast<int>(recurrent->size()) >= c.n_layer, "attention.recurrent_layers");
        for (int il = 0; il < c.n_layer; ++il)
            expect((*recurrent)[static_cast<size_t>(il)] == c.recurrent(il), "attention.recurrent_layers");
    }
    expect(static_cast<int>(c.ple_multipliers.size()) >= c.ple_ngram &&
               static_cast<int>(c.ple_head_offsets.size()) >= c.ple_heads() &&
               static_cast<int>(c.ple_head_vocab.size()) >= c.ple_heads(),
           "PLE hash metadata");
    // M-RoPE sections: for text every position axis is equal, so they must cover exactly the n_rot / 2 pairs.
    const auto sections = required<std::vector<int32_t>>(f, key("rope.dimension_sections"));
    expect(std::accumulate(sections.begin(), sections.end(), 0) * 2 == c.n_rot, "rope.dimension_sections");
    expect(sections.size() >= 3 && std::all_of(sections.begin(), sections.end(), [](int32_t s) { return s >= 0; }) &&
               (sections.size() < 4 || sections[3] == 0),
           "rope.dimension_sections");
    c.rope_sections = {sections[0], sections[1], sections[2]};
    if (const auto image = f.get<uint32_t>(key("ple.image_token_id"))) {
        expect(*image < static_cast<uint32_t>(c.n_vocab), "ple.image_token_id");
        c.image_token = static_cast<int32_t>(*image);
    }
    return c;
}

}  // namespace torch::model

// The model's hyperparameters, read from the GGUF metadata of shard 1 and checked against what the kernels support.
//
// The engine supports the models docs/model-files.md lists: the qwen4exp ones (Qwen3.8-Flash-Next, Qwen4-35B-A3B) and
// Muse Glimmer 1.5 (muse-glimmer). Instead of handling every value such a file could hold, Config::read refuses a file
// whose shape differs from theirs in any way a kernel depends on. The values are listed in docs/architecture.md ("The
// model") and docs/glimmer.md.
#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "gguf/gguf.h"

namespace torch::model {

struct Config {
    int n_layer = 0;  // trunk layers, without the multi-token-prediction block
    int n_nextn = 0;  // multi-token-prediction blocks in the file after the trunk (0 or 1): the draft layer
    int n_embd = 0;   // width of one hyper-connection stream
    int n_vocab = 0;
    int context_length = 0;
    float eps = 0;  // RMS norm epsilon

    // Gated full attention, every full_attention_interval-th layer.
    int full_attention_interval = 0;
    int n_head = 0, n_head_kv = 0, head_dim = 0;
    int n_rot = 0;  // RoPE dimensions: NeoX pairs (i, i + n_rot / 2)
    float rope_base = 0;
    // M-RoPE: the pairs of the time, height and width axes, interleaved (kernels/attention/mrope.h); a text token is
    // at the same position on every axis.
    std::array<int, 3> rope_sections{};
    int32_t image_token = -1;  // the token an image's positions hold in the prompt (ple.image_token_id); -1: none
    int indexer_top_k = 0;     // below this many tokens, sparse attention selects every cell

    // Gated DeltaNet, the other layers.
    int ssm_k_heads = 0, ssm_v_heads = 0, ssm_head_dim = 0, ssm_conv = 0;

    // Mixture of experts.
    int n_expert = 0, n_expert_used = 0, n_ff_expert = 0, n_ff_shared = 0;

    // Hyper-connections: hc streams of n_embd, mixed through rank-hc_rank projections.
    int hc = 0, hc_rank = 0;

    // Per-layer embeddings from the hashed n-gram table.
    int ple_layer = 0, ple_ngram = 0, ple_heads_per_ngram = 0, ple_dim = 0, ple_conv = 0;
    uint32_t ple_eos = 0;  // fills the n-gram window before the first token and after an end of sequence
    std::vector<uint64_t> ple_multipliers, ple_head_offsets, ple_head_vocab;

    // Muse Glimmer: a dense transformer whose layers are all attention, over a sliding window (sliding[il]) or the
    // whole context, each followed by a SwiGLU FFN of n_ff, with sandwich norms (eps post_eps after each block), and a
    // head that scales and soft-caps the logits. The qwen4exp fields it has no use for stay 0, hc is 1 (one residual
    // stream) and full_attention_interval 1 (no recurrent layer).
    int n_ff = 0;
    int sliding_window = 0;  // positions a sliding layer's query sees, its own included
    std::vector<bool> sliding;
    float post_eps = 0, logit_scale = 0, softcap = 0;
    bool dense() const noexcept { return n_ff > 0; }

    uint32_t eos_token = 0;
    // Tokens a sampler may draw: the vocabulary without its trailing unused ids (tokenizer.ggml.token_type 5), the
    // padding of the embedding and output rows (248,077 of 248,320 here). n_vocab when the file has no token types.
    int n_vocab_used = 0;

    bool recurrent(int layer) const noexcept { return (layer + 1) % full_attention_interval != 0; }
    int ple_heads() const noexcept { return (ple_ngram - 1) * ple_heads_per_ngram; }
    int conv_channels() const noexcept { return (2 * ssm_k_heads + ssm_v_heads) * ssm_head_dim; }

    // Reads and checks the metadata and the token embedding's shape. Throws Error naming the first key that is
    // missing or has a value the engine does not support.
    static Config read(const gguf::File& shard1);
};

}  // namespace torch::model

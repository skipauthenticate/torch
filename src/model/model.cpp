#include "model/model.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "core/cuda_check.h"
#include "core/error.h"
#include "core/placement.h"
#include "core/swaps.h"
#include "formats/dequant.h"
#include "kernels/attention/attention.h"
#include "kernels/deltanet/deltanet.h"
#include "kernels/gemm/gemm.h"
#include "kernels/gemv/gemv.h"
#include "kernels/hc/hc.h"
#include "kernels/indexer/indexer.h"
#include "kernels/moe/moe.h"
#include "kernels/norm/norm.h"
#include "kernels/ple/ple.h"
#include "kernels/sampling/argmax.h"
#include "kernels/sampling/bounded_argmax.h"
#include "kernels/sampling/sample.h"
#include "kernels/window/window.h"
#include "model/weights.h"
#include "runtime/direct_io.h"
#include "runtime/expert_store.h"
#include "runtime/ple_rows.h"
#include "runtime/prefill_reads.h"

namespace torch::model {
namespace {

using kernels::BlockQ8;

constexpr int kReadThreads = 16;  // 128 KiB reads reach ~5.4 GB/s at queue depth 16 (bench/ssd_reads.cpp)

using Clock = std::chrono::steady_clock;
double ms(Clock::duration d) {
    return std::chrono::duration<double, std::milli>(d).count();
}
constexpr int kMaxContext = 262144;  // tokens the engine allows; above indexer_top_k attention is sparse
// Attention is dense up to indexer_top_k tokens of context and sparse above. TORCH_DENSE_ATTENTION=1 keeps the dense
// kernel at any context, which is exact only up to 2,051 tokens: a test of the sparse path's identity with it.
bool sparse_attention(const Config& c, int context) {
    return context > c.indexer_top_k && std::getenv("TORCH_DENSE_ATTENTION") == nullptr;
}
// A sparse prefill chunk's indexer scores, selection and cell attention run on batches of an eighth of the chunk, at
// least 128 columns: the batch's scores then grow with the chunk, as the experts' temporaries that share their memory.
int attention_batch(int chunk) {
    return std::min(chunk, std::max(128, chunk / 8));
}
constexpr uint64_t kCudaContext = kGiB / 2;  // the CUDA context and allocator slack [est]

// Lays out device buffers in one allocation. The dry run (no base) only adds up the bytes, so the memory budget and
// the allocation come from the same list.
class DeviceLayout {
public:
    explicit DeviceLayout(uint8_t* base, int column = 0, int copies = kMaxColumns)
        : base_(base), column_(column), copies_(copies) {}

    // One allocation of `count` elements.
    template <class T>
    T* take(size_t count) {
        T* at = base_ ? reinterpret_cast<T*>(base_ + used_) : nullptr;
        used_ += (count * sizeof(T) + 255) / 256 * 256;
        return at;
    }
    // `copies` (kMaxColumns, or a prefill chunk's columns) of `count` elements, column after column; returns the
    // layout's column.
    template <class T>
    T* cols(size_t count) {
        T* at = take<T>(count * static_cast<size_t>(copies_));
        return at ? at + count * static_cast<size_t>(column_) : nullptr;
    }
    uint64_t used() const noexcept { return std::max(used_, peak_); }
    // What is laid out between mark() and rewind(mark) shares its bytes with what is laid out after the rewind: a
    // prefill chunk's blocks never run at once.
    uint64_t mark() const noexcept { return used_; }
    void rewind(uint64_t at) noexcept {
        peak_ = std::max(peak_, used_);
        used_ = at;
    }

private:
    uint8_t* base_;
    int column_, copies_;
    uint64_t used_ = 0, peak_ = 0;
};

// One sequence's state on the GPU (Options::slots of them, each laid out in an allocation of its own). What reset()
// clears comes first.
struct State {
    std::vector<float*> conv_state, ssm_state;  // DeltaNet layers: [3][channels]; [v heads][128][128]
    float* ple_history = nullptr;               // [9][hc x n_embd]
    uint64_t state_bytes = 0;
    std::vector<uint16_t*> k_cache, v_cache;  // attention layers: [context][kv heads x head dim], F16
    // Sparse attention (a context above indexer_top_k): per attention layer the 16-row ring of raw indexer keys and the
    // pooled keys by block, both F16 and indexed by position.
    std::vector<uint16_t*> idx_ring, idx_pool;
    // A window reads the DeltaNet state from one buffer and writes the state after it to the other; which is which
    // flips with every window (Impl::Slot::parity).
    std::vector<float*> ssm_other;  // the second state buffer per DeltaNet layer
    float* residual = nullptr;      // with several slots, [kMaxColumns][hc x n_embd] (Impl::Slot::residual)
    // Paged KV (Options::kv_tokens): k_cache and v_cache are the pool's, and position p is in the pool row of page
    // pages[p / kKvPageRows] (kernels/attention/attention.h); null without paging.
    int32_t* pages = nullptr;

    void lay_out(DeviceLayout& d, const Config& c, int context, bool residuals, bool paged = false) {
        const size_t CC = static_cast<size_t>(c.conv_channels()), KV = static_cast<size_t>(c.n_head_kv * c.head_dim);
        const size_t E = static_cast<size_t>(c.n_embd), HCD = static_cast<size_t>(c.hc) * E;
        const size_t HV = static_cast<size_t>(c.ssm_v_heads), DS = static_cast<size_t>(c.ssm_head_dim);
        k_cache.assign(static_cast<size_t>(c.n_layer), nullptr);
        v_cache = k_cache;
        conv_state.assign(static_cast<size_t>(c.n_layer), nullptr);
        ssm_state = conv_state;
        for (int il = 0; il < c.n_layer; ++il)
            if (c.recurrent(il)) {
                conv_state[static_cast<size_t>(il)] = d.take<float>(3 * CC);
                ssm_state[static_cast<size_t>(il)] = d.take<float>(HV * DS * DS);
            }
        ple_history = d.take<float>(9 * HCD);
        state_bytes = d.used();
        // K/V rows are written before they are read, so the reset leaves them (and the experts lent their tail) alone
        for (int il = 0; il < c.n_layer && !paged; ++il)
            if (!c.recurrent(il)) {
                k_cache[static_cast<size_t>(il)] = d.take<uint16_t>(static_cast<size_t>(context) * KV);
                v_cache[static_cast<size_t>(il)] = d.take<uint16_t>(static_cast<size_t>(context) * KV);
            }
        // position-indexed and written before read: not sequence state, no reset needed
        const bool sparse = sparse_attention(c, context);
        idx_ring.assign(static_cast<size_t>(c.n_layer), nullptr);
        idx_pool = idx_ring;
        for (int il = 0; il < c.n_layer && sparse; ++il)
            if (!c.recurrent(il)) {
                idx_ring[static_cast<size_t>(il)] = d.take<uint16_t>(kernels::kIndexRing * kernels::kIndexDim);
                idx_pool[static_cast<size_t>(il)] =
                    d.take<uint16_t>(static_cast<size_t>(context / kernels::kIndexPool) * kernels::kIndexDim);
            }
        ssm_other.assign(static_cast<size_t>(c.n_layer), nullptr);
        for (int il = 0; il < c.n_layer; ++il)
            if (c.recurrent(il))
                ssm_other[static_cast<size_t>(il)] = d.take<float>(HV * DS * DS);
        residual = residuals ? d.take<float>(kMaxColumns * HCD) : nullptr;
        pages = paged ? d.take<int32_t>(static_cast<size_t>(context / kernels::kKvPageRows)) : nullptr;
    }
};

// A chunk's product workspace (Buffers::q8_columns): Q8 columns of hc * n_embd values (a dense model's: of its FFN
// width), and room for a BF16 PLE key projection's (hc * n_embd rows of n_embd values) packed weights.
size_t chunk_workspace_bytes(const Config& c, int chunk) {
    const int HCD = c.hc * c.n_embd;
    const size_t q8 = kernels::q8_columns_bytes((c.dense() ? c.n_ff : HCD) / 32, chunk);
    return c.ple_ngram > 0 ? std::max(q8, kernels::gemm_bf16_workspace_bytes(HCD, c.n_embd)) : q8;
}

// Everything else the forward pass keeps on the GPU: the windows' activations, which the slots' windows share, and a
// prefill chunk's.
struct Buffers {
    uint64_t head_scratch_bytes = 0;  // prompt mixer storage that the final vocabulary product can reuse
    // Each DeltaNet layer keeps its window's inputs, which accept() needs to commit the convolution history and, when
    // it keeps fewer tokens than the window ran, to replay the state: [kMaxColumns][...] per DeltaNet layer, column t
    // the window's column t whichever sequence it belongs to.
    std::vector<float*> win_qkv, win_conv, win_alpha, win_beta;

    // Activations: kMaxColumns copies of each, one per window column (DeviceLayout::cols); a Buffers laid out for
    // column t points at column t's copies, and at the same sequence state.
    int32_t* pos = nullptr;  // this column's position, read by the kernels
    float *res, *xn, *lo, *hc_gate, *mixed, *inject, *out;
    float *embd, *ple_embd;
    float *qkv, *z, *beta, *alpha, *conv_out, *o;
    float *q, *k, *v, *attn, *attn_scratch;
    // Sparse attention: per column the indexer's projections and normed queries; and the window's scores, cell lists
    // and attention scratch.
    float *idx_q_raw = nullptr, *idx_k_raw = nullptr, *idx_q = nullptr;
    uint16_t* idx_raw = nullptr;  // a chunk's F16 raw indexer keys, [column][kIndexDim]
    float* idx_scores = nullptr;
    kernels::IndexCells cells{};
    float *router, *weights, *h, *y, *shared_g, *shared_u, *shared_h, *shared_y, *shared_gate;
    int32_t* ids;
    float *key, *key_n, *value, *query, *ple_gate, *gated, *ple_x;
    float* logits;
    kernels::ArgmaxResult *argmax, *argmax_scratch;
    float* sample_scratch = nullptr;  // the sampler's distributions, kMaxColumns of n_vocab (windows' buffers only)
    // Q8 copies of the vectors quantized products read, one buffer per vector so that no column's copy is overwritten
    // by another vector's before it is read: the block input, the attention or DeltaNet output (6,144 wide), the shared
    // expert's hidden vector, the routed experts' hidden vectors, and any other input (up to hc x n_embd wide).
    BlockQ8 *q8, *q8_x, *q8_sh, *q8_h, *q8_wide;
    // A chunk's quantized product input re-laid for the tensor-core kernels (kernels/gemm), the widest input's size;
    // and its routed experts: the routes' buckets, each slot's input re-laid, the gate and up products (the gate's
    // becomes h), h quantized and re-laid, and the device table of the experts' matrices ([3][n_expert]).
    uint8_t* q8_columns = nullptr;
    // A dense model's block input (mixed) as Q8 columns, which its tiled products read (Matrix::tiles); q8_columns then
    // holds the second product's input (the attention output, or h), for windows too.
    uint8_t* q8_mixed = nullptr;
    uint8_t *route_buckets = nullptr, *q8_routes = nullptr, *q8_h_routes = nullptr;
    float *gate_routes = nullptr, *up_routes = nullptr;
    const uint8_t** expert_table = nullptr;

    // d's column picks the activations' copy. chunk > 0 lays out a prefill chunk of that many columns instead, with one
    // set of DeltaNet inputs for every layer, since a chunk commits each layer's convolution history right after the
    // layer.
    void lay_out(DeviceLayout& d, const Config& c, int context, int chunk = 0) {
        if (chunk > 0)
            lay_out_chunk(d, c, context, chunk);
        else
            lay_out_activations(d, c, context, sparse_attention(c, context));
    }

    // A chunk's buffers: those read across blocks, then one region that each block's own buffers share in turn (the
    // mixer's temporaries, DeltaNet's, attention's, the experts' with their grouped workspace, the PLE block's), since
    // a chunk runs one block at a time. The windows' buffers (lay_out_activations) are separate.
    void lay_out_chunk(DeviceLayout& d, const Config& c, int context, int chunk) {
        const size_t E = static_cast<size_t>(c.n_embd), HCD = static_cast<size_t>(c.hc) * E;
        const size_t KV = static_cast<size_t>(c.n_head_kv * c.head_dim),
                     HD = static_cast<size_t>(c.n_head * c.head_dim);
        const size_t CC = static_cast<size_t>(c.conv_channels());
        const size_t HV = static_cast<size_t>(c.ssm_v_heads), DS = static_cast<size_t>(c.ssm_head_dim);
        const size_t V = HV * DS, K = static_cast<size_t>(c.n_expert_used), FF = static_cast<size_t>(c.n_ff_expert);
        // shared_g, shared_u and shared_h are a dense model's FFN (Impl::dense_ffn)
        const size_t SH = static_cast<size_t>(c.dense() ? c.n_ff : c.n_ff_shared), N = static_cast<size_t>(chunk);
        pos = d.cols<int32_t>(1);
        res = d.cols<float>(HCD), mixed = d.cols<float>(E), inject = d.cols<float>(static_cast<size_t>(c.hc));
        out = d.cols<float>(E), embd = d.cols<float>(E), ple_embd = d.cols<float>(E), ple_x = d.cols<float>(HCD);
        q8 = d.cols<BlockQ8>(E / 32), q8_x = d.cols<BlockQ8>(std::max(V, HD) / 32), q8_wide = d.cols<BlockQ8>(HCD / 32);
        q8_columns = d.take<uint8_t>(chunk_workspace_bytes(c, chunk));
        q8_mixed = c.dense() ? d.take<uint8_t>(kernels::q8_columns_bytes(c.n_embd / 32, chunk)) : nullptr;
        logits = d.take<float>(static_cast<size_t>(c.n_vocab));  // the head runs for the chunk's last column only
        argmax = d.take<kernels::ArgmaxResult>(1),
        argmax_scratch = d.take<kernels::ArgmaxResult>(kernels::kArgmaxBlocks);
        expert_table = d.take<const uint8_t*>(3 * static_cast<size_t>(c.n_expert));
        qkv = conv_out = beta = alpha = nullptr;  // a window's; a chunk's DeltaNet inputs are win_* below
        const uint64_t region = d.mark();
        xn = d.cols<float>(HCD), lo = d.cols<float>(static_cast<size_t>(c.hc_rank)), hc_gate = d.cols<float>(HCD);
        head_scratch_bytes = d.mark() - region;
        d.rewind(region);  // DeltaNet: one set of inputs for every layer (each layer commits its history at once)
        float *qkv_in = d.take<float>(N * CC), *conv_in = d.take<float>(N * CC);
        float *alpha_in = d.take<float>(N * HV), *beta_in = d.take<float>(N * HV);
        win_qkv.assign(static_cast<size_t>(c.n_layer), qkv_in), win_conv.assign(win_qkv.size(), conv_in);
        win_alpha.assign(win_qkv.size(), alpha_in), win_beta.assign(win_qkv.size(), beta_in);
        z = d.cols<float>(V), o = d.cols<float>(V);
        d.rewind(region);  // attention
        q = d.cols<float>(2 * HD), k = d.cols<float>(KV), v = d.cols<float>(KV), attn = d.cols<float>(HD);
        if (sparse_attention(c, context)) {
            idx_q_raw = d.cols<float>(kernels::kIndexHeads * kernels::kIndexDim);
            idx_k_raw = d.cols<float>(kernels::kIndexDim);
            idx_q = d.cols<float>(kernels::kIndexHeads * kernels::kIndexDim);
            // scored, selected and attended in batches (Impl::attention)
            const int batch = attention_batch(chunk);
            idx_raw = d.take<uint16_t>(N * kernels::kIndexDim);
            idx_scores = d.take<float>(static_cast<size_t>(kernels::index_score_floats(context, batch)));
            cells.blocks = d.take<int32_t>(static_cast<size_t>(batch) * kernels::kIndexTopBlocks);
            cells.info = d.take<int32_t>(static_cast<size_t>(batch) * 4);
            attn_scratch = d.take<float>(
                static_cast<size_t>(kernels::attention_cells_scratch_floats(c.n_head, c.n_head_kv, batch)));
        }
        d.rewind(region);  // the experts, the routed ones grouped (Impl::routed_experts)
        router = d.cols<float>(static_cast<size_t>(c.n_expert)), weights = d.cols<float>(K);
        shared_gate = d.cols<float>(1), ids = d.cols<int32_t>(K), y = d.cols<float>(K * E);
        shared_g = d.cols<float>(SH), shared_u = d.cols<float>(SH), shared_h = d.cols<float>(SH);
        shared_y = d.cols<float>(E), q8_sh = d.cols<BlockQ8>(SH / 32);
        h = nullptr, q8_h = nullptr;  // a window's
        const int routes = chunk * c.n_expert_used, slots = kernels::expert_slots(c.n_expert, routes);
        const size_t S = static_cast<size_t>(slots);
        route_buckets = d.take<uint8_t>(kernels::expert_buckets_bytes(c.n_expert, routes));
        q8_routes = d.take<uint8_t>(kernels::q8_columns_bytes(static_cast<int>(E / 32), slots + 64));
        gate_routes = d.take<float>(S * FF), up_routes = d.take<float>(S * FF);
        q8_h_routes = d.take<uint8_t>(kernels::q8_columns_bytes(static_cast<int>(FF / 32), slots + 64));
        d.rewind(region);  // the PLE block (its ple_x stays: the ring takes it at the chunk's end)
        key = d.cols<float>(HCD), key_n = d.cols<float>(HCD), value = d.cols<float>(E), query = d.cols<float>(HCD);
        ple_gate = d.cols<float>(static_cast<size_t>(c.hc)), gated = d.cols<float>(HCD);
        d.rewind(region);
    }

    void lay_out_activations(DeviceLayout& d, const Config& c, int context, bool sparse) {
        const size_t E = static_cast<size_t>(c.n_embd), HCD = static_cast<size_t>(c.hc) * E;
        const size_t KV = static_cast<size_t>(c.n_head_kv * c.head_dim);
        const size_t CC = static_cast<size_t>(c.conv_channels());
        const size_t HV = static_cast<size_t>(c.ssm_v_heads), DS = static_cast<size_t>(c.ssm_head_dim);
        const size_t V = HV * DS, K = static_cast<size_t>(c.n_expert_used), FF = static_cast<size_t>(c.n_ff_expert);
        win_qkv.assign(static_cast<size_t>(c.n_layer), nullptr);
        win_conv = win_alpha = win_beta = win_qkv;
        for (int il = 0; il < c.n_layer; ++il) {
            const size_t l = static_cast<size_t>(il);
            if (c.recurrent(il)) {
                win_qkv[l] = d.take<float>(kMaxColumns * CC), win_conv[l] = d.take<float>(kMaxColumns * CC);
                win_alpha[l] = d.take<float>(kMaxColumns * HV), win_beta[l] = d.take<float>(kMaxColumns * HV);
            }
        }
        pos = d.cols<int32_t>(1);
        res = d.cols<float>(HCD), xn = d.cols<float>(HCD), lo = d.cols<float>(static_cast<size_t>(c.hc_rank));
        hc_gate = d.cols<float>(HCD), mixed = d.cols<float>(E), inject = d.cols<float>(static_cast<size_t>(c.hc));
        out = d.cols<float>(E), embd = d.cols<float>(E), ple_embd = d.cols<float>(E);
        qkv = d.cols<float>(CC), z = d.cols<float>(V), beta = d.cols<float>(HV), alpha = d.cols<float>(HV);
        conv_out = d.cols<float>(CC), o = d.cols<float>(V);
        q = d.cols<float>(2 * static_cast<size_t>(c.n_head * c.head_dim)), k = d.cols<float>(KV);
        v = d.cols<float>(KV), attn = d.cols<float>(static_cast<size_t>(c.n_head * c.head_dim));
        // one scratch for the whole window: attention_decode indexes it by column (a chunk runs these kernels on groups
        // of up to kMaxColumns columns, with the windows' scratch: Impl::share_state)
        if (sparse) {
            idx_q_raw = d.cols<float>(kernels::kIndexHeads * kernels::kIndexDim);
            idx_k_raw = d.cols<float>(kernels::kIndexDim);
            idx_q = d.cols<float>(kernels::kIndexHeads * kernels::kIndexDim);
        }
        if (c.dense()) {
            attn_scratch = d.take<float>(static_cast<size_t>(
                kernels::window_attention_scratch_floats(context, c.sliding_window, kernels::kWindowMaxColumns)));
            q8_columns = d.take<uint8_t>(chunk_workspace_bytes(c, kMaxColumns));  // one each for the whole window
            q8_mixed = d.take<uint8_t>(kernels::q8_columns_bytes(c.n_embd / 32, kMaxColumns));
        } else if (sparse) {
            idx_scores = d.take<float>(static_cast<size_t>(kernels::index_score_floats(context, kMaxColumns)));
            cells.blocks = d.take<int32_t>(kMaxColumns * kernels::kIndexTopBlocks);
            cells.info = d.take<int32_t>(kMaxColumns * 4);
            attn_scratch = d.take<float>(
                static_cast<size_t>(kernels::attention_cells_scratch_floats(c.n_head, c.n_head_kv, kMaxColumns)));
        } else {
            attn_scratch =
                d.take<float>(static_cast<size_t>(kernels::attention_scratch_floats(c.n_head, context, kMaxColumns)));
        }
        router = d.cols<float>(static_cast<size_t>(c.n_expert)), weights = d.cols<float>(K);
        ids = d.cols<int32_t>(K), h = d.cols<float>(K * FF), y = d.cols<float>(K * E);
        const size_t SH = static_cast<size_t>(c.dense() ? c.n_ff : c.n_ff_shared);  // as lay_out_chunk
        shared_g = d.cols<float>(SH), shared_u = d.cols<float>(SH), shared_h = d.cols<float>(SH);
        shared_y = d.cols<float>(E), shared_gate = d.cols<float>(1);
        key = d.cols<float>(HCD), key_n = d.cols<float>(HCD), value = d.cols<float>(E), query = d.cols<float>(HCD);
        ple_gate = d.cols<float>(static_cast<size_t>(c.hc)), gated = d.cols<float>(HCD), ple_x = d.cols<float>(HCD);
        logits = d.cols<float>(static_cast<size_t>(c.n_vocab));
        argmax = d.cols<kernels::ArgmaxResult>(1),
        argmax_scratch = d.cols<kernels::ArgmaxResult>(kernels::kArgmaxBlocks);
        q8 = d.cols<BlockQ8>(E / 32),
        q8_x = d.cols<BlockQ8>(std::max(V, static_cast<size_t>(c.n_head * c.head_dim)) / 32);
        q8_sh = d.cols<BlockQ8>(SH / 32), q8_h = d.cols<BlockQ8>(K * FF / 32), q8_wide = d.cols<BlockQ8>(HCD / 32);
        sample_scratch = d.take<float>(static_cast<size_t>(kernels::sampling_scratch_floats(c.n_vocab, kMaxColumns)));
    }
};

// Pinned host memory the GPU copies to and from: a window's inputs, kMaxColumns of each, column after column.
struct HostBuffers {
    float *embd, *ple;  // [columns][n_embd]: each token's embedding row and PLE rows
    int32_t* pos;       // [columns]

    static uint64_t bytes(const Config& c) {
        return kMaxColumns * (2 * static_cast<uint64_t>(c.n_embd) * sizeof(float) + sizeof(int32_t));
    }
    // A slot's results, pinned: the argmax of each column of its last window, then (Options::logits) their logits.
    static uint64_t result_bytes(const Config& c, bool logits) {
        return kMaxColumns *
               (sizeof(kernels::ArgmaxResult) + (logits ? static_cast<uint64_t>(c.n_vocab) * sizeof(float) : 0));
    }
    // A slot's sampler memory (mapped, allocated on its own): the history counts, then its small inputs and outputs.
    static constexpr int kSamplingInts = 4 * kMaxColumns;
    static uint64_t sampling_bytes(const Config& c) {
        return (static_cast<uint64_t>(c.n_vocab) + kSamplingInts) * sizeof(int32_t);
    }
    void lay_out(uint8_t* host, const Config& c) {
        embd = reinterpret_cast<float*>(host);
        ple = embd + static_cast<size_t>(kMaxColumns) * static_cast<size_t>(c.n_embd);
        pos = reinterpret_cast<int32_t*>(ple + static_cast<size_t>(kMaxColumns) * static_cast<size_t>(c.n_embd));
    }
};

}  // namespace

struct Model::Impl {
    // One sequence (Options::slots of them): its state on the GPU and on the host. A window's columns of the shared
    // buffers (the window inputs, logits, residuals) stay this slot's until its next window: the commit, the sampler
    // and the draft layer read them there.
    struct Slot {
        int index = 0;
        int context = 0;          // tokens its KV cache holds
        size_t state_offset = 0;  // where st starts in `states`
        State st;
        // Paged KV: the pool pages that hold its positions, page j positions j * kKvPageRows on (the first `held` are
        // its; st.pages has a copy); written under Impl::pages_mutex, by the slot's own thread or while it is idle.
        std::vector<int32_t> pages;
        std::atomic<int> held{0};
        std::vector<int32_t> history;
        size_t window_start = 0;    // the last window's first position, its width, and its first column in the window
        int window = 0, first = 0;  // buffers (another slot's columns may come before it)
        int parity = 0;             // which DeltaNet state buffer holds the state before the next window
        bool window_open = false;   // the last window is not committed yet
        // Sessions, option B (milestone M6): the sequence state after the last prefill chunk, in an allocation of its
        // own (never lent): the bytes reset() clears, each DeltaNet state in ssm_state's place, then the indexer's
        // raw-key rings. rewind() restores it; snapshot_at is its position, or -1.
        uint8_t* snapshot = nullptr;
        int snapshot_at = -1;
        // Options::images: the sequence's M-RoPE positions (set_images), which every rotary kernel reads; null without
        // images, and the kernels then compute positions as before
        kernels::Mrope* mrope = nullptr;
        kernels::Mrope mrope_host{};
        // Sampling (sample()): mapped memory the host writes and the kernels read, its device address, and the last
        // window's logits on the device with the position of the token its column 0 draws.
        int32_t *sampling_host = nullptr, *sampling_device = nullptr;
        float* last_logits = nullptr;
        size_t first_draw = 0;
        // A constrained request (Model::allowed): mapped memory with the tokens allowed next, then the argmax's scratch
        // and result over the masked logits, and its device address; made at the slot's first such request.
        uint32_t *allowed = nullptr, *allowed_device = nullptr;
        // A logit bias (Model::bias): mapped memory with bias_capacity ids, as many values, then the argmax's scratch
        // and result, and its device address; made (and grown) by the slot's first such request.
        uint8_t *bias = nullptr, *bias_device = nullptr;
        size_t bias_capacity = 0;
        // Log-probabilities (Model::logprobs): mapped memory with lp_capacity results, then the columns' tokens, and
        // its device address; and the row keep_logits() set aside, on the device. Made at the slot's first such
        // request. lp_top: what a checked chunk takes (Model::set_logprobs, -1: none); lp_count: the columns it took.
        kernels::LogprobResult *lp = nullptr, *lp_device = nullptr;
        int lp_capacity = 0, lp_top = -1, lp_count = 0;
        float* kept_row = nullptr;
        // The last window's results, pinned (HostBuffers::result_bytes): each column's argmax and (Options::logits)
        // logits; and its columns' residuals on the GPU (Model::residual): the windows' own with one slot, else st's.
        uint8_t* results = nullptr;
        kernels::ArgmaxResult* argmax = nullptr;
        float* logits = nullptr;
        float* residual = nullptr;
        std::atomic<bool> cancel_requested{false};  // Model::cancel(), from any thread
        bool cancelled = false;
        std::string error;
        // The batch (Impl::verify): the window it waits to run and its place in the queue; whether a window ran for it,
        // and its failure; whether it still reads its last window's columns (from that window to its next verify(),
        // prefill() or leave()); and whether it takes part in windows (from its first verify() to leave()).
        std::span<const int32_t> request;
        std::span<const float> gains;  // Model::verify's: empty, or one per draft
        uint64_t ticket = 0;
        bool waiting = false, ran = false, holding = false, active = false;
        std::string failure;
        // Model::gather: the job it waits to run, and whether one ran since its last window (and its failure).
        void* job = nullptr;
        bool served = false;
        std::string job_failure;

        // The DeltaNet state buffers of layer l for the next window: the state before it, and where the state after it
        // goes.
        float* state_in(size_t l) const { return parity ? st.ssm_other[l] : st.ssm_state[l]; }
        float* state_out(size_t l) const { return parity ? st.ssm_state[l] : st.ssm_other[l]; }
    };
    // A window's or chunk's run of one sequence's tokens: its columns first .. first + width - 1.
    struct Segment {
        Slot* slot;
        int first, width;
    };

    gguf::File file;             // every shard's tensors (gguf::File::open_model)
    runtime::DirectFile direct;  // reads them where file's offsets say
    Config cfg;
    int context;  // the largest slot's: the shared buffers' size, and dense or sparse attention for all
    std::vector<std::unique_ptr<Slot>> slots;
    uint8_t* states = nullptr;  // the slots' State, one after the other (Slot::state_offset)
    uint64_t state_bytes = 0;   // and the bytes of each that reset() clears (State::state_bytes)
    // Paged KV (Options::kv_tokens): the pool's positions and its K and V rows, every attention layer's; the free
    // pages; and a stream for the page tables' uploads, which never wait for a window.
    int kv_rows = 0;
    uint8_t* kv_pool = nullptr;
    std::vector<int32_t> free_pages;
    mutable std::mutex pages_mutex;
    cudaStream_t page_stream = nullptr;
    Slot& at(int slot) const { return *slots[static_cast<size_t>(slot)]; }
    // Several slots' threads share the stream: every call that uses it holds `gpu` (no capture may take in another's
    // work). The batch: a slot's verify() waits until a window that holds its tokens has run. A window runs once no
    // slot of the last one still reads its columns, with the waiting slots' tokens, first come first, as many as
    // kMaxColumns columns hold; the thread that finds it can run leads it. The prefill chunk's buffers are one slot's
    // from its prefill() to its next verify() or leave() (the draft layer reads its residuals, the sampler its last
    // logits): another slot's prefill() waits.
    std::mutex gpu, batch;
    std::condition_variable batch_moved;
    bool leading = false;
    uint64_t tickets = 0;
    const Slot* chunk_owner = nullptr;
    // Prefill time-sharing: a chunk that ran while other slots decoded owes them its time (ms), which their windows pay
    // back, and the next chunk waits while any is owed: prompts take about half of the GPU's time at most while others
    // decode.
    double owed = 0;
    // The window or chunk being enqueued: its sequences' columns, in column order (the ops on sequence state run once
    // per segment, the others once over all columns).
    std::vector<Segment> segs;
    runtime::ReadPool pool{kReadThreads};
    Budget budget;
    RouteCounts ranking;  // the order experts are made resident in, without --resident
    std::unique_ptr<Weights> weights;
    std::unique_ptr<runtime::ExpertStore> store;
    std::unique_ptr<runtime::PleRows> ple;
    cudaStream_t stream = nullptr;
    // A window's DeltaNet replay (commit(), about 1 ms) runs on `side`, below `stream`'s priority, beside the draft's
    // passes, which never read what it writes; the next window, chunk or state change waits for it (wait_commit).
    cudaStream_t side = nullptr;
    cudaEvent_t window_done = nullptr, committed = nullptr;
    bool replaying = false;
    void wait_commit() {
        if (replaying)
            TORCH_CUDA_CHECK(cudaStreamWaitEvent(stream, committed, 0));
        replaying = false;
    }
    // --lend-kv: per attention layer its K rows, V rows and pooled keys, bytes per position; the experts with a matrix
    // below position lend_mark of a region are no longer resident there (Options::lend_from).
    struct LendRegion {
        uint8_t* base;
        uint64_t per_position;
    };
    std::vector<LendRegion> lend_regions;
    int lend_mark = 0, lend_step = 0, tenants_now = 0;
    uint8_t* device = nullptr;
    uint8_t* host = nullptr;
    std::array<Buffers, kMaxColumns> cols;  // each window column's view of the buffers
    Buffers b;                              // the column being enqueued (each_column)
    int col_ = 0;
    HostBuffers hb{};
    // Prefill (Options::prefill_columns): one chunk's activations, chunk_cap columns of each, in a device allocation of
    // their own, and its pinned token rows; the ops read `ops`, the windows' buffers (cols[0]) or the chunk's.
    int chunk_cap = 0;
    Buffers chunk, chunk_last;  // the chunk from its column 0, and from its last column (the head's)
    uint8_t* chunk_device = nullptr;
    uint64_t chunk_device_bytes = 0;
    uint8_t* chunk_host = nullptr;
    // Options::lend_chunk: experts lent the chunk's device buffer until the next prefill, ranked by prompt_routes
    bool lend_chunk_on = false;
    bool fast_prefill = false;            // Options::fast_prefill: kernels::gemm_bf16_tc for a chunk's BF16 products
    std::vector<uint64_t> prompt_routes;  // the prefill chunks' route counts since the last lend
    int chunk_tenants = 0;
    bool lent_early = false;                            // lend_chunk(true) has lent the part after the residuals
    float *chunk_embd = nullptr, *chunk_ple = nullptr;  // [chunk_cap][n_embd]
    int ple_columns = 0;                                // set by the PLE reader and used after its join
    std::future<int> ple_ready;
    int initial_columns = 0;             // ordinary prompt positions or the distinct text tokens
    std::future<double> chunk_ple_read;  // the chunk's PLE rows into chunk_ple (ms), joined by ple_rows_in
    int32_t* chunk_pos = nullptr;        // [chunk_cap]
    // A dense model's window_attention ancestors for a chain of kWindowMaxColumns columns, then those of the current
    // tree chunk (prefill with parent; device).
    uint64_t* chain = nullptr;
    bool tree_chunk = false;  // the chunk being enqueued is a tree: its attention reads the tree's ancestors
    // Options::taps: [tap_cap][tap_layers.size()][n_embd] F32 on the GPU, the copied residuals (Model::taps).
    std::vector<int> tap_layers;
    float* tap_rows = nullptr;
    int tap_cap = 0, tap_from = 0;    // rows held; a chunk copies its columns at position tap_from and later
    int tap_first = 0;                // the column the running window or chunk copies from
    int tap_pos0 = 0, tap_count = 0;  // the rows the last window or chunk copied
    // The routed experts of a chunk's layer: their route counts, and each pass's experts and matrix table on the host,
    // a ring of kTableRing (a pass's copies to the GPU read them after the host has moved on).
    static constexpr int kTableRing = 4;
    int32_t* chunk_counts = nullptr;                // [n_expert]
    int32_t* chunk_lists[kTableRing] = {};          // [n_expert + 1]: the pass's experts, their count last
    const uint8_t** chunk_tables[kTableRing] = {};  // [3][n_expert]
    // A chunk's route counts of each layer that ran routed_experts ([n_layer][n_expert], pinned, copied without a
    // wait), tallied as hits and misses once the chunk is in; and the experts its passes read.
    int32_t* layer_counts = nullptr;
    std::vector<char> layer_grouped;
    uint64_t prefill_hits = 0, prefill_misses = 0, prefill_reads_n = 0;
    // A checked chunk's layer inputs, kept per layer until its check (a plain chunk's layers share one set): every
    // DeltaNet layer's qkv, alpha and beta, and with sparse attention every attention layer's raw indexer keys.
    // A check that meets a wrong token replays them over the columns before it (keep_columns).
    static constexpr int kCopyColumns = 256;  // the widest checked chunk
    uint8_t* kept = nullptr;
    bool checks = false;  // copied passages are checked (Options::logits and fast_prefill off)
    std::vector<float*> kept_qkv, kept_alpha, kept_beta, shared_inputs;
    std::vector<uint16_t*> kept_raw;
    bool keeping = false;  // the chunk being enqueued is a checked one
    uint64_t lay_out_kept(uint8_t* base) {
        DeviceLayout d(base);
        const size_t N = static_cast<size_t>(std::min(kCopyColumns, chunk_cap));
        const size_t layers = static_cast<size_t>(cfg.n_layer);
        kept_qkv.assign(layers, nullptr), kept_alpha = kept_beta = kept_qkv, kept_raw.assign(layers, nullptr);
        for (size_t l = 0; l < layers; ++l)
            if (cfg.recurrent(static_cast<int>(l))) {
                kept_qkv[l] = d.take<float>(N * static_cast<size_t>(cfg.conv_channels()));
                kept_alpha[l] = d.take<float>(N * static_cast<size_t>(cfg.ssm_v_heads));
                kept_beta[l] = d.take<float>(N * static_cast<size_t>(cfg.ssm_v_heads));
            } else if (sparse_attention(cfg, context)) {
                kept_raw[l] = d.take<uint16_t>(N * kernels::kIndexDim);
            }
        return d.used();
    }
    std::array<cudaEvent_t, kTableRing> table_copied{};  // after a ring entry's copies
    int table_next = 0;
    // Wide chunks read their layers' non-resident experts ahead (runtime/prefill_reads.h): per layer, its passes'
    // tickets and experts, planned at the chunk's start; empty: the chunk waits for each layer's route counts instead.
    static constexpr int kReadAheadColumns = 256;  // (1 - 10/512)^256 < 1%: nearly every expert is routed
    std::unique_ptr<runtime::PrefillReads> prefill_reads;
    std::vector<std::vector<std::pair<int, std::vector<int32_t>>>> chunk_passes;
    const Buffers* ops = nullptr;
    bool prefilling = false;
    static constexpr int kPleBatch = 256;  // a chunk's PLE reads go this many tokens' worth at a time
    // TORCH_PREFILL_STAGES=1: the GPU time of each stage of the prefill chunks (CUDA events), printed at the end.
    // The g* stages time whole blocks of a layer (they hold the kernel-kind stages above, as kTotal does).
    enum Stage {
        kDense,
        kBf16,
        kExperts,
        kAttention,
        kDeltaNet,
        kTotal,
        gMix,
        gGdn,
        gAttn,
        gMoe,
        gShared,
        gPle,
        gHead,
        gGateUp,
        gDown,
        kStages
    };
    const bool stage_times = std::getenv("TORCH_PREFILL_STAGES") != nullptr;
    std::vector<cudaEvent_t> stage_events;  // a pool, two per mark
    std::vector<int> stage_marks;           // the stage of each recorded pair, in order
    std::array<double, kStages> stage_ms{};
    int stage_chunks = 0;
    // Runs f, timed as stage s when profiling a chunk.
    template <class F>
    void stage(Stage s, F&& f) {
        if (!prefilling || !stage_times) {
            f();
            return;
        }
        const size_t at = 2 * stage_marks.size();  // the mark's slot first: stages nest (kTotal holds the others)
        stage_marks.push_back(s);
        while (stage_events.size() < at + 2) {
            cudaEvent_t e = nullptr;
            TORCH_CUDA_CHECK(cudaEventCreate(&e));
            stage_events.push_back(e);
        }
        TORCH_CUDA_CHECK(cudaEventRecord(stage_events[at], stream));
        f();
        TORCH_CUDA_CHECK(cudaEventRecord(stage_events[at + 1], stream));
    }
    void collect_stages() {  // after the chunk's work has finished
        for (size_t i = 0; i < stage_marks.size(); ++i) {
            float elapsed = 0;
            TORCH_CUDA_CHECK(cudaEventElapsedTime(&elapsed, stage_events[2 * i], stage_events[2 * i + 1]));
            stage_ms[static_cast<size_t>(stage_marks[i])] += elapsed;
        }
        stage_marks.clear();
        ++stage_chunks;
    }
    // TORCH_DECODE_STAGES=1: the GPU time between consecutive marks of a window, by the stage each mark ends, recorded
    // as event nodes in each width's graph (cudaEventRecordExternal), so the windows still replay graphs. Printed at
    // each new prompt (the windows since the last one) and at the end. Graph mode only.
    enum DStage {
        dCopies,
        dPle,
        dMixers,
        dDense,
        dAttention,
        dDeltaNet,
        dRouter,
        dGate,
        dGateUp,
        dQuantize,
        dDown,
        dShared,
        dCombine,
        dHead,
        dOther,
        kDStages
    };
    static constexpr const char* kDStageNames[kDStages] = {"copies",   "ple",    "mixers",    "dense",   "attention",
                                                           "deltanet", "router", "gate+wait", "gate+up", "quantize",
                                                           "down",     "shared", "combine",   "head",    "other"};
    const bool dstage_times = std::getenv("TORCH_DECODE_STAGES") != nullptr;  // used only when !eager
    struct Timeline {
        std::vector<cudaEvent_t> events;
        std::vector<int> stages;
    };
    std::map<uint64_t, Timeline> timelines;  // by layout_key, as the graphs
    Timeline* recording = nullptr;           // the timeline a graph capture is filling
    std::array<std::array<double, kDStages>, kMaxColumns + 1> dstage_ms{};
    std::array<int, kMaxColumns + 1> dstage_windows{};
    int dstage_report = 0;
    void mark(DStage s) {
        if (!recording || prefilling)
            return;
        cudaEvent_t e = nullptr;
        TORCH_CUDA_CHECK(cudaEventCreate(&e));
        TORCH_CUDA_CHECK(cudaEventRecordWithFlags(e, stream, cudaEventRecordExternal));
        recording->events.push_back(e);
        recording->stages.push_back(s);
    }
    void collect_window(const Timeline& t, int columns) {  // after the window's work has finished
        for (size_t i = 1; i < t.events.size(); ++i) {
            float elapsed = 0;
            TORCH_CUDA_CHECK(cudaEventElapsedTime(&elapsed, t.events[i - 1], t.events[i]));
            dstage_ms[static_cast<size_t>(columns)][static_cast<size_t>(t.stages[i])] += elapsed;
        }
        ++dstage_windows[static_cast<size_t>(columns)];
    }
    void report_windows() {
        int windows = 0;
        std::array<double, kDStages> sum{};
        for (int w = 1; w <= kMaxColumns; ++w) {
            const auto& row = dstage_ms[static_cast<size_t>(w)];
            const int n = dstage_windows[static_cast<size_t>(w)];
            if (n == 0)
                continue;
            windows += n;
            double total = 0;
            std::string line;
            for (int k = 0; k < kDStages; ++k) {
                sum[static_cast<size_t>(k)] += row[static_cast<size_t>(k)];
                total += row[static_cast<size_t>(k)];
                line += std::string(" ") + kDStageNames[k] + " " + std::to_string(row[static_cast<size_t>(k)] / n);
            }
            std::fprintf(stderr, "DECODE %d width %d: %d windows, GPU ms per window %.3f:%s\n", dstage_report, w, n,
                         total / n, line.c_str());
        }
        if (windows) {
            double total = 0;
            std::string line;
            for (int k = 0; k < kDStages; ++k) {
                total += sum[static_cast<size_t>(k)];
                line +=
                    std::string(" ") + kDStageNames[k] + " " + std::to_string(sum[static_cast<size_t>(k)] / windows);
            }
            std::fprintf(stderr, "DECODE %d all: %d windows, GPU ms per window %.3f:%s\n", dstage_report, windows,
                         total / windows, line.c_str());
        }
        dstage_ms = {}, dstage_windows = {};
        ++dstage_report;
    }
    DecodeTimes times;
    // TORCH_DUMP=1: after every stage, one line on stderr with the stage's sum, mean |x| and count of non-finite
    // values, for bisecting numerics. TORCH_DUMP_DIR=dir also writes each stage's values to
    // dir/<position>-<layer>-<stage>.f32. TORCH_DUMP_STAGES=a,b limits both to those stages, TORCH_DUMP_FROM=p to
    // positions p and later. Slow: every dumped stage waits for the GPU.
    const char* dump_dir = std::getenv("TORCH_DUMP_DIR");
    const std::string dump_stages =
        std::getenv("TORCH_DUMP_STAGES") ? std::string(",") + std::getenv("TORCH_DUMP_STAGES") + "," : "";
    const bool dumping = std::getenv("TORCH_DUMP") != nullptr || dump_dir != nullptr;
    const size_t dump_from =
        std::getenv("TORCH_DUMP_FROM") ? std::strtoull(std::getenv("TORCH_DUMP_FROM"), nullptr, 10) : 0;
    // A token runs as one replayed CUDA graph; TORCH_EAGER=1 (and the stage dumps, from TORCH_DUMP_FROM on) launch
    // kernel by kernel instead.
    const bool eager = dumping || std::getenv("TORCH_EAGER") != nullptr;
    // One graph per layout of a window's segments (layout_key), recorded at its first use. Several slots make many
    // layouts: past kGraphs, the least recently used one goes.
    static constexpr size_t kGraphs = 64;
    struct Graph {
        cudaGraphExec_t exec;
        uint64_t used;
        cudaGraphExec_t tail = nullptr;  // from the first PLE block on (run() reads the PLE rows between the two)
    };
    std::map<uint64_t, Graph> graphs;
    uint64_t graph_uses = 0;
    kernels::OutputIndex* output_index = nullptr;
    bool want_logits = true;
    int layer_ = -1;              // the layer being computed, for dump lines
    uint64_t reserved_later = 0;  // Options::reserve, allocated by the caller after the model
    // Swaps (Options::swaps_per_window): which experts are resident; their recency is the store's stamps.
    int swaps_per_window = 0;
    Residency residency;
    std::vector<uint32_t> stamps_cache;  // the store's stamps of the layers a swap decision reads
    std::mutex swap_mutex;               // residency, stamps_cache and swapped_in_window: swaps on either thread
    int swapped_in_window = 0;
    std::atomic<uint32_t> window_stamp{0};  // the gate's stamp for the running window (window_start + 1)
    // Several slots: the stamps count passes instead (their sequences' positions say nothing of recency), the gate
    // reading the pass count - 1 from mapped memory; reset() keeps them.
    int32_t *pass_stamp = nullptr, *pass_stamp_device = nullptr;
    uint32_t pass_count = 0;

    explicit Impl(const Options& o)
        : file(gguf::File::open_model(o.model)), direct(file), cfg(Config::read(file)), context(o.context) {
        want_logits = o.logits;
        if (o.slots < 1 || o.slots > kMaxColumns)
            throw Error("A model holds 1 to " + std::to_string(kMaxColumns) + " sequences (slots).");
        std::vector<int> contexts =
            o.contexts.empty() ? std::vector<int>(static_cast<size_t>(o.slots), o.context) : o.contexts;
        if (contexts.size() != static_cast<size_t>(o.slots))
            throw Error("Give one context per slot.");
        context = *std::max_element(contexts.begin(), contexts.end());
        for (const int n : contexts) {
            if (n < 1 || n > kMaxContext)
                throw Error("The context must be between 1 and " + std::to_string(kMaxContext) + " tokens.");
            // the attention kind follows the largest slot (the shared buffers): bitwise each slot's own only if alike
            if (sparse_attention(cfg, n) != sparse_attention(cfg, context))
                throw Error("Slots of different contexts must all be above " + std::to_string(cfg.indexer_top_k) +
                            " tokens, or none.");
        }
        if (o.slots > 1 && o.lend_from > 0)
            throw Error("Lending the KV cache's tail to experts needs a single slot.");
        const size_t n_slots = static_cast<size_t>(o.slots);
        kv_rows = o.kv_tokens;
        const bool paged = kv_rows > 0;
        if (paged) {
            const uint64_t row_halves = static_cast<uint64_t>(cfg.n_head_kv * cfg.head_dim);
            if (kv_rows % kernels::kKvPageRows != 0 || static_cast<uint64_t>(kv_rows) * row_halves >= (1ull << 31))
                throw Error("The paged KV pool takes a multiple of " + std::to_string(kernels::kKvPageRows) +
                            " positions, under 2^31 halves per layer.");
            if (o.lend_from > 0)
                throw Error("Paged KV cannot lend the KV cache's tail to experts.");
            for (const int n : contexts)  // (a dense model's attention reads pages at any context)
                if (n % kernels::kKvPageRows != 0 || !(sparse_attention(cfg, n) || cfg.dense()))
                    throw Error("Paged KV needs contexts that are multiples of " +
                                std::to_string(kernels::kKvPageRows) + " and above " +
                                std::to_string(cfg.indexer_top_k) + " tokens.");
        }

        // MemAvailable is read before the CUDA context exists; the budget reserves room for it.
        DeviceLayout dry(nullptr);
        b.lay_out(dry, cfg, context);
        std::vector<size_t> offsets;  // each slot's state in `states`
        uint64_t all_states = 0, all_kv = 0;
        for (const int n : contexts) {
            DeviceLayout state_dry(nullptr);
            State st;
            st.lay_out(state_dry, cfg, n, n_slots > 1, paged);
            offsets.push_back(all_states);
            all_states += state_dry.used(), state_bytes = st.state_bytes;
            const uint64_t KV = static_cast<uint64_t>(cfg.n_head_kv * cfg.head_dim), N = static_cast<uint64_t>(n);
            const uint64_t pooled = sparse_attention(cfg, n) ? kernels::kIndexRing + N / kernels::kIndexPool : 0;
            for (int il = 0; il < cfg.n_layer; ++il)  // F16 K and V rows and indexer keys, all allocated up front
                all_kv += cfg.recurrent(il) ? 0 : 2 * ((paged ? 0 : 2 * N * KV) + pooled * kernels::kIndexDim);
        }
        uint64_t pool_bytes = 0;  // paged: every attention layer's K and V rows of the pool
        for (int il = 0; il < cfg.n_layer && paged; ++il)
            pool_bytes += cfg.recurrent(il) ? 0
                                            : 2 * 2 * static_cast<uint64_t>(kv_rows) *
                                                  static_cast<uint64_t>(cfg.n_head_kv * cfg.head_dim);
        const uint64_t slot_host = HostBuffers::result_bytes(cfg, want_logits) + HostBuffers::sampling_bytes(cfg);
        const bool mixed = std::any_of(contexts.begin(), contexts.end(), [&](int n) { return n != context; });
        std::string sizes = std::to_string(context) + " tokens" + (n_slots > 1 ? " x " + std::to_string(n_slots) : "");
        if (mixed) {
            sizes.clear();
            for (const int n : contexts)
                sizes += (sizes.empty() ? "" : " + ") + std::to_string(n);
            sizes += " tokens";
        }
        const std::string each = n_slots > 1 ? " x " + std::to_string(n_slots) + " slots" : "";
        std::vector<Reservation> reservations = {
            {cfg.dense() ? "weights" : "weights other than routed experts", Weights::base_bytes(cfg, file)},
            {"KV cache and indexer keys (" + sizes + (n_slots > 1 && !mixed ? " slots" : "") +
                 (paged ? ", K/V paged from " + std::to_string(kv_rows) + " positions" : "") + ")",
             all_kv + pool_bytes},
            {"DeltaNet state and its window copy, activations",
             all_states - all_kv + n_slots * slot_host + dry.used() + HostBuffers::bytes(cfg)},
            {"expert staging (" + std::to_string(runtime::kGateSlots) + " slots), map and tables",
             cfg.dense() ? 0 : runtime::ExpertStore::fixed_bytes(cfg, file)},
            {"CUDA context and allocator slack", kCudaContext},
        };
        chunk_cap = o.prefill_columns;
        if (chunk_cap < 0 || chunk_cap > kMaxPrefillColumns)
            throw Error("A prefill chunk holds 1 to " + std::to_string(kMaxPrefillColumns) + " tokens.");
        if (chunk_cap > 0) {
            DeviceLayout chunk_dry(nullptr, 0, chunk_cap);
            chunk.lay_out(chunk_dry, cfg, context, chunk_cap);
            reservations.push_back({"prefill chunk of " + std::to_string(chunk_cap) + " tokens: activations, rows",
                                    chunk_dry.used() + chunk_host_bytes()});
            if (chunk_cap >= kReadAheadColumns && o.prefill_staging > 0)
                reservations.push_back({"prefill expert reads ahead (2 x " + std::to_string(o.prefill_staging) + ")",
                                        runtime::PrefillReads::bytes(cfg, file, o.prefill_staging)});
            reservations.push_back(
                {"session state after a prefill (sessions" + each + ")", n_slots * snapshot_bytes()});
            if (!o.logits && !o.fast_prefill && !cfg.dense())  // the requests that check copied passages
                reservations.push_back({"a checked copy's layer inputs", lay_out_kept(nullptr)});
        }
        tap_layers = o.taps;
        for (const int il : tap_layers)
            if (il < 0 || il >= cfg.n_layer || !cfg.dense() || n_slots > 1)
                throw Error("Taps are the residual entering one of a dense model's " + std::to_string(cfg.n_layer) +
                            " layers, with one slot.");
        tap_cap = tap_layers.empty() ? 0 : std::max(kMaxColumns, std::min(chunk_cap, kTapRows));
        const uint64_t tap_bytes =
            sizeof(float) * static_cast<uint64_t>(tap_cap) * tap_layers.size() * static_cast<uint64_t>(cfg.n_embd);
        if (tap_bytes > 0)
            reservations.push_back({"block drafter taps (" + std::to_string(tap_cap) + " positions)", tap_bytes});
        for (const Reservation& r : o.reserve) {
            reservations.push_back(r);
            reserved_later += r.bytes;
        }
        budget = plan_budget(mem_available(), kFreeFloor, std::move(reservations));
        const Placement placement = cfg.dense() ? Placement{} : place(o);  // a dense model has no experts to place

        int least = 0, greatest = 0;
        TORCH_CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least, &greatest));
        TORCH_CUDA_CHECK(cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, greatest));
        TORCH_CUDA_CHECK(cudaStreamCreateWithPriority(&side, cudaStreamNonBlocking, least));
        TORCH_CUDA_CHECK(cudaEventCreateWithFlags(&window_done, cudaEventDisableTiming));
        TORCH_CUDA_CHECK(cudaEventCreateWithFlags(&committed, cudaEventDisableTiming));
        kernels::upload_iq_tables();
        void* d = nullptr;
        TORCH_CUDA_CHECK(cudaMalloc(&d, dry.used()));
        device = static_cast<uint8_t*>(d);
        // Every page now, so the top-up's MemAvailable reading does not depend on when the driver backs them.
        TORCH_CUDA_CHECK(cudaMemset(d, 0, dry.used()));
        TORCH_CUDA_CHECK(cudaMalloc(&d, all_states));
        states = static_cast<uint8_t*>(d);
        TORCH_CUDA_CHECK(cudaMemset(d, 0, all_states));
        if (paged) {
            TORCH_CUDA_CHECK(cudaMalloc(&d, pool_bytes));
            kv_pool = static_cast<uint8_t*>(d);
            TORCH_CUDA_CHECK(cudaMemset(d, 0, pool_bytes));
            TORCH_CUDA_CHECK(cudaStreamCreateWithFlags(&page_stream, cudaStreamNonBlocking));
            for (int p = kv_rows / kernels::kKvPageRows; p-- > 0;)
                free_pages.push_back(p);  // page 0 is taken first
        }
        TORCH_CUDA_CHECK(cudaDeviceSynchronize());  // before anything on the model's non-blocking stream writes them
        if (n_slots > 1) {
            void* h_stamp = nullptr;
            TORCH_CUDA_CHECK(cudaHostAlloc(&h_stamp, sizeof(int32_t), cudaHostAllocMapped));
            pass_stamp = static_cast<int32_t*>(h_stamp);
            *pass_stamp = 0;
            TORCH_CUDA_CHECK(cudaHostGetDevicePointer(&h_stamp, pass_stamp, 0));
            pass_stamp_device = static_cast<int32_t*>(h_stamp);
        }
        if (o.images && cfg.image_token < 0)
            throw Error("This model file has no image token (ple.image_token_id): it cannot take images.");
        for (int t = 0; t < kMaxColumns; ++t) {
            DeviceLayout layout(device, t);
            cols[static_cast<size_t>(t)].lay_out(layout, cfg, context);
        }
        b = cols[0];
        ops = &cols[0];
        void* h = nullptr;
        TORCH_CUDA_CHECK(cudaHostAlloc(&h, HostBuffers::bytes(cfg), cudaHostAllocDefault));
        host = static_cast<uint8_t*>(h);
        hb.lay_out(host, cfg);
        for (size_t i = 0; i < n_slots; ++i) {
            Slot& s = *slots.emplace_back(std::make_unique<Slot>());
            s.index = static_cast<int>(i);
            s.context = contexts[i], s.state_offset = offsets[i];
            DeviceLayout layout(states + s.state_offset);
            s.st.lay_out(layout, cfg, s.context, n_slots > 1, paged);
            if (paged) {  // every slot's K and V caches are the pool's
                const size_t rows_bytes = static_cast<size_t>(kv_rows) * static_cast<size_t>(cfg.n_head_kv) *
                                          static_cast<size_t>(cfg.head_dim) * sizeof(uint16_t);
                uint8_t* at = kv_pool;
                for (int il = 0; il < cfg.n_layer; ++il)
                    if (!cfg.recurrent(il)) {
                        s.st.k_cache[static_cast<size_t>(il)] = reinterpret_cast<uint16_t*>(at);
                        s.st.v_cache[static_cast<size_t>(il)] = reinterpret_cast<uint16_t*>(at + rows_bytes);
                        at += 2 * rows_bytes;
                    }
                s.pages.assign(static_cast<size_t>(s.context / kernels::kKvPageRows), -1);
            }
            s.residual = n_slots > 1 ? s.st.residual : cols[0].res;
            TORCH_CUDA_CHECK(cudaHostAlloc(&h, HostBuffers::result_bytes(cfg, want_logits), cudaHostAllocDefault));
            s.results = static_cast<uint8_t*>(h);
            s.argmax = reinterpret_cast<kernels::ArgmaxResult*>(s.results);
            s.logits = want_logits ? reinterpret_cast<float*>(s.argmax + kMaxColumns) : nullptr;
            TORCH_CUDA_CHECK(cudaHostAlloc(&h, HostBuffers::sampling_bytes(cfg), cudaHostAllocMapped));
            s.sampling_host = static_cast<int32_t*>(h);
            std::fill_n(s.sampling_host, cfg.n_vocab + HostBuffers::kSamplingInts, 0);
            TORCH_CUDA_CHECK(cudaHostGetDevicePointer(&h, s.sampling_host, 0));
            s.sampling_device = static_cast<int32_t*>(h);
            if (o.images) {
                TORCH_CUDA_CHECK(cudaMalloc(&d, sizeof(kernels::Mrope)));
                s.mrope = static_cast<kernels::Mrope*>(d);
                s.mrope_host.sections[0] = cfg.rope_sections[0], s.mrope_host.sections[1] = cfg.rope_sections[1];
                s.mrope_host.sections[2] = cfg.rope_sections[2];
                TORCH_CUDA_CHECK(cudaMemcpy(s.mrope, &s.mrope_host, sizeof(kernels::Mrope), cudaMemcpyHostToDevice));
            }
        }
        if (tap_cap > 0) {
            TORCH_CUDA_CHECK(cudaMalloc(&d, sizeof(float) * static_cast<size_t>(tap_cap) * tap_layers.size() *
                                                static_cast<size_t>(cfg.n_embd)));
            tap_rows = static_cast<float*>(d);
        }
        if (chunk_cap > 0) {
            DeviceLayout chunk_dry(nullptr, 0, chunk_cap);
            chunk.lay_out(chunk_dry, cfg, context, chunk_cap);
            TORCH_CUDA_CHECK(cudaMalloc(&d, chunk_dry.used()));
            chunk_device = static_cast<uint8_t*>(d);
            chunk_device_bytes = chunk_dry.used();
            DeviceLayout layout(chunk_device, 0, chunk_cap);
            chunk.lay_out(layout, cfg, context, chunk_cap);
            if (!sparse_attention(cfg, context))  // a sparse chunk has its own (Buffers::lay_out_chunk)
                chunk.attn_scratch = cols[0].attn_scratch;
            TORCH_CUDA_CHECK(cudaHostAlloc(&h, chunk_host_bytes(), cudaHostAllocDefault));
            chunk_host = static_cast<uint8_t*>(h);
            chunk_embd = reinterpret_cast<float*>(chunk_host);
            chunk_ple = chunk_embd + static_cast<size_t>(chunk_cap) * static_cast<size_t>(cfg.n_embd);
            chunk_pos = reinterpret_cast<int32_t*>(chunk_ple +
                                                   static_cast<size_t>(chunk_cap) * static_cast<size_t>(cfg.n_embd));
            uint8_t* at =
                reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(chunk_pos + chunk_cap) + 15) & ~uintptr_t{15});
            const size_t NE = static_cast<size_t>(cfg.n_expert);
            for (int k = 0; k < kTableRing; ++k) {
                chunk_tables[k] = reinterpret_cast<const uint8_t**>(at);
                chunk_lists[k] = reinterpret_cast<int32_t*>(at + 3 * NE * sizeof(void*));
                at += (3 * NE * sizeof(void*) + (NE + 1) * sizeof(int32_t) + 15) / 16 * 16;
                TORCH_CUDA_CHECK(
                    cudaEventCreateWithFlags(&table_copied[static_cast<size_t>(k)], cudaEventDisableTiming));
            }
            chunk_counts = reinterpret_cast<int32_t*>(at);
            kernels::upload_gemm_tables();
            for (const auto& s : slots) {
                TORCH_CUDA_CHECK(cudaMalloc(&d, snapshot_bytes()));
                s->snapshot = static_cast<uint8_t*>(d);
            }
            shared_inputs = {chunk.win_qkv[0], chunk.win_alpha[0], chunk.win_beta[0]};
            checks = !o.logits && !o.fast_prefill;
            if (checks && cfg.dense()) {
                lay_out_kept(nullptr);  // a dense model's layers keep no inputs: K/V rows are indexed by position
            } else if (checks) {
                TORCH_CUDA_CHECK(cudaMalloc(&d, lay_out_kept(nullptr)));
                kept = static_cast<uint8_t*>(d);
                lay_out_kept(kept);
            }
            TORCH_CUDA_CHECK(cudaHostAlloc(&h, sizeof(int32_t) * static_cast<size_t>(cfg.n_layer * cfg.n_expert),
                                           cudaHostAllocDefault));
            layer_counts = static_cast<int32_t*>(h);
            layer_grouped.assign(static_cast<size_t>(cfg.n_layer), 0);
        }

        weights = std::make_unique<Weights>(cfg, file, direct, pool);
        if (cfg.dense()) {
            tile_products();
            uint64_t bits[kernels::kWindowMaxColumns];  // a chain: column t sees columns 0 .. t
            for (int t = 0; t < kernels::kWindowMaxColumns; ++t)
                bits[t] = (uint64_t{2} << t) - 1;
            TORCH_CUDA_CHECK(cudaMalloc(&d, 2 * sizeof bits));
            chain = static_cast<uint64_t*>(d);
            TORCH_CUDA_CHECK(cudaMemcpy(chain, bits, sizeof bits, cudaMemcpyHostToDevice));
        }
        if (!cfg.dense()) {  // a dense model's weights are all in the arena, and it has no PLE table
            store = std::make_unique<runtime::ExpertStore>(cfg, weights->layers, direct, placement.resident);
            ple = std::make_unique<runtime::PleRows>(cfg, file, direct,
                                                     std::max(kMaxColumns, std::min(chunk_cap, kPleBatch)));
            if (chunk_cap >= kReadAheadColumns && o.prefill_staging > 0)
                prefill_reads = std::make_unique<runtime::PrefillReads>(weights->layers, direct, o.prefill_staging);
            if (!o.resident)
                top_up(placement, o.resident_total);
        }
        // Build the optional index only out of surplus memory. Do not displace
        // experts, caller reservations, or the free-memory margin.
        static_assert(kMaxColumns == kernels::kOutputColumns);
        const Type head = weights->output.type;
        const auto index_bytes = kernels::output_index_bytes(head);
        if (o.prefer_argmax && !want_logits && !dumping && n_slots == 1 && cfg.n_vocab == kernels::kOutputRows &&
            cfg.n_embd == kernels::kOutputWidth && (head == Type::Q8_0 || head == Type::Q6_K) &&
            budget.resident == budget.experts && budget.left() >= index_bytes + kTopUpMargin &&
            mem_available() >= index_bytes + budget.floor + kTopUpMargin + reserved_later) {
            const auto result = cudaMalloc(&output_index, index_bytes);
            if (result == cudaErrorMemoryAllocation) {
                cudaGetLastError();  // Continue with the full output matrix.
                output_index = nullptr;
            } else {
                TORCH_CUDA_CHECK(result);
                budget.reservations.push_back({"greedy output index", index_bytes});
                kernels::index_output(output_index, head, weights->output.data, stream);
                TORCH_CUDA_CHECK(cudaStreamSynchronize(stream));
                budget.available_after_load = mem_available();
            }
        }
        if (o.lend_from > 0 && cfg.dense())
            throw Error("Lending the KV cache's tail needs a model with experts.");
        if (o.lend_from > 0)
            lend(o.lend_from);
        swaps_per_window = o.swaps_per_window;
        // the CPU copies those swaps (lent tenants are device memory); TORCH_SWAP_WHEN_FULL=0 turns them off where no
        // option reaches (the C API, torch_server)
        const char* fast = std::getenv("TORCH_FAST_PREFILL");
        fast_prefill = o.fast_prefill || (fast && std::string(fast) == "1");
        const char* lend = std::getenv("TORCH_LEND_CHUNK");
        // the lent experts are the last prompt's, and the chunk is any slot's
        lend_chunk_on = o.lend_chunk && n_slots == 1 && chunk_device != nullptr &&
                        !(lend && std::string(lend) == "0") && store != nullptr;
        const char* full = std::getenv("TORCH_SWAP_WHEN_FULL");
        if (o.swap_when_full && o.lend_from == 0 && !(full && std::string(full) == "0") && store)
            store->on_full([this](std::span<const runtime::ExpertStore::Staged> s) { swap_staged(s, true); });
        residency.n_layer = cfg.n_layer, residency.n_expert = cfg.n_expert;
        const size_t pairs = static_cast<size_t>(cfg.n_layer) * static_cast<size_t>(cfg.n_expert);
        residency.resident.assign(pairs, 0);
        for (int l = 0; l < cfg.n_layer; ++l)
            for (int e = 0; e < cfg.n_expert; ++e)
                residency.resident[residency.at(l, e)] = store->resident(l, e) ? 1 : 0;
        stamps_cache.assign(pairs, 0);
        residency.last_use = stamps_cache;
        residency.calibration = ranking.counts.size() == pairs ? ranking.counts : std::vector<uint64_t>(pairs, 0);
        for (const auto& s : slots)
            reset(*s);
    }

    // Measures MemAvailable now that everything is allocated and makes the next-ranked experts resident until it is
    // down to the floor plus kTopUpMargin (budget.h), or until `total` experts are resident. Output does not change,
    // only the hit rate.
    void top_up(const Placement& placement, std::optional<int> total) {
        budget.available_after_load = mem_available();
        const uint64_t keep = budget.floor + kTopUpMargin + reserved_later;
        const int want = total ? *total - placement.count() : INT_MAX;
        if (budget.available_after_load > keep && want > 0) {
            const Placement more =
                extend_ranked(ranking, runtime::ExpertStore::layer_expert_bytes(cfg, file), placement,
                              budget.available_after_load - keep, static_cast<size_t>(want));
            store->add(more.resident);
            budget.added = more.count();
            budget.added_bytes = more.bytes;
        }
        if (total && placement.count() + budget.added < *total)
            throw Error("Only " + std::to_string(placement.count() + budget.added) +
                        " experts fit in free memory, not " + std::to_string(*total) +
                        "; ask for fewer with --resident-total.");
    }

    // Lends the bytes of positions [from, context) of every attention layer's K rows, V rows and pooled keys to the
    // next-ranked experts after the residency: each expert's three slots together, page-aligned, region by region.
    void lend(int from) {
        if (from < 64 || from % 64 != 0)
            throw Error("--lend-from takes a multiple of 64 positions.");
        lend_mark = lend_step = from;
        if (from >= context)
            return;
        const State& c = slots[0]->st;  // the only slot (Options::lend_from)
        const uint64_t row = static_cast<uint64_t>(cfg.n_head_kv * cfg.head_dim) * sizeof(uint16_t);
        for (int il = 0; il < cfg.n_layer; ++il) {
            const size_t l = static_cast<size_t>(il);
            if (cfg.recurrent(il))
                continue;
            lend_regions.push_back({reinterpret_cast<uint8_t*>(c.k_cache[l]), row});
            lend_regions.push_back({reinterpret_cast<uint8_t*>(c.v_cache[l]), row});
            if (c.idx_pool[l])  // one pooled row of 128 F16 per 4 positions
                lend_regions.push_back({reinterpret_cast<uint8_t*>(c.idx_pool[l]),
                                        kernels::kIndexDim * sizeof(uint16_t) / kernels::kIndexPool});
        }
        uint64_t lent = 0;
        for (const LendRegion& r : lend_regions)
            lent += static_cast<uint64_t>(context - from) * r.per_position;
        budget.lend_from = from;
        budget.tenants = tenants_now = lend_range(from, context);
        budget.lent_bytes = lent;
    }

    // Places the next-ranked experts that are not resident in positions [from, to) of every lend region and returns
    // how many.
    int lend_range(int from, int to) {
        Placement have;
        have.resident.resize(static_cast<size_t>(cfg.n_layer));
        for (int l = 0; l < cfg.n_layer; ++l)
            for (int e = 0; e < cfg.n_expert; ++e)
                if (store->resident(l, e))
                    have.resident[static_cast<size_t>(l)].push_back(e);
        uint64_t room = 0;
        for (const LendRegion& r : lend_regions)
            room += static_cast<uint64_t>(to - from) * r.per_position;
        const std::vector<uint64_t> bytes = runtime::ExpertStore::layer_expert_bytes(cfg, file);
        const RouteCounts order = ranking.counts.empty() ? uniform_ranking(cfg.n_layer, cfg.n_expert) : ranking;
        const Placement next = extend_ranked(order, bytes, have, room);
        std::vector<runtime::ExpertStore::Tenant> tenants;
        size_t r = 0;
        uint64_t at = 0, end = 0;
        const auto open = [&] {
            const uint64_t base = reinterpret_cast<uint64_t>(lend_regions[r].base);
            at = runtime::page_ceil(base + static_cast<uint64_t>(from) * lend_regions[r].per_position);
            end = base + static_cast<uint64_t>(to) * lend_regions[r].per_position;
        };
        open();
        for (int l = 0; l < cfg.n_layer && r < lend_regions.size(); ++l)
            for (const int32_t e : next.resident[static_cast<size_t>(l)]) {
                const uint64_t need = bytes[static_cast<size_t>(l)];
                while (at + need > end && ++r < lend_regions.size())
                    open();
                if (r == lend_regions.size())
                    break;  // the fragments left over hold no more experts
                tenants.push_back({l, e, reinterpret_cast<uint8_t*>(at)});
                at += need;
            }
        store->add_tenants(tenants);
        if (!residency.resident.empty())  // a re-lend after a reset: swaps may pick the new tenants
            for (const runtime::ExpertStore::Tenant& t : tenants)
                residency.resident[residency.at(t.layer, t.expert)] = 1;
        return static_cast<int>(tenants.size());
    }

    // Moves the lend mark one step: the experts with a matrix below it stop being resident (later routes are misses).
    void unlend() {
        lend_mark = std::min(context, lend_mark + lend_step);
        for (const LendRegion& r : lend_regions) {
            const uint8_t* below = r.base + static_cast<uint64_t>(lend_mark) * r.per_position;
            for (const auto& [l, e] : store->evict(r.base, below)) {
                residency.resident[residency.at(l, e)] = 0;
                --tenants_now;
            }
        }
    }

    // Model::lend_chunk(): the experts that are not resident, the prompt's most routed first and then the placement's
    // ranking, each expert's three slots together and page-aligned, in the chunk's device buffer. Residency (the swaps'
    // view) keeps them out, so no swap evicts them or writes into the buffer; the store routes to them as to any
    // resident expert.
    // early: only the part after the chunk's residuals, which the draft's KV-only passes still read (stage_residuals),
    // from another thread while they run; the prefill's GPU work is done. Then a later lend_chunk() adds the residuals'
    // part. Not early: the whole buffer, or the residuals' part after an early lend.
    int lend_chunk(bool early) {
        if (!lend_chunk_on || chunk_device == nullptr || (chunk_tenants > 0 && !(lent_early && !early)))
            return 0;
        const uint64_t base = reinterpret_cast<uint64_t>(chunk_device);
        const uint64_t residuals_end =
            reinterpret_cast<uint64_t>(chunk.res) +
            static_cast<uint64_t>(chunk_cap) * static_cast<uint64_t>(cfg.hc) * static_cast<uint64_t>(cfg.n_embd) * 4;
        uint64_t begin = runtime::page_ceil(base), end = base + chunk_device_bytes;
        if (early)
            begin = runtime::page_ceil(residuals_end);
        else if (lent_early)
            end = runtime::page_ceil(residuals_end);  // where the early lend began
        if (!early)
            TORCH_CUDA_CHECK(cudaStreamSynchronize(stream));  // nothing still reads the chunk's buffers
        store->before_window();                               // swaps still queued land first
        Placement have;
        have.resident.resize(static_cast<size_t>(cfg.n_layer));
        for (int l = 0; l < cfg.n_layer; ++l)
            for (int e = 0; e < cfg.n_expert; ++e)
                if (store->resident(l, e))
                    have.resident[static_cast<size_t>(l)].push_back(e);
        const std::vector<uint64_t> bytes = runtime::ExpertStore::layer_expert_bytes(cfg, file);
        RouteCounts order = ranking.counts.empty() ? uniform_ranking(cfg.n_layer, cfg.n_expert) : ranking;
        if (prompt_routes.size() == order.counts.size())
            for (size_t i = 0; i < order.counts.size(); ++i)  // calibration counts stay far below 2^32
                order.counts[i] += prompt_routes[i] << 32;
        if (!early)
            std::fill(prompt_routes.begin(), prompt_routes.end(), 0);
        const Placement next = extend_ranked(order, bytes, have, end > begin ? end - begin : 0);
        std::vector<runtime::ExpertStore::Tenant> tenants;
        uint64_t at = begin;
        for (int l = 0; l < cfg.n_layer; ++l)
            for (const int32_t e : next.resident[static_cast<size_t>(l)]) {
                const uint64_t need = bytes[static_cast<size_t>(l)];
                if (at + need > end)
                    break;
                tenants.push_back({l, e, reinterpret_cast<uint8_t*>(at)});
                at += need;
            }
        store->add_tenants(tenants);
        chunk_tenants += static_cast<int>(tenants.size());
        lent_early = early;
        return static_cast<int>(tenants.size());
    }
    // Before a prefill writes the chunk's buffers: the lent experts are not resident any more.
    void reclaim_chunk() {
        if (chunk_tenants == 0)
            return;
        const auto out = store->evict(chunk_device, chunk_device + chunk_device_bytes);
        chunk_tenants = 0, lent_early = false;
        if (out.empty())
            throw Error("The prefill chunk's lent experts were not resident; this is a bug in the engine.");
    }

    // Which experts are resident: exactly --resident per layer, the most-routed in Options::placement, or as many of
    // every layer's first experts as fit. Fills in the budget's placement lines and the ranking top_up() continues.
    Placement place(const Options& o) {
        const std::vector<uint64_t> bytes = runtime::ExpertStore::layer_expert_bytes(cfg, file);
        Placement p;
        if (o.resident_total && (o.resident || o.placement.empty() || *o.resident_total < 0))
            throw Error(
                "--resident-total takes a count of experts and keeps a ranked placement: give --placement, "
                "not --resident.");
        if (o.resident) {
            if (*o.resident < 0 || *o.resident > cfg.n_expert)
                throw Error("--resident must be between 0 and " + std::to_string(cfg.n_expert) + ".");
            p = place_uniform(*o.resident, cfg.n_expert, bytes);
            if (p.bytes > budget.room())
                throw Error("Only " + std::to_string(uniform_capacity(budget.room(), cfg.n_expert, bytes)) +
                            " experts per layer fit in free memory, not " + std::to_string(*o.resident) +
                            "; ask for fewer with --resident.");
            budget.placement = *o.resident == 0
                                   ? "no experts resident (--resident 0)"
                                   : "experts 0 to " + std::to_string(*o.resident - 1) + " of every layer (--resident)";
        } else if (!o.placement.empty()) {
            const RouteCounts counts = RouteCounts::read(o.placement);
            if (counts.n_layer != cfg.n_layer || counts.n_expert != cfg.n_expert)
                throw Error("The route counts in " + o.placement.string() + " were recorded with another model.");
            p = place_ranked(counts, bytes, budget.placement_room(),
                             o.resident_total ? static_cast<size_t>(*o.resident_total) : SIZE_MAX);
            budget.placement = "the most-routed experts in " + o.placement.string() +
                               (o.resident_total ? ", " + std::to_string(*o.resident_total) + " in total" : "");
            ranking = counts;
        } else {
            const int k = uniform_capacity(budget.placement_room(), cfg.n_expert, bytes);
            p = place_uniform(k, cfg.n_expert, bytes);
            budget.placement = "experts 0 to " + std::to_string(k - 1) + " of every layer (no route counts given)";
            ranking = uniform_ranking(cfg.n_layer, cfg.n_expert);
        }
        budget.resident = p.count();
        budget.experts = cfg.n_layer * cfg.n_expert;
        budget.resident_bytes = p.bytes;
        return p;
    }

    ~Impl() {
        if (stream)
            cudaStreamSynchronize(stream);
        if (side)
            cudaStreamSynchronize(side);
        if (stage_times && stage_chunks) {
            const double sum =
                stage_ms[kDense] + stage_ms[kBf16] + stage_ms[kExperts] + stage_ms[kAttention] + stage_ms[kDeltaNet];
            std::fprintf(
                stderr,
                "PREFILL GPU ms over %d chunks: dense %.1f bf16 %.1f experts %.1f attention %.1f deltanet %.1f "
                "other %.1f total %.1f\n",
                stage_chunks, stage_ms[kDense], stage_ms[kBf16], stage_ms[kExperts], stage_ms[kAttention],
                stage_ms[kDeltaNet], stage_ms[kTotal] - sum, stage_ms[kTotal]);
            const double blocks =
                stage_ms[gMix] + stage_ms[gGdn] + stage_ms[gAttn] + stage_ms[gMoe] + stage_ms[gPle] + stage_ms[gHead];
            std::fprintf(stderr,
                         "PREFILL blocks GPU ms: mixers %.1f deltanet-block %.1f attention-block %.1f moe %.1f "
                         "(shared+combine %.1f, routed gate+up %.1f, routed down %.1f) ple %.1f head %.1f rest %.1f\n",
                         stage_ms[gMix], stage_ms[gGdn], stage_ms[gAttn], stage_ms[gMoe], stage_ms[gShared],
                         stage_ms[gGateUp], stage_ms[gDown], stage_ms[gPle], stage_ms[gHead],
                         stage_ms[kTotal] - blocks);
        }
        for (cudaEvent_t e : stage_events)
            cudaEventDestroy(e);
        if (dstage_times)
            report_windows();
        for (const auto& [key, t] : timelines)
            for (cudaEvent_t e : t.events)
                cudaEventDestroy(e);
        if (std::getenv("TORCH_HOST_STAGES") && hs_windows)
            std::fprintf(
                stderr,
                "HOST per window: commit %.3f embed %.3f before_window %.3f launch %.3f swaps %.3f ms (%d windows)\n",
                hs[0] / hs_windows, hs[1] / hs_windows, hs[2] / hs_windows, hs[3] / hs_windows, hs[4] / hs_windows,
                hs_windows);
        for (const auto& [key, g] : graphs) {
            cudaGraphExecDestroy(g.exec);
            if (g.tail)
                cudaGraphExecDestroy(g.tail);
        }
        for (const auto& [key, g] : commit_graphs)
            cudaGraphExecDestroy(g);
        if (output_index)
            cudaFree(output_index);
        if (device)
            cudaFree(device);
        if (states)
            cudaFree(states);
        if (kv_pool)
            cudaFree(kv_pool);
        if (page_stream)
            cudaStreamDestroy(page_stream);
        if (side) {
            cudaStreamDestroy(side);
            cudaEventDestroy(window_done);
            cudaEventDestroy(committed);
        }
        if (host)
            cudaFreeHost(host);
        if (pass_stamp)
            cudaFreeHost(pass_stamp);
        for (const auto& s : slots) {
            if (s->results)
                cudaFreeHost(s->results);
            if (s->sampling_host)
                cudaFreeHost(s->sampling_host);
            if (s->allowed)
                cudaFreeHost(s->allowed);
            if (s->bias)
                cudaFreeHost(s->bias);
            if (s->lp)
                cudaFreeHost(s->lp);
            if (s->kept_row)
                cudaFree(s->kept_row);
            if (s->snapshot)
                cudaFree(s->snapshot);
            if (s->mrope)
                cudaFree(s->mrope);
        }
        prefill_reads.reset();  // its reads finish first
        for (cudaEvent_t e : table_copied)
            if (e)
                cudaEventDestroy(e);
        if (chunk_device)
            cudaFree(chunk_device);
        if (tap_rows)
            cudaFree(tap_rows);
        if (chain)
            cudaFree(chain);
        if (chunk_host)
            cudaFreeHost(chunk_host);
        if (kept)
            cudaFree(kept);
        if (layer_counts)
            cudaFreeHost(layer_counts);
        if (stream)
            cudaStreamDestroy(stream);
    }

    void dump(const char* stage, int layer, const float* d, int n) {
        const size_t at = static_cast<size_t>(hb.pos[col_]);  // the column's position (a window's)
        if (!dumping || at < dump_from ||
            (!dump_stages.empty() && dump_stages.find(std::string(",") + stage + ",") == std::string::npos))
            return;
        std::vector<float> h(static_cast<size_t>(n));
        TORCH_CUDA_CHECK(cudaMemcpyAsync(h.data(), d, sizeof(float) * h.size(), cudaMemcpyDeviceToHost, stream));
        TORCH_CUDA_CHECK(cudaStreamSynchronize(stream));
        if (dump_dir) {
            const std::string path =
                std::string(dump_dir) + "/" + std::to_string(at) + "-" + std::to_string(layer) + "-" + stage + ".f32";
            if (std::FILE* f = std::fopen(path.c_str(), "wb")) {
                std::fwrite(h.data(), sizeof(float), h.size(), f);
                std::fclose(f);
            }
        }
        double sum = 0, abs = 0;
        int bad = 0;
        for (float v : h) {
            if (!std::isfinite(v)) {
                ++bad;
                continue;
            }
            sum += v;
            abs += std::fabs(v);
        }
        std::fprintf(stderr, "dump pos %zu layer %2d %-16s n %6d sum %14.6g mean|x| %12.6g non-finite %d [%g %g %g]\n",
                     at, layer, stage, n, sum, abs / n, bad, h[0], n > 1 ? h[1] : 0.0f, n > 2 ? h[2] : 0.0f);
    }

    // Before a window or chunk of n tokens: Error when they pass the slot's context or, paged, the pages it holds.
    static void full_check(const Slot& s, size_t n) {
        if (s.history.size() + n > static_cast<size_t>(s.context))
            throw Error("The context of " + std::to_string(s.context) + " tokens is full; start a new sequence.");
        if (!s.pages.empty() && s.history.size() + n > static_cast<size_t>(s.held) * kernels::kKvPageRows)
            throw Error("The slot holds KV pages for " + std::to_string(s.held * kernels::kKvPageRows) +
                        " positions, fewer than its window needs (Model::hold).");
    }

    // Paged KV (Model::hold, Model::release).
    bool hold(Slot& s, int n) {
        const int want = (std::min(n, s.context) + kernels::kKvPageRows - 1) / kernels::kKvPageRows;
        const std::lock_guard lock(pages_mutex);
        const int have = s.held;
        if (want <= have)
            return true;
        if (static_cast<size_t>(want - have) > free_pages.size())
            return false;
        for (int j = have; j < want; ++j) {
            s.pages[static_cast<size_t>(j)] = free_pages.back();
            free_pages.pop_back();
        }
        TORCH_CUDA_CHECK(cudaMemcpyAsync(s.st.pages + have, s.pages.data() + have,
                                         sizeof(int32_t) * static_cast<size_t>(want - have), cudaMemcpyHostToDevice,
                                         page_stream));
        TORCH_CUDA_CHECK(cudaStreamSynchronize(page_stream));
        s.held = want;
        return true;
    }
    void release(Slot& s, int n) {
        const int keep = (std::max(n, 0) + kernels::kKvPageRows - 1) / kernels::kKvPageRows;
        const std::lock_guard lock(pages_mutex);
        for (int j = s.held; j-- > keep;)
            free_pages.push_back(std::exchange(s.pages[static_cast<size_t>(j)], -1));
        s.held = std::min<int>(s.held, keep);
    }

    void reset(Slot& s) {
        wait_commit();
        s.history.clear();
        s.snapshot_at = -1;
        s.parity = 0;  // the state before the first window is in ssm_state, which the memset below clears
        s.window_open = false;
        TORCH_CUDA_CHECK(cudaMemsetAsync(states + s.state_offset, 0, s.st.state_bytes, stream));
        TORCH_CUDA_CHECK(cudaStreamSynchronize(stream));
        if (store) {
            store->before_window();  // swaps still queued land first
            if (!pass_stamp)
                store->clear_stamps();
        }
        if (!lend_regions.empty() && lend_mark > lend_step) {  // the new sequence starts below the lent tail again
            const int moved_to = lend_mark;
            lend_mark = lend_step;
            tenants_now += lend_range(lend_step, moved_to);
        }
    }

    // A dense model's Q8_0 product matrices, and its Q4_K ones whose super-blocks are uniform (one scale and one min:
    // the model's own INT4 grid), re-laid in place into tensor-core tiles, once (kernels/window), which its windows and
    // chunks then multiply with the window kernels. Other matrices keep gemv_q8 and gemm_q8. token_embd stays as read:
    // the CPU reads its rows.
    void tile_products() {
        void* scratch = nullptr;
        TORCH_CUDA_CHECK(cudaMalloc(&scratch, kernels::kTileScratchBytes));
        auto tile = [&](Matrix& m) {
            auto* w = const_cast<uint8_t*>(m.data);
            auto* s = static_cast<uint8_t*>(scratch);
            if (m.type == Type::Q8_0 && kernels::window_q8_fits(m.rows, m.cols)) {
                kernels::tile_q8_0(w, m.rows, m.cols, s, kernels::kTileScratchBytes, stream);
                m.tiles = true;
            } else if (m.type == Type::Q4_K && kernels::window_q4_fits(m.rows, m.cols)) {
                m.tiles = kernels::tile_q4_k(w, m.rows, m.cols, s, kernels::kTileScratchBytes, stream);
            }
        };
        for (Layer& L : weights->layers)
            for (Matrix* m : {&L.wq, &L.wk, &L.wv, &L.wg, &L.wo, &L.ffn_gate, &L.ffn_up, &L.ffn_down})
                tile(*m);
        tile(weights->output);
        TORCH_CUDA_CHECK(cudaStreamSynchronize(stream));
        TORCH_CUDA_CHECK(cudaFree(scratch));
    }

    // x (n values a column) quantized to Q8 and re-laid as Q8 columns for the window kernels: the block input into
    // q8_mixed, anything else into q8_columns.
    kernels::Q8Columns q8_columns_of(const float* x, int n, int columns, bool quantized) {
        BlockQ8* xq = q8_of(x);
        if (!quantized)
            kernels::quantize_q8(x, int64_t{n} * columns, xq, stream);
        const kernels::Q8Columns xc =
            kernels::q8_columns_at(x == ops->mixed ? ops->q8_mixed : ops->q8_columns, n / 32, columns);
        kernels::q8_to_columns(xq, xc, stream);
        return xc;
    }

    // Columns g .. g + n - 1 of x: the window kernels take up to kWindowMaxColumns at a time.
    static kernels::Q8Columns column_slice(kernels::Q8Columns x, int g, int n) {
        x.q += size_t{32} * static_cast<size_t>(g), x.d += g, x.sum += g, x.columns = n;
        return x;
    }
    static kernels::Q8Blocks column_slice(kernels::Q8Blocks x, int g, int n) {
        x.q += size_t{32} * static_cast<size_t>(g), x.s += g, x.e += g, x.columns = n;
        return x;
    }

    // y = m . x: BF16 weights take x as F32, quantized weights take it quantized to Q8 (gemv.h).
    void matvec(const Matrix& m, const float* x, float* y, bool quantized = false, int columns = 1) {
        products(x, {{&m, y}}, quantized, columns);
    }

    // y_i = m_i . x for matrices that read the same x (at most 4, one width): x is quantized once into its Q8 buffer
    // for the quantized ones, which share one launch when gemv_q8_group takes their formats; two BF16 ones share one
    // too. `quantized`: the kernel that wrote x also wrote its Q8 copy (hc_collapse for b.mixed, rms_norm_q8 for b.o).
    struct Product {
        const Matrix* m;
        float* y;
    };
    // With `columns`, x and every y are column 0's pointers of a window, laid out column after column (the matrices'
    // multi-column launches read each weight row once for all columns).
    void products(const float* x, std::initializer_list<Product> list, bool quantized = false, int columns = 1,
                  kernels::Q8Columns xc = {}, kernels::Q8Blocks xb = {}) {
        Product bf16[4], q8[4], tiled[4];
        kernels::Q8Part parts[4];
        int nb = 0, nq = 0, np = 0, nt = 0;
        for (const Product& p : list)
            (p.m->tiles ? tiled[nt++] : p.m->type == Type::BF16 ? bf16[nb++] : q8[nq++]) = p;
        if (nt > 0)
            window_products(x, {tiled, static_cast<size_t>(nt)}, quantized, columns, xc, xb);
        BlockQ8* xq = nq > 0 ? q8_of(x) : nullptr;
        if (nq > 0 && !quantized)
            kernels::quantize_q8(x, int64_t{q8[0].m->cols} * columns, xq, stream);
        stage(kDense, [&] {
            // A chunk multiplies the formats kernels/gemm has on the tensor cores, from its input re-laid once.
            const bool wide = prefilling && columns > kMaxColumns;
            for (int i = 0; i < nq; ++i) {
                const Matrix& m = *q8[i].m;
                if (wide && kernels::gemm_q8_can_run(m.type, m.cols, columns)) {
                    if (xc.q == nullptr) {
                        xc = kernels::q8_columns_at(ops->q8_columns, m.cols / 32, columns);
                        kernels::q8_to_columns(xq, xc, stream);
                    }
                    kernels::gemm_q8(m.type, m.data, m.rows, m.cols, xc, q8[i].y, stream);
                } else if (nq > 1 && kernels::gemv_q8_groups(m.type))
                    parts[np++] = {m.type, m.data, m.rows, q8[i].y};
                else
                    groups(columns, [&](int g, int n) {
                        kernels::gemv_q8(m.type, m.data, m.rows, m.cols, xq + int64_t{g} * (m.cols / 32),
                                         q8[i].y + int64_t{g} * m.rows, stream, n);
                    });
            }
            const int64_t units = nq > 0 ? q8[0].m->cols / 32 : 0;
            if (np == 1)
                groups(columns, [&](int g, int n) {
                    kernels::gemv_q8(parts[0].type, parts[0].w, parts[0].rows, q8[0].m->cols, xq + g * units,
                                     parts[0].y + int64_t{g} * parts[0].rows, stream, n);
                });
            else if (np > 1)
                groups(columns, [&](int g, int n) {
                    kernels::Q8Part at[4];
                    for (int i = 0; i < np; ++i)
                        at[i] = {parts[i].type, parts[i].w, parts[i].rows, parts[i].y + int64_t{g} * parts[i].rows};
                    kernels::gemv_q8_group(at, np, q8[0].m->cols, xq + g * units, false, stream, n);
                });
        });
        stage(kBf16, [&] {
            if (prefilling && nb > 0 && kernels::gemm_bf16_wins(bf16[0].m->cols)) {  // a chunk: the window order on all
                                                                                     // its columns at once, pairs too
                for (int i = 0; i < nb; i += 2) {
                    const Matrix& m = *bf16[i].m;
                    const Matrix* m2 = i + 1 < nb ? bf16[i + 1].m : nullptr;
                    bf16_chunk(m.data, m.rows, m.cols, x, bf16[i].y, columns, 0.0f, m2 ? m2->data : nullptr,
                               m2 ? m2->rows : 0, m2 ? bf16[i + 1].y : nullptr);
                }
                return;
            }
            for (int i = 0; i < nb; i += 2) {
                const Matrix& m = *bf16[i].m;
                groups(columns, [&](int g, int n) {
                    if (i + 1 < nb)
                        kernels::gemv_bf16_pair(m.data, m.rows, bf16[i + 1].m->data, bf16[i + 1].m->rows, m.cols,
                                                x + int64_t{g} * m.cols, bf16[i].y + int64_t{g} * m.rows,
                                                bf16[i + 1].y + int64_t{g} * bf16[i + 1].m->rows, stream, 0.0f, n);
                    else
                        kernels::gemv_bf16(m.data, m.rows, m.cols, x + int64_t{g} * m.cols,
                                           bf16[i].y + int64_t{g} * m.rows, stream, n);
                });
            }
        });
    }

    // Products of tiled matrices (Matrix::tiles) that read the same x, those of one format in one launch per
    // kWindowMaxColumns columns (a chunk's in one launch): Q8_0 from x as Q8 columns (xc, when given), Q4_K from x
    // in blocks of 256 (xb, when given). Each format's activations are written in turn into the same buffer.
    void window_products(const float* x, std::span<const Product> list, bool quantized, int columns,
                         kernels::Q8Columns xc, kernels::Q8Blocks xb) {
        const int n = list[0].m->cols;
        for (const bool q4 : {false, true}) {
            kernels::WindowPart parts[kernels::kWindowMaxParts];
            int count = 0;
            for (const Product& p : list)
                if ((p.m->type == Type::Q4_K) == q4)
                    parts[count++] = {p.m->data, p.m->rows, p.y};
            if (count == 0)
                continue;
            if (!q4 && xc.q == nullptr)
                xc = q8_columns_of(x, n, columns, quantized);
            if (q4 && xb.q == nullptr) {
                xb = kernels::q8_blocks_at(x == ops->mixed ? ops->q8_mixed : ops->q8_columns, n / 32, columns);
                kernels::quantize_q8_blocks(x, nullptr, n, columns, xb, stream);
            }
            stage(kDense, [&] {
                if (columns > kernels::kWindowMaxColumns) {  // a chunk: every column in one launch
                    if (q4)
                        kernels::chunk_q4(parts, count, n, xb, stream);
                    else
                        kernels::chunk_q8(parts, count, n, xc, stream);
                    return;
                }
                groups(
                    columns,
                    [&](int g, int width) {
                        kernels::WindowPart at[kernels::kWindowMaxParts];
                        for (int i = 0; i < count; ++i)
                            at[i] = {parts[i].w, parts[i].rows, parts[i].y + int64_t{g} * parts[i].rows};
                        if (q4)
                            kernels::window_q4(at, count, n, column_slice(xb, g, width), stream);
                        else
                            kernels::window_q8(at, count, n, column_slice(xc, g, width), stream);
                    },
                    kernels::kWindowMaxColumns);
            });
        }
    }

    // The window kernels take 1 to kMaxColumns columns: a prefill chunk runs them on its columns in groups of that many
    // (or `width`), in order, f(first column, count); a window is one group.
    template <class F>
    void groups(int columns, F&& f, int width = kMaxColumns) {
        for (int g = 0; g < columns; g += width)
            f(g, std::min(width, columns - g));
    }

    // A chunk's BF16 product: the window order (gemm_bf16, bitwise the windows), or with Options::fast_prefill the
    // tensor cores (gemm_bf16_tc), which take K in multiples of 64.
    void bf16_chunk(const uint8_t* w, int rows, int width, const float* x, float* y, int columns, float silu_scale,
                    const uint8_t* w2, int rows2, float* y2) {
        if (!fast_prefill || !kernels::gemm_bf16_tc(w, rows, width, x, y, columns, silu_scale, stream, w2, rows2, y2))
            kernels::gemm_bf16(w, rows, width, x, y, columns, silu_scale, stream, w2, rows2, y2, ops->q8_columns,
                               chunk_workspace_bytes(cfg, chunk_cap));
    }

    // A hyper-connection mixer over the window's columns: the hc streams of each column's residual, normalized, mixed
    // into one block input (b.mixed, and its Q8), and, when `inject` is given, the block output's per-stream weights
    // (b.inject). With `combine`, the previous block's output (b.out, weighted by b.inject) is first added to the
    // residual, in the same launch as the norm.
    void hc_mix(const float* norm, const Matrix& down, const Matrix& up, const Matrix* inject, bool combine,
                int columns) {
        const int E = cfg.n_embd;
        const Buffers& c = *ops;
        const bool q8_down = !prefilling && down.type == Type::Q8_0;
        // xn's Q8 blocks for a Q8_0 down projection, or a chunk's quantized one (the products then skip quantize_q8)
        BlockQ8* const xq = q8_down || (prefilling && combine && down.type != Type::BF16) ? q8_of(c.xn) : nullptr;
        // A chunk's Q8_0 up rows: the product and the collapse in one launch, no 4-stream gate written or read. When
        // the down and inject rows read xn's Q8 blocks only, xn itself is not written: the collapse recomputes it from
        // the residual and the norm's scales (kept where the gate would be).
        const bool fused_up = prefilling && columns > kMaxColumns &&
                              kernels::gemm_q8_can_run(up.type, up.cols, columns) &&
                              kernels::gemm_q8_collapse_supports(up.type, up.cols, E, cfg.hc);
        float* const scales =
            fused_up && xq && combine && inject && !dumping && inject->type != Type::BF16 && inject->cols == down.cols
                ? c.hc_gate
                : nullptr;
        // When both products read the column layout, omit the intermediate BlockQ8 array and its copy.
        kernels::Q8Columns packed{};
        if (scales && E == 2048 && cfg.hc == 4 && down.cols == E * cfg.hc && down.type == Type::Q8_0 &&
            inject->type == Type::Q8_0 && kernels::gemm_q8_can_run(down.type, down.cols, columns)) {
            packed = kernels::q8_columns_at(c.q8_columns, down.cols / 32, columns);
            kernels::hc_combine_norm_columns(c.res, c.out, c.inject, norm, cfg.eps, packed, scales, stream);
        } else if (combine)
            kernels::hc_combine_norm(c.res, c.out, c.inject, norm, c.xn, E, cfg.hc, cfg.eps, stream, columns, xq,
                                     scales);
        else
            kernels::rms_norm(c.res, E, norm, E, nullptr, 0, c.xn, E, E, cfg.hc, cfg.eps, stream, columns);
        // A BF16 down projection applies the low-rank SiLU as it stores; BF16 inject rows read the same input, so
        // they share its launch.
        const float scale = 1.0f / static_cast<float>(cfg.hc);
        // Qwen4's merged hc_*_down_inject: Q8_0 inject rows right after the down rows share the down launch.
        const bool merged = inject && q8_down && inject->type == Type::Q8_0 && inject->cols == down.cols &&
                            inject->data == down.data + down.row_bytes() * static_cast<uint64_t>(down.rows);
        const bool paired = merged || (inject && (down.type == Type::BF16 || q8_down) && inject->type == Type::BF16 &&
                                       inject->cols == down.cols);
        // Quantized down and inject rows otherwise (a chunk's): one products() quantizes and re-lays xn for both.
        const bool together = !paired && inject && down.type != Type::BF16 && !q8_down && inject->type != Type::BF16 &&
                              inject->cols == down.cols;
        if (down.type == Type::BF16 && prefilling && kernels::gemm_bf16_wins(down.cols)) {  // a chunk: all columns
            stage(kBf16, [&] {
                bf16_chunk(down.data, down.rows, down.cols, c.xn, c.lo, columns, scale, paired ? inject->data : nullptr,
                           paired ? inject->rows : 0, c.inject);
            });
        } else if (down.type == Type::BF16) {
            stage(kBf16, [&] {
                groups(columns, [&](int g, int n) {
                    kernels::gemv_bf16_pair(down.data, down.rows, paired ? inject->data : nullptr,
                                            paired ? inject->rows : 0, down.cols, c.xn + int64_t{g} * down.cols,
                                            c.lo + int64_t{g} * down.rows, c.inject + int64_t{g} * cfg.hc, stream,
                                            scale, n);
                });
            });
        } else if (q8_down) {
            if (!combine)
                kernels::quantize_q8(c.xn, int64_t{columns} * down.cols, xq, stream);
            kernels::mixer_down_q8(down.data, paired && !merged ? inject->data : nullptr, down.rows,
                                   paired ? inject->rows : 0, down.cols, xq, c.xn, c.lo, c.inject, scale, columns,
                                   stream);
        } else {
            if (together)
                products(c.xn, {{&down, c.lo}, {inject, c.inject}}, xq != nullptr, columns, packed);
            else
                matvec(down, c.xn, c.lo, xq != nullptr, columns);
            kernels::silu_scale(c.lo, cfg.hc_rank, scale, stream, columns);
        }
        if (inject && !paired && !together)
            matvec(*inject, c.xn, c.inject, xq != nullptr && inject->type != Type::BF16, columns);
        // A window's up projection and collapse share one launch, bitwise the two (gemv_bf16_collapse).
        if (!prefilling && up.type == Type::Q8_0 && (up.cols == 320 || up.cols == 256) && cfg.hc == 4 && E % 32 == 0)
            kernels::mixer_up_q8(up.data, E, up.cols, c.lo, c.xn, c.mixed, c.q8, columns, stream);
        else if (prefilling || up.type != Type::BF16 ||
                 !kernels::gemv_bf16_collapse(up.data, E, cfg.hc, up.cols, c.lo, c.xn, c.mixed, c.q8, stream,
                                              columns)) {
            if (fused_up) {
                BlockQ8* const lq = q8_of(c.lo);
                kernels::quantize_q8(c.lo, int64_t{up.cols} * columns, lq, stream);
                const kernels::Q8Columns xc = kernels::q8_columns_at(ops->q8_columns, up.cols / 32, columns);
                kernels::q8_to_columns(lq, xc, stream);
                stage(kDense, [&] {
                    kernels::gemm_q8_collapse(up.data, up.cols, xc, scales ? nullptr : c.xn, {c.res, norm, scales},
                                              c.mixed, c.q8, E, stream);
                });
            } else {
                // a chunk's BF16 up rows and the collapse in one launch, no gate; --fast-prefill keeps gemm_bf16_tc for
                // every chunk, so its rows do not depend on where a chunk starts (a restored checkpoint's tail)
                bool collapsed = false;
                if (prefilling && !fast_prefill && up.type == Type::BF16)
                    stage(kBf16, [&] {
                        collapsed = kernels::gemm_bf16_collapse(up.data, E, cfg.hc, up.cols, c.lo, c.xn, c.mixed, c.q8,
                                                                columns, stream);
                    });
                if (!collapsed) {
                    matvec(up, c.lo, c.hc_gate, false, columns);
                    kernels::hc_collapse(c.xn, c.hc_gate, c.mixed, c.q8, E, cfg.hc, stream, columns);
                }
            }
        }
        each_column(columns, [&] {
            dump("hc_norm", layer_, b.xn, cfg.hc * E);
            dump("hc_lo", layer_, b.lo, cfg.hc_rank);
            dump("hc_mixed", layer_, b.mixed, E);
            if (inject)
                dump("hc_inject", layer_, b.inject, cfg.hc);
        });
    }

    // The PLE block over the window's columns. Its convolution reads the 9-row ring for the positions before the
    // window and the earlier columns for the rest, and leaves the ring to commit() (kernels/ple/ple.h).
    void ple_block(const Layer& L, int columns, int start = 0) {
        const int E = cfg.n_embd;
        const Buffers& c = *ops;
        const bool compact = prefilling && ple_columns < columns;
        const int count = compact ? ple_columns : columns;
        // query and ple_x are unused until after the expansion. Keep the
        // distinct normalized keys and values there without extra allocation.
        float* const value = compact ? c.ple_x : c.value;
        float* const key_n = compact ? c.query : c.key_n;
        const int64_t base = int64_t{start} * E;
        matvec(L.ple_key, c.ple_embd + base, c.key + base * cfg.hc, false, count - start);
        matvec(L.ple_value, c.ple_embd + base, value + base, false, count - start);
        kernels::rms_norm(c.key, E, L.ple_norm_key, E, nullptr, 0, key_n, E, E, cfg.hc, cfg.eps, stream, count);
        if (compact) {
            const auto* index = reinterpret_cast<const int32_t*>(c.ple_embd + int64_t{count} * E);
            kernels::ple_expand(key_n, value, index, c.key_n, c.value, E, cfg.hc, columns, stream);
        }
        kernels::rms_norm(c.res, E, L.ple_norm_query, E, nullptr, 0, c.query, E, E, cfg.hc, cfg.eps, stream, columns);
        const int64_t HCD = int64_t{cfg.hc} * E;
        kernels::ple_gate(c.key_n, c.query, c.ple_gate, E, cfg.hc, stream, columns);
        kernels::ple_gated_value(c.value, c.ple_gate, c.gated, E, cfg.hc, stream, columns);
        kernels::rms_norm(c.gated, E, L.ple_norm_conv, E, nullptr, 0, c.ple_x, E, E, cfg.hc, cfg.eps, stream, columns);
        for (const Segment& g : segs) {  // each sequence's ring
            const int64_t at = g.first * HCD;
            kernels::ple_conv_window(c.res + at, c.gated + at, c.ple_x + at, g.slot->st.ple_history, L.ple_conv,
                                     cfg.hc * E, c.pos + g.first, g.width, stream);
        }
        each_column(columns, [&] {
            dump("ple_gate", layer_, b.ple_gate, cfg.hc);
            dump("ple_out", layer_, b.res, cfg.hc * E);
        });
    }

    // A DeltaNet block over the window's columns. Its inputs stay in the layer's window buffers for commit(); the
    // convolution reads the history without writing it, and the recurrence reads state_in and writes state_out.
    void deltanet(const Layer& L, int il, int columns) {
        const int DS = cfg.ssm_head_dim, QK = cfg.ssm_k_heads * DS, HV = cfg.ssm_v_heads, CC = cfg.conv_channels();
        const size_t l = static_cast<size_t>(il);
        const Buffers& c = *ops;
        float *qkv = c.win_qkv[l], *conv = c.win_conv[l], *alpha = c.win_alpha[l], *beta = c.win_beta[l];
        if (prefilling && il == 0 && initial_columns < columns) {
            // The first layer precedes PLE. Use its unused buffer (8,192
            // values per position) to keep 12,356 per distinct token.
            const int64_t m = initial_columns;
            float* const packed = c.ple_x;
            products(c.mixed,
                     {{&L.qkv, packed},
                      {&L.z, packed + m * 8192},
                      {&L.beta, packed + m * 12288},
                      {&L.alpha, packed + m * 12320}},
                     true, initial_columns);
            TORCH_CUDA_CHECK(cudaMemcpyAsync(packed + m * 12352, c.inject, sizeof(float) * 4 * static_cast<size_t>(m),
                                             cudaMemcpyDeviceToDevice, stream));
            const auto* index = reinterpret_cast<const int32_t*>(c.ple_embd + m * 2048);
            kernels::expand_initial(c.ple_embd, index, packed, initial_columns, columns, c.embd, c.res, qkv, c.z, beta,
                                    alpha, c.inject, stream);
        } else {
            products(c.mixed, {{&L.qkv, qkv}, {&L.z, c.z}, {&L.beta, beta}, {&L.alpha, alpha}}, true, columns);
        }
        mark(dDense);
        // q and k are L2-normalized in the convolution's launch; the gates are computed in the recurrence's
        stage(kDeltaNet, [&] {
            for (const Segment& g : segs) {  // each sequence's history and state
                const Slot& s = *g.slot;
                const int64_t x = int64_t{g.first} * CC, h = int64_t{g.first} * HV;
                kernels::conv_silu_l2_window(s.st.conv_state[l], qkv + x, L.conv, conv + x, CC, 2 * QK, cfg.eps,
                                             g.width, stream);
                kernels::gdn_window(s.state_in(l), unwritten(g.width) ? nullptr : s.state_out(l), conv + x,
                                    conv + x + QK, conv + x + 2 * QK, CC, alpha + h, beta + h, L.dt_bias, L.a, nullptr,
                                    c.o + int64_t{g.first} * HV * DS, cfg.ssm_k_heads, HV,
                                    1.0f / std::sqrt(static_cast<float>(DS)), g.width, stream);
            }
        });
        if (prefilling)  // the chunk is kept whole, and the next layer reuses its input buffers
            kernels::conv_commit(segs[0].slot->st.conv_state[l], qkv, CC, columns, stream);
        mark(dDeltaNet);
        kernels::rms_norm_q8(c.o, DS, L.ssm_norm, 0, c.z, DS, c.o, DS, c.q8_x, DS, HV, cfg.eps, stream, columns);
        matvec(L.ssm_out, c.o, c.out, true, columns);
        mark(dDense);
        each_column(columns, [&] {
            const size_t t = static_cast<size_t>(col_);
            dump("qkv", layer_, qkv + t * static_cast<size_t>(CC), CC);
            dump("conv_l2", layer_, conv + t * static_cast<size_t>(CC), CC);
            dump("gdn_norm", layer_, b.o, HV * DS);
            dump("linear_attn_out", layer_, b.out, cfg.n_embd);
        });
    }

    // A gated attention block over the window's columns: every column's K/V rows go into the cache first, then
    // column t attends to rows 0 .. pos + t (kernels/attention/attention.h).
    void attention(const Layer& L, int il, int columns) {
        const int D = cfg.head_dim, H = cfg.n_head, HKV = cfg.n_head_kv;
        const size_t l = static_cast<size_t>(il);
        const Buffers& c = *ops;
        products(c.mixed, {{&L.wq, c.q}, {&L.wk, c.k}, {&L.wv, c.v}}, true, columns);  // q: per head [q | gate]
        const bool sparse = sparse_attention(cfg, context);
        if (sparse)
            products(c.mixed, {{&L.idx_q, c.idx_q_raw}, {&L.idx_k, c.idx_k_raw}}, true, columns);
        const int64_t QS = int64_t{H} * 2 * D, KVS = int64_t{HKV} * D, IQ = kernels::kIndexHeads * kernels::kIndexDim;
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        // A dense chunk's groups go through the whole block in order, as windows would: the raw-key ring holds 16
        // positions. A sparse chunk stores every K/V row, raw key and pooled key first (later rows are outside a
        // column's cells), then scores, selects and attends in batches: bitwise windows of 8 (indexer_test).
        const bool batched = prefilling && sparse;
        mark(dDense);
        stage(kAttention, [&] {
            for (const Segment& seg : segs) {  // each sequence's caches (a chunk is one segment from column 0)
                const State& st = seg.slot->st;
                const kernels::Mrope* mrope = seg.slot->mrope;
                if (batched) {
                    kernels::qk_norm_rope_store(c.q, 2 * D, L.q_norm, c.k, L.k_norm, c.v, st.k_cache[l], st.v_cache[l],
                                                H, HKV, cfg.n_rot, c.pos, cfg.rope_base, cfg.eps, columns, stream,
                                                nullptr, mrope, st.pages);
                    kernels::index_prepare_chunk(c.idx_q_raw, c.idx_k_raw, L.idx_q_norm, c.idx_q, c.idx_raw, c.pos,
                                                 cfg.n_rot, cfg.rope_base, cfg.eps, columns, stream, mrope);
                    kernels::index_pool_chunk(st.idx_ring[l], c.idx_raw, L.idx_k_norm, st.idx_pool[l], c.pos, cfg.n_rot,
                                              cfg.rope_base, cfg.eps, columns, stream, mrope);
                    if (keeping)
                        TORCH_CUDA_CHECK(
                            cudaMemcpyAsync(kept_raw[l], c.idx_raw,
                                            sizeof(uint16_t) * static_cast<size_t>(columns) * kernels::kIndexDim,
                                            cudaMemcpyDeviceToDevice, stream));
                }
                groups(
                    seg.width,
                    [&](int at, int n) {
                        const int g = seg.first + at;  // the group's first column
                        float* q = c.q + g * QS;
                        const int32_t* pos = c.pos + g;
                        if (!batched)
                            kernels::qk_norm_rope_store(q, 2 * D, L.q_norm, c.k + g * KVS, L.k_norm, c.v + g * KVS,
                                                        st.k_cache[l], st.v_cache[l], H, HKV, cfg.n_rot, pos,
                                                        cfg.rope_base, cfg.eps, n, stream, nullptr, mrope, st.pages);
                        if (sparse) {  // the indexer picks each column's cells
                            float* idx_q = c.idx_q + g * IQ;
                            if (!batched) {
                                kernels::index_prepare(
                                    c.idx_q_raw + g * IQ, c.idx_k_raw + int64_t{g} * kernels::kIndexDim, L.idx_q_norm,
                                    idx_q, st.idx_ring[l], pos, cfg.n_rot, cfg.rope_base, cfg.eps, n, stream, mrope);
                                kernels::index_pool(st.idx_ring[l], L.idx_k_norm, st.idx_pool[l], pos, cfg.n_rot,
                                                    cfg.rope_base, cfg.eps, n, stream, mrope);
                            }
                            kernels::index_score(idx_q, st.idx_pool[l], c.idx_scores, pos,
                                                 context / kernels::kIndexPool, n, stream);
                            kernels::index_select(c.idx_scores, c.cells, pos, context / kernels::kIndexPool, n, stream);
                            each_column(  // the scores of a column that drops blocks (tests/model/parity.py --gaps)
                                n,
                                [&] {
                                    const int blocks = (hb.pos[col_] + 1) / kernels::kIndexPool;
                                    if (blocks > kernels::kIndexTopBlocks)
                                        dump("index_scores", layer_,
                                             c.idx_scores + int64_t{col_ - g} * (context / kernels::kIndexPool),
                                             blocks);
                                },
                                g);
                            kernels::attention_decode_cells(
                                q, q + D, 2 * D, st.k_cache[l], st.v_cache[l], c.attn + g * (QS / 2), c.attn_scratch,
                                pos, H, HKV, scale, c.cells, n, stream, st.pages, batched ? chunk_pos[g] + n : 0);
                        } else {
                            kernels::attention_decode(q, q + D, 2 * D, st.k_cache[l], st.v_cache[l],
                                                      c.attn + g * (QS / 2), c.attn_scratch, pos, H, HKV, scale,
                                                      context, n, stream);
                        }
                    },
                    batched ? attention_batch(chunk_cap) : kMaxColumns);
            }
        });
        mark(dAttention);
        matvec(L.wo, c.attn, c.out, false, columns);
        mark(dDense);
        each_column(columns, [&] {
            dump("attn", layer_, b.attn, H * D);
            dump("attn_out", layer_, b.out, cfg.n_embd);
        });
    }

    // The MoE block over the window's columns: routers, then each column's experts, then the combine.
    void experts(const Layer& L, int il, int columns) {
        const int E = cfg.n_embd, K = cfg.n_expert_used;
        const Buffers& c = *ops;
        products(c.mixed, {{&L.router, c.router}, {&L.shared_gate_inp, c.shared_gate}}, true, columns);
        each_column(columns, [&] { dump("router", layer_, b.router, cfg.n_expert); });
        kernels::router_top_k(c.router, cfg.n_expert, K, c.ids, c.weights, stream, columns);
        mark(dRouter);
        if (!prefilling && moe_fused(L)) {  // a window: two launches, the shared expert and the combine in them
            const runtime::GateTables gt = store->gate_tables(il);
            const int FF = cfg.n_ff_expert, gate_slots = std::min(columns * K, runtime::kGateSlots);
            runtime::expert_gate(c.ids, K, columns, il, store->map(), cfg.n_expert, gt, store->mailbox(), store->seq(),
                                 store->counters(), store->route_counts(), store->zeros(),
                                 pass_stamp ? pass_stamp_device : c.pos, store->last_use(), stream);
            mark(dGate);
            kernels::moe_gate_up(L.gate_exps.type, gt.table, gt.table + runtime::kGateSlots, gt.columns, gt.rank,
                                 gt.count, gate_slots, K, FF, L.shared_gate.data, L.shared_up.data, cfg.n_ff_shared, E,
                                 c.q8, c.h, c.shared_h, columns, stream);  // b.mixed's Q8
            mark(dGateUp);
            kernels::quantize_q8(c.h, int64_t{columns} * K * FF, c.q8_h, stream);
            mark(dQuantize);
            kernels::moe_down(L.down_exps.type, gt.table + 2 * runtime::kGateSlots, gt.columns, gt.rank, gt.count,
                              gate_slots, K, L.shared_down.type, L.shared_down.data, E, FF, cfg.n_ff_shared, c.q8_h,
                              c.shared_h, c.weights, c.shared_gate, c.out, columns, stream);
            mark(dDown);
            return;
        }
        if (prefilling && kernels::gemm_q8_experts_supports(L.gate_exps.type) &&  // a chunk of any width
            kernels::gemm_q8_experts_supports(L.up_exps.type) && kernels::gemm_q8_experts_supports(L.down_exps.type)) {
            stage(kExperts, [&] { routed_experts(L, il, columns); });
            stage(gShared, [&] {
                shared_expert(L, columns);
                kernels::moe_combine(c.y, c.weights, K, c.shared_y, c.shared_gate, c.out, E, stream, columns);
            });
            return;
        }
        if (prefilling)  // a chunk has no window expert buffers (Buffers::lay_out_chunk)
            throw Error("Prefill has no grouped kernel for layer " + std::to_string(il) + "'s expert formats.");
        // One gate launch places the whole window's experts: each missing one is read once, all of a layer's misses
        // in one request (a chunk: per group of columns, in order).
        const runtime::GateTables gt = store->gate_tables(il);
        const int FF = cfg.n_ff_expert;
        const bool fused_down = moe_fused_down(L, columns);  // the shared expert's down and the combine in it
        stage(kExperts, [&] {
            groups(columns, [&](int g, int n) {
                const int64_t routes = int64_t{g} * K;
                float* h = c.h + routes * FF;
                BlockQ8* q8_h = c.q8_h + routes * FF / 32;
                runtime::expert_gate(c.ids + routes, K, n, il, store->map(), cfg.n_expert, gt, store->mailbox(),
                                     store->seq(), store->counters(), store->route_counts(), store->zeros(),
                                     pass_stamp ? pass_stamp_device : c.pos + g, store->last_use(), stream);
                mark(dGate);
                // Each unique expert's gate, up and down rows are read once for all the columns that chose it.
                kernels::gemv_q8_experts_window(L.gate_exps.type, gt.table, gt.table + runtime::kGateSlots, gt.columns,
                                                gt.rank, gt.count, std::min(n * K, runtime::kGateSlots), K, FF, E,
                                                c.q8 + int64_t{g} * (E / 32), h, n, stream);  // b.mixed's Q8
                mark(dGateUp);
                // h is quantized by its own launch: writing it as Q8 from gate and up measured slower (+5-9 us a routed
                // launch, +0.15-0.3 ms a token against 0.14 ms of quantize_q8; branch m3-gemv-q8-epilogues).
                kernels::quantize_q8(h, int64_t{n} * K * FF, q8_h, stream);
                mark(dQuantize);
                if (fused_down)
                    return;
                // Q2_0's down measured faster per (column, rank) route (105 against 112 us at T = 3); both bitwise
                // equal.
                if (n == 1 || L.down_exps.type == Type::Q2_0)
                    kernels::gemv_q8_experts(L.down_exps.type, gt.down_routes, nullptr, n * K, E, FF, q8_h, FF / 32,
                                             c.y + routes * E, stream);
                else
                    kernels::gemv_q8_experts_down_window(
                        L.down_exps.type, gt.table + 2 * runtime::kGateSlots, gt.columns, gt.rank, gt.count,
                        std::min(n * K, runtime::kGateSlots), K, E, FF, q8_h, c.y + routes * E, n, stream);
                mark(dDown);
            });
        });
        shared_expert(L, columns, !fused_down);
        mark(dShared);
        if (fused_down) {
            kernels::moe_down(L.down_exps.type, gt.table + 2 * runtime::kGateSlots, gt.columns, gt.rank, gt.count,
                              std::min(columns * K, runtime::kGateSlots), K, L.shared_down.type, L.shared_down.data, E,
                              FF, cfg.n_ff_shared, c.q8_h, c.shared_h, c.weights, c.shared_gate, c.out, columns,
                              stream);
            mark(dDown);
            return;
        }
        kernels::moe_combine(c.y, c.weights, K, c.shared_y, c.shared_gate, c.out, E, stream, columns);
        mark(dCombine);
        each_column(columns, [&] {
            dump("experts_h", layer_, b.h, K * cfg.n_ff_expert);
            dump("experts_y", layer_, b.y, K * E);
            dump("shared_y", layer_, b.shared_y, E);
            dump("ffn_out", layer_, b.out, E);
        });
    }

    // True when a window runs the layer's experts as kernels::moe_gate_up and moe_down: their formats and sizes, and
    // every matrix 16-byte aligned (an expert keeps its file offset within a page wherever it is read to, so the
    // tensor's offset decides). Stage dumps take the separate launches, which write y and shared_y.
    bool moe_fused(const Layer& L) const {
        const auto aligned = [](const uint8_t* p) { return reinterpret_cast<uintptr_t>(p) % 16 == 0; };
        const auto expert = [](const ExpertTensor& t) { return t.file_offset % 16 == 0 && t.slice_bytes % 16 == 0; };
        return !dumping && L.gate_exps.type == L.up_exps.type && L.shared_gate.type == L.shared_up.type &&
               expert(L.gate_exps) && expert(L.up_exps) && expert(L.down_exps) && aligned(L.shared_gate.data) &&
               aligned(L.shared_up.data) && aligned(L.shared_down.data) &&
               kernels::moe_fused_supports(L.gate_exps.type, L.down_exps.type, L.shared_gate.type, L.shared_down.type,
                                           cfg.n_embd, cfg.n_ff_expert, cfg.n_ff_shared, cfg.n_expert_used);
    }

    // True when a window runs the layer's routed and shared down projections and the combine as kernels::moe_down
    // after separate gate and up launches (Qwen3.8-Flash-Next: 2,560 x 640 IQ4_NL or Q2_0 experts, IQ4_NL shared), as
    // moe_fused decides for the down matrices. Faster at every width 1-6 (all 48 layers' formats, ms a window: 1
    // column 9.47 -> 8.84, 4 columns 23.4 -> 20.3, 6 columns 32.8 -> 28.6).
    bool moe_fused_down(const Layer& L, int columns) const {
        return !dumping && !prefilling && L.down_exps.file_offset % 16 == 0 && L.down_exps.slice_bytes % 16 == 0 &&
               reinterpret_cast<uintptr_t>(L.shared_down.data) % 16 == 0 &&
               kernels::moe_down_supports(L.down_exps.type, L.shared_down.type, cfg.n_embd, cfg.n_ff_expert,
                                          cfg.n_ff_shared, cfg.n_expert_used, columns);
    }

    // A chunk's routed experts, grouped by expert (kernels/gemm): the routes' buckets; each slot's input; gate and up
    // over each expert's slots, SwiGLU, h quantized and re-laid, down into y in route order, so moe_combine reads y as
    // a window's (each route bitwise the window kernels' product). Non-resident experts are read into the staging
    // buffers kGateSlots at a time: each pass runs gate, up and down for its experts (the first pass also for the
    // resident ones), waiting for the GPU before the next pass's reads reuse the buffers.
    static constexpr int kSwigluColumns = 768;  // chunks from which routed_experts fuses gate, up and h
    void routed_experts(const Layer& L, int il, int columns) {
        const int E = cfg.n_embd, K = cfg.n_expert_used, FF = cfg.n_ff_expert, NE = cfg.n_expert;
        const Buffers& c = *ops;
        const int routes = columns * K;
        const kernels::ExpertBuckets bk = kernels::expert_buckets_at(c.route_buckets, NE, routes);
        kernels::expert_buckets(c.ids, routes, K, NE, bk, il, c.pos, store->route_counts(), store->last_use(), stream);
        TORCH_CUDA_CHECK(cudaMemcpyAsync(layer_counts + int64_t{il} * NE, bk.counts,
                                         sizeof(int32_t) * static_cast<size_t>(NE), cudaMemcpyDeviceToHost, stream));
        layer_grouped[static_cast<size_t>(il)] = 1;
        kernels::Q8Columns xg = kernels::q8_columns_at(c.q8_routes, E / 32, bk.slots + 64);  // gemm.h: 64 more
        xg.columns = bk.slots;
        kernels::q8_gather_columns(c.q8, E / 32, bk, K, xg, stream);  // b.mixed's Q8, from hc_collapse
        kernels::Q8Columns hc = kernels::q8_columns_at(c.q8_h_routes, FF / 32, bk.slots + 64);
        hc.columns = bk.slots;
        // The layer's passes: (ticket, -1 or kResidentPass, experts read for it). Reading ahead, the resident experts
        // run as their own pass after the passes the read-ahead's two pools hold, so the reads of the passes after it
        // (into the pools those free) run beside its GPU work; else the first pass also runs them.
        constexpr int kResidentPass = -2;
        std::vector<int32_t> present;
        std::vector<std::pair<int, std::vector<int32_t>>> passes;
        const bool ahead = !chunk_passes.empty();
        if (ahead) {  // read ahead: every resident expert (an unrouted one has an empty bucket) and the planned passes
            for (int e = 0; e < NE; ++e)
                if (store->resident(il, e))
                    present.push_back(e);
            passes = chunk_passes[static_cast<size_t>(il)];
        } else {  // wait for the route counts, then read the misses kGateSlots at a time
            TORCH_CUDA_CHECK(cudaMemcpyAsync(chunk_counts, bk.counts, sizeof(int32_t) * static_cast<size_t>(NE),
                                             cudaMemcpyDeviceToHost, stream));
            TORCH_CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<int32_t> missing;
            for (int e = 0; e < NE; ++e)
                if (chunk_counts[e] > 0)
                    (store->resident(il, e) ? present : missing).push_back(e);
            for (size_t at = 0; at < missing.size(); at += static_cast<size_t>(runtime::kGateSlots))
                passes.emplace_back(
                    -1, std::vector<int32_t>(
                            missing.begin() + static_cast<std::ptrdiff_t>(at),
                            missing.begin() + static_cast<std::ptrdiff_t>(std::min(
                                                  missing.size(), at + static_cast<size_t>(runtime::kGateSlots)))));
        }
        size_t resident_pass = 0;
        if (ahead) {
            resident_pass = std::min<size_t>(2, passes.size());
            passes.insert(passes.begin() + static_cast<std::ptrdiff_t>(resident_pass),
                          {kResidentPass, std::vector<int32_t>{}});
        } else if (passes.empty()) {
            passes.emplace_back(-1, std::vector<int32_t>{});
        }
        for (size_t p = 0; p < passes.size(); ++p) {
            const auto& [ticket, staged_ids] = passes[p];
            const std::vector<const uint8_t*> staged = ticket >= 0 ? prefill_reads->wait(ticket)
                                                       : ticket == kResidentPass
                                                           ? std::vector<const uint8_t*>{}
                                                           : store->stage_for_prefill(il, staged_ids);
            prefill_reads_n += staged_ids.size();
            const int slot = table_next++ % kTableRing;  // the ring entry's last copies have run
            TORCH_CUDA_CHECK(cudaEventSynchronize(table_copied[static_cast<size_t>(slot)]));
            const uint8_t** table = chunk_tables[slot];
            int32_t* list = chunk_lists[slot];
            std::vector<int32_t> pass = p == resident_pass ? present : std::vector<int32_t>{};
            for (int e : pass) {
                const std::array<const uint8_t*, 3> m = store->resident_matrices(il, e);
                for (int kind = 0; kind < 3; ++kind)
                    table[kind * NE + e] = m[static_cast<size_t>(kind)];
            }
            for (size_t i = 0; i < staged_ids.size(); ++i) {
                const int e = staged_ids[i];
                pass.push_back(e);
                for (int kind = 0; kind < 3; ++kind)
                    table[kind * NE + e] = staged[3 * i + static_cast<size_t>(kind)];
            }
            std::sort(pass.begin(), pass.end());
            std::copy(pass.begin(), pass.end(), list);
            list[NE] = static_cast<int32_t>(pass.size());
            TORCH_CUDA_CHECK(cudaMemcpyAsync(c.expert_table, table, sizeof(void*) * 3 * static_cast<size_t>(NE),
                                             cudaMemcpyHostToDevice, stream));
            TORCH_CUDA_CHECK(
                cudaMemcpyAsync(bk.list, list, sizeof(int32_t) * pass.size(), cudaMemcpyHostToDevice, stream));
            TORCH_CUDA_CHECK(cudaMemcpyAsync(bk.n_list, list + NE, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            TORCH_CUDA_CHECK(cudaEventRecord(table_copied[static_cast<size_t>(slot)], stream));
            const int active = ahead ? 0 : static_cast<int>(pass.size());
            // Short chunks run gate, up and h as three launches: the fused kernel decodes each row block once for
            // all its slots, which pays only when the buckets are large (one layer, Orin, 2026-12-28: 512 columns
            // 7.45 ms fused against 7.33, 768 columns 8.10 against 8.28, 4,096 columns 16.8 against 22.8).
            stage(gGateUp, [&] {
                if (L.gate_exps.type != L.up_exps.type || columns < kSwigluColumns ||
                    !kernels::expert_swiglu_columns(L.gate_exps.type, c.expert_table, c.expert_table + NE, bk, FF, E,
                                                    xg, hc, stream)) {
                    kernels::gemm_q8_experts(L.gate_exps.type, c.expert_table, bk, NE, FF, E, xg, nullptr,
                                             c.gate_routes, stream, active);
                    kernels::gemm_q8_experts(L.up_exps.type, c.expert_table + NE, bk, NE, FF, E, xg, nullptr,
                                             c.up_routes, stream, active);
                    kernels::expert_h_columns(c.gate_routes, c.up_routes, bk, NE, hc, stream);  // the pass's slots only
                }
            });
            stage(gDown, [&] {
                kernels::gemm_q8_experts(L.down_exps.type, c.expert_table + 2 * NE, bk, NE, E, FF, hc, bk.slot_route,
                                         c.y, stream, active);
            });
            if (ticket >= 0)
                prefill_reads->release(ticket, stream);  // its bytes are free once these kernels have run
            else if (ticket != kResidentPass)
                TORCH_CUDA_CHECK(cudaStreamSynchronize(stream));  // the store's staging is reused by the next pass
        }
    }

    // The shared expert of the window's columns: gate and up with their SwiGLU in one launch, then down (with `down`
    // false only c.shared_h, for moe_down).
    void shared_expert(const Layer& L, int columns, bool down = true) {
        const int E = cfg.n_embd;
        const Buffers& c = *ops;
        const Matrix &sg = L.shared_gate, &su = L.shared_up;
        const int64_t SH = cfg.n_ff_shared;
        if (prefilling && columns > kMaxColumns && kernels::gemm_q8_supports(sg.type) &&
            kernels::gemm_q8_supports(su.type) && kernels::gemm_q8_fits(E)) {  // a chunk: tensor cores, SwiGLU at once
            stage(kDense, [&] {
                const kernels::Q8Columns xc = kernels::q8_columns_at(c.q8_columns, E / 32, columns);
                kernels::q8_to_columns(c.q8, xc, stream);  // b.mixed's Q8
                kernels::gemm_q8(sg.type, sg.data, sg.rows, E, xc, c.shared_g, stream);
                kernels::gemm_q8(su.type, su.data, su.rows, E, xc, c.shared_u, stream);
            });
            kernels::swiglu(c.shared_g, c.shared_u, c.shared_h, static_cast<int>(SH * columns), stream);
        } else if (kernels::gemv_q8_groups(sg.type) && kernels::gemv_q8_groups(su.type) && sg.rows == su.rows) {
            stage(kDense, [&] {
                groups(columns, [&](int g, int n) {
                    const kernels::Q8Part parts[2] = {{sg.type, sg.data, sg.rows, c.shared_h + g * SH},
                                                      {su.type, su.data, su.rows, nullptr}};
                    kernels::gemv_q8_group(parts, 2, E, c.q8 + int64_t{g} * (E / 32), true, stream, n);  // b.mixed's Q8
                });
            });
        } else {  // any other formats (Qwen4's UD-Q8_K_XL: BF16, which the BF16 kernels take in one launch)
            products(c.mixed, {{&sg, c.shared_g}, {&su, c.shared_u}}, true, columns);  // b.mixed's Q8 is written
            for (int t = 0; t < columns; ++t)
                kernels::swiglu(c.shared_g + t * SH, c.shared_u + t * SH, c.shared_h + t * SH, cfg.n_ff_shared, stream);
        }
        if (down)
            matvec(L.shared_down, c.shared_h, c.shared_y, false, columns);
    }

    // Muse Glimmer (Config::dense(), docs/glimmer.md) over the columns of *ops: the embedding's RMS norm starts the
    // residual; each block is attention and a SwiGLU FFN, each between two RMS norms, the norm after a block, its
    // residual add and the next norm in one launch (add_rms_norm). Leaves each column's output norm in mixed.
    // Options::taps: columns tap_first .. columns - 1 of the residual entering layer il, when il is a tap layer, into
    // tap rows 0 .. columns - tap_first - 1 (Model::taps).
    void copy_taps(int il, int columns) {
        const auto it = std::find(tap_layers.begin(), tap_layers.end(), il);
        if (it == tap_layers.end() || columns <= tap_first)
            return;
        const size_t E = static_cast<size_t>(cfg.n_embd), T = tap_layers.size();
        const size_t k = static_cast<size_t>(it - tap_layers.begin());
        TORCH_CUDA_CHECK(cudaMemcpy2DAsync(
            tap_rows + k * E, sizeof(float) * T * E, ops->res + static_cast<size_t>(tap_first) * E, sizeof(float) * E,
            sizeof(float) * E, static_cast<size_t>(columns - tap_first), cudaMemcpyDeviceToDevice, stream));
    }

    void dense_layers(int columns) {
        const int E = cfg.n_embd;
        const Buffers& c = *ops;
        layer_ = -1;
        kernels::rms_norm(c.embd, E, nullptr, 0, nullptr, 0, c.res, E, E, columns, cfg.eps, stream);
        kernels::rms_norm(c.res, E, weights->layers[0].attn_norm, 0, nullptr, 0, c.mixed, E, E, columns, cfg.eps,
                          stream);
        mark(dMixers);
        for (int il = 0; il < cfg.n_layer; ++il) {
            const Layer& L = weights->layers[static_cast<size_t>(il)];
            layer_ = il;
            copy_taps(il, columns);
            dense_attention(L, il, columns);
            kernels::add_rms_norm(c.res, c.out, L.post_attn_norm, cfg.post_eps, L.ffn_norm, cfg.eps, c.mixed, E,
                                  columns, stream);
            mark(dMixers);
            dense_ffn(L, columns);
            const float* next =
                il + 1 < cfg.n_layer ? weights->layers[static_cast<size_t>(il) + 1].attn_norm : weights->output_norm;
            kernels::add_rms_norm(c.res, c.out, L.post_ffn_norm, cfg.post_eps, next, cfg.eps, c.mixed, E, columns,
                                  stream);
            mark(dMixers);
            each_column(columns, [&] { dump("residual", layer_, b.res, E); });
        }
        layer_ = -1;
    }

    // q, k, v and the gate from mixed; the QK norms, and on sliding blocks the rotation; each sequence's K/V rows; the
    // gated attention over the block's window or the whole context; Wo into out.
    void dense_attention(const Layer& L, int il, int columns) {
        const int D = cfg.head_dim, H = cfg.n_head, HKV = cfg.n_head_kv;
        const int64_t HD = int64_t{H} * D, KV = int64_t{HKV} * D;
        const size_t l = static_cast<size_t>(il);
        const Buffers& c = *ops;
        float* gate = c.q + columns * HD;  // q's buffer holds every column's q, then every column's gate
        products(c.mixed, {{&L.wq, c.q}, {&L.wk, c.k}, {&L.wv, c.v}, {&L.wg, gate}}, false, columns);
        mark(dDense);
        const int window = L.sliding ? cfg.sliding_window : 0;
        // a Q8_0-tiled output product reads the attention output as Q8 columns, which the attention writes too
        const kernels::Q8Columns o8 = L.wo.tiles && L.wo.type == Type::Q8_0
                                          ? kernels::q8_columns_at(c.q8_columns, static_cast<int>(HD / 32), columns)
                                          : kernels::Q8Columns{};
        stage(kAttention, [&] {
            for (const Segment& seg : segs) {  // each sequence's caches (a chunk is one segment from column 0)
                const State& st = seg.slot->st;
                const int f = seg.first;
                kernels::qk_norm_rope_store_128(c.q + f * HD, L.q_norm, c.k + f * KV, L.k_norm, c.v + f * KV,
                                                st.k_cache[l], st.v_cache[l], H, HKV, L.sliding, c.pos + f,
                                                cfg.rope_base, cfg.eps, seg.width, stream, st.pages);
                if (seg.width >= kernels::kChunkAttentionColumns) {  // a prompt chunk: one launch, the windows' bits
                    kernels::chunk_attention(c.q + f * HD, gate + f * HD, st.k_cache[l], st.v_cache[l], st.pages,
                                             c.pos + f, seg.width, window, c.attn + f * HD,
                                             o8.q ? column_slice(o8, f, seg.width) : o8, stream);
                    continue;
                }
                groups(
                    seg.width,
                    [&](int at, int n) {  // each group a chain (column t sees the group's columns up to t), or a tree
                        const int g = f + at;
                        kernels::window_attention(c.q + g * HD, gate + g * HD, st.k_cache[l], st.v_cache[l], st.pages,
                                                  c.pos + g, tree_chunk ? chain + kernels::kWindowMaxColumns : chain, n,
                                                  window, context, c.attn_scratch, c.attn + g * HD,
                                                  o8.q ? column_slice(o8, g, n) : o8, stream);
                    },
                    kernels::kWindowMaxColumns);
            }
        });
        mark(dAttention);
        each_column(columns, [&] { dump("attn", layer_, b.attn, static_cast<int>(HD)); });
        products(c.attn, {{&L.wo, c.out}}, false, columns, o8);
        mark(dDense);
        each_column(columns, [&] { dump("attn_out", layer_, b.out, cfg.n_embd); });
    }

    // h = silu(W_gate x) * (W_up x) from mixed into shared_h (n_ff wide for a dense model), then W_down h into out.
    void dense_ffn(const Layer& L, int columns) {
        const int E = cfg.n_embd, FF = cfg.n_ff;
        const Buffers& c = *ops;
        const Matrix &gm = L.ffn_gate, &um = L.ffn_up, &dm = L.ffn_down;
        const auto q8_tiles = [](const Matrix& m) { return m.tiles && m.type == Type::Q8_0; };
        // Tiled matrices take h straight as the down product's activations: Q8_0 with SwiGLU and h's quantization in
        // the gate and up products' launch, Q4_K with SwiGLU in h's quantization.
        kernels::Q8Columns h{};
        kernels::Q8Blocks h4{};
        if (q8_tiles(gm) && q8_tiles(um) && q8_tiles(dm)) {
            const kernels::Q8Columns x = q8_columns_of(c.mixed, E, columns, false);
            h = kernels::q8_columns_at(c.q8_columns, FF / 32, columns);
            stage(kDense, [&] {
                if (columns > kernels::kWindowMaxColumns) {  // a chunk: every column in one launch
                    kernels::chunk_swiglu_q8(gm.data, um.data, FF, E, x, h, stream);
                    return;
                }
                groups(
                    columns,
                    [&](int g, int n) {
                        kernels::window_swiglu_q8(gm.data, um.data, FF, E, column_slice(x, g, n), column_slice(h, g, n),
                                                  stream);
                    },
                    kernels::kWindowMaxColumns);
            });
        } else if (gm.tiles || um.tiles || !kernels::gemv_q8_groups(gm.type) || !kernels::gemv_q8_groups(um.type) ||
                   (prefilling && columns > kMaxColumns && kernels::gemm_q8_can_run(gm.type, E, columns) &&
                    kernels::gemm_q8_can_run(um.type, E, columns))) {
            // a chunk on the tensor cores, or formats the grouped launch does not take: the products, then SwiGLU
            products(c.mixed, {{&gm, c.shared_g}, {&um, c.shared_u}}, false, columns);
            if (dm.tiles && dm.type == Type::Q4_K) {
                h4 = kernels::q8_blocks_at(c.q8_columns, FF / 32, columns);
                kernels::quantize_q8_blocks(c.shared_g, c.shared_u, FF, columns, h4, stream);
            } else {
                kernels::swiglu(c.shared_g, c.shared_u, c.shared_h, FF * columns, stream);
            }
        } else {  // SwiGLU in the products' launch
            kernels::quantize_q8(c.mixed, int64_t{E} * columns, c.q8, stream);
            stage(kDense, [&] {
                groups(columns, [&](int g, int n) {
                    const kernels::Q8Part parts[2] = {{gm.type, gm.data, FF, c.shared_h + int64_t{g} * FF},
                                                      {um.type, um.data, FF, nullptr}};
                    kernels::gemv_q8_group(parts, 2, E, c.q8 + int64_t{g} * (E / 32), true, stream, n);
                });
            });
        }
        mark(dGateUp);
        products(c.shared_h, {{&dm, c.out}}, false, columns, h, h4);
        mark(dDown);
        each_column(columns, [&] { dump("ffn_out", layer_, b.out, E); });
    }

    // The head's logits from mixed (the output norm): the product, then the logit scale and softcap.
    void dense_logits(const float* mixed, float* logits, int columns) {
        matvec(weights->output, mixed, logits, false, columns);
        kernels::logit_softcap(logits, int64_t{cfg.n_vocab} * columns, cfg.logit_scale, cfg.softcap, stream);
    }

    void enqueue_dense(int columns) {
        const Buffers& c0 = cols[0];
        tap_first = 0;  // a window copies every column
        const size_t n = static_cast<size_t>(columns);
        mark(dOther);  // the timeline's start
        TORCH_CUDA_CHECK(cudaMemcpyAsync(c0.pos, hb.pos, sizeof(int32_t) * n, cudaMemcpyHostToDevice, stream));
        TORCH_CUDA_CHECK(cudaMemcpyAsync(c0.embd, hb.embd, sizeof(float) * n * static_cast<size_t>(cfg.n_embd),
                                         cudaMemcpyHostToDevice, stream));
        mark(dCopies);
        dense_layers(columns);
        dense_logits(c0.mixed, c0.logits, columns);
        mark(dHead);
        each_column(columns, [&] { dump("logits", layer_, b.logits, cfg.n_vocab); });
        kernels::argmax(c0.logits, cfg.n_vocab, c0.argmax_scratch, c0.argmax, stream, columns);
        copy_results();
        mark(dOther);
    }

    // A dense model's prefill chunk: enqueue_chunk_work's results, from the layers' output norms.
    void enqueue_dense_chunk(Slot& s, int n, std::span<kernels::ArgmaxResult> scores) {
        const size_t N = static_cast<size_t>(n), V = static_cast<size_t>(cfg.n_vocab);
        // taps from tap_from on, the chunk's last kTapRows at most
        tap_first = std::min(n, std::max({0, tap_from - chunk_pos[0], n - kTapRows}));
        tap_pos0 = chunk_pos[0] + tap_first, tap_count = tap_layers.empty() ? 0 : n - tap_first;
        TORCH_CUDA_CHECK(cudaMemcpyAsync(chunk.pos, chunk_pos, sizeof(int32_t) * N, cudaMemcpyHostToDevice, stream));
        TORCH_CUDA_CHECK(cudaMemcpyAsync(chunk.embd, chunk_embd, sizeof(float) * N * static_cast<size_t>(cfg.n_embd),
                                         cudaMemcpyHostToDevice, stream));
        dense_layers(n);
        if (!scores.empty()) {  // every column's scores, in the region the layers are done with (as Qwen's chunks)
            float* logits = chunk.xn;
            auto* scratch = reinterpret_cast<kernels::ArgmaxResult*>(logits + N * V);
            auto* best = scratch + N * kernels::kArgmaxBlocks;
            dense_logits(chunk.mixed, logits, n);
            kernels::argmax(logits, cfg.n_vocab, scratch, best, stream, n);
            TORCH_CUDA_CHECK(cudaMemcpyAsync(scores.data(), best, scores.size_bytes(), cudaMemcpyDeviceToHost, stream));
            TORCH_CUDA_CHECK(cudaMemcpyAsync(s.argmax, best + n - 1, sizeof(*best), cudaMemcpyDeviceToHost, stream));
            TORCH_CUDA_CHECK(cudaMemcpyAsync(chunk_last.logits, logits + (N - 1) * V, sizeof(float) * V,
                                             cudaMemcpyDeviceToDevice, stream));
            return;
        }
        ops = &chunk_last, b = chunk_last;  // only the last column feeds the head
        dense_logits(chunk_last.mixed, chunk_last.logits, 1);
        kernels::argmax(chunk_last.logits, cfg.n_vocab, chunk_last.argmax_scratch, chunk_last.argmax, stream, 1);
        TORCH_CUDA_CHECK(cudaMemcpyAsync(s.argmax, chunk_last.argmax, sizeof(kernels::ArgmaxResult),
                                         cudaMemcpyDeviceToHost, stream));
        if (want_logits)
            TORCH_CUDA_CHECK(
                cudaMemcpyAsync(s.logits, chunk_last.logits, sizeof(float) * V, cudaMemcpyDeviceToHost, stream));
    }

    // Runs `f` once per window column with `b` pointing at that column's buffers, columns in order. Each op of the
    // forward runs over all columns before the next op starts (op-major), so a multi-column kernel can replace the
    // loop with one launch; ops on sequence state (attention, DeltaNet, the PLE ring) see the columns in order.
    template <class F>
    void each_column(int columns, F&& f, int first = 0) {
        if (prefilling)
            return;  // stage dumps are per window column
        for (int t = first; t < first + columns; ++t) {
            b = cols[static_cast<size_t>(t)];
            col_ = t;
            f();
        }
        b = cols[0];
        col_ = 0;
    }

    // The current column's Q8 buffer for input vector x (see Buffers::q8).
    BlockQ8* q8_of(const float* x) const {
        if (x == b.mixed)
            return b.q8;
        if (x == b.o || x == b.attn)
            return b.q8_x;
        if (x == b.shared_h)
            return b.q8_sh;
        return b.q8_wide;
    }

    // Everything the GPU does for a window of `columns` tokens, on `stream`: run directly, or recorded once per width
    // into that width's graph.
    // part 0 stops before the first PLE block and part 1 starts there (run() reads the PLE rows between the two);
    // -1 is the whole window.
    void enqueue(int columns, int part = -1) {
        if (cfg.dense())
            return enqueue_dense(columns);
        const int E = cfg.n_embd;
        const Buffers& c0 = cols[0];
        const size_t n = static_cast<size_t>(columns);
        const auto copy_ple = [&] {
            TORCH_CUDA_CHECK(cudaMemcpyAsync(c0.ple_embd, hb.ple, sizeof(float) * n * static_cast<size_t>(E),
                                             cudaMemcpyHostToDevice, stream));
        };
        if (part != 1) {
            mark(dOther);  // the timeline's start
            TORCH_CUDA_CHECK(cudaMemcpyAsync(c0.pos, hb.pos, sizeof(int32_t) * n, cudaMemcpyHostToDevice, stream));
            TORCH_CUDA_CHECK(cudaMemcpyAsync(c0.embd, hb.embd, sizeof(float) * n * static_cast<size_t>(E),
                                             cudaMemcpyHostToDevice, stream));
            if (part == -1)
                copy_ple();
            mark(dCopies);

            layer_ = -1;
            kernels::hc_broadcast(c0.embd, c0.res, E, cfg.hc, stream, columns);
            each_column(columns, [&] {
                dump("embd", layer_, b.embd, E);
                dump("ple_rows", layer_, b.ple_embd, E);
            });
        }
        // A block's output is added to the residual in the next mixer's norm launch (hc_combine_norm), except before a
        // PLE block, which reads the residual first, and when dumping stages, which shows the residual per layer.
        bool pending = false;  // b.out and b.inject still to be added to b.res
        const auto settle = [&] {
            if (pending)
                kernels::hc_combine(c0.res, c0.out, c0.inject, E, cfg.hc, stream, columns);
            pending = false;
        };
        for (int il = part == 1 ? first_ple() : 0; il < cfg.n_layer; ++il) {
            const Layer& L = weights->layers[static_cast<size_t>(il)];
            layer_ = il;
            if (L.ple) {
                settle();
                if (part == 0)
                    return;
                if (part == 1 && il == first_ple()) {
                    copy_ple();
                    mark(dCopies);
                }
                ple_block(L, columns);
                mark(dPle);
            }
            const bool combine = pending;
            hc_mix(L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up, &L.hc_attn_inject, combine, columns);
            mark(dMixers);
            if (L.recurrent)
                deltanet(L, il, columns);
            else
                attention(L, il, columns);
            hc_mix(L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_up, &L.hc_ffn_inject, true, columns);
            mark(dMixers);
            experts(L, il, columns);
            pending = true;
            if (dumping) {
                settle();
                each_column(columns, [&] { dump("residual", layer_, b.res, cfg.hc * E); });
            }
        }
        layer_ = -1;
        // The head's mixer is the output norm: there is no separate one.
        const bool combine = pending;
        hc_mix(weights->head_hc_norm, weights->head_hc_down, weights->head_hc_up, nullptr, combine, columns);
        mark(dMixers);
        if (output_index) {
            kernels::bounded_argmax(output_index, weights->output.type, weights->output.data, c0.q8, c0.logits,
                                    c0.argmax_scratch, c0.argmax, columns, stream);
            mark(dHead);
        } else {
            matvec(weights->output, c0.mixed, c0.logits, true, columns);
            mark(dHead);
            each_column(columns, [&] { dump("logits", layer_, b.logits, cfg.n_vocab); });
            kernels::argmax(c0.logits, cfg.n_vocab, c0.argmax_scratch, c0.argmax, stream, columns);
        }
        copy_results();
        mark(dOther);
    }

    // Each sequence's results of the window: its columns' argmax, logits (Options::logits) and residuals.
    void copy_results() {
        const size_t V = static_cast<size_t>(cfg.n_vocab);
        const size_t HCD = static_cast<size_t>(cfg.hc) * static_cast<size_t>(cfg.n_embd);
        for (const Segment& g : segs) {
            const Buffers& at = cols[static_cast<size_t>(g.first)];
            const size_t w = static_cast<size_t>(g.width);
            TORCH_CUDA_CHECK(cudaMemcpyAsync(g.slot->argmax, at.argmax, sizeof(kernels::ArgmaxResult) * w,
                                             cudaMemcpyDeviceToHost, stream));
            if (want_logits)
                TORCH_CUDA_CHECK(
                    cudaMemcpyAsync(g.slot->logits, at.logits, sizeof(float) * w * V, cudaMemcpyDeviceToHost, stream));
            if (g.slot->residual != at.res)
                TORCH_CUDA_CHECK(cudaMemcpyAsync(g.slot->residual, at.res, sizeof(float) * w * HCD,
                                                 cudaMemcpyDeviceToDevice, stream));
        }
    }

    // Draws columns first .. first + n - 1 of the last window (sample_columns), the later columns conditional on the
    // window's inputs after column `first` as drafts, then keeps the longest prefix of those drafts equal to the drawn
    // tokens and the first drawn token that differs (accept_drafts). The inputs, position and tokens go through the
    // mapped memory after the history counts; the scratch is the windows' (the draws run after the window).
    std::vector<int32_t> sample(Slot& s, kernels::SamplingParams params, int first, int n) {
        if (s.last_logits == nullptr || first < 0 || n < 1 || first + n > s.window)
            throw Error("Sample columns of the last window, before accept().");
        int32_t* in = s.sampling_host + cfg.n_vocab;  // drafts [kMaxColumns], position, sampled, accepted + tokens
        int32_t *drafts = in, *position = in + kMaxColumns, *sampled = position + 1, *accepted = sampled + kMaxColumns;
        const size_t off = static_cast<size_t>(cfg.n_vocab);
        for (int j = 0; j + 1 < n; ++j)
            drafts[j] = s.history[s.window_start + static_cast<size_t>(first + 1 + j)];
        *position = static_cast<int32_t>(s.first_draw) + first;
        const bool penalties =
            params.repetition_penalty != 1.0f || params.presence_penalty != 0.0f || params.frequency_penalty != 0.0f;
        int32_t* dev = s.sampling_device + off;  // the same ints at their device address
        // Only a verification window uses the index. A prefill chunk leaves full logits.
        if (output_index && s.last_logits == cols[0].logits)
            kernels::output_logits(output_index, weights->output.type, weights->output.data,
                                   cols[0].logits + int64_t{first} * cfg.n_vocab, first, n, stream);
        kernels::sample_columns(s.last_logits + static_cast<int64_t>(first) * cfg.n_vocab, cfg.n_vocab, n,
                                penalties ? s.sampling_device : nullptr, n > 1 ? dev : nullptr, params,
                                dev + kMaxColumns, cols[0].sample_scratch, dev + kMaxColumns + 1, stream);
        if (n > 1)
            kernels::accept_drafts(dev + kMaxColumns + 1, dev, n, dev + 2 * kMaxColumns + 1, dev + 2 * kMaxColumns + 2,
                                   stream);
        TORCH_CUDA_CHECK(cudaStreamSynchronize(stream));
        TORCH_CUDA_CHECK(cudaGetLastError());
        if (n == 1)
            return {sampled[0]};
        return std::vector<int32_t>(accepted + 1, accepted + 1 + *accepted);
    }

    // Model::constrain: column `column` of the last window keeps only the allowed tokens' logits, and its argmax is
    // taken again over them. The mask, the argmax's scratch and its result are the slot's mapped memory.
    void constrain(Slot& s, int column) {
        if (s.last_logits == nullptr || s.allowed == nullptr || column < 0 || column >= s.window)
            throw Error("Constrain a column of the last window, after allowed() and before accept().");
        if (output_index && s.last_logits == cols[0].logits)
            throw Error("A constrained request needs every logit; this model holds the greedy output index.");
        const size_t words = (static_cast<size_t>(cfg.n_vocab) + 31) / 32;
        auto* scratch = reinterpret_cast<kernels::ArgmaxResult*>(s.allowed_device + words);
        float* x = s.last_logits + static_cast<int64_t>(column) * cfg.n_vocab;
        kernels::disallow(x, cfg.n_vocab, s.allowed_device, stream);
        kernels::argmax(x, cfg.n_vocab, scratch, scratch + kernels::kArgmaxBlocks, stream);
        TORCH_CUDA_CHECK(cudaStreamSynchronize(stream));
        TORCH_CUDA_CHECK(cudaGetLastError());
        const kernels::ArgmaxResult best =
            reinterpret_cast<kernels::ArgmaxResult*>(s.allowed + words)[kernels::kArgmaxBlocks];
        if (best.value == -INFINITY)
            throw Error("The request allowed no token for its next one.");
        s.argmax[column] = best;
    }

    // Model::bias: the values added to column `column`'s logits, and its argmax taken again over them.
    void bias(Slot& s, int column, std::span<const int32_t> ids, std::span<const float> values) {
        if (s.last_logits == nullptr || column < 0 || column >= s.window || ids.size() != values.size())
            throw Error("Bias a column of the last window, before accept().");
        if (output_index && s.last_logits == cols[0].logits)
            throw Error("A logit bias needs every logit; this model holds the greedy output index.");
        const size_t n = ids.size();
        const auto scratch_at = [](size_t capacity) { return (capacity * 8 + 15) / 16 * 16; };
        if (n > s.bias_capacity || !s.bias) {
            if (s.bias)
                TORCH_CUDA_CHECK(cudaFreeHost(s.bias));
            s.bias = nullptr, s.bias_capacity = 0;
            const size_t capacity = std::max<size_t>(n, 256);
            void* h = nullptr;
            TORCH_CUDA_CHECK(
                cudaHostAlloc(&h, scratch_at(capacity) + (kernels::kArgmaxBlocks + 1) * sizeof(kernels::ArgmaxResult),
                              cudaHostAllocMapped));
            s.bias = static_cast<uint8_t*>(h), s.bias_capacity = capacity;
            TORCH_CUDA_CHECK(cudaHostGetDevicePointer(&h, s.bias, 0));
            s.bias_device = static_cast<uint8_t*>(h);
        }
        auto* id_host = reinterpret_cast<int32_t*>(s.bias);
        auto* value_host = reinterpret_cast<float*>(s.bias + s.bias_capacity * 4);
        std::copy(ids.begin(), ids.end(), id_host);
        std::copy(values.begin(), values.end(), value_host);
        auto* scratch = reinterpret_cast<kernels::ArgmaxResult*>(s.bias_device + scratch_at(s.bias_capacity));
        float* x = s.last_logits + static_cast<int64_t>(column) * cfg.n_vocab;
        kernels::add_bias(x, reinterpret_cast<const int32_t*>(s.bias_device),
                          reinterpret_cast<const float*>(s.bias_device + s.bias_capacity * 4), static_cast<int>(n),
                          stream);
        kernels::argmax(x, cfg.n_vocab, scratch, scratch + kernels::kArgmaxBlocks, stream);
        TORCH_CUDA_CHECK(cudaStreamSynchronize(stream));
        TORCH_CUDA_CHECK(cudaGetLastError());
        s.argmax[column] =
            reinterpret_cast<kernels::ArgmaxResult*>(s.bias + scratch_at(s.bias_capacity))[kernels::kArgmaxBlocks];
    }

    // Model::logprobs and keep_logits: read the last window's logits (or the kept row) on the GPU, into mapped memory.
    std::span<const kernels::LogprobResult> logprobs(Slot& s, int first, int n, std::span<const int32_t> tokens,
                                                     int top, bool from_kept) {
        if (n < 1 || n > kMaxColumns || tokens.size() != static_cast<size_t>(n) ||
            (from_kept ? !s.kept_row || first != 0 || n != 1
                       : s.last_logits == nullptr || first < 0 || first + n > s.window))
            throw Error("Take log-probabilities of columns of the last window, before accept().");
        if (!from_kept && output_index && s.last_logits == cols[0].logits)
            throw Error("Log-probabilities need every logit; this model holds the greedy output index.");
        lp_room(s);
        std::copy(tokens.begin(), tokens.end(), reinterpret_cast<int32_t*>(s.lp + s.lp_capacity));
        enqueue_logprobs(s, from_kept ? s.kept_row : s.last_logits + int64_t{first} * cfg.n_vocab, n, top, 0);
        TORCH_CUDA_CHECK(cudaStreamSynchronize(stream));
        TORCH_CUDA_CHECK(cudaGetLastError());
        return {s.lp, static_cast<size_t>(n)};
    }

    // The slot's mapped log-probability results: for a window's columns or a checked chunk's.
    void lp_room(Slot& s) {
        if (s.lp)
            return;
        const int capacity = std::max(kMaxColumns, copy_window_limit());
        void* h = nullptr;
        TORCH_CUDA_CHECK(
            cudaHostAlloc(&h, static_cast<size_t>(capacity) * (sizeof(kernels::LogprobResult) + sizeof(int32_t)),
                          cudaHostAllocMapped));
        s.lp = static_cast<kernels::LogprobResult*>(h);
        TORCH_CUDA_CHECK(cudaHostGetDevicePointer(&h, s.lp, 0));
        s.lp_device = static_cast<kernels::LogprobResult*>(h);
        s.lp_capacity = capacity;
    }

    // kernels::logprobs of n columns of logits from x into results at .. at + n - 1, of the tokens there.
    void enqueue_logprobs(Slot& s, const float* x, int n, int top, int at) {
        const int used = cfg.n_vocab_used > 0 ? cfg.n_vocab_used : cfg.n_vocab;
        kernels::logprobs(x, used, cfg.n_vocab, n, reinterpret_cast<const int32_t*>(s.lp_device + s.lp_capacity) + at,
                          top, s.lp_device + at, stream);
    }

    void keep_row(Slot& s, const float* x) {
        const size_t bytes = sizeof(float) * static_cast<size_t>(cfg.n_vocab);
        if (!s.kept_row)
            TORCH_CUDA_CHECK(cudaMalloc(&s.kept_row, bytes));
        TORCH_CUDA_CHECK(cudaMemcpyAsync(s.kept_row, x, bytes, cudaMemcpyDeviceToDevice, stream));
    }

    void keep_logits(Slot& s, int column) {
        if (s.last_logits == nullptr || column < 0 || column >= s.window)
            throw Error("Keep a column of the last window, before accept().");
        if (output_index && s.last_logits == cols[0].logits)
            throw Error("Log-probabilities need every logit; this model holds the greedy output index.");
        keep_row(s, s.last_logits + int64_t{column} * cfg.n_vocab);
        TORCH_CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    // What f enqueues on the stream, recorded as a graph (nothing is kept when f throws; the stream stays usable).
    template <class F>
    cudaGraphExec_t capture(F&& f) {
        cudaGraph_t g = nullptr;
        TORCH_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        try {
            f();
        } catch (...) {
            cudaStreamEndCapture(stream, &g);
            if (g)
                cudaGraphDestroy(g);
            throw;
        }
        TORCH_CUDA_CHECK(cudaStreamEndCapture(stream, &g));
        cudaGraphExec_t exec = nullptr;
        const cudaError_t made = cudaGraphInstantiate(&exec, g, 0);
        cudaGraphDestroy(g);
        TORCH_CUDA_CHECK(made);
        return exec;
    }

    // Settles a slot's last window, keeping its first n tokens: the convolution histories and the PLE ring take the
    // kept columns, and when n is short of the window the DeltaNet state is recomputed from the state before the window
    // over the kept columns in the same arithmetic order, so the state is bitwise identical. The KV rows of the
    // dropped columns stay; they are rewritten before they are read.
    // One graph per slot, first column, DeltaNet state parity, kept columns and whether the state is replayed (n short
    // of the window). Outside the Qwen4 path the graph avoids dozens of host launches per update.
    std::map<uint64_t, cudaGraphExec_t> commit_graphs;

    // The first layer with a PLE block (n_layer when none).
    int first_ple() const {
        int il = 0;
        while (il < cfg.n_layer && !weights->layers[static_cast<size_t>(il)].ple)
            ++il;
        return il;
    }

    // Whether a window of `width` columns leaves its DeltaNet state for commit() to replay from the kept columns
    // (beside the drafting, on `side`), instead of writing it (60 MB on Qwen4) before the drafting can start.
    bool unwritten(int width) const { return !prefilling && width > 1; }

    void enqueue_commit(const Slot& s, int n) {
        const int DS = cfg.ssm_head_dim, QK = cfg.ssm_k_heads * DS, HV = cfg.ssm_v_heads, CC = cfg.conv_channels();
        const bool replay = n < s.window || unwritten(s.window);
        const Buffers& c = cols[0];
        const int64_t f = s.first;  // the window inputs of the slot's columns
        if (cfg.n_layer == 40 && cfg.full_attention_interval == 4 && DS == 128 && cfg.ssm_k_heads == 16 && HV == 32 &&
            n >= 1 && n <= 8) {
            kernels::Qwen4Commit updates{};
            int index = 0;
            for (int il = 0; il < cfg.n_layer; ++il) {
                if (!cfg.recurrent(il))
                    continue;
                const size_t l = static_cast<size_t>(il);
                const Layer& L = weights->layers[l];
                const float* conv = c.win_conv[l] + f * CC;
                updates.layers[index++] = {
                    s.state_in(l), conv + QK, conv + 2 * QK,  c.win_alpha[l] + f * HV, c.win_beta[l] + f * HV,
                    L.dt_bias,     L.a,       s.state_out(l), c.win_qkv[l] + f * CC,   s.st.conv_state[l]};
            }
            kernels::qwen4_commit(updates, n, replay, stream);
        } else {
            for (int il = 0; il < cfg.n_layer; ++il) {
                const size_t l = static_cast<size_t>(il);
                if (!cfg.recurrent(il))
                    continue;
                const float* conv = c.win_conv[l] + f * CC;
                if (replay) {
                    const Layer& L = weights->layers[l];
                    kernels::gdn_window(s.state_in(l), s.state_out(l), conv, conv + QK, conv + 2 * QK, CC,
                                        c.win_alpha[l] + f * HV, c.win_beta[l] + f * HV, L.dt_bias, L.a, nullptr, c.o,
                                        cfg.ssm_k_heads, HV, 1.0f / std::sqrt(static_cast<float>(DS)), n, stream);
                }
                kernels::conv_commit(s.st.conv_state[l], c.win_qkv[l] + f * CC, CC, n, stream);
            }
        }
        const int HCD = cfg.hc * cfg.n_embd;
        kernels::ple_commit(s.st.ple_history, c.ple_x + f * HCD, HCD, c.pos + f, n, stream);
    }

    void commit(Slot& s, int n) {
        if (cfg.dense()) {
            // nothing to settle: a dense model's K/V rows are indexed by position
        } else if (eager) {
            enqueue_commit(s, n);
        } else {
            const bool replay = n < s.window || unwritten(s.window);
            const uint64_t key = static_cast<uint64_t>(s.index) | static_cast<uint64_t>(s.first) << 3 |
                                 static_cast<uint64_t>(s.parity) << 6 | static_cast<uint64_t>(n) << 7 |
                                 static_cast<uint64_t>(replay) << 11;
            auto graph = commit_graphs.find(key);
            if (graph == commit_graphs.end())
                graph = commit_graphs.emplace(key, capture([&] { enqueue_commit(s, n); })).first;
            if (replay) {
                TORCH_CUDA_CHECK(cudaEventRecord(window_done, stream));
                TORCH_CUDA_CHECK(cudaStreamWaitEvent(side, window_done, 0));
                TORCH_CUDA_CHECK(cudaGraphLaunch(graph->second, side));
                TORCH_CUDA_CHECK(cudaEventRecord(committed, side));
                replaying = true;
            } else {
                TORCH_CUDA_CHECK(cudaGraphLaunch(graph->second, stream));
            }
        }
        s.parity ^= 1;
        s.history.resize(s.window_start + static_cast<size_t>(n));
        s.window_open = false;
    }

    // A window's graph is one per layout of its segments: each one's slot, width and DeltaNet state parity.
    uint64_t layout_key() const {
        uint64_t key = 0;
        for (size_t i = 0; i < segs.size(); ++i) {
            const Segment& g = segs[i];
            key |= (uint64_t{1} << 7 | static_cast<uint64_t>(g.slot->parity) << 6 |
                    static_cast<uint64_t>(g.width - 1) << 3 | static_cast<uint64_t>(g.slot->index))
                   << (8 * i);
        }
        return key;
    }

    // One sequence's tokens in a window.
    struct Window {
        Slot* slot;
        std::span<const int32_t> tokens;
    };
    std::array<double, 5> hs{};  // measurement: host ms in commit, embedding, before_window, launch, swaps
    int hs_windows = 0;
    void verify(Slot& s, std::span<const int32_t> tokens, std::span<const float> gains = {}) {
        const int columns = static_cast<int>(tokens.size());
        if (columns < 1 || columns > kMaxColumns)
            throw Error("A window holds 1 to " + std::to_string(kMaxColumns) + " tokens, not " +
                        std::to_string(columns) + ".");
        for (const int32_t token : tokens)
            if (token < 0 || token >= cfg.n_vocab)
                throw Error("Token id " + std::to_string(token) + " is outside the vocabulary of " +
                            std::to_string(cfg.n_vocab) + ".");
        full_check(s, tokens.size());
        if (!gains.empty() && gains.size() + 1 != tokens.size())
            throw Error("A window's gains are one per token after the first.");
        std::unique_lock lock(batch);
        release(s);
        s.active = s.waiting = true, s.ran = false;
        s.request = tokens, s.gains = gains, s.ticket = ++tickets;
        while (!s.ran) {
            if (!leading && std::none_of(slots.begin(), slots.end(), [](const auto& o) { return o->holding; })) {
                try {
                    lead(lock);
                } catch (...) {  // nothing ran: this window leaves the queue, another slot may lead
                    s.waiting = false;
                    batch_moved.notify_all();
                    throw;
                }
            } else
                batch_moved.wait(lock);
        }
        if (!s.failure.empty())
            throw Error(s.failure);
    }

    // A slot is done with its last window's columns, and with the prefill chunk's (`batch` held).
    void release(Slot& s) {
        s.holding = false;
        if (chunk_owner == &s)
            chunk_owner = nullptr;
        batch_moved.notify_all();
    }

    // The pass's columns (`batch` held): each waiting slot's first token, first come first, a window without gains or
    // alone whole (it waits for the next pass if it does not fit), then the drafts by marginal acceptance: a draft
    // column goes in while the tokens it is expected to add per millisecond of pass beat the pass's tokens per
    // millisecond so far, by a pass cost line (kPass* below, measured on the Orin with Qwen4-35B-A3B). Which drafts
    // run never changes a request's tokens, only how many a window keeps.
    std::vector<Window> allocate(std::span<Slot* const> queue) const {
        constexpr double kPassMs = 26.0, kPassColumnMs = 6.0, kPassSlotMs = 1.0;
        std::vector<Window> windows;
        int columns = 0;
        for (Slot* o : queue) {
            const size_t want = o->gains.empty() || queue.size() == 1 ? o->request.size() : 1;
            if (columns + static_cast<int>(want) <= kMaxColumns) {
                windows.push_back({o, o->request.first(want)});
                columns += static_cast<int>(want);
            }
        }
        struct Offer {
            float gain;
            size_t window;
        };
        std::vector<Offer> offers;  // per window in draft order, each no more likely than the one before
        for (size_t w = 0; w < windows.size(); ++w) {
            float gain = 1.0f;
            for (size_t j = 0; windows[w].tokens.size() == 1 && j < windows[w].slot->gains.size(); ++j)
                offers.push_back({gain = std::min(gain, windows[w].slot->gains[j]), w});
        }
        std::stable_sort(offers.begin(), offers.end(), [](const Offer& x, const Offer& y) { return x.gain > y.gain; });
        double tokens = static_cast<double>(windows.size()),
               pass = kPassMs + kPassColumnMs * (columns - 1) + kPassSlotMs * (static_cast<double>(windows.size()) - 1);
        for (const Offer& o : offers) {
            if (columns == kMaxColumns || o.gain * pass <= kPassColumnMs * tokens)
                break;
            Window& w = windows[o.window];
            w.tokens = w.slot->request.first(w.tokens.size() + 1);
            ++columns, tokens += o.gain, pass += kPassColumnMs;
        }
        return windows;
    }

    // Runs one window for the waiting slots (`lock` on `batch`, released while the window runs).
    void lead(std::unique_lock<std::mutex>& lock) {
        std::vector<Slot*> queue;
        for (const auto& o : slots)
            if (o->waiting)
                queue.push_back(o.get());
        std::sort(queue.begin(), queue.end(), [](const Slot* x, const Slot* y) { return x->ticket < y->ticket; });
        std::vector<Window> windows = allocate(queue);
        std::sort(windows.begin(), windows.end(),  // slot order: fewer layouts to record
                  [](const Window& x, const Window& y) { return x.slot->index < y.slot->index; });
        leading = true;  // only once nothing above can throw: a leader that never ran would hold every verify()
        lock.unlock();
        std::string failure;
        double took = 0;  // with the stream held
        try {
            const std::lock_guard on(gpu);
            const auto t_commit = Clock::now();
            for (Slot* o : queue)  // their threads wait: the lazy commit of a window that accept() did not cut
                if (o->window_open)
                    commit(*o, o->window);
            hs[0] += ms(Clock::now() - t_commit);
            run(windows);
            took = ms(Clock::now() - t_commit);
        } catch (const std::exception& e) {
            failure = e.what();
        }
        lock.lock();
        for (const Window& w : windows) {
            w.slot->waiting = w.slot->served = false, w.slot->ran = w.slot->holding = true;
            w.slot->failure = failure;
        }
        owed = std::max(0.0, owed - took);
        leading = false;
        batch_moved.notify_all();
    }

    // Model::gather (`run` with the stream's lock, `batch` released meanwhile).
    void gather(Slot& s, void* job, const std::function<void(std::span<void* const>)>& run) {
        std::unique_lock lock(batch);
        s.job = job;
        s.job_failure.clear();
        while (s.job) {
            // a slot outside the last pass (a prompt's chunks, a restored prefix) waits for no one: it may hold locks
            // (the prefix cache's) that a slot of the pass needs before it gets here
            if (leading || (s.holding && !std::all_of(slots.begin(), slots.end(), [](const auto& o) {
                                return !o->holding || o->job || o->served;
                            }))) {
                batch_moved.wait(lock);
                continue;
            }
            std::vector<Slot*> with;
            std::vector<void*> jobs;
            try {
                for (const auto& o : slots)
                    if (o->job)
                        with.push_back(o.get()), jobs.push_back(o->job);
            } catch (...) {
                s.job = nullptr;
                throw;
            }
            leading = true;
            lock.unlock();
            std::string failure;
            try {
                const std::lock_guard on(gpu);
                run(jobs);
            } catch (const std::exception& e) {
                failure = e.what();
            }
            lock.lock();
            for (Slot* o : with)
                o->job = nullptr, o->served = true, o->job_failure = failure;
            leading = false;
            batch_moved.notify_all();
        }
        if (!s.job_failure.empty())
            throw Error(s.job_failure);
    }

    // Model::leave(): the slot's request is over. Its last window is kept whole first, while no other window can run.
    void leave(Slot& s) noexcept {
        try {
            const std::lock_guard on(gpu);
            if (s.window_open)
                commit(s, s.window);
            wait_commit();
        } catch (const std::exception& e) {
            s.error = e.what();  // the state is undefined: the next request resets or rewinds it
        }
        const std::lock_guard lock(batch);
        release(s);
        s.active = false;
    }

    // Another slot takes part in windows.
    int others(const Slot& s) {
        const std::lock_guard lock(batch);
        return static_cast<int>(
            std::count_if(slots.begin(), slots.end(), [&](const auto& o) { return o.get() != &s && o->active; }));
    }

    // Runs the windows of these sequences as one pass over the model (milestone M4's window, one segment of columns per
    // sequence, in the given order). Every slot's last window must be committed: the shared window buffers then hold
    // these windows' results.
    void run(std::span<const Window> windows) {
        wait_commit();
        const auto start = Clock::now();
        const auto t_embed = Clock::now();
        const int E = cfg.n_embd;
        // The token embedding and the PLE rows are single rows: the CPU dequantizes them to F32 into pinned memory,
        // which the window's first copies read.
        const Matrix& te = weights->token_embd;
        segs.clear();
        int columns = 0;
        for (const auto& [slot, tokens] : windows) {
            Slot& s = *slot;
            const int width = static_cast<int>(tokens.size());
            segs.push_back({&s, columns, width});
            s.window_start = s.history.size();
            s.window = width, s.first = columns;
            s.last_logits = cols[static_cast<size_t>(columns)].logits, s.first_draw = s.window_start + 1;
            for (int t = 0; t < width; ++t, ++columns) {
                const int32_t token = tokens[static_cast<size_t>(t)];
                s.history.push_back(token);
                const size_t at = static_cast<size_t>(columns) * static_cast<size_t>(E);
                dequant_row(te.type, te.data + static_cast<uint64_t>(token) * te.row_bytes(), E, hb.embd + at);
                hb.pos[columns] = static_cast<int32_t>(s.window_start) + t;
            }
        }
        const Slot& lead = *segs[0].slot;  // swaps and KV lending follow one sequence (Options::slots 1)
        tap_pos0 = static_cast<int>(lead.window_start), tap_count = tap_layers.empty() ? 0 : columns;
        if (pass_stamp)
            *pass_stamp = static_cast<int32_t>(pass_count++);
        window_stamp.store(pass_stamp ? pass_count : static_cast<uint32_t>(lead.window_start) + 1,
                           std::memory_order_release);
        hs[1] += ms(Clock::now() - t_embed);
        // All of the window's PLE rows in one batch of reads (rows are E floats a column, hb.ple's layout): before the
        // launch, or (split) while the GPU runs the window's layers before the first PLE block.
        const auto read_ple = [&] {
            const auto ple_start = Clock::now();
            std::vector<runtime::PleRows::Part> parts;
            for (const Segment& g : segs)
                parts.push_back({g.slot->history, g.slot->window_start, g.width});
            ple->read_windows(parts, hb.ple);
            const double ple_ms = ms(Clock::now() - ple_start);
            times.ple += ple_ms;
            times.ple_max = std::max(times.ple_max, ple_ms);
            times.ple_slow += ple_ms > 5.0 ? 1 : 0;
        };
        const bool dumped = std::any_of(segs.begin(), segs.end(), [&](const Segment& g) {
            return g.slot->window_start + static_cast<size_t>(g.width) > dump_from;
        });
        const bool split = !(eager && dumped) && first_ple() > 0 && first_ple() < cfg.n_layer;
        if (!split && ple)
            read_ple();

        const auto t_bw = Clock::now();
        if (store)
            store->before_window();  // the last window's swaps have landed and its staging buffers are free
        {
            const std::lock_guard lock(swap_mutex);
            swapped_in_window = 0;
        }
        while (!lend_regions.empty() && lend_mark < context &&
               lead.window_start + static_cast<size_t>(segs[0].width) > static_cast<size_t>(lend_mark))
            unlend();  // the window writes K/V rows at or past the lend mark
        hs[2] += ms(Clock::now() - t_bw);
        const auto t_launch = Clock::now();
        const uint64_t key = layout_key();
        if (eager && dumped) {  // earlier windows replay graphs
            enqueue(columns);
        } else {
            auto graph = graphs.find(key);
            if (graph == graphs.end()) {  // recorded at the first window of this layout; its pointers stay fixed
                if (graphs.size() >= kGraphs) {
                    const auto old = std::min_element(graphs.begin(), graphs.end(), [](const auto& x, const auto& y) {
                        return x.second.used < y.second.used;
                    });
                    cudaGraphExecDestroy(old->second.exec);
                    if (old->second.tail)
                        cudaGraphExecDestroy(old->second.tail);
                    if (const auto t = timelines.find(old->first); t != timelines.end()) {
                        for (cudaEvent_t e : t->second.events)
                            cudaEventDestroy(e);
                        timelines.erase(t);
                    }
                    graphs.erase(old);
                }
                if (dstage_times)
                    recording = &timelines[key];
                try {
                    const cudaGraphExec_t head = capture([&] { enqueue(columns, split ? 0 : -1); });
                    cudaGraphExec_t tail = nullptr;
                    try {
                        if (split)
                            tail = capture([&] { enqueue(columns, 1); });
                    } catch (...) {
                        cudaGraphExecDestroy(head);
                        throw;
                    }
                    graph = graphs.emplace(key, Graph{head, 0, tail}).first;
                } catch (...) {
                    recording = nullptr;
                    throw;
                }
                recording = nullptr;
            }
            graph->second.used = ++graph_uses;
            TORCH_CUDA_CHECK(cudaGraphLaunch(graph->second.exec, stream));
            if (split) {
                try {
                    read_ple();
                } catch (...) {
                    cudaStreamSynchronize(stream);  // the first part still reads the pinned inputs
                    throw;
                }
                TORCH_CUDA_CHECK(cudaGraphLaunch(graph->second.tail, stream));
            }
        }
        hs[3] += ms(Clock::now() - t_launch);
        const auto gpu_start = Clock::now();
        TORCH_CUDA_CHECK(cudaStreamSynchronize(stream));
        TORCH_CUDA_CHECK(cudaGetLastError());
        if (dstage_times && !eager)
            collect_window(timelines[key], columns);
        if (store)
            store->check();
        for (const Segment& g : segs)
            g.slot->window_open = true;
        times.gpu += ms(Clock::now() - gpu_start);
        const auto t_sw = Clock::now();
        if (swaps_per_window > 0 && store)
            swap_missed();
        hs[4] += ms(Clock::now() - t_sw);
        ++hs_windows;
        times.total += ms(Clock::now() - start);
    }

    uint64_t chunk_host_bytes() const {
        const uint64_t E = static_cast<uint64_t>(cfg.n_expert);
        return static_cast<uint64_t>(chunk_cap) *
                   (2 * static_cast<uint64_t>(cfg.n_embd) * sizeof(float) + sizeof(int32_t)) +
               E * sizeof(int32_t) + kTableRing * ((E + 1) * sizeof(int32_t) + 3 * E * sizeof(void*) + 16) + 16;
    }

    // The first input mixer and projections have no position dependence.
    // For a large text chunk, try one column per token number. The half-full
    // limit keeps both the position map and the projected values in existing buffers.
    int pack_initial(std::span<const int32_t> tokens) {
        const int n = static_cast<int>(tokens.size());
        if (n < 1024 || fast_prefill || dumping || cfg.ple_layer <= 0 || !cfg.recurrent(0) || cfg.n_embd != 2048 ||
            cfg.hc != 4 || cfg.ssm_k_heads != 16 || cfg.ssm_v_heads != 32 || cfg.ssm_head_dim != 128)
            return n;
        std::map<int32_t, int32_t> seen;
        std::vector<int32_t> index(tokens.size());
        for (int i = 0; i < n; ++i) {
            const auto result = seen.try_emplace(tokens[i], static_cast<int32_t>(seen.size()));
            index[i] = result.first->second;
            // Stop early when more than three quarters of the sample are distinct.
            if (i == 255 && seen.size() > 192)
                return n;
        }
        const int m = static_cast<int>(seen.size());
        if (m > n / 2)
            return n;
        const Matrix& te = weights->token_embd;
        for (const auto& [token, col] : seen)
            dequant_row(te.type, te.data + static_cast<uint64_t>(token) * te.row_bytes(), 2048,
                        chunk_embd + int64_t{col} * 2048);
        std::memcpy(chunk_embd + int64_t{m} * 2048, index.data(), tokens.size_bytes());
        return m;
    }

    // A prefill chunk (Options::prefill_columns): the tokens run through the model op by op over all their columns. The
    // kernels capped at kMaxColumns (matrix products, the expert gate and expert kernels, attention and the indexer)
    // run on groups of that many columns in order, so every column is bitwise what feeding the tokens in windows of
    // kMaxColumns gives. The chunk is kept whole: each DeltaNet layer commits its convolution history right after it,
    // the PLE ring at the end. Prompt processing scores the last column. A copied passage needs scores at every column.
    void prefill(Slot& s, std::span<const int32_t> tokens, std::span<int32_t> predictions,
                 std::span<const float* const> rows = {}, const kernels::SamplingParams* draws = nullptr,
                 std::span<const int32_t> parent = {}) {
        const auto start = Clock::now();
        if (dstage_times && std::any_of(dstage_windows.begin(), dstage_windows.end(), [](int w) { return w > 0; }))
            report_windows();  // the windows of the previous request
        const int n = static_cast<int>(tokens.size());
        if (chunk_cap == 0)
            throw Error("Prefill needs a chunk size (Options::prefill_columns, torch run --prefill N).");
        if (n < 1 || n > chunk_cap)
            throw Error("A prefill chunk holds 1 to " + std::to_string(chunk_cap) + " tokens, not " +
                        std::to_string(n) + ".");
        if (!rows.empty() && (rows.size() != tokens.size() || !s.mrope))
            throw Error(s.mrope ? "A prefill chunk has one image row pointer per token."
                                : "This model was not started for images (Options::images).");
        const auto image = [&](size_t t) { return !rows.empty() && rows[t] != nullptr; };
        for (size_t t = 0; t < tokens.size(); ++t)
            if (!image(t) && (tokens[t] < 0 || tokens[t] >= cfg.n_vocab))
                throw Error("Token id " + std::to_string(tokens[t]) + " is outside the vocabulary of " +
                            std::to_string(cfg.n_vocab) + ".");
        full_check(s, tokens.size());
        const bool checking = !predictions.empty(), tree = !parent.empty();
        if (checking && (predictions.size() != tokens.size() || n > copy_window_limit()))
            throw Error("The copy window exceeds the prompt workspace.");
        if (tree && (!checking || !rows.empty() || !cfg.dense() || parent.size() != tokens.size()))
            throw Error("A tree of candidates is a checked chunk of a dense model's text tokens, one parent each.");
        if (draws && (!checking || draws->repetition_penalty != 1.0f || draws->presence_penalty != 0.0f ||
                      draws->frequency_penalty != 0.0f))
            throw Error("A chunk draws only checked positions, without penalties.");
        std::vector<kernels::ArgmaxResult> scores(predictions.size());
        if (s.window_open)
            commit(s, s.window);
        wait_commit();  // the chunk reads the state the commit writes
        if (!checking)
            s.snapshot_at = -1;  // until this chunk is in: a failed chunk leaves the sequence to reset()
        std::fill(layer_grouped.begin(), layer_grouped.end(), 0);
        const int E = cfg.n_embd;
        const size_t window_start = s.window_start = s.history.size();
        std::vector<int32_t>& history = s.history;
        const Matrix& te = weights->token_embd;
        initial_columns = rows.empty() && !checking ? pack_initial(tokens) : n;
        int32_t tree_pos[kernels::kWindowMaxColumns];  // a tree's: each token at the position after its parent's
        uint64_t anc[kernels::kWindowMaxColumns];
        if (tree) {
            kernels::window_tree(parent.data(), n, static_cast<int>(window_start), tree_pos, anc);
            TORCH_CUDA_CHECK(cudaMemcpyAsync(chain + kernels::kWindowMaxColumns, anc, sizeof(uint64_t) * tokens.size(),
                                             cudaMemcpyHostToDevice, stream));
        }
        for (int t = 0; t < n; ++t) {
            const size_t ts = static_cast<size_t>(t);
            float* row = chunk_embd + ts * static_cast<size_t>(E);
            if (image(ts)) {  // the vision encoder's row takes the token embedding's place; the n-gram reads the token
                history.push_back(cfg.image_token);
                std::memcpy(row, rows[ts], sizeof(float) * static_cast<size_t>(E));
            } else {
                const int32_t token = tokens[ts];
                history.push_back(token);
                if (initial_columns == n)
                    dequant_row(te.type, te.data + static_cast<uint64_t>(token) * te.row_bytes(), E, row);
            }
            chunk_pos[t] = tree ? tree_pos[t] : static_cast<int32_t>(window_start) + t;
        }
        // The PLE rows (each distinct row once) are read while the GPU runs the layers before the PLE layer;
        // ple_rows_in() waits for them there.
        // A checked copy and a short prompt use the original reader. A full text
        // chunk can start the key and value projections before the last reads finish.
        const bool reuse = !checking && !dumping && !fast_prefill && n >= 1024 && cfg.n_embd == 2048 && cfg.hc == 4 &&
                           cfg.ple_ngram == 3 && cfg.ple_layer == 1;
        std::optional<std::promise<int>> ready;
        ple_ready = {};
        if (reuse && n >= 4096)
            ple_ready = ready.emplace().get_future();
        if (ple)
            chunk_ple_read = std::async(std::launch::async, [this, &history, first = window_start, n, reuse,
                                                             signal = std::move(ready)]() mutable {
                // Destroy the promise on the worker even on an error. The future for
                // the whole read then reports the original exception to ple_rows_in.
                auto notify = std::move(signal);
                const auto ple_start = Clock::now();
                const int published = ple->read_tokens(history, first, n, chunk_ple, notify ? &*notify : nullptr);
                ple_columns = reuse && !published ? compact_ple(history, first, n) : n;
                if (notify && !published)
                    notify->set_value(0);
                return ms(Clock::now() - ple_start);
            });
        if (store)
            store->before_window();
        reclaim_chunk();  // the chunk's buffers are written below
        // The unused residual columns hold the state before a proposed continuation.
        auto* undo = reinterpret_cast<uint8_t*>(chunk.res + static_cast<size_t>(n) * cfg.hc * E);
        if (checking)
            copy_snapshot(s, true, undo);
        while (!lend_regions.empty() && lend_mark < context &&
               window_start + static_cast<size_t>(n) > static_cast<size_t>(lend_mark))
            unlend();  // the chunk writes K/V rows at or past the lend mark
        plan_reads(n);
        segs.assign(1, {&s, 0, n});
        keeping = checking;  // copy_window_limit() is 0 without the kept buffers
        for (size_t l = 0; l < chunk.win_qkv.size(); ++l) {
            chunk.win_qkv[l] = keeping && kept_qkv[l] ? kept_qkv[l] : shared_inputs[0];
            chunk.win_alpha[l] = keeping && kept_alpha[l] ? kept_alpha[l] : shared_inputs[1];
            chunk.win_beta[l] = keeping && kept_beta[l] ? kept_beta[l] : shared_inputs[2];
        }
        prefilling = true, tree_chunk = tree;
        try {
            enqueue_chunk(s, n, scores);
        } catch (...) {
            keeping = false, tree_chunk = false;
            prefilling = false, ops = &cols[0], b = cols[0];
            if (chunk_ple_read.valid())
                chunk_ple_read.wait();  // its thread writes chunk_ple
            throw;
        }
        prefilling = false, ops = &cols[0], b = cols[0];
        keeping = false, tree_chunk = false;
        const auto gpu_start = Clock::now();
        TORCH_CUDA_CHECK(cudaStreamSynchronize(stream));
        TORCH_CUDA_CHECK(cudaGetLastError());
        if (store)
            store->check();
        times.gpu += ms(Clock::now() - gpu_start);
        if (stage_times)
            collect_stages();
        for (int il = 0; il < cfg.n_layer; ++il)  // residency did not change during the chunk
            for (int e = 0; e < cfg.n_expert && layer_grouped[static_cast<size_t>(il)]; ++e)
                (store->resident(il, e) ? prefill_hits : prefill_misses) +=
                    static_cast<uint64_t>(layer_counts[il * cfg.n_expert + e]);
        if (lend_chunk_on && !checking) {
            prompt_routes.resize(static_cast<size_t>(cfg.n_layer) * static_cast<size_t>(cfg.n_expert), 0);
            for (int il = 0; il < cfg.n_layer; ++il)
                for (int e = 0; e < cfg.n_expert && layer_grouped[static_cast<size_t>(il)]; ++e)
                    prompt_routes[static_cast<size_t>(il * cfg.n_expert + e)] +=
                        static_cast<uint64_t>(layer_counts[il * cfg.n_expert + e]);
        }
        s.parity ^= 1;  // every DeltaNet layer wrote its state after the chunk to state_out
        s.window = 1;   // logits(0) and argmax(0): the chunk's last token's
        s.last_logits = chunk_last.logits, s.first_draw = history.size();
        s.window_open = false;
        if (checking) {
            std::transform(scores.begin(), scores.end(), predictions.begin(),
                           [](const auto& best) { return best.index; });
            // A sampled request: each column's own draw, at the position after its token (sample()'s), from the
            // chunk's logits, kMaxColumns at a time through the windows' scratch and mapped ints (the group's later
            // inputs, read but not counted, its positions, its draws).
            int32_t *in = s.sampling_host + cfg.n_vocab, *dev = s.sampling_device + cfg.n_vocab;
            for (int g = 0; draws && g < n; g += kMaxColumns) {
                const int count = std::min(kMaxColumns, n - g);
                std::copy_n(tokens.begin() + g + 1, count - 1, in);
                for (int j = 0; j < count; ++j)
                    in[kMaxColumns + j] = chunk_pos[g + j] + 1;
                kernels::sample_columns(chunk.xn + static_cast<size_t>(g) * cfg.n_vocab, cfg.n_vocab, count, nullptr,
                                        dev, *draws, dev + kMaxColumns, cols[0].sample_scratch, dev + 2 * kMaxColumns,
                                        stream, true);
                TORCH_CUDA_CHECK(cudaStreamSynchronize(stream));  // the next group rewrites the mapped ints
                std::copy_n(in + 2 * kMaxColumns, count, predictions.begin() + g);
            }
            TORCH_CUDA_CHECK(cudaGetLastError());
            // The checked tokens that are right stay (keep_columns): from token 0 on, each one's child (a chain: the
            // next token) that is its prediction, none after a predicted end of sequence (the generator accepts no
            // draft after one).
            const auto child = [&, eos = static_cast<int32_t>(cfg.eos_token)](int at) {
                const int32_t next = predictions[static_cast<size_t>(at)];
                for (int c = at + 1; next != eos && c < (tree ? n : std::min(n, at + 2)); ++c)
                    if ((!tree || parent[static_cast<size_t>(c)] == at) && tokens[static_cast<size_t>(c)] == next)
                        return c;
                return 0;
            };
            std::vector<int32_t> path{0};
            while (const int c = child(path.back()))
                path.push_back(c);
            const int right = static_cast<int>(path.size()) - 1;
            s.lp_count = 0;
            if (s.lp_top >= 0) {  // Model::set_logprobs: the kept columns' (their predictions), before keep_columns()
                lp_room(s);
                const float* logits = chunk.xn;
                auto* lp_tokens = reinterpret_cast<int32_t*>(s.lp + s.lp_capacity);
                for (size_t i = 0; i < path.size(); ++i)
                    lp_tokens[i] = predictions[static_cast<size_t>(path[i])];
                if (tree)
                    for (size_t i = 0; i < path.size(); ++i)
                        enqueue_logprobs(s, logits + static_cast<size_t>(path[i]) * cfg.n_vocab, 1, s.lp_top,
                                         static_cast<int>(i));
                else
                    enqueue_logprobs(s, logits, static_cast<int>(path.size()), s.lp_top, 0);
                keep_row(s, logits + static_cast<size_t>(path.back()) * cfg.n_vocab);
                TORCH_CUDA_CHECK(cudaStreamSynchronize(stream));
                TORCH_CUDA_CHECK(cudaGetLastError());
                s.lp_count = static_cast<int>(path.size());
            }
            const bool match = right == n - 1;
            if (!match) {
                restore_state(s, undo, window_start);
                std::vector<int32_t> path_tokens(path.size());
                for (size_t i = 0; i < path.size(); ++i) {  // path[i] >= i: each read comes before its overwrite
                    path_tokens[i] = tokens[static_cast<size_t>(path[i])];
                    predictions[i] = predictions[static_cast<size_t>(path[i])];
                }
                if (tree)
                    keep_path(s, path, static_cast<int>(window_start));
                keep_columns(s, path_tokens);
            }
            if (dstage_times)
                std::fprintf(stderr, "Copied passage of %d positions at %zu: %d right, %.0f ms\n", n, window_start,
                             right, ms(Clock::now() - start));
        } else
            take_snapshot(s);
        times.total += ms(Clock::now() - start);
    }

    void set_images(Slot& s, std::span<const ImageSpan> images) {
        if (!s.mrope) {
            if (!images.empty())
                throw Error("This model was not started for images (Options::images).");
            return;
        }
        if (images.size() > static_cast<size_t>(kernels::kMropeImages))
            throw Error("A sequence holds at most " + std::to_string(kernels::kMropeImages) + " images.");
        kernels::Mrope m{};
        std::copy(s.mrope_host.sections, s.mrope_host.sections + 3, m.sections);
        int64_t delta = 0, end = 0;
        for (const ImageSpan& im : images) {
            const int64_t n = int64_t{im.rows} * im.cols;
            if (im.rows < 1 || im.cols < 1 || im.start < end || im.start + n > s.context)
                throw Error("Images are in sequence order, apart and inside the context, with at least one token.");
            m.images[m.count++] = {im.start, im.rows, im.cols, static_cast<int32_t>(delta)};
            delta += std::max(im.rows, im.cols) - n;
            end = im.start + n;
        }
        m.end = static_cast<int32_t>(end), m.delta_end = static_cast<int32_t>(delta);
        if (std::memcmp(&m, &s.mrope_host, sizeof m) == 0)
            return;
        s.mrope_host = m;
        // from pageable memory: staged before the call returns, ordered before the next window on the stream
        TORCH_CUDA_CHECK(cudaMemcpyAsync(s.mrope, &s.mrope_host, sizeof m, cudaMemcpyHostToDevice, stream));
    }

    int copy_window_limit() const noexcept {
        if (!chunk_cap || fast_prefill || want_logits || !checks)
            return 0;
        const uint64_t per_residual = sizeof(float) * static_cast<uint64_t>(cfg.hc) * cfg.n_embd;
        const uint64_t undo_cols = (snapshot_bytes() + per_residual - 1) / per_residual;
        const uint64_t per_score = sizeof(float) * static_cast<uint64_t>(cfg.n_vocab) +
                                   sizeof(kernels::ArgmaxResult) * (kernels::kArgmaxBlocks + 1);
        if (undo_cols >= static_cast<uint64_t>(chunk_cap))
            return 0;
        return static_cast<int>(std::min({uint64_t{kCopyColumns}, static_cast<uint64_t>(chunk_cap) - undo_cols,
                                          chunk.head_scratch_bytes / per_score}));
    }

    uint64_t snapshot_bytes() const {
        const uint64_t ring = sparse_attention(cfg, context) ? kernels::kIndexRing * kernels::kIndexDim * 2 : 0;
        uint64_t bytes = state_bytes;
        for (int il = 0; il < cfg.n_layer; ++il)
            bytes += cfg.recurrent(il) ? 0 : ring;
        return bytes;
    }

    // Copies (to==true) a slot's sequence state to the snapshot, or back; every DeltaNet state goes through
    // ssm_state's place, so a restored state is the one before the next window at parity 0.
    void copy_snapshot(const Slot& s, bool to, uint8_t* storage) {
        const State& w = s.st;
        uint8_t* base = states + s.state_offset;
        const auto copy = [&](void* snap, void* live, size_t n) {
            TORCH_CUDA_CHECK(cudaMemcpyAsync(to ? snap : live, to ? live : snap, n, cudaMemcpyDeviceToDevice, stream));
        };
        copy(storage, base, w.state_bytes);
        const size_t state = sizeof(float) * static_cast<size_t>(cfg.ssm_v_heads) *
                             static_cast<size_t>(cfg.ssm_head_dim) * static_cast<size_t>(cfg.ssm_head_dim);
        uint8_t* ring = storage + w.state_bytes;
        for (size_t l = 0; l < w.ssm_state.size(); ++l) {
            if (to && s.parity && w.ssm_state[l])  // the state before the next window is in ssm_other
                copy(storage + (reinterpret_cast<uint8_t*>(w.ssm_state[l]) - base), w.ssm_other[l], state);
            if (!w.idx_ring.empty() && w.idx_ring[l]) {
                copy(ring, w.idx_ring[l], kernels::kIndexRing * kernels::kIndexDim * sizeof(uint16_t));
                ring += kernels::kIndexRing * kernels::kIndexDim * sizeof(uint16_t);
            }
        }
    }

    void take_snapshot(Slot& s) {
        copy_snapshot(s, true, s.snapshot);
        s.snapshot_at = static_cast<int>(s.history.size());
    }

    // Back to the end of the last prefill chunk (sessions, option B): K/V rows and pooled keys are indexed by position
    // and written before they are read, so only the state the snapshot holds goes back.
    void rewind(Slot& s) {
        if (s.snapshot_at < 0)
            throw Error("There is no prefill to go back to; start a new sequence.");
        restore_state(s, s.snapshot, static_cast<size_t>(s.snapshot_at));
    }

    // A tree chunk's kept path (prefill with parent): the K/V rows and taps of tokens path[i] move to position p + i.
    void keep_path(const Slot& s, const std::vector<int32_t>& path, int p) {
        std::vector<uint16_t*> caches;
        for (size_t l = 0; l < s.st.k_cache.size(); ++l)
            if (s.st.k_cache[l])
                caches.push_back(s.st.k_cache[l]), caches.push_back(s.st.v_cache[l]);
        const int n = static_cast<int>(path.size());
        for (size_t at = 0; at < caches.size(); at += kernels::kKeepCaches)
            kernels::kv_keep_path(caches.data() + at,
                                  static_cast<int>(std::min<size_t>(kernels::kKeepCaches, caches.size() - at)),
                                  s.st.pages, p, path.data(), n, cfg.n_head_kv, stream);
        const size_t row = tap_layers.size() * static_cast<size_t>(cfg.n_embd);  // a tap row's floats
        for (int i = std::max(1, tap_first); tap_rows && i < n; ++i)             // in order, as kv_keep_path
            if (path[static_cast<size_t>(i)] != i)
                TORCH_CUDA_CHECK(
                    cudaMemcpyAsync(tap_rows + static_cast<size_t>(i - tap_first) * row,
                                    tap_rows + static_cast<size_t>(path[static_cast<size_t>(i)] - tap_first) * row,
                                    sizeof(float) * row, cudaMemcpyDeviceToDevice, stream));
    }

    // After restore_state() took a checked chunk back: the state after its first columns only. Every DeltaNet layer's
    // convolution and recurrence run again over its kept inputs, from the state before the chunk (the chunk's own
    // kernels and order, so bitwise the state a chunk of these tokens leaves), each attention layer pools its kept
    // raw keys again (the ring's last 16), and the PLE ring takes the columns. K/V rows and pooled keys past them are
    // written again before they are read.
    void keep_columns(Slot& s, std::span<const int32_t> tokens) {
        const int n = static_cast<int>(tokens.size());
        const int DS = cfg.ssm_head_dim, QK = cfg.ssm_k_heads * DS, HV = cfg.ssm_v_heads, CC = cfg.conv_channels();
        float* conv = chunk.win_conv[0];  // the chunk's scratch: its scores have been read
        const State& st = s.st;
        for (int il = 0; il < cfg.n_layer; ++il) {
            const size_t l = static_cast<size_t>(il);
            const Layer& L = weights->layers[l];
            if (L.recurrent) {
                kernels::conv_silu_l2_window(st.conv_state[l], kept_qkv[l], L.conv, conv, CC, 2 * QK, cfg.eps, n,
                                             stream);
                kernels::gdn_window(s.state_in(l), s.state_out(l), conv, conv + QK, conv + 2 * QK, CC, kept_alpha[l],
                                    kept_beta[l], L.dt_bias, L.a, nullptr, chunk.o, cfg.ssm_k_heads, HV,
                                    1.0f / std::sqrt(static_cast<float>(DS)), n, stream);
                kernels::conv_commit(st.conv_state[l], kept_qkv[l], CC, n, stream);
            } else if (kept_raw[l]) {
                kernels::index_pool_chunk(st.idx_ring[l], kept_raw[l], L.idx_k_norm, st.idx_pool[l], chunk.pos,
                                          cfg.n_rot, cfg.rope_base, cfg.eps, n, stream, s.mrope);
            }
        }
        if (ple)
            kernels::ple_commit(st.ple_history, chunk.ple_x, cfg.hc * cfg.n_embd, chunk.pos, n, stream);
        TORCH_CUDA_CHECK(cudaStreamSynchronize(stream));
        TORCH_CUDA_CHECK(cudaGetLastError());
        s.parity ^= 1;  // as after a chunk: the states are in state_out
        s.history.insert(s.history.end(), tokens.begin(), tokens.end());
    }

    void restore_state(Slot& s, uint8_t* storage, size_t at) {
        wait_commit();
        s.window_open = false;
        copy_snapshot(s, false, storage);
        s.parity = 0;
        s.history.resize(at);
        s.window = 0;
    }

    // A wide chunk routes nearly every expert, so each layer's non-resident experts are read ahead, in passes of the
    // reader's slots, queued now in layer order (routed_experts waits for each pass).
    void plan_reads(int n) {
        chunk_passes.clear();
        if (!prefill_reads || n < kReadAheadColumns)
            return;
        prefill_reads->reset();  // the GPU is idle between chunks
        chunk_passes.resize(static_cast<size_t>(cfg.n_layer));
        for (int il = 0; il < cfg.n_layer; ++il) {
            std::vector<int32_t> missing;
            for (int e = 0; e < cfg.n_expert; ++e)
                if (!store->resident(il, e))
                    missing.push_back(e);
            for (size_t at = 0; at < missing.size(); at += static_cast<size_t>(prefill_reads->slots())) {
                std::vector<int32_t> pass(
                    missing.begin() + static_cast<std::ptrdiff_t>(at),
                    missing.begin() + static_cast<std::ptrdiff_t>(
                                          std::min(missing.size(), at + static_cast<size_t>(prefill_reads->slots()))));
                const int ticket = prefill_reads->request(il, pass);
                chunk_passes[static_cast<size_t>(il)].emplace_back(ticket, std::move(pass));
            }
        }
    }

    void enqueue_chunk(Slot& s, int n, std::span<kernels::ArgmaxResult> scores) {
        DeviceLayout last(chunk_device, n - 1, chunk_cap);
        chunk_last.lay_out(last, cfg, context, chunk_cap);
        chunk_last.attn_scratch = chunk.attn_scratch;
        ops = &chunk, b = chunk;
        stage(kTotal, [&] { enqueue_chunk_work(s, n, scores); });
    }

    // The PLE table uses only the token and its two predecessors for this
    // model. An equal triple gives the same rows, also across an end marker.
    // Keep the first occurrence and append a position map in the unused space.
    int compact_ple(std::span<const int32_t> history, size_t first, int n) {
        std::map<std::array<int32_t, 3>, int32_t> seen;
        std::vector<int32_t> index(static_cast<size_t>(n));
        for (int t = 0; t < n; ++t) {
            const size_t i = first + static_cast<size_t>(t);
            const std::array<int32_t, 3> key{history[i], i >= 1 ? history[i - 1] : -1, i >= 2 ? history[i - 2] : -1};
            const auto result = seen.try_emplace(key, static_cast<int32_t>(seen.size()));
            index[t] = result.first->second;
            // Skip the rest of the search if the sample has fewer than 32 repeats.
            if (t == 255 && seen.size() > 224)
                return n;
        }
        const int keep = static_cast<int>(seen.size());
        if (keep > n / 2)
            return n;
        const size_t E = static_cast<size_t>(cfg.n_embd);
        int next = 0;
        for (int t = 0; t < n; ++t) {
            if (index[t] != next)
                continue;
            if (t != next)
                std::memcpy(chunk_ple + next * E, chunk_ple + t * E, E * sizeof(float));
            ++next;
        }
        std::memcpy(chunk_ple + keep * E, index.data(), index.size() * sizeof(int32_t));
        return keep;
    }

    // The chunk's PLE rows, once their reads are done, into the chunk's device rows (before the PLE layer reads them).
    int ple_rows_in(int n, const Layer* layer = nullptr) {
        if (!chunk_ple_read.valid())
            return 0;
        int start = 0;
        if (ple_ready.valid()) {
            try {
                start = ple_ready.get();
            } catch (const std::future_error&) {
                chunk_ple_read.get();  // Report a failed table read instead of a broken promise.
                throw;
            }
        }
        const size_t offset = static_cast<size_t>(start) * static_cast<size_t>(cfg.n_embd);
        if (start > 0 && layer) {
            TORCH_CUDA_CHECK(
                cudaMemcpyAsync(chunk.ple_embd, chunk_ple, offset * sizeof(float), cudaMemcpyHostToDevice, stream));
            matvec(layer->ple_key, chunk.ple_embd, chunk.key, false, start);
            matvec(layer->ple_value, chunk.ple_embd, chunk.value, false, start);
        }
        const double ple_ms = chunk_ple_read.get();  // rethrows a failed read
        times.ple += ple_ms;
        times.ple_max = std::max(times.ple_max, ple_ms);
        const size_t first = layer ? offset : 0;
        const size_t bytes =
            sizeof(float) * (static_cast<size_t>(ple_columns) * static_cast<size_t>(cfg.n_embd) - first) +
            (ple_columns < n ? sizeof(int32_t) * static_cast<size_t>(n) : 0);
        TORCH_CUDA_CHECK(
            cudaMemcpyAsync(chunk.ple_embd + first, chunk_ple + first, bytes, cudaMemcpyHostToDevice, stream));
        return layer ? start : 0;
    }

    void enqueue_chunk_work(Slot& s, int n, std::span<kernels::ArgmaxResult> scores) {
        if (cfg.dense())
            return enqueue_dense_chunk(s, n, scores);
        const int E = cfg.n_embd;
        const size_t N = static_cast<size_t>(n);
        TORCH_CUDA_CHECK(cudaMemcpyAsync(chunk.pos, chunk_pos, sizeof(int32_t) * N, cudaMemcpyHostToDevice, stream));
        const size_t bytes = sizeof(float) * static_cast<size_t>(initial_columns) * static_cast<size_t>(E) +
                             (initial_columns < n ? N * sizeof(int32_t) : 0);
        // Preserve the full prompt embeddings for draft_chunk. The first layer
        // reads packed rows from ple_embd and restores embd in position order.
        float* const input = initial_columns < n ? chunk.ple_embd : chunk.embd;
        TORCH_CUDA_CHECK(cudaMemcpyAsync(input, chunk_embd, bytes, cudaMemcpyHostToDevice, stream));
        layer_ = -1;
        kernels::hc_broadcast(input, chunk.res, E, cfg.hc, stream, initial_columns);
        bool pending = false;  // as enqueue()
        for (int il = 0; il < cfg.n_layer; ++il) {
            const Layer& L = weights->layers[static_cast<size_t>(il)];
            layer_ = il;
            if (L.ple) {
                if (pending)
                    kernels::hc_combine(chunk.res, chunk.out, chunk.inject, E, cfg.hc, stream, n);
                pending = false;
                const int start = ple_rows_in(n, &L);
                stage(gPle, [&] { ple_block(L, n, start); });
            }
            stage(gMix, [&] {
                hc_mix(L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up, &L.hc_attn_inject, pending,
                       il == 0 ? initial_columns : n);
            });
            if (L.recurrent)
                stage(gGdn, [&] { deltanet(L, il, n); });
            else
                stage(gAttn, [&] { attention(L, il, n); });
            stage(gMix, [&] { hc_mix(L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_up, &L.hc_ffn_inject, true, n); });
            stage(gMoe, [&] { experts(L, il, n); });
            pending = true;
        }
        ple_rows_in(n);  // (joined above when a layer is the PLE layer)
        layer_ = -1;
        if (!scores.empty()) {
            hc_mix(weights->head_hc_norm, weights->head_hc_down, weights->head_hc_up, nullptr, pending, n);
            // The mixer is finished with xn, lo and hc_gate. Their shared region holds the vocabulary results.
            float* logits = chunk.xn;
            auto* scratch = reinterpret_cast<kernels::ArgmaxResult*>(logits + static_cast<size_t>(n) * cfg.n_vocab);
            auto* best = scratch + static_cast<size_t>(n) * kernels::kArgmaxBlocks;
            matvec(weights->output, chunk.mixed, logits, true, n);
            kernels::argmax(logits, cfg.n_vocab, scratch, best, stream, n);
            TORCH_CUDA_CHECK(cudaMemcpyAsync(scores.data(), best, scores.size_bytes(), cudaMemcpyDeviceToHost, stream));
            TORCH_CUDA_CHECK(cudaMemcpyAsync(s.argmax, best + n - 1, sizeof(*best), cudaMemcpyDeviceToHost, stream));
            TORCH_CUDA_CHECK(cudaMemcpyAsync(chunk_last.logits, logits + static_cast<size_t>(n - 1) * cfg.n_vocab,
                                             sizeof(float) * static_cast<size_t>(cfg.n_vocab), cudaMemcpyDeviceToDevice,
                                             stream));
            kernels::ple_commit(s.st.ple_history, chunk.ple_x, cfg.hc * E, chunk.pos, n, stream);
            return;
        }
        // The draft reads every residual. Only the last column feeds the output head.
        stage(gHead, [&] {
            if (fast_prefill) {
                hc_mix(weights->head_hc_norm, weights->head_hc_down, weights->head_hc_up, nullptr, pending, n);
                ops = &chunk_last, b = chunk_last;
            } else {
                if (pending && n > 1)
                    kernels::hc_combine(chunk.res, chunk.out, chunk.inject, E, cfg.hc, stream, n - 1);
                ops = &chunk_last, b = chunk_last;
                hc_mix(weights->head_hc_norm, weights->head_hc_down, weights->head_hc_up, nullptr, pending, 1);
            }
            matvec(weights->output, chunk_last.mixed, chunk_last.logits, true, 1);
            kernels::argmax(chunk_last.logits, cfg.n_vocab, chunk_last.argmax_scratch, chunk_last.argmax, stream, 1);
        });
        TORCH_CUDA_CHECK(cudaMemcpyAsync(s.argmax, chunk_last.argmax, sizeof(kernels::ArgmaxResult),
                                         cudaMemcpyDeviceToHost, stream));
        if (want_logits)
            TORCH_CUDA_CHECK(cudaMemcpyAsync(s.logits, chunk_last.logits,
                                             sizeof(float) * static_cast<size_t>(cfg.n_vocab), cudaMemcpyDeviceToHost,
                                             stream));
        kernels::ple_commit(s.st.ple_history, chunk.ple_x, cfg.hc * E, chunk.pos, n, stream);
    }

    // Copies the 4-stream residual of columns first .. first + n - 1 of the last chunk to the windows' columns 0 .. n -
    // 1 (Model::residual), for the draft layer's passes over the chunk.
    void stage_residuals(Slot& s, int first, int n) {
        if (chunk_cap == 0 || first < 0 || n < 1 || n > kMaxColumns || first + n > chunk_cap)
            throw Error("Stage 1 to " + std::to_string(kMaxColumns) + " columns of the last prefill chunk.");
        const size_t HCD = static_cast<size_t>(cfg.hc) * static_cast<size_t>(cfg.n_embd);
        TORCH_CUDA_CHECK(cudaMemcpyAsync(s.residual, chunk.res + static_cast<size_t>(first) * HCD,
                                         sizeof(float) * HCD * static_cast<size_t>(n), cudaMemcpyDeviceToDevice,
                                         stream));
    }

    // Keeps the last window's first n tokens.
    void accept(Slot& s, int n) {
        if (!s.window_open || n < 1 || n > s.window)
            throw Error("accept() keeps 1 to " + std::to_string(s.window) + " tokens of the last window, once, not " +
                        std::to_string(n) + ".");
        commit(s, n);
    }

    void decode(Slot& s, int32_t token) {
        verify(s, std::span(&token, 1));
        const std::lock_guard on(gpu);
        commit(s, 1);
    }

    // Before a slot's prefill(): it is done with its last window's columns, and the chunk's buffers become its own once
    // no other slot's are in them and no chunk time is owed. Returns whether other slots decode.
    bool own_chunk(Slot& s) {
        {
            const std::lock_guard on(gpu);
            if (s.window_open)  // kept whole, while no other window can run
                commit(s, s.window);
            wait_commit();  // the chunk reads the state the commit writes
        }
        std::unique_lock lock(batch);
        release(s);
        batch_moved.wait(lock, [&] { return chunk_owner == nullptr && (owed <= 0 || !decoding(s)); });
        chunk_owner = &s;
        return decoding(s);
    }

    // After a chunk of `ms` that ran while other slots decoded (`contended`), or not.
    void chunk_done(bool contended, double ms) {
        const std::lock_guard lock(batch);
        owed = contended ? owed + ms : 0;
    }

    // Another slot waits in verify() or will come back to it (`batch` held).
    bool decoding(const Slot& s) const {
        return std::any_of(slots.begin(), slots.end(),
                           [&](const auto& o) { return o.get() != &s && (o->waiting || o->holding); });
    }

    // After a window: the experts it read from the SSD, still in the staging buffers, are swapped in (swap_staged).
    void swap_missed() { swap_staged(store->staged(), false); }

    // Up to the window's swap budget (swaps_per_window, less the swaps it has made) of `staged` take the slots of their
    // layers' least recently routed experts. After the window on the main thread, or, with Options::swap_when_full,
    // on the I/O thread when the staging fills (their layers are done for this window).
    void swap_staged(std::span<const runtime::ExpertStore::Staged> staged, bool full) {
        const auto start = Clock::now();
        const std::lock_guard lock(swap_mutex);
        const int cap = swaps_per_window - swapped_in_window;
        if (staged.empty() || cap <= 0)
            return;
        std::vector<std::pair<int, int>> missed;
        for (const runtime::ExpertStore::Staged& s : staged)
            missed.push_back({s.layer, s.expert});
        // the stamps of the layers that missed, in host memory (the CPU reads the mapped array slowly)
        const std::span<const uint32_t> stamps = store->stamps();
        const size_t row = static_cast<size_t>(cfg.n_expert);
        for (const auto& [layer, expert] : missed)
            std::copy_n(stamps.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(layer) * row), row,
                        stamps_cache.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(layer) * row));
        const uint32_t now = window_stamp.load(std::memory_order_acquire);  // the gate's stamp for this window
        for (const Swap& w : online_swaps(residency, missed, now, cap)) {
            const auto it = std::find_if(staged.begin(), staged.end(),
                                         [&](const auto& s) { return s.layer == w.layer && s.expert == w.in; });
            store->swap_in(*it, w.out, full);
            ++times.swaps;
            times.swaps_when_full += full ? 1 : 0;
            ++swapped_in_window;
        }
        if (!full)
            store->end_swaps();
        times.swap_ms += ms(Clock::now() - start);
    }
};

namespace {
// A call of the decode loop, which does not throw (CONTRIBUTING.md): a failure becomes the slot's error. A window's
// call returns false at once when the slot was cancelled since its last one.
template <class S, class F>
bool no_throw(S& s, bool window, F&& f) noexcept {
    if (window && (s.cancelled = s.cancel_requested.exchange(false))) {
        s.error = "The request was cancelled between windows.";
        return false;
    }
    try {
        s.error.clear();
        f();
        return true;
    } catch (const std::exception& e) {
        s.error = e.what();
        return false;
    }
}
}  // namespace

Model::Model(const Options& options) : impl_(std::make_shared<Impl>(options)) {}

Model::Model(Model& first, int slot) : impl_(first.impl_), slot_(slot) {
    if (slot < 1 || slot >= static_cast<int>(impl_->slots.size()))
        throw Error("Slot " + std::to_string(slot) + " is not one of the model's other " +
                    std::to_string(impl_->slots.size() - 1) + " (Options::slots).");
}

Model::~Model() = default;

const Config& Model::config() const noexcept {
    return impl_->cfg;
}

const Budget& Model::budget() const noexcept {
    return impl_->budget;
}

DecodeTimes Model::decode_times() const noexcept {
    const std::lock_guard on(impl_->gpu);
    DecodeTimes t = impl_->times;
    if (impl_->store) {
        t.expert_reads = impl_->store->read_ms();
        t.ple_hedged = impl_->ple->hedged_reads();
    }
    return t;
}

ExpertStats Model::expert_stats() const {
    const std::lock_guard on(impl_->gpu);
    if (!impl_->store)
        return {};  // a dense model
    const auto [hits, misses] = impl_->store->hits_and_misses();
    return {impl_->budget.resident + impl_->budget.added + impl_->tenants_now,
            impl_->budget.experts,
            hits + impl_->prefill_hits,
            misses + impl_->prefill_misses,
            impl_->store->hedged_reads(),
            impl_->tenants_now,
            impl_->prefill_reads_n};
}

RouteCounts Model::route_counts() const {
    const std::lock_guard on(impl_->gpu);
    RouteCounts c;
    c.n_layer = impl_->cfg.n_layer;
    c.n_expert = impl_->cfg.n_expert;
    if (impl_->store)
        c.counts = impl_->store->read_route_counts();
    return c;
}

int Model::position() const noexcept {
    return static_cast<int>(impl_->at(slot_).history.size());
}

bool Model::decode(int32_t token) noexcept {
    auto& s = impl_->at(slot_);
    return no_throw(s, true, [&] { impl_->decode(s, token); });
}

bool Model::verify(std::span<const int32_t> tokens, std::span<const float> gains) noexcept {
    auto& s = impl_->at(slot_);
    return no_throw(s, true, [&] { impl_->verify(s, tokens, gains); });
}

int Model::window_columns() const noexcept {
    return impl_->at(slot_).window;
}

bool Model::prefill(std::span<const int32_t> tokens, std::span<int32_t> predictions, std::span<const float* const> rows,
                    const kernels::SamplingParams* draws, std::span<const int32_t> parent) noexcept {
    auto& s = impl_->at(slot_);
    return no_throw(s, true, [&] {
        const bool contended = impl_->own_chunk(s);
        std::unique_lock on(impl_->gpu);
        const auto start = std::chrono::steady_clock::now();
        impl_->prefill(s, tokens, predictions, rows, draws, parent);
        const double took = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        on.unlock();
        impl_->chunk_done(contended, took);
    });
}

int Model::copy_window_limit() const noexcept {
    return impl_->copy_window_limit();
}

bool Model::draft_chunk(const DraftWeights& w, bool pooled, int position, int n, uint16_t* keys,
                        uint16_t* values) const {
    const auto lock = stream_lock();
    const Config& cfg = config();
    const Layer& L = w.layer;
    const int E = cfg.n_embd, HCD = E * cfg.hc, LR = cfg.hc_rank;
    const auto& c = impl_->chunk;
    const auto s = stream();
    const auto& slot = impl_->at(slot_);
    if (slot_count() != 1 || !impl_->chunk_device || impl_->chunk_tenants || n >= impl_->chunk_cap ||
        slot.window_start != static_cast<size_t>(position) ||
        slot.history.size() <= slot.window_start + static_cast<size_t>(n) || E != 2048 || cfg.hc != 4 ||
        cfg.n_head_kv * cfg.head_dim > E || !kernels::gemm_q8_collapse_supports(L.hc_attn_up.type, LR, E, cfg.hc))
        return false;
    for (const Matrix* m : {&w.fc_hidden, &w.fc_embedding, &L.hc_attn_down, &L.wk, &L.wv})
        if (m->type != Type::Q8_0)
            return false;
    if (kernels::q8_columns_bytes(E / 32, n * cfg.hc) > chunk_workspace_bytes(cfg, impl_->chunk_cap))
        return false;

    // Each operation reuses the same quantized input buffer. The normalized hidden
    // streams occupy n * hc columns of width E, the same space as n columns of width HCD.
    auto pack = [&](const float* x, int width, int cols) {
        kernels::quantize_q8(x, int64_t{width} * cols, c.q8_wide, s);
        auto a = kernels::q8_columns_at(c.q8_columns, width / 32, cols);
        kernels::q8_to_columns(c.q8_wide, a, s);
        return a;
    };
    auto mm = [&](const Matrix& m, const kernels::Q8Columns& a, float* y) {
        kernels::gemm_q8(m.type, m.data, m.rows, m.cols, a, y, s);
    };
    // The known next-token embeddings start in row one.
    kernels::rms_norm(c.embd + E, E, w.enorm, 0, nullptr, 0, c.mixed, E, E, 1, cfg.eps, s, n);
    mm(w.fc_embedding, pack(c.mixed, E, n), c.out);
    if (pooled)
        kernels::rms_norm(c.res, HCD, w.hnorm, 0, nullptr, 0, c.xn, HCD, HCD, 1, cfg.eps, s, n);
    else
        kernels::rms_norm(c.res, E, w.hnorm, E, nullptr, 0, c.xn, E, E, cfg.hc, cfg.eps, s, n);
    // The trunk has already committed its PLE history. Keep the original residuals for the final
    // draft window and for any other draft variants.
    mm(w.fc_hidden, pack(c.xn, E, n * cfg.hc), c.ple_x);
    TORCH_CUDA_CHECK(
        cudaMemsetAsync(c.inject, 0, sizeof(float) * static_cast<size_t>(n) * static_cast<size_t>(cfg.hc), s));
    const auto wide = kernels::q8_columns_at(c.q8_columns, HCD / 32, n);
    kernels::hc_combine_norm_columns(c.ple_x, c.out, c.inject, L.hc_attn_norm, cfg.eps, wide, c.hc_gate, s);
    mm(L.hc_attn_down, wide, c.lo);
    kernels::silu_scale(c.lo, LR, 1.0f / static_cast<float>(cfg.hc), s, n);
    kernels::gemm_q8_collapse(L.hc_attn_up.data, LR, pack(c.lo, LR, n), nullptr, {c.ple_x, L.hc_attn_norm, c.hc_gate},
                              c.mixed, c.q8, E, s);
    // The embedding projection and the low-rank mixer have finished. Use the two
    // E-wide output buffers for the keys and values.
    const auto kv = kernels::q8_columns_at(c.q8_columns, E / 32, n);
    kernels::q8_to_columns(c.q8, kv, s);
    mm(L.wk, kv, c.out);
    mm(L.wv, kv, c.ple_embd);
    kernels::qk_norm_rope_store(nullptr, 0, nullptr, c.out, L.k_norm, c.ple_embd, keys, values, 0, cfg.n_head_kv,
                                cfg.n_rot, c.pos, cfg.rope_base, cfg.eps, n, s, nullptr, mrope());
    TORCH_CUDA_CHECK(cudaStreamSynchronize(s));
    TORCH_CUDA_CHECK(cudaGetLastError());
    return true;
}

void Model::stage_residuals(int first, int n) {
    const std::lock_guard on(impl_->gpu);
    impl_->stage_residuals(impl_->at(slot_), first, n);
}

bool Model::accept(int n) noexcept {
    auto& s = impl_->at(slot_);
    return no_throw(s, false, [&] {
        const std::lock_guard on(impl_->gpu);
        impl_->accept(s, n);
    });
}

std::span<const float> Model::logits(int column) const noexcept {
    const auto& s = impl_->at(slot_);
    if (!s.logits || column < 0 || column >= s.window)
        return {};
    const size_t n = static_cast<size_t>(impl_->cfg.n_vocab);
    return {s.logits + static_cast<size_t>(column) * n, n};
}

int32_t Model::argmax(int column) const noexcept {
    const auto& s = impl_->at(slot_);
    return column >= 0 && column < s.window ? s.argmax[column].index : -1;
}

std::vector<int32_t> Model::sample(const kernels::SamplingParams& params, int first, int n) {
    const std::lock_guard on(impl_->gpu);
    return impl_->sample(impl_->at(slot_), params, first, n);
}

std::span<int32_t> Model::history_counts() noexcept {
    return {impl_->at(slot_).sampling_host, static_cast<size_t>(impl_->cfg.n_vocab)};
}

std::span<uint32_t> Model::allowed() {
    auto& s = impl_->at(slot_);
    const size_t words = (static_cast<size_t>(impl_->cfg.n_vocab) + 31) / 32;
    if (!s.allowed) {
        void* h = nullptr;
        TORCH_CUDA_CHECK(
            cudaHostAlloc(&h, words * sizeof(uint32_t) + (kernels::kArgmaxBlocks + 1) * sizeof(kernels::ArgmaxResult),
                          cudaHostAllocMapped));
        s.allowed = static_cast<uint32_t*>(h);
        TORCH_CUDA_CHECK(cudaHostGetDevicePointer(&h, s.allowed, 0));
        s.allowed_device = static_cast<uint32_t*>(h);
    }
    return {s.allowed, words};
}

void Model::constrain(int column) {
    const auto on = stream_lock();  // it rewrites the window's logits: after accept()'s replay, if one runs
    impl_->constrain(impl_->at(slot_), column);
}

void Model::bias(int column, std::span<const int32_t> ids, std::span<const float> values) {
    const auto on = stream_lock();  // it rewrites the window's logits, as constrain() does
    impl_->bias(impl_->at(slot_), column, ids, values);
}

std::span<const kernels::LogprobResult> Model::logprobs(int first, int n, std::span<const int32_t> tokens, int top,
                                                        bool kept) {
    const std::lock_guard on(impl_->gpu);
    return impl_->logprobs(impl_->at(slot_), first, n, tokens, top, kept);
}

void Model::set_logprobs(int top) noexcept {
    impl_->at(slot_).lp_top = top;
}

std::span<const kernels::LogprobResult> Model::chunk_logprobs() const noexcept {
    const auto& s = impl_->at(slot_);
    return {s.lp, static_cast<size_t>(s.lp_count)};
}

void Model::keep_logits(int column) {
    const std::lock_guard on(impl_->gpu);
    impl_->keep_logits(impl_->at(slot_), column);
}

const std::string& Model::error() const noexcept {
    return impl_->at(slot_).error;
}

void Model::set_swaps_per_window(int n) noexcept {
    impl_->swaps_per_window = std::max(n, 0);
}

int Model::lend_chunk(bool early) {
    return impl_->lend_chunk(early);
}

const Weights& Model::weights() const noexcept {
    return *impl_->weights;
}

CUstream_st* Model::stream() const noexcept {
    return impl_->stream;
}

const float* Model::taps() const noexcept {
    return impl_->tap_rows;
}

int Model::taps_position() const noexcept {
    return impl_->tap_pos0;
}

int Model::taps_count() const noexcept {
    return impl_->tap_count;
}

void Model::set_taps_from(int position) noexcept {
    impl_->tap_from = position;
}

const float* Model::residual(int column) const noexcept {
    return impl_->at(slot_).residual +
           static_cast<size_t>(column) * static_cast<size_t>(impl_->cfg.hc) * static_cast<size_t>(impl_->cfg.n_embd);
}

void Model::reset() {
    const std::lock_guard on(impl_->gpu);
    impl_->reset(impl_->at(slot_));
}

int Model::prefill_end() const noexcept {
    return impl_->at(slot_).snapshot_at;
}

void Model::rewind() {
    const std::lock_guard on(impl_->gpu);
    impl_->rewind(impl_->at(slot_));
}

void Model::reclaim(int n) {
    const std::lock_guard on(impl_->gpu);
    auto& m = *impl_;
    if (m.lend_regions.empty() || m.lend_mark >= n)
        return;
    TORCH_CUDA_CHECK(cudaStreamSynchronize(m.stream));  // nothing still reads the lent experts
    m.store->before_window();                           // swaps still queued land first
    while (m.lend_mark < std::min(n, m.context))
        m.unlend();
}

int Model::context() const noexcept {
    return impl_->at(slot_).context;
}

bool Model::paged() const noexcept {
    return impl_->kv_rows > 0;
}

int Model::rows() const noexcept {
    const auto& s = impl_->at(slot_);
    return s.pages.empty() ? s.context : s.held * kernels::kKvPageRows;
}

bool Model::hold(int n) {
    auto& s = impl_->at(slot_);
    return s.pages.empty() || impl_->hold(s, n);
}

void Model::release(int n) {
    auto& s = impl_->at(slot_);
    if (!s.pages.empty())
        impl_->release(s, n);
}

int Model::free_rows() const noexcept {
    const std::lock_guard lock(impl_->pages_mutex);
    return static_cast<int>(impl_->free_pages.size()) * kernels::kKvPageRows;
}

std::span<uint8_t> Model::checkpoint_state() const noexcept {
    return {impl_->at(slot_).snapshot, impl_->snapshot_bytes()};
}

std::span<uint8_t> Model::checkpoint_residual() const noexcept {
    return {reinterpret_cast<uint8_t*>(impl_->at(slot_).residual), sizeof(float) * impl_->cfg.hc * impl_->cfg.n_embd};
}

void Model::checkpoint_rows(int first, int end, std::vector<std::span<uint8_t>>& out) const {
    if (first < 0 || end < first || end > context())
        throw Error("The checkpoint exceeds the active cache rows.");
    const auto& s = impl_->at(slot_);
    const auto& b = s.st;
    if (!s.pages.empty() && end > s.held * kernels::kKvPageRows)
        throw Error("The checkpoint exceeds the slot's KV pages.");
    const size_t row = static_cast<size_t>(impl_->cfg.n_head_kv) * impl_->cfg.head_dim;
    const auto add = [&](uint16_t* data, int a, int z, size_t width) {
        if (data && z > a)
            out.emplace_back(reinterpret_cast<uint8_t*>(data + a * width), (z - a) * width * sizeof(uint16_t));
    };
    // K/V rows [a, z): paged, a range per page, split where the positions' pages are, so every slot's list of the
    // same positions has the same sizes (copies between slots pair them)
    const auto add_rows = [&](uint16_t* data, int a, int z) {
        if (s.pages.empty())
            return add(data, a, z, row);
        constexpr int P = kernels::kKvPageRows;
        for (int at = a; at < z; at = (at / P + 1) * P) {
            const int page = s.pages[static_cast<size_t>(at / P)], to = std::min(z, (at / P + 1) * P);
            add(data, page * P + at % P, page * P + at % P + (to - at), row);
        }
    };
    for (size_t l = 0; l < b.k_cache.size(); ++l) {
        add_rows(b.k_cache[l], first, end);
        add_rows(b.v_cache[l], first, end);
        if (!b.idx_pool.empty())
            add(b.idx_pool[l], first / kernels::kIndexPool, end / kernels::kIndexPool, kernels::kIndexDim);
    }
}

void Model::restore_checkpoint(std::span<const int32_t> ids) {
    if (ids.empty() || ids.size() > static_cast<size_t>(context()))
        throw Error("The checkpoint position exceeds the active cache rows.");
    auto& s = impl_->at(slot_);
    s.history.assign(ids.begin(), ids.end());
    for (int32_t& id : s.history)  // an image's positions (the caller's negative ids) hold the image token
        if (id < 0)
            id = impl_->cfg.image_token;
    s.snapshot_at = static_cast<int>(ids.size());
    const std::lock_guard on(impl_->gpu);
    impl_->rewind(s);
}

void Model::set_images(std::span<const ImageSpan> images) {
    const std::lock_guard on(impl_->gpu);
    impl_->set_images(impl_->at(slot_), images);
}

const kernels::Mrope* Model::mrope() const noexcept {
    return impl_->at(slot_).mrope;
}

void Model::cancel() noexcept {
    impl_->at(slot_).cancel_requested = true;
}

void Model::leave() noexcept {
    impl_->leave(impl_->at(slot_));
}

bool Model::shared() const {
    return others() > 0;
}

int Model::slot_count() const noexcept {
    return static_cast<int>(impl_->slots.size());
}

void Model::gather(void* job, const std::function<void(std::span<void* const>)>& run) const {
    impl_->gather(impl_->at(slot_), job, run);
}

int Model::others() const {
    return impl_->others(impl_->at(slot_));
}

std::unique_lock<std::mutex> Model::stream_lock() const {
    std::unique_lock on(impl_->gpu);
    impl_->wait_commit();
    return on;
}

std::unique_lock<std::mutex> Model::draft_lock() const {
    return std::unique_lock(impl_->gpu);
}

bool Model::cancelled() const noexcept {
    return impl_->at(slot_).cancelled;
}

}  // namespace torch::model

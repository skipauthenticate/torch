#include "model/draft.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "core/cuda_check.h"
#include "core/error.h"
#include "formats/dequant.h"
#include "gguf/gguf.h"
#include "kernels/attention/attention.h"
#include "kernels/gemm/gemm.h"
#include "kernels/gemv/gemv.h"
#include "kernels/hc/hc.h"
#include "kernels/moe/moe.h"
#include "kernels/norm/norm.h"
#include "kernels/sampling/argmax.h"
#include "kernels/sampling/bounded_argmax.h"
#include "model/block_draft.h"
#include "model/config.h"
#include "model/model.h"
#include "model/weights.h"
#include "runtime/direct_io.h"

namespace torch::model {
namespace {

using kernels::BlockQ8;

constexpr int kMaxDepth = 64;
constexpr int kReadThreads = 16;

// Lays out device buffers in one allocation; the dry run (no base) only adds up the bytes.
class Layout {
public:
    explicit Layout(uint8_t* base) : base_(base) {}
    template <class T>
    T* take(size_t count) {
        T* at = base_ ? reinterpret_cast<T*>(base_ + used_) : nullptr;
        used_ += (count * sizeof(T) + 255) / 256 * 256;
        return at;
    }
    uint64_t used() const noexcept { return used_; }

private:
    uint8_t* base_;
    uint64_t used_ = 0;
};

// The rows of a draft K/V cache: a ring (row = position % rows) of the last kDraftWindow positions at most.
int ring_rows(int context) {
    return std::min(context, kDraftWindow);
}

// The draft's device memory: a K/V cache per variant first (zeroed with `zeros` at start), the inputs of an extend's
// columns (embedding and positions per column), then the activations: kMaxColumns columns of those the KV-only pass
// uses (it runs an extend's positions as columns), `full` columns of the rest (1, or kMaxColumns with several slots:
// the slots' full passes at once, Impl::run_jobs).
struct Buffers {
    std::vector<uint16_t*> k_cache, v_cache;  // per variant: [ring_rows][kv heads x head dim], F16
    float* zeros;                             // hc zeros: the inject that adds e to every stream with weight 1
    uint64_t zeroed = 0;
    int32_t* pos;  // [3][kMaxColumns]: positions, their ring rows, and the last ring row attention reads
    float* embd;   // [kMaxColumns][n_embd]
    float *res, *xn, *lo, *hc_gate, *mixed, *inject, *out, *en, *e, *n;
    float *q, *k, *v, *attn, *attn_scratch;
    float *router, *weights, *hx, *y, *shared_g, *shared_u, *shared_h, *shared_y, *shared_gate;
    int32_t* ids;
    const uint8_t** table;  // the routed experts' matrices: k gate, k up, k down
    // One column's tables for the fused expert launches (moe_gate_up, moe_down): each expert in column 0 at its rank.
    uint8_t* columns;
    int8_t* rank;
    int32_t* count;
    float *logits, *prob;
    kernels::ArgmaxResult *best, *scratch;
    BlockQ8 *q8, *q8_h;
    void* head_input;  // kernels::head_argmax's prepared columns

    void lay_out(Layout& d, const Config& c, int context, size_t variants, size_t full) {
        const size_t E = static_cast<size_t>(c.n_embd), HCD = static_cast<size_t>(c.hc) * E;
        const size_t KV = static_cast<size_t>(c.n_head_kv * c.head_dim),
                     HD = static_cast<size_t>(c.n_head * c.head_dim);
        const size_t K = static_cast<size_t>(c.n_expert_used), FF = static_cast<size_t>(c.n_ff_expert);
        const size_t SH = static_cast<size_t>(c.n_ff_shared);
        k_cache.assign(variants, nullptr);
        v_cache = k_cache;
        const size_t rows = static_cast<size_t>(ring_rows(context));
        for (size_t i = 0; i < variants; ++i) {
            k_cache[i] = d.take<uint16_t>(rows * KV);
            v_cache[i] = d.take<uint16_t>(rows * KV);
        }
        constexpr size_t C = kMaxColumns;
        zeros = d.take<float>(static_cast<size_t>(c.hc) * C);
        zeroed = d.used();
        pos = d.take<int32_t>(3 * kMaxColumns), embd = d.take<float>(kMaxColumns * E);
        res = d.take<float>(HCD * C), xn = d.take<float>(HCD * C);
        lo = d.take<float>(static_cast<size_t>(c.hc_rank) * C), hc_gate = d.take<float>(HCD * C);
        mixed = d.take<float>(E * C);
        inject = d.take<float>(static_cast<size_t>(c.hc) * full), out = d.take<float>(E * full);
        en = d.take<float>(E * C), e = d.take<float>(E * C), n = d.take<float>(HCD * C);
        q = d.take<float>(2 * HD * full), k = d.take<float>(KV * C), v = d.take<float>(KV * C);
        attn = d.take<float>(HD * full);
        const int64_t scratch_floats = kernels::attention_scratch_floats(c.n_head, static_cast<int>(rows), 1);
        attn_scratch = d.take<float>(static_cast<size_t>(scratch_floats));
        router = d.take<float>(static_cast<size_t>(c.n_expert) * full), weights = d.take<float>(K * full);
        hx = d.take<float>(K * FF * full), y = d.take<float>(K * E);
        shared_g = d.take<float>(SH), shared_u = d.take<float>(SH), shared_h = d.take<float>(SH * full);
        shared_y = d.take<float>(E), shared_gate = d.take<float>(full);
        ids = d.take<int32_t>(K * full), table = d.take<const uint8_t*>(3 * K * full);
        columns = d.take<uint8_t>(K), rank = d.take<int8_t>(K * kMaxColumns), count = d.take<int32_t>(1);
        logits = d.take<float>(static_cast<size_t>(c.n_vocab) * full), prob = d.take<float>(full);
        best = d.take<kernels::ArgmaxResult>(full);
        scratch = d.take<kernels::ArgmaxResult>(kernels::kArgmaxBlocks * full);
        q8 = d.take<BlockQ8>(std::max(HCD, HD) * C / 32), q8_h = d.take<BlockQ8>(K * FF / 32 * full);
        head_input = d.take<uint8_t>(kernels::head_input_bytes(static_cast<int>(full)));
    }
};

// Pinned host memory: the columns' embeddings the CPU dequantizes and their positions, and the argmax with its
// probability.
struct Host {
    float* embd;   // [kMaxColumns][n_embd]
    int32_t* pos;  // [3][kMaxColumns], as Buffers::pos
    kernels::ArgmaxResult* best;
    float* prob;

    static uint64_t bytes(const Config& c, uint64_t full) {
        return kMaxColumns * (static_cast<uint64_t>(c.n_embd) * sizeof(float) + 3 * sizeof(int32_t)) +
               full * (sizeof(kernels::ArgmaxResult) + sizeof(float));
    }
    void lay_out(uint8_t* at, const Config& c, size_t full) {
        embd = reinterpret_cast<float*>(at);
        pos = reinterpret_cast<int32_t*>(embd + static_cast<size_t>(kMaxColumns) * static_cast<size_t>(c.n_embd));
        best = reinterpret_cast<kernels::ArgmaxResult*>(pos + 3 * kMaxColumns);
        prob = reinterpret_cast<float*>(best + full);
    }
};

// The head rows a variant's drafts' probability counts (DraftVariant::counted_rows).
int counted(const DraftVariant& v) {
    return v.counted_rows > 0 ? v.counted_rows : v.head_rows;
}

int max_head_rows(const std::vector<DraftVariant>& variants) {
    int rows = 0;
    for (const DraftVariant& v : variants)
        rows = std::max(rows, v.head_rows);
    return rows;
}

uint64_t device_bytes(const Config& c, int context, size_t variants, size_t full) {
    Layout dry(nullptr);
    Buffers b;
    b.lay_out(dry, c, context, variants, full);
    return dry.used();
}

// The columns of full passes a draft lays out: all slots' at once with several (Draft::Impl::run_jobs).
size_t full_columns(int slots) {
    return slots > 1 ? kMaxColumns : 1;
}

}  // namespace

struct Draft::Impl {
    const Model& trunk;
    const Config& cfg;
    const Weights& tw;  // the trunk's: the token embedding and the output head
    cudaStream_t stream;
    int context;
    std::shared_ptr<DraftWeights> w;  // the slots' drafts share it, and the head rows
    std::vector<DraftVariant> variants;
    std::vector<int32_t> vocab;  // head row -> token id, for variants with head_rows > 0
    Matrix head;                 // those rows of the output head, gathered at load
    bool planar = false;         // head re-laid for gemv_q6k_planar (Q6_K rows)
    bool split = false;          // head re-laid for kernels::head_argmax (Q8_0 rows, with room for its estimates)
    std::shared_ptr<uint8_t> head_data;
    Buffers b;
    Host hb{};
    uint8_t* device = nullptr;
    uint8_t* host = nullptr;
    // The passes run as CUDA graphs recorded at first use: per variant, the extends of 1 to kMaxColumns positions
    // (KV-only, and KV-only but a full last pass) and the depth step. TORCH_EAGER=1 launches kernel by kernel instead
    // (the same result, bit for bit).
    const bool eager = std::getenv("TORCH_EAGER") != nullptr;
    std::vector<cudaGraphExec_t> graphs;
    // With several slots: the full passes of the slots' jobs at once in this draft's buffers, a graph per layout
    // (run_jobs' key).
    const size_t full_cols = full_columns(trunk.slot_count());
    std::map<std::vector<int>, cudaGraphExec_t> batch_graphs;

    Impl(const Model& m, const std::filesystem::path& path, std::vector<DraftVariant> vs, std::vector<int32_t> ids,
         int ctx)
        : trunk(m),
          cfg(m.config()),
          tw(m.weights()),
          stream(m.stream()),
          context(ctx),
          variants(std::move(vs)),
          vocab(std::move(ids)) {
        if (variants.empty())
            throw Error("Give at least one draft variant.");
        for (const DraftVariant& v : variants)
            if (v.counted_rows < 0 || v.counted_rows > v.head_rows)
                throw Error("A draft variant counts at most the head rows it scores (and none without head rows).");
        const int rows = max_head_rows(variants);
        if (rows > static_cast<int>(vocab.size()) || rows > cfg.n_vocab)
            throw Error("A draft head of " + std::to_string(rows) +
                        " rows needs that many token ids in the draft vocabulary; it has " +
                        std::to_string(vocab.size()) + ".");
        std::vector<bool> seen(static_cast<size_t>(cfg.n_vocab));
        for (int i = 0; i < rows; ++i) {
            const int32_t id = vocab[static_cast<size_t>(i)];
            if (id < 0 || id >= cfg.n_vocab || seen[static_cast<size_t>(id)])
                throw Error("The draft vocabulary must list distinct token ids below " + std::to_string(cfg.n_vocab) +
                            "; " + std::to_string(id) + " is out of range or repeated.");
            seen[static_cast<size_t>(id)] = true;
        }
        {
            const gguf::File file = gguf::File::open(path);
            const runtime::DirectFile direct(path);
            runtime::ReadPool pool(kReadThreads);
            w = std::make_shared<DraftWeights>(cfg, file, direct, pool);
        }
        allocate();
        if (rows > 0) {  // the output head's rows of the listed ids, in that order
            const Matrix& out = tw.output;
            const uint64_t rb = out.row_bytes();
            void* hd = nullptr;
            TORCH_CUDA_CHECK(cudaHostAlloc(&hd, rb * static_cast<uint64_t>(rows), cudaHostAllocMapped));
            head_data.reset(static_cast<uint8_t*>(hd), [](uint8_t* p) { cudaFreeHost(p); });
            // a pass of the slots' drafts is a launch of up to slot_count() columns (run_jobs)
            planar = out.type == Type::Q6_K && kernels::q6k_planar_supports(out.cols, trunk.slot_count());
            split = out.type == Type::Q8_0 && out.cols == kernels::kOutputWidth && 2 * rows <= cfg.n_vocab;
            for (int i = 0; i < rows; ++i) {
                const uint8_t* row = out.data + rb * static_cast<uint64_t>(vocab[static_cast<size_t>(i)]);
                if (planar)
                    kernels::q6k_planar(row, out.cols, i, rows, head_data.get());
                else if (split)
                    kernels::split_head(row, i, rows, head_data.get());
                else
                    std::memcpy(head_data.get() + rb * static_cast<uint64_t>(i), row, rb);
            }
            head = {out.type, rows, out.cols, head_data.get()};
        }
        TORCH_CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    // Another slot's (Options::slots): first's weights and head rows, its own caches and activations.
    Impl(const Impl& first, const Model& m)
        : trunk(m),
          cfg(m.config()),
          tw(m.weights()),
          stream(m.stream()),
          context(m.context()),
          w(first.w),
          variants(first.variants),
          vocab(first.vocab),
          head(first.head),
          planar(first.planar),
          split(first.split),
          head_data(first.head_data) {
        allocate();
        TORCH_CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    // The K/V caches (zeroed) and activations on the GPU, the pinned host slots, and the fused expert launches' one
    // column tables.
    void allocate() {
        void* d = nullptr;
        const uint64_t bytes = device_bytes(cfg, context, variants.size(), full_cols);
        TORCH_CUDA_CHECK(cudaMalloc(&d, bytes));
        device = static_cast<uint8_t*>(d);
        Layout layout(device);
        b.lay_out(layout, cfg, context, variants.size(), full_cols);
        TORCH_CUDA_CHECK(cudaMemsetAsync(device, 0, b.zeroed, stream));
        void* h = nullptr;
        TORCH_CUDA_CHECK(cudaHostAlloc(&h, Host::bytes(cfg, full_cols), cudaHostAllocDefault));
        host = static_cast<uint8_t*>(h);
        hb.lay_out(host, cfg, full_cols);
        const int K = cfg.n_expert_used;
        const std::vector<uint8_t> columns(static_cast<size_t>(K), 1);
        std::vector<int8_t> rank(static_cast<size_t>(K) * kMaxColumns, -1);
        for (int u = 0; u < K; ++u)
            rank[static_cast<size_t>(u) * kMaxColumns] = static_cast<int8_t>(u);
        TORCH_CUDA_CHECK(cudaMemcpyAsync(b.columns, columns.data(), columns.size(), cudaMemcpyHostToDevice, stream));
        TORCH_CUDA_CHECK(cudaMemcpyAsync(b.rank, rank.data(), rank.size(), cudaMemcpyHostToDevice, stream));
        TORCH_CUDA_CHECK(cudaMemcpyAsync(b.count, &K, sizeof K, cudaMemcpyHostToDevice, stream));
        TORCH_CUDA_CHECK(cudaStreamSynchronize(stream));  // `columns` and `rank` are read before they go
    }

    ~Impl() {
        cudaStreamSynchronize(stream);
        for (cudaGraphExec_t g : graphs)
            if (g)
                cudaGraphExecDestroy(g);
        for (const auto& [key, g] : batch_graphs)
            cudaGraphExecDestroy(g);
        if (device)
            cudaFree(device);
        if (host)
            cudaFreeHost(host);
    }

    // y = m . x for `columns` vectors x (back to back, as are their results), the weights read once: BF16 weights take
    // x as F32, quantized ones x quantized into b.q8, unless `quantized` says the kernel that wrote x already put it
    // there (hc_collapse for b.mixed).
    void matvec(const Matrix& m, const float* x, float* y, bool quantized = false, int columns = 1) {
        if (m.type == Type::BF16) {
            kernels::gemv_bf16(m.data, m.rows, m.cols, x, y, stream, columns);
            return;
        }
        if (!quantized)
            kernels::quantize_q8(x, int64_t{m.cols} * columns, b.q8, stream);
        kernels::gemv_q8(m.type, m.data, m.rows, m.cols, b.q8, y, stream, columns);
    }

    // A hyper-connection mixer on b.res of `columns` slots, as the trunk's: `out` weighted by `weights` (the previous
    // block's b.out and b.inject, or b.e and b.zeros: weight 2 sigmoid(0) = 1 on every stream) is added first, in the
    // norm's launch; then this mixer's inject (when given), and b.mixed (with b.q8) for the block.
    void mix(const float* norm, const Matrix& down, const Matrix& up, const Matrix* inject, const float* out,
             const float* weights, int columns = 1) {
        const int E = cfg.n_embd;
        // Q8_0 down rows (the inject rows merged after them) and up rows: the trunk's two launches, bitwise the
        // products, the SiLU and the collapse below (kernels/gemv/gemv.h), on xn's Q8 blocks from the norm.
        const bool merged = inject == nullptr || (inject->type == Type::Q8_0 && inject->cols == down.cols &&
                                                  inject->data == down.data + down.row_bytes() * down.rows);
        const bool fused = down.type == Type::Q8_0 && up.type == Type::Q8_0 && merged &&
                           (up.cols == 256 || up.cols == 320) && cfg.hc == 4;
        kernels::hc_combine_norm(b.res, out, weights, norm, b.xn, E, cfg.hc, cfg.eps, stream, columns,
                                 fused ? b.q8 : nullptr);
        if (fused) {
            kernels::mixer_down_q8(down.data, nullptr, down.rows, inject ? inject->rows : 0, down.cols, b.q8, b.xn,
                                   b.lo, b.inject, 1.0f / static_cast<float>(cfg.hc), columns, stream);
            kernels::mixer_up_q8(up.data, E, up.cols, b.lo, b.xn, b.mixed, b.q8, columns, stream);
            return;
        }
        if (inject)
            matvec(*inject, b.xn, b.inject, false, columns);
        matvec(down, b.xn, b.lo, false, columns);
        kernels::silu_scale(b.lo, cfg.hc_rank, 1.0f / static_cast<float>(cfg.hc), stream, columns);
        matvec(up, b.lo, b.hc_gate, false, columns);
        kernels::hc_collapse(b.xn, b.hc_gate, b.mixed, b.q8, E, cfg.hc, stream, columns);
    }

    // Products of b.mixed (in b.q8 as the mixer quantized it) for `columns` slots: one launch when every format
    // allows, each row bitwise its own product (gemv_q8_group).
    void products(std::initializer_list<std::pair<const Matrix*, float*>> parts, int columns = 1) {
        if (parts.size() <= 4 && std::all_of(parts.begin(), parts.end(),
                                             [](const auto& p) { return kernels::gemv_q8_groups(p.first->type); })) {
            kernels::Q8Part group[4];
            int n = 0;
            for (const auto& [m, y] : parts)
                group[n++] = {m->type, m->data, m->rows, y};
            kernels::gemv_q8_group(group, n, cfg.n_embd, b.q8, false, stream, columns);
            return;
        }
        for (const auto& [m, y] : parts)
            matvec(*m, b.mixed, y, true, columns);
    }

    void attention(const Layer& L, uint16_t* k_cache, uint16_t* v_cache, const int32_t* pos) {
        const int D = cfg.head_dim, H = cfg.n_head, HKV = cfg.n_head_kv;
        products({{&L.wq, b.q}, {&L.wk, b.k}, {&L.wv, b.v}});  // q: per head [q | gate]
        kernels::qk_norm_rope_store(b.q, 2 * D, L.q_norm, b.k, L.k_norm, b.v, k_cache, v_cache, H, HKV, cfg.n_rot, pos,
                                    cfg.rope_base, cfg.eps, 1, stream, pos + kMaxColumns, trunk.mrope());
        // Rows 0 .. min(position, rows - 1) of the ring: every earlier position below kDraftWindow, the last
        // kDraftWindow positions from there on.
        kernels::attention_decode(b.q, b.q + D, 2 * D, k_cache, v_cache, b.attn, b.attn_scratch, pos + 2 * kMaxColumns,
                                  H, HKV, 1.0f / std::sqrt(static_cast<float>(D)), ring_rows(context), 1, stream);
        matvec(L.wo, b.attn, b.out);
    }

    // The experts' two fused launches apply (moe_gate_up, moe_down).
    bool fused(const Layer& L) const {
        const int E = cfg.n_embd, K = cfg.n_expert_used, FF = cfg.n_ff_expert;
        const auto aligned = [](const void* p) { return reinterpret_cast<uintptr_t>(p) % 16 == 0; };
        return L.gate_exps.type == L.up_exps.type && L.shared_gate.type == L.shared_up.type && aligned(w->gate_exps) &&
               aligned(w->up_exps) && aligned(w->down_exps) && L.gate_exps.slice_bytes % 16 == 0 &&
               L.down_exps.slice_bytes % 16 == 0 && aligned(L.shared_gate.data) && aligned(L.shared_up.data) &&
               aligned(L.shared_down.data) &&
               kernels::moe_fused_supports(L.gate_exps.type, L.down_exps.type, L.shared_gate.type, L.shared_down.type,
                                           E, FF, cfg.n_ff_shared, K);
    }

    // The experts of full-pass column c (several slots' passes at once: run_jobs), as experts() with the fused
    // launches and a BF16 router (batchable()).
    void experts_column(const Layer& L, int c) {
        const int E = cfg.n_embd, K = cfg.n_expert_used, FF = cfg.n_ff_expert, SH = cfg.n_ff_shared;
        const size_t u = static_cast<size_t>(c);
        const float* mixed = b.mixed + u * static_cast<size_t>(E);
        const BlockQ8* q8 = b.q8 + u * static_cast<size_t>(E / 32);
        float *router = b.router + u * static_cast<size_t>(cfg.n_expert), *weights = b.weights + u * K,
              *gate = b.shared_gate + u, *hx = b.hx + u * static_cast<size_t>(K) * FF,
              *sh = b.shared_h + u * static_cast<size_t>(SH), *out = b.out + u * static_cast<size_t>(E);
        int32_t* ids = b.ids + u * K;
        const uint8_t** table = b.table + u * 3 * K;
        BlockQ8* q8_h = b.q8_h + u * static_cast<size_t>(K) * FF / 32;
        kernels::gemv_bf16_pair(L.router.data, L.router.rows, L.shared_gate_inp.data, L.shared_gate_inp.rows, E, mixed,
                                router, gate, stream);
        kernels::router_top_k(router, cfg.n_expert, K, ids, weights, stream);
        kernels::expert_table(
            ids, K, {w->gate_exps, w->up_exps, w->down_exps, L.gate_exps.slice_bytes, L.down_exps.slice_bytes}, table,
            stream);
        kernels::moe_gate_up(L.gate_exps.type, table, table + K, b.columns, b.rank, b.count, K, K, FF,
                             L.shared_gate.data, L.shared_up.data, SH, E, q8, hx, sh, 1, stream);
        kernels::quantize_q8(hx, int64_t{K} * FF, q8_h, stream);
        kernels::moe_down(L.down_exps.type, table + 2 * K, b.columns, b.rank, b.count, K, K, L.shared_down.type,
                          L.shared_down.data, E, FF, SH, q8_h, sh, weights, gate, out, 1, stream);
    }

    // Several slots' full passes can run at once (run_jobs): the experts' fused launches and a BF16 router.
    bool batchable() const {
        const Layer& L = w->layer;
        return full_cols > 1 && fused(L) && L.router.type == Type::BF16 && L.shared_gate_inp.type == Type::BF16;
    }

    void experts(const Layer& L) {
        const int E = cfg.n_embd, K = cfg.n_expert_used, FF = cfg.n_ff_expert;
        if (L.router.type == Type::BF16 && L.shared_gate_inp.type == Type::BF16) {  // one launch, bitwise the two
            kernels::gemv_bf16_pair(L.router.data, L.router.rows, L.shared_gate_inp.data, L.shared_gate_inp.rows, E,
                                    b.mixed, b.router, b.shared_gate, stream);
        } else {
            matvec(L.router, b.mixed, b.router, true);
            matvec(L.shared_gate_inp, b.mixed, b.shared_gate, true);
        }
        kernels::router_top_k(b.router, cfg.n_expert, K, b.ids, b.weights, stream);
        kernels::expert_table(
            b.ids, K, {w->gate_exps, w->up_exps, w->down_exps, L.gate_exps.slice_bytes, L.down_exps.slice_bytes},
            b.table, stream);
        if (fused(L)) {  // two launches, bitwise the ones below
            kernels::moe_gate_up(L.gate_exps.type, b.table, b.table + K, b.columns, b.rank, b.count, K, K, FF,
                                 L.shared_gate.data, L.shared_up.data, cfg.n_ff_shared, E, b.q8, b.hx, b.shared_h, 1,
                                 stream);
            kernels::quantize_q8(b.hx, int64_t{K} * FF, b.q8_h, stream);
            kernels::moe_down(L.down_exps.type, b.table + 2 * K, b.columns, b.rank, b.count, K, K, L.shared_down.type,
                              L.shared_down.data, E, FF, cfg.n_ff_shared, b.q8_h, b.shared_h, b.weights, b.shared_gate,
                              b.out, 1, stream);
            return;
        }
        // the routed and the shared experts' gate and up read b.mixed as hc_collapse quantized it
        kernels::gemv_q8_experts(L.gate_exps.type, b.table, b.table + K, K, FF, E, b.q8, 0, b.hx, stream);
        matvec(L.shared_gate, b.mixed, b.shared_g, true);
        matvec(L.shared_up, b.mixed, b.shared_u, true);
        kernels::swiglu(b.shared_g, b.shared_u, b.shared_h, cfg.n_ff_shared, stream);
        kernels::quantize_q8(b.hx, int64_t{K} * FF, b.q8_h, stream);
        kernels::gemv_q8_experts(L.down_exps.type, b.table + 2 * K, nullptr, K, E, FF, b.q8_h, FF / 32, b.y, stream);
        matvec(L.shared_down, b.shared_h, b.shared_y);
        kernels::moe_combine(b.y, b.weights, K, b.shared_y, b.shared_gate, b.out, E, stream);
    }

    // fc_hidden(hnorm(x)_s) into b.res and fc_embedding(enorm(embedding of slot c)) into b.e: the attention mixer
    // adds b.e to every stream, so S_s = their sum.
    void input(const DraftVariant& dv, const float* x, int c) {
        const int E = cfg.n_embd, HCD = cfg.hc * E;
        kernels::rms_norm(b.embd + static_cast<size_t>(c) * E, E, w->enorm, 0, nullptr, 0, b.en, E, E, 1, cfg.eps,
                          stream);
        matvec(w->fc_embedding, b.en, b.e);
        if (dv.pooled_hnorm)
            kernels::rms_norm(x, HCD, w->hnorm, 0, nullptr, 0, b.n, HCD, HCD, 1, cfg.eps, stream);
        else
            kernels::rms_norm(x, E, w->hnorm, E, nullptr, 0, b.n, E, E, cfg.hc, cfg.eps, stream);
        matvec(w->fc_hidden, b.n, b.res, false, cfg.hc);  // the hc streams as columns: fc_hidden is read once
    }

    // The KV-only passes of slots 0 .. n - 1, from H = the trunk's columns 0 .. n - 1: the input, the attention mixer,
    // the K and V projections, then each slot's k-norm, RoPE and cache row at its position. Every matrix is read once
    // for all the slots by the multi-column kernels (each column bitwise its one-column launch; fc_hidden takes the
    // slots' streams as columns). A contiguous group writes all its K/V rows in one launch.
    void kv_only_columns(int variant, int n, bool contiguous = false) {
        const int E = cfg.n_embd, D = cfg.head_dim, HKV = cfg.n_head_kv, HCD = cfg.hc * E, KV = HKV * D;
        const DraftVariant& dv = variants[static_cast<size_t>(variant)];
        const Layer& L = w->layer;
        kernels::rms_norm(b.embd, E, w->enorm, 0, nullptr, 0, b.en, E, E, 1, cfg.eps, stream, n);
        matvec(w->fc_embedding, b.en, b.e, false, n);
        const float* x = trunk.residual(0);  // the trunk's columns, one after the other
        if (dv.pooled_hnorm)
            kernels::rms_norm(x, HCD, w->hnorm, 0, nullptr, 0, b.n, HCD, HCD, 1, cfg.eps, stream, n);
        else
            kernels::rms_norm(x, E, w->hnorm, E, nullptr, 0, b.n, E, E, cfg.hc, cfg.eps, stream, n);
        // All streams of the eight prompt tokens use the same projection. The logits are idle here.
        const Matrix& fc = w->fc_hidden;
        if (contiguous && cfg.hc == 4 && E == 2048 && fc.type == Type::Q8_0 && fc.cols == E && fc.rows == E &&
            kernels::q8_columns_bytes(E / 32, n * cfg.hc) <= sizeof(float) * static_cast<size_t>(cfg.n_vocab)) {
            kernels::quantize_q8(b.n, int64_t{n} * HCD, b.q8, stream);
            const auto inputs = kernels::q8_columns_at(b.logits, E / 32, n * cfg.hc);
            kernels::q8_to_columns(b.q8, inputs, stream);
            kernels::gemm_q8(fc.type, fc.data, E, E, inputs, b.res, stream);
        } else {
            for (int c = 0; c < n * cfg.hc; c += kMaxColumns)
                matvec(fc, b.n + static_cast<size_t>(c) * E, b.res + static_cast<size_t>(c) * E, false,
                       std::min(kMaxColumns, n * cfg.hc - c));
        }
        mix(L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up, nullptr, b.e, b.zeros, n);
        products({{&L.wk, b.k}, {&L.wv, b.v}}, n);
        if (contiguous) {
            kernels::qk_norm_rope_store(nullptr, 0, nullptr, b.k, L.k_norm, b.v,
                                        b.k_cache[static_cast<size_t>(variant)],
                                        b.v_cache[static_cast<size_t>(variant)], 0, HKV, cfg.n_rot, b.pos,
                                        cfg.rope_base, cfg.eps, n, stream, b.pos + kMaxColumns, trunk.mrope());
            return;
        }
        for (int c = 0; c < n; ++c)  // one launch a slot (no q heads), as its ring row may wrap to row 0
            kernels::qk_norm_rope_store(nullptr, 0, nullptr, b.k + static_cast<size_t>(c) * KV, L.k_norm,
                                        b.v + static_cast<size_t>(c) * KV, b.k_cache[static_cast<size_t>(variant)],
                                        b.v_cache[static_cast<size_t>(variant)], 0, HKV, cfg.n_rot, b.pos + c,
                                        cfg.rope_base, cfg.eps, 1, stream, b.pos + kMaxColumns + c, trunk.mrope());
    }

    // The full pass of slot c from x (H, or the block's own state S' in b.res): the block, the head's mixer (b.res
    // becomes S'), the head rows, their argmax and its probability, copied to the host.
    void full(int variant, const float* x, int c) {
        const DraftVariant& dv = variants[static_cast<size_t>(variant)];
        const Layer& L = w->layer;
        input(dv, x, c);
        mix(L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up, &L.hc_attn_inject, b.e, b.zeros);
        attention(L, b.k_cache[static_cast<size_t>(variant)], b.v_cache[static_cast<size_t>(variant)], b.pos + c);
        mix(L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_up, &L.hc_ffn_inject, b.out, b.inject);
        experts(L);
        mix(w->head_hc_norm, w->head_hc_down, w->head_hc_up, nullptr, b.out, b.inject);
        const Matrix rows = dv.head_rows > 0 ? Matrix{head.type, dv.head_rows, head.cols, head.data} : tw.output;
        if (dv.head_rows > 0 && split) {
            kernels::head_argmax(head.data, head.rows, dv.head_rows, counted(dv), b.q8, b.head_input, b.logits,
                                 b.logits + dv.head_rows, b.scratch, b.best, b.prob, 1, stream);
        } else {
            if (dv.head_rows > 0 && planar)
                kernels::gemv_q6k_planar(head.data, head.rows, dv.head_rows, head.cols, b.q8, b.logits, stream);
            else
                matvec(rows, b.mixed, b.logits, true);
            kernels::argmax(b.logits, rows.rows, b.scratch, b.best, stream);
            kernels::argmax_prob(b.logits, dv.head_rows > 0 ? counted(dv) : rows.rows, b.best, b.prob, stream);
        }
        TORCH_CUDA_CHECK(
            cudaMemcpyAsync(hb.best, b.best, sizeof(kernels::ArgmaxResult), cudaMemcpyDeviceToHost, stream));
        TORCH_CUDA_CHECK(cudaMemcpyAsync(hb.prob, b.prob, sizeof(float), cudaMemcpyDeviceToHost, stream));
    }

    // The first n slots' embeddings and positions, from pinned host memory.
    void upload(int n) {
        const size_t E = static_cast<size_t>(cfg.n_embd), cols = static_cast<size_t>(n);
        TORCH_CUDA_CHECK(cudaMemcpyAsync(b.embd, hb.embd, sizeof(float) * cols * E, cudaMemcpyHostToDevice, stream));
        TORCH_CUDA_CHECK(
            cudaMemcpyAsync(b.pos, hb.pos, sizeof(int32_t) * 3 * kMaxColumns, cudaMemcpyHostToDevice, stream));
    }

    // Slot c's input: the embedding of `token` and position `position`, written on the host (the GPU is idle). A
    // negative token is an image's (Model::prefill): the image token's embedding.
    void set_slot(int c, int32_t token, int position) {
        const Matrix& te = tw.token_embd;
        if (token < 0)
            token = cfg.image_token;
        dequant_row(te.type, te.data + static_cast<uint64_t>(token) * te.row_bytes(), cfg.n_embd,
                    hb.embd + static_cast<size_t>(c) * static_cast<size_t>(cfg.n_embd));
        const int rows = ring_rows(context);
        hb.pos[c] = position, hb.pos[kMaxColumns + c] = position % rows;
        hb.pos[2 * kMaxColumns + c] = std::min(position, rows - 1);
    }

    // The drafted token of the last full pass (of its column c), after the GPU has finished.
    Drafted result(const DraftVariant& dv, int c = 0) const {
        const int32_t row = hb.best[c].index;
        return {dv.head_rows > 0 ? vocab[static_cast<size_t>(row)] : row, hb.prob[c]};
    }

    // Runs what `enqueue` puts on the stream: directly when eager, else graph `index`, recorded at its first use (every
    // pointer it bakes in stays fixed; the inputs come from the pinned host slots set before the launch).
    template <class F>
    void launch(size_t index, F&& enqueue) {
        if (eager) {
            enqueue();
            return;
        }
        if (graphs.empty())
            graphs.assign(variants.size() * (2 * (kMaxColumns + 1) + 1), nullptr);
        cudaGraphExec_t& graph = graphs[index];
        if (graph == nullptr) {
            cudaGraph_t g = nullptr;
            TORCH_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            try {
                enqueue();
            } catch (...) {
                cudaStreamEndCapture(stream, &g);  // leave the stream usable; the half-recorded graph is dropped
                if (g)
                    cudaGraphDestroy(g);
                throw;
            }
            TORCH_CUDA_CHECK(cudaStreamEndCapture(stream, &g));
            const cudaError_t made = cudaGraphInstantiate(&graph, g, 0);
            cudaGraphDestroy(g);
            TORCH_CUDA_CHECK(made);
        }
        TORCH_CUDA_CHECK(cudaGraphLaunch(graph, stream));
    }
    size_t extend_graph(int variant, bool full_last, int n) const {
        return (static_cast<size_t>(variant) * 2 + (full_last ? 1 : 0)) * (kMaxColumns + 1) + static_cast<size_t>(n);
    }
    size_t step_graph(int variant) const {
        return variants.size() * 2 * (kMaxColumns + 1) + static_cast<size_t>(variant);
    }

    // A Draft::run call.
    struct Job {
        Impl* d;
        int variant, t;
        std::span<const int32_t> next;
        int depth;
        std::vector<Drafted>* out;
        const std::function<bool(int, float)>* more;
    };

    // Draft::run's argument checks (before any work, so that one slot's mistake never fails another's).
    void check(const Job& j) const {
        const int n = static_cast<int>(j.next.size());
        if (j.variant < 0 || j.variant >= static_cast<int>(variants.size()) || j.depth < 0 || j.depth > kMaxDepth ||
            n < 1 || n > kMaxColumns)
            throw Error("Ask for an existing draft variant, 1 to " + std::to_string(kMaxColumns) +
                        " positions and a depth between 0 and " + std::to_string(kMaxDepth) + ".");
        for (const int32_t token : j.next)  // a negative id is an image token (Model::prefill)
            if (token >= cfg.n_vocab || (token < 0 && (cfg.image_token < 0 || !trunk.mrope())))
                throw Error("Token id " + std::to_string(token) + " is outside the vocabulary.");
        if (j.t < 0 || j.t + n > trunk.position())
            throw Error("Draft from positions the trunk has computed in its last window.");
        const int last = j.t + n - 1 + std::max(j.depth - 1, 0);
        if (last >= context)
            throw Error("Drafting to position " + std::to_string(last) + " passes the context of " +
                        std::to_string(context) + " tokens.");
    }

    // One job alone (the stream's lock held).
    void run(const Job& j) {
        const int n = static_cast<int>(j.next.size()), variant = j.variant, depth = j.depth, t = j.t;
        const DraftVariant& dv = variants[static_cast<size_t>(variant)];
        std::vector<Drafted>& out = *j.out;
        out.clear();
        for (int i = 0; i < n; ++i)
            set_slot(i, j.next[static_cast<size_t>(i)], t + i);
        // A graph always writes the same number of contiguous rows. Reserve the unused width-zero index
        // for eight adjacent prompt rows. Keep the per-row graph for groups that wrap around the ring.
        const int rows = ring_rows(context);
        const bool contiguous = depth == 0 && n == kMaxColumns && t % rows + n <= rows;
        launch(extend_graph(variant, depth > 0, contiguous ? 0 : n), [&] {
            upload(n);
            if (const int kv = depth > 0 ? n - 1 : n; kv > 0)
                kv_only_columns(variant, kv, contiguous);
            if (depth > 0)
                full(variant, trunk.residual(n - 1), n - 1);
        });
        if (depth > 0) {
            TORCH_CUDA_CHECK(cudaStreamSynchronize(stream));
            out.push_back(result(dv));
        }
        for (int k = 1; k < depth; ++k) {  // from S' and the previous draft, one position further each
            if (*j.more && !(*j.more)(k, out.back().prob))
                break;
            set_slot(0, out.back().token, t + n - 1 + k);
            launch(step_graph(variant), [&] {
                upload(1);
                full(variant, b.res, 0);
            });
            TORCH_CUDA_CHECK(cudaStreamSynchronize(stream));
            out.push_back(result(dv));
        }
        TORCH_CUDA_CHECK(cudaStreamSynchronize(stream));
        TORCH_CUDA_CHECK(cudaGetLastError());
    }

    // The slots' jobs after a pass (Model::gather, the stream's lock held). Each job's KV-only positions run on its
    // own draft as alone; then the full passes of every job that drafts run at once in the first job's buffers, one
    // column each (its own K/V ring, positions and images), step after step while jobs go on drafting: the head and
    // the layer's matrices are read once for all of them. Each column is bitwise its one-column pass.
    static void run_jobs(std::span<void* const> all) {
        std::vector<Job*> jobs;
        for (void* p : all)
            jobs.push_back(static_cast<Job*>(p));
        Impl& lead = *jobs[0]->d;
        const bool together =
            jobs.size() > 1 && lead.batchable() &&
            std::all_of(jobs.begin(), jobs.end(), [&](const Job* j) {  // one ring size: lead's positions are rows
                return j->variant == jobs[0]->variant && ring_rows(j->d->context) == ring_rows(lead.context);
            });
        if (!together) {
            for (const Job* j : jobs)
                j->d->run(*j);
            return;
        }
        std::vector<Job*> live;
        std::vector<int> from;  // where a column's input is: -1 its trunk's residual, else a column of lead.b.res
        for (Job* j : jobs) {
            Impl& d = *j->d;
            const int n = static_cast<int>(j->next.size()), kv = j->depth > 0 ? n - 1 : n;
            j->out->clear();
            if (kv > 0) {
                for (int i = 0; i < kv; ++i)
                    d.set_slot(i, j->next[static_cast<size_t>(i)], j->t + i);
                d.launch(d.extend_graph(j->variant, false, kv), [&] {
                    d.upload(kv);
                    d.kv_only_columns(j->variant, kv);
                });
            }
            if (j->depth > 0)
                live.push_back(j), from.push_back(-1);
        }
        const DraftVariant& dv = lead.variants[static_cast<size_t>(jobs[0]->variant)];
        for (int step = 0; !live.empty(); ++step) {
            std::vector<int> key{jobs[0]->variant};
            for (size_t c = 0; c < live.size(); ++c) {
                const Job& j = *live[c];
                const int n = static_cast<int>(j.next.size());
                lead.set_slot(static_cast<int>(c), step == 0 ? j.next.back() : j.out->back().token, j.t + n - 1 + step);
                key.insert(key.end(), {j.d->trunk.slot(), from[c], from[c] < 0 ? n - 1 : 0});
            }
            lead.launch_batch(key, [&] {
                lead.upload(static_cast<int>(live.size()));
                lead.full_batch(jobs[0]->variant, live, from);
            });
            TORCH_CUDA_CHECK(cudaStreamSynchronize(lead.stream));
            std::vector<Job*> going;
            std::vector<int> going_from;
            for (size_t c = 0; c < live.size(); ++c) {
                Job& j = *live[c];
                j.out->push_back(lead.result(dv, static_cast<int>(c)));
                const int made = static_cast<int>(j.out->size());
                if (made < j.depth && (!*j.more || (*j.more)(made, j.out->back().prob)))
                    going.push_back(&j), going_from.push_back(static_cast<int>(c));
            }
            live = std::move(going), from = std::move(going_from);
        }
        TORCH_CUDA_CHECK(cudaStreamSynchronize(lead.stream));
        TORCH_CUDA_CHECK(cudaGetLastError());
    }

    // The full passes of jobs' columns (run_jobs): column c's input from its trunk's residual or from column from[c]
    // of b.res (the block's own state S' of the step before), its embedding and positions in this draft's columns c.
    void full_batch(int variant, std::span<Job* const> jobs, std::span<const int> from) {
        const DraftVariant& dv = variants[static_cast<size_t>(variant)];
        const Layer& L = w->layer;
        const int E = cfg.n_embd, HCD = cfg.hc * E, J = static_cast<int>(jobs.size());
        const int D = cfg.head_dim, H = cfg.n_head, HKV = cfg.n_head_kv, KV = HKV * D, HD = H * D;
        kernels::rms_norm(b.embd, E, w->enorm, 0, nullptr, 0, b.en, E, E, 1, cfg.eps, stream, J);
        matvec(w->fc_embedding, b.en, b.e, false, J);
        for (int c = 0; c < J; ++c) {  // every input is normalized before fc_hidden writes b.res
            const Job& j = *jobs[static_cast<size_t>(c)];
            const float* x = from[static_cast<size_t>(c)] < 0
                                 ? j.d->trunk.residual(static_cast<int>(j.next.size()) - 1)
                                 : b.res + static_cast<size_t>(from[static_cast<size_t>(c)]) * HCD;
            float* n = b.n + static_cast<size_t>(c) * HCD;
            if (dv.pooled_hnorm)
                kernels::rms_norm(x, HCD, w->hnorm, 0, nullptr, 0, n, HCD, HCD, 1, cfg.eps, stream);
            else
                kernels::rms_norm(x, E, w->hnorm, E, nullptr, 0, n, E, E, cfg.hc, cfg.eps, stream);
        }
        for (int c = 0; c < J * cfg.hc; c += kMaxColumns)
            matvec(w->fc_hidden, b.n + static_cast<size_t>(c) * E, b.res + static_cast<size_t>(c) * E, false,
                   std::min(kMaxColumns, J * cfg.hc - c));
        mix(L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up, &L.hc_attn_inject, b.e, b.zeros, J);
        products({{&L.wq, b.q}, {&L.wk, b.k}, {&L.wv, b.v}}, J);
        for (int c = 0; c < J; ++c) {
            const Impl& d = *jobs[static_cast<size_t>(c)]->d;
            const size_t u = static_cast<size_t>(c);
            uint16_t *kc = d.b.k_cache[static_cast<size_t>(variant)], *vc = d.b.v_cache[static_cast<size_t>(variant)];
            float* q = b.q + u * 2 * HD;
            kernels::qk_norm_rope_store(q, 2 * D, L.q_norm, b.k + u * KV, L.k_norm, b.v + u * KV, kc, vc, H, HKV,
                                        cfg.n_rot, b.pos + c, cfg.rope_base, cfg.eps, 1, stream,
                                        b.pos + kMaxColumns + c, d.trunk.mrope());
            kernels::attention_decode(q, q + D, 2 * D, kc, vc, b.attn + u * HD, b.attn_scratch,
                                      b.pos + 2 * kMaxColumns + c, H, HKV, 1.0f / std::sqrt(static_cast<float>(D)),
                                      ring_rows(context), 1, stream);
        }
        matvec(L.wo, b.attn, b.out, false, J);
        mix(L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_up, &L.hc_ffn_inject, b.out, b.inject, J);
        for (int c = 0; c < J; ++c)
            experts_column(L, c);
        mix(w->head_hc_norm, w->head_hc_down, w->head_hc_up, nullptr, b.out, b.inject, J);
        const Matrix rows = dv.head_rows > 0 ? Matrix{head.type, dv.head_rows, head.cols, head.data} : tw.output;
        if (dv.head_rows > 0 && split) {
            kernels::head_argmax(head.data, head.rows, dv.head_rows, counted(dv), b.q8, b.head_input, b.logits,
                                 b.logits + static_cast<size_t>(J) * static_cast<size_t>(dv.head_rows), b.scratch,
                                 b.best, b.prob, J, stream);
        } else {
            if (dv.head_rows > 0 && planar)
                kernels::gemv_q6k_planar(head.data, head.rows, dv.head_rows, head.cols, b.q8, b.logits, stream, J);
            else
                matvec(rows, b.mixed, b.logits, true, J);
            for (int c = 0; c < J; ++c) {
                const float* logits = b.logits + static_cast<size_t>(c) * static_cast<size_t>(rows.rows);
                kernels::argmax(logits, rows.rows, b.scratch, b.best + c, stream);
                kernels::argmax_prob(logits, dv.head_rows > 0 ? counted(dv) : rows.rows, b.best + c, b.prob + c,
                                     stream);
            }
        }
        TORCH_CUDA_CHECK(cudaMemcpyAsync(hb.best, b.best, sizeof(kernels::ArgmaxResult) * static_cast<size_t>(J),
                                         cudaMemcpyDeviceToHost, stream));
        TORCH_CUDA_CHECK(
            cudaMemcpyAsync(hb.prob, b.prob, sizeof(float) * static_cast<size_t>(J), cudaMemcpyDeviceToHost, stream));
    }

    // launch() for run_jobs' layouts: a graph per key, recorded at its first use (at most kBatchGraphs kept).
    template <class F>
    void launch_batch(const std::vector<int>& key, F&& enqueue) {
        constexpr size_t kBatchGraphs = 64;
        if (eager) {
            enqueue();
            return;
        }
        auto it = batch_graphs.find(key);
        if (it == batch_graphs.end()) {
            if (batch_graphs.size() >= kBatchGraphs) {
                for (const auto& [k, g] : batch_graphs)
                    cudaGraphExecDestroy(g);
                batch_graphs.clear();
            }
            cudaGraph_t g = nullptr;
            TORCH_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            try {
                enqueue();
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
            it = batch_graphs.emplace(key, exec).first;
        }
        TORCH_CUDA_CHECK(cudaGraphLaunch(it->second, stream));
    }

    int first_kv_difference(int a, int b2, int rows, int first) const {
        const auto on = trunk.stream_lock();
        const size_t row = static_cast<size_t>(cfg.n_head_kv * cfg.head_dim), n = row * static_cast<size_t>(rows);
        std::vector<uint16_t> ka(n), kb(n), va(n), vb(n);
        TORCH_CUDA_CHECK(cudaStreamSynchronize(stream));
        for (auto [dst, src] : {std::pair{&ka, b.k_cache[static_cast<size_t>(a)]},
                                {&kb, b.k_cache[static_cast<size_t>(b2)]},
                                {&va, b.v_cache[static_cast<size_t>(a)]},
                                {&vb, b.v_cache[static_cast<size_t>(b2)]}}) {
            const int offset = first % ring_rows(context);
            const size_t part = row * static_cast<size_t>(std::min(rows, ring_rows(context) - offset));
            TORCH_CUDA_CHECK(
                cudaMemcpy(dst->data(), src + row * offset, sizeof(uint16_t) * part, cudaMemcpyDeviceToHost));
            if (part < n)
                TORCH_CUDA_CHECK(
                    cudaMemcpy(dst->data() + part, src, sizeof(uint16_t) * (n - part), cudaMemcpyDeviceToHost));
        }
        for (int r = 0; r < rows; ++r) {
            const size_t at = static_cast<size_t>(r) * row;
            if (!std::equal(ka.begin() + at, ka.begin() + at + row, kb.begin() + at) ||
                !std::equal(va.begin() + at, va.begin() + at + row, vb.begin() + at))
                return first + r;
        }
        return -1;
    }
};

Reservation Draft::reservation(const std::filesystem::path& model, const std::filesystem::path& file,
                               const std::vector<DraftVariant>& variants, int context, int slots) {
    if (!taps(file).empty()) {
        if (slots != 1 || variants.size() != 1)
            throw Error("A block drafter drafts for one slot, as one variant.");
        return BlockDraft::reservation(file);
    }
    const gguf::File main = gguf::File::open_model(model, true), draft = gguf::File::open(file);
    const Config c = Config::read(main);
    const gguf::TensorInfo* out = main.tensor("output.weight");
    const uint64_t row = out ? torch::row_bytes(*type_info(out->type), static_cast<uint64_t>(c.n_embd)) : 0;
    const int rows = max_head_rows(variants);
    return {"draft layer, all experts resident, " + std::to_string(rows) + " head rows and " +
                std::to_string(static_cast<size_t>(slots) * variants.size()) + " K/V rings of " +
                std::to_string(ring_rows(context)) + " rows",
            DraftWeights::bytes(c, draft) + static_cast<uint64_t>(rows) * row +
                static_cast<uint64_t>(slots) * (device_bytes(c, context, variants.size(), full_columns(slots)) +
                                                Host::bytes(c, full_columns(slots)))};
}

std::vector<int> Draft::taps(const std::filesystem::path& file) {
    const auto arch = gguf::File::open(file, true).get<std::string>("general.architecture");
    return arch && *arch == "dflash" ? BlockDraft::taps(file) : std::vector<int>{};
}

Draft::Draft(const Model& trunk, const std::filesystem::path& file, std::vector<DraftVariant> variants,
             std::vector<int32_t> vocab, int context) {
    const std::vector<int> layers = taps(file);
    if (layers.empty()) {
        impl_ = std::make_unique<Impl>(trunk, file, std::move(variants), std::move(vocab), context);
        return;
    }
    if (!trunk.taps() || variants.size() != 1)
        throw Error("A block drafter needs its trunk loaded with Options::taps = Draft::taps(file), and one variant.");
    trunk_ = &trunk;
    tap_floats_ = layers.size() * static_cast<size_t>(trunk.config().n_embd);
    block_ = std::make_unique<BlockDraft>(trunk.weights().token_embd, trunk.weights().output, trunk.stream(), file);
}

Draft::Draft(const Draft& first, const Model& trunk) {
    if (first.block_)
        throw Error("A block drafter drafts for one slot.");
    impl_ = std::make_unique<Impl>(*first.impl_, trunk);
}

Draft::~Draft() = default;

void Draft::commit(int position, int n) {
    // positions before the first the trunk copied (Model::set_taps_from) are never read: they are left out
    const int from = std::max(position, trunk_->taps_position()), at = from - trunk_->taps_position();
    if (position + n <= from)
        return;
    if (at + position + n - from > trunk_->taps_count())
        throw Error("A block drafter commits positions the trunk's last window or chunk copied the taps of.");
    const auto on = trunk_->draft_lock();
    block_->commit(trunk_->taps() + static_cast<size_t>(at) * tap_floats_, from, position + n - from);
}

int Draft::prefill(int variant, int position, int columns) {
    if (block_) {  // all the chunk's positions but its last
        if (variant != 0 || columns < 1)
            throw Error("A block drafter has one variant and commits whole chunks.");
        commit(position, columns - 1);
        return columns - 1;
    }
    // Use whole tiles. Do not cross the end of the first ring or overwrite the row that
    // needs the next chunk's first token. A checkpoint may also need that row intact.
    const int n = (columns - 1) / 64 * 64;
    if (n < 256 || position < 0 || position > ring_rows(impl_->context) - n)
        return 0;
    const size_t v = static_cast<size_t>(variant);
    if (v >= impl_->variants.size())
        throw Error("Ask for an existing draft variant.");
    return impl_->trunk.draft_chunk(*impl_->w, impl_->variants[v].pooled_hnorm, position, n, impl_->b.k_cache[v],
                                    impl_->b.v_cache[v])
               ? n
               : 0;
}

void Draft::run(int variant, int position, std::span<const int32_t> next, int depth, std::vector<Drafted>& out,
                const std::function<bool(int, float)>& more, std::vector<int32_t>* parent) {
    if (block_) {
        if (variant != 0 || next.empty() || depth < 0 || depth > BlockDraft::kDrafts)
            throw Error("A block drafter has one variant and drafts 0 to 15 tokens after one or more positions.");
        const int n = static_cast<int>(next.size());
        commit(position, n);
        out.clear();
        if (parent)
            parent->clear();
        if (depth == 0)
            return;
        BlockDraft::Lattice lattice;
        {
            const auto on = trunk_->draft_lock();
            block_->draft(next.back(), position + n, lattice);
        }
        if (parent)
            return lattice.tree(BlockDraft::kTreeColumns - 1, depth, out, *parent);
        for (const Drafted& d : lattice.greedy()) {
            out.push_back(d);
            if (static_cast<int>(out.size()) == depth || (more && !more(static_cast<int>(out.size()), d.prob)))
                break;
        }
        return;
    }
    Impl::Job job{impl_.get(), variant, position, next, depth, &out, &more};
    impl_->check(job);
    if (impl_->full_cols == 1) {
        const auto on = impl_->trunk.draft_lock();
        impl_->run(job);
    } else {
        impl_->trunk.gather(&job, Impl::run_jobs);
    }
}

void Draft::checkpoint_rows(int end, int variants, std::vector<std::span<uint8_t>>& out) const {
    if (block_) {
        if (variants != 1)
            throw Error("A block drafter has one variant.");
        block_->checkpoint_rows(end, out);
        return;
    }
    const int ring = ring_rows(impl_->context);
    if (end < 1 || end > impl_->context || variants < 0 || variants > static_cast<int>(impl_->variants.size()))
        throw Error("The draft checkpoint exceeds its cache.");
    const size_t width = static_cast<size_t>(impl_->cfg.n_head_kv) * impl_->cfg.head_dim;
    for (int v = 0; v < variants; ++v)
        for (auto* cache : {impl_->b.k_cache[static_cast<size_t>(v)], impl_->b.v_cache[static_cast<size_t>(v)]}) {
            for (int pos = std::max(0, end - ring); pos < end - 1;) {
                const int row = pos % ring, n = std::min(ring - row, end - 1 - pos);
                out.emplace_back(reinterpret_cast<uint8_t*>(cache + row * width), n * width * sizeof(uint16_t));
                pos += n;
            }
        }
}

int Draft::first_kv_difference(int a, int b, int rows, int first) const {
    if (block_)
        throw Error("A block drafter has one variant.");
    if (a < 0 || b < 0 || a >= static_cast<int>(impl_->variants.size()) ||
        b >= static_cast<int>(impl_->variants.size()) || rows < 0 || rows > ring_rows(impl_->context) || first < 0 ||
        first > impl_->context - rows)
        throw Error("Compare existing draft variants over rows within the draft's K/V ring.");
    return impl_->first_kv_difference(a, b, rows, first);
}

}  // namespace torch::model

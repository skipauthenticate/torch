#include "model/block_draft.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <queue>
#include <string>
#include <utility>

#include "core/cuda_check.h"
#include "core/error.h"
#include "formats/dequant.h"
#include "formats/types.h"
#include "gguf/gguf.h"
#include "kernels/gemm/gemm.h"
#include "kernels/gemv/gemv.h"
#include "kernels/moe/moe.h"
#include "kernels/norm/norm.h"
#include "kernels/window/window.h"

namespace torch::model {
namespace {

using kernels::BlockQ8;
using Clock = std::chrono::steady_clock;

constexpr int kLayers = 5, kHeads = 32, kKvHeads = 8, kHeadDim = kernels::kBdHeadDim, kRank = kernels::kBdRank;
constexpr int kTaps = 5, kConv = 2 * 2;  // a conv row: [side][tap] per group
constexpr int kBlock = BlockDraft::kBlock, kDrafts = BlockDraft::kDrafts, kTop = BlockDraft::kTop;
constexpr int kCommit = 256;  // positions a commit pass fuses at most
constexpr float kEps = 1e-5f, kTheta = 500000.0f;

double ms_since(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

// A tensor of the drafter's file in the weights arena (mapped pinned memory, so its device pointer).
struct Tensor {
    Type type = Type::F32;
    int rows = 0, cols = 0;
    const uint8_t* data = nullptr;
};

// A product matrix in the window kernels' tiles: Q8_0, or Q4_K with one scale and one min a super-block (window.h).
bool q4_tiles(const Tensor& t) {
    return t.type == Type::Q4_K;
}

const float* f32(const Tensor& t) {
    return reinterpret_cast<const float*>(t.data);
}

// The target's head as the drafter reads it: in the window kernels' tiles (Q8_0, or Q4_K on the model's INT4 grid) when
// the model tiled it, else in a format gemm_q8 multiplies.
bool head_fits(const Matrix& m) {
    return m.tiles ? m.type == Type::Q8_0 || m.type == Type::Q4_K : kernels::gemm_q8_supports(m.type);
}

struct BdLayer {
    Tensor attn_norm, ffn_norm, q, k, v, o, q_norm, k_norm, gate, up, down, attn_base, attn_proj, ffn_base, ffn_proj;
};

uint64_t aligned(uint64_t n) {
    return (n + 255) / 256 * 256;
}

uint64_t arena_bytes(const gguf::File& f) {
    uint64_t n = 0;
    for (const gguf::TensorInfo& t : f.tensors())
        n += aligned(t.nbytes);
    return n;
}

uint32_t meta(const gguf::File& f, const char* key) {
    const auto v = f.get<uint32_t>(key);
    if (!v)
        throw Error(std::string("The block drafter file has no ") + key + ".");
    return *v;
}

// The geometry the kernels and buffers are built for: Muse Glimmer 1.5's DFlash-2 drafter.
void check_file(const gguf::File& f) {
    const auto arch = f.get<std::string>("general.architecture");
    if (!arch || *arch != "dflash" || !f.tensor("selector_predecessor.weight"))
        throw Error("Not a DFlash-2 drafter file (architecture dflash with a selector).");
    if (meta(f, "dflash.block_count") != kLayers || meta(f, "dflash.block_size") != kBlock ||
        meta(f, "dflash.attention.head_count") != kHeads || meta(f, "dflash.attention.head_count_kv") != kKvHeads ||
        meta(f, "dflash.attention.key_length") != kHeadDim || meta(f, "dflash.selector_top_k") != kTop ||
        meta(f, "dflash.selector_rank") != kRank || meta(f, "dflash.conv_kernel_size") != 2 ||
        meta(f, "dflash.conv_group_size") != kernels::kBdGroupSize ||
        meta(f, "dflash.attention.sliding_window") != BlockDraft::kWindow ||
        f.get<bool>("dflash.attention.causal") != false || f.get<float>("dflash.rope.freq_base") != kTheta ||
        f.find("dflash.logit_scale") || f.find("dflash.final_logit_softcapping"))
        throw Error("This drafter's geometry is not the one Torch runs (Muse Glimmer 1.5's: 5 layers, 16-row blocks).");
}

}  // namespace

std::vector<Drafted> BlockDraft::Lattice::greedy() const {
    std::vector<Drafted> out;
    int a = 0;
    for (int i = 0; i < kDrafts; ++i) {
        const float* s = score.data() + (i * kTop + a) * kTop;
        a = static_cast<int>(std::max_element(s, s + kTop) - s);
        float sum = 0.0f;
        for (int c = 0; c < kTop; ++c)
            sum += std::exp(s[c] - s[a]);
        out.push_back({cand[static_cast<size_t>(i * kTop + a)], 1.0f / sum});
    }
    return out;
}

void BlockDraft::Lattice::tree(int nodes, int depth, std::vector<Drafted>& out, std::vector<int32_t>& parent) const {
    if (nodes < 1 || depth < 1 || depth > kDrafts)
        throw Error("A block drafter's tree has 1 or more nodes in 1 to 15 rows.");
    std::array<float, kDrafts * kTop * kTop> step;  // log softmax of each row's candidates after each predecessor
    for (int r = 0; r < depth * kTop; ++r) {
        const float* s = score.data() + r * kTop;
        const float m = *std::max_element(s, s + kTop);
        float sum = 0.0f;
        for (int c = 0; c < kTop; ++c)
            sum += std::exp((s[c] - m) / kTreeTemperature);
        for (int c = 0; c < kTop; ++c)
            step[static_cast<size_t>(r * kTop + c)] = (s[c] - m) / kTreeTemperature - std::log(sum);
    }
    struct Node {
        float logp, step;          // the path's log probability and its last step's
        int order, row, pick, up;  // push order, its row and candidate, its parent's index in out (-1: none)
    };
    const auto worse = [](const Node& a, const Node& b) {
        return a.logp < b.logp || (a.logp == b.logp && a.order > b.order);
    };
    std::priority_queue<Node, std::vector<Node>, decltype(worse)> heap(worse);
    int order = 0;
    const auto push = [&](float logp, int row, int pred, int up) {
        for (int c = 0; c < kTop; ++c) {
            const float st = step[static_cast<size_t>((row * kTop + pred) * kTop + c)];
            heap.push({logp + st, st, order++, row, c, up});
        }
    };
    out.clear(), parent.clear();
    push(0.0f, 0, 0, -1);
    while (static_cast<int>(out.size()) < nodes && !heap.empty()) {
        const Node n = heap.top();
        heap.pop();
        out.push_back({cand[static_cast<size_t>(n.row * kTop + n.pick)], std::exp(n.step)});
        parent.push_back(n.up);
        if (n.row + 1 < depth)
            push(n.logp, n.row + 1, n.pick, static_cast<int>(out.size()) - 1);
    }
}

struct BlockDraft::Impl {
    Matrix embd, head;
    cudaStream_t stream;
    gguf::File file;
    int E = 0, FF = 0, n_vocab = 0, mask_id = 0;
    uint8_t* arena = nullptr;  // mapped pinned: the weights the GPU reads
    Tensor fc, enc_norm, out_norm, sel_hidden, sel_pred, sel_succ;
    std::vector<BdLayer> layers;
    uint8_t* device = nullptr;
    uint16_t *k_ring = nullptr, *v_ring = nullptr;  // [kLayers][kWindow][kKvHeads x kHeadDim] F16
    float *x, *u, *v, *coef, *q, *kb, *vb, *att, *o, *mo, *ctx, *ctxn, *kraw, *vraw, *hn, *logits, *vals, *gate,
        *lattice, *scratch;
    int32_t* ids;
    BlockQ8* q8;
    void* q8c;       // the products' Q8Columns
    void* hq;        // the FFN's h as the down product's Q8Columns
    void* xb;        // the products' Q8Blocks, for Q4_K tiles (and a tiled Q4_K head)
    float *gq, *uq;  // the FFN's gate and up outputs, when they are Q4_K tiles
    float* host;     // pinned: the block's embedding rows in, the lattice and candidates out
    std::vector<float> mask_row;

    Impl(const Matrix& token_embd, const Matrix& output, cudaStream_t s, const std::filesystem::path& path)
        : embd(token_embd), head(output), stream(s), file(gguf::File::open(path)) {
        check_file(file);
        E = embd.cols;
        n_vocab = head.rows;
        FF = static_cast<int>(meta(file, "dflash.feed_forward_length"));
        mask_id = static_cast<int>(meta(file, "tokenizer.ggml.mask_token_id"));
        if (static_cast<int>(meta(file, "dflash.embedding_length")) != E || head.cols != E || embd.rows != n_vocab ||
            mask_id >= n_vocab || !head_fits(head) || taps_of(file).size() != kTaps)
            throw Error("The block drafter does not fit this model: it was made for Muse Glimmer 1.5.");

        void* h = nullptr;
        TORCH_CUDA_CHECK(cudaHostAlloc(&h, arena_bytes(file), cudaHostAllocMapped));
        arena = static_cast<uint8_t*>(h);
        uint8_t* dev = nullptr;
        TORCH_CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&dev), arena, 0));
        uint64_t at = 0;
        // A product matrix may be Q8_0 or Q4_K (Q4_K on a grid of one scale and one min per 256 values: tile_products
        // refuses any other); the selector's rows are read as Q8_0.
        const auto load = [&](const std::string& name, Type want, int64_t cols, bool product = false) {
            const gguf::TensorInfo* t = file.tensor(name);
            const bool ok =
                t && t->shape[0] == cols &&
                (t->type == static_cast<uint32_t>(want) || (product && t->type == static_cast<uint32_t>(Type::Q4_K)));
            const char* what = want == Type::F32 ? "F32" : product ? "Q8_0 or Q4_K" : "Q8_0";
            if (!ok)
                throw Error("The block drafter's " + name + " is missing or not the expected " + what + " tensor.");
            file.read(*t, 0, t->nbytes, arena + at);
            Tensor out{static_cast<Type>(t->type), static_cast<int>(t->elements() / cols), static_cast<int>(cols),
                       dev + at};
            at += aligned(t->nbytes);
            return out;
        };
        fc = load("fc.weight", Type::Q8_0, int64_t{kTaps} * E, true);
        enc_norm = load("enc.output_norm.weight", Type::F32, E);
        out_norm = load("output_norm.weight", Type::F32, E);
        sel_hidden = load("selector_hidden.weight", Type::Q8_0, E, true);
        sel_pred = load("selector_predecessor.weight", Type::Q8_0, kRank);
        sel_succ = load("selector_successor.weight", Type::Q8_0, kRank);
        if (fc.rows != E || sel_hidden.rows != kRank || sel_pred.rows != n_vocab || sel_succ.rows != n_vocab)
            throw Error("The block drafter's context or selector tensors have unexpected shapes.");
        for (int l = 0; l < kLayers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            BdLayer L;
            L.attn_norm = load(p + "attn_norm.weight", Type::F32, E),
            L.ffn_norm = load(p + "ffn_norm.weight", Type::F32, E);
            L.q = load(p + "attn_q.weight", Type::Q8_0, E, true), L.k = load(p + "attn_k.weight", Type::Q8_0, E, true);
            L.v = load(p + "attn_v.weight", Type::Q8_0, E, true);
            L.o = load(p + "attn_output.weight", Type::Q8_0, int64_t{kHeads} * kHeadDim, true);
            L.q_norm = load(p + "attn_q_norm.weight", Type::F32, kHeadDim);
            L.k_norm = load(p + "attn_k_norm.weight", Type::F32, kHeadDim);
            L.gate = load(p + "ffn_gate.weight", Type::Q8_0, E, true),
            L.up = load(p + "ffn_up.weight", Type::Q8_0, E, true);
            L.down = load(p + "ffn_down.weight", Type::Q8_0, FF, true);
            L.attn_base = load(p + "attn_conv_base", Type::F32, E),
            L.ffn_base = load(p + "ffn_conv_base", Type::F32, E);
            L.attn_proj = load(p + "attn_conv_proj.weight", Type::Q8_0, E, true);
            L.ffn_proj = load(p + "ffn_conv_proj.weight", Type::Q8_0, E, true);
            if (L.q.rows != kHeads * kHeadDim || L.k.rows != kKvHeads * kHeadDim || L.v.rows != kKvHeads * kHeadDim ||
                L.o.rows != E || L.gate.rows != FF || L.up.rows != FF || L.down.rows != E ||
                L.attn_proj.rows != kConv * E / kernels::kBdGroupSize || L.ffn_proj.rows != L.attn_proj.rows)
                throw Error("The block drafter's layer " + std::to_string(l) + " has unexpected shapes.");
            layers.push_back(L);
        }
        tile_products();

        // Device buffers: the rings, a block's activations, then a commit pass's.
        TORCH_CUDA_CHECK(cudaMalloc(&h, device_bytes(E, FF, n_vocab)));
        device = static_cast<uint8_t*>(h);
        uint8_t* d = device;
        const auto take = [&](size_t bytes) {
            uint8_t* p = d;
            d += aligned(bytes);
            return p;
        };
        const auto floats = [&](size_t n) { return reinterpret_cast<float*>(take(n * sizeof(float))); };
        const size_t ring = size_t{kLayers} * BlockDraft::kWindow * kKvHeads * kHeadDim;
        k_ring = reinterpret_cast<uint16_t*>(take(ring * sizeof(uint16_t)));
        v_ring = reinterpret_cast<uint16_t*>(take(ring * sizeof(uint16_t)));
        const size_t BE = size_t{kBlock} * static_cast<size_t>(E), CE = size_t{kCommit} * static_cast<size_t>(E);
        x = floats(BE), u = floats(BE), v = floats(BE), att = floats(BE), o = floats(BE), hn = floats(BE);
        mo = floats(BE), ctx = floats(CE), ctxn = floats(CE);
        coef = floats(size_t{kBlock} * kConv * static_cast<size_t>(E) / kernels::kBdGroupSize);
        q = floats(size_t{kBlock} * kHeads * kHeadDim);
        kb = floats(size_t{kBlock} * kKvHeads * kHeadDim), vb = floats(size_t{kBlock} * kKvHeads * kHeadDim);
        kraw = floats(size_t{kCommit} * kKvHeads * kHeadDim), vraw = floats(size_t{kCommit} * kKvHeads * kHeadDim);
        logits = floats(size_t{kDrafts} * static_cast<size_t>(n_vocab));
        vals = floats(size_t{kDrafts} * kTop), gate = floats(size_t{kDrafts} * kRank);
        lattice = floats(size_t{kDrafts} * kTop * kTop);
        ids = reinterpret_cast<int32_t*>(take(sizeof(int32_t) * kDrafts * kTop));
        scratch = floats(static_cast<size_t>(kernels::bd_attention_scratch_floats(kKvHeads)));
        q8 = reinterpret_cast<BlockQ8*>(take(sizeof(BlockQ8) * size_t{kCommit} * kTaps * static_cast<size_t>(E) / 32));
        q8c = take(kernels::q8_columns_bytes(kTaps * E / 32, kCommit));
        hq = take(kernels::q8_columns_bytes(FF / 32, kBlock));
        xb = take(kernels::q8_blocks_bytes(kTaps * E / 32, kCommit));
        gq = floats(size_t{kBlock} * static_cast<size_t>(FF)), uq = floats(size_t{kBlock} * static_cast<size_t>(FF));
        if (static_cast<uint64_t>(d - device) > device_bytes(E, FF, n_vocab))
            throw Error("The block drafter's device layout outgrew its plan.");
        TORCH_CUDA_CHECK(cudaMemsetAsync(k_ring, 0, 2 * aligned(ring * sizeof(uint16_t)), stream));
        TORCH_CUDA_CHECK(cudaHostAlloc(&h, sizeof(float) * (BE + kDrafts * kTop * (kTop + 1)), cudaHostAllocDefault));
        host = static_cast<float*>(h);
        mask_row.resize(static_cast<size_t>(E));
        embed(mask_id, mask_row.data());
        TORCH_CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    ~Impl() {
        cudaStreamSynchronize(stream);
        if (device)
            cudaFree(device);
        if (host)
            cudaFreeHost(host);
        if (arena)
            cudaFreeHost(arena);
    }

    static std::vector<int> taps_of(const gguf::File& f) {
        const auto layers = f.get<std::vector<int32_t>>("dflash.target_layers");
        return layers ? std::vector<int>(layers->begin(), layers->end()) : std::vector<int>{};
    }

    // The device buffers Impl lays out (an upper bound: every buffer rounded up to 256 bytes).
    static uint64_t device_bytes(int E, int FF, int n_vocab) {
        const uint64_t e = static_cast<uint64_t>(E), nv = static_cast<uint64_t>(n_vocab);
        uint64_t n = 2 * aligned(sizeof(uint16_t) * kLayers * BlockDraft::kWindow * kKvHeads * kHeadDim);
        n += 7 * aligned(sizeof(float) * kBlock * e) + 2 * aligned(sizeof(float) * kCommit * e);
        n += aligned(sizeof(float) * kBlock * kConv * e / kernels::kBdGroupSize);
        n += aligned(sizeof(float) * kBlock * kHeads * kHeadDim) +
             2 * aligned(sizeof(float) * kBlock * kKvHeads * kHeadDim);
        n += 2 * aligned(sizeof(float) * kCommit * kKvHeads * kHeadDim);
        n += aligned(sizeof(float) * kDrafts * nv) + aligned(sizeof(float) * kDrafts * kTop);
        n += aligned(sizeof(float) * kDrafts * kRank) + aligned(sizeof(float) * kDrafts * kTop * kTop);
        n += aligned(sizeof(int32_t) * kDrafts * kTop) + aligned(sizeof(BlockQ8) * kCommit * kTaps * e / 32);
        n += aligned(kernels::q8_columns_bytes(static_cast<int>(kTaps * e / 32), kCommit));
        n += aligned(kernels::q8_columns_bytes(FF / 32, kBlock));
        n += aligned(kernels::q8_blocks_bytes(static_cast<int>(kTaps * e / 32), kCommit));
        n += 2 * aligned(sizeof(float) * kBlock * static_cast<uint64_t>(FF));
        return n + aligned(sizeof(float) * static_cast<uint64_t>(kernels::bd_attention_scratch_floats(kKvHeads)));
    }

    void embed(int32_t id, float* out) const {
        if (!dequant_row(embd.type, embd.data + embd.row_bytes() * static_cast<uint64_t>(id), E, out))
            throw Error("The token embedding's format cannot be read on the CPU.");
    }

    uint16_t* ring_k(int l) const { return k_ring + size_t(l) * BlockDraft::kWindow * kKvHeads * kHeadDim; }
    uint16_t* ring_v(int l) const { return v_ring + size_t(l) * BlockDraft::kWindow * kKvHeads * kHeadDim; }

    // The drafter's product matrices, re-laid in place into the window kernels' tiles, once.
    void tile_products() {
        std::vector<Tensor*> list = {&fc, &sel_hidden};
        for (BdLayer& L : layers)
            list.insert(list.end(), {&L.q, &L.k, &L.v, &L.o, &L.gate, &L.up, &L.down, &L.attn_proj, &L.ffn_proj});
        for (const Tensor* t : list)
            if (q4_tiles(*t) ? !kernels::window_q4_fits(t->rows, t->cols) : !kernels::window_q8_fits(t->rows, t->cols))
                throw Error("The block drafter's matrices do not fit the window kernels' tiles.");
        void* scratch_tiles = nullptr;
        TORCH_CUDA_CHECK(cudaMalloc(&scratch_tiles, kernels::kTileScratchBytes));
        auto* room = static_cast<uint8_t*>(scratch_tiles);
        bool uniform = true;
        for (Tensor* t : list) {
            auto* w = const_cast<uint8_t*>(t->data);
            if (!q4_tiles(*t))
                kernels::tile_q8_0(w, t->rows, t->cols, room, kernels::kTileScratchBytes, stream);
            else
                uniform = uniform && kernels::tile_q4_k(w, t->rows, t->cols, room, kernels::kTileScratchBytes, stream);
        }
        TORCH_CUDA_CHECK(cudaStreamSynchronize(stream));
        TORCH_CUDA_CHECK(cudaFree(scratch_tiles));
        if (!uniform)
            throw Error(
                "The block drafter's Q4_K matrices need one scale and one min for all 8 sub-blocks of every "
                "super-block (tools/make_glimmer_draft.py writes them so).");
    }

    // x (n values a column, `columns` columns) quantized to Q8 as the window kernels read it, in q8c.
    kernels::Q8Columns q8_columns(const float* in, int n, int columns) {
        kernels::quantize_q8(in, int64_t{n} * columns, q8, stream);
        const kernels::Q8Columns xc = kernels::q8_columns_at(q8c, n / 32, columns);
        kernels::q8_to_columns(q8, xc, stream);
        return xc;
    }

    // A products' input, n values a column: quantized once for each kind of tile that reads it (Q8Columns for Q8_0,
    // Q8Blocks for Q4_K).
    struct Input {
        const float* x;
        int n, columns;
        bool c8 = false, b4 = false;
        kernels::Q8Columns xc{};
        kernels::Q8Blocks xq{};
    };

    // y = W x for tiled matrices that read the same x (at most 4), in launches of up to kWindowMaxColumns columns.
    void products(Input& in, std::initializer_list<std::pair<const Tensor*, float*>> list) {
        for (const bool q4 : {false, true}) {
            kernels::WindowPart parts[kernels::kWindowMaxParts];
            const Tensor* w[kernels::kWindowMaxParts];
            float* y[kernels::kWindowMaxParts];
            int count = 0;
            for (const auto& [t, out] : list)
                if (q4_tiles(*t) == q4)
                    w[count] = t, y[count++] = out;
            if (count == 0)
                continue;
            if (q4 && !in.b4) {
                in.xq = kernels::q8_blocks_at(xb, in.n / 32, in.columns);
                kernels::quantize_q8_blocks(in.x, nullptr, in.n, in.columns, in.xq, stream);
                in.b4 = true;
            } else if (!q4 && !in.c8) {
                in.xc = q8_columns(in.x, in.n, in.columns);
                in.c8 = true;
            }
            for (int g = 0; g < in.columns; g += kernels::kWindowMaxColumns) {
                const int columns = std::min(kernels::kWindowMaxColumns, in.columns - g);
                for (int p = 0; p < count; ++p)
                    parts[p] = {w[p]->data, w[p]->rows, y[p] + int64_t{g} * w[p]->rows};
                if (q4) {
                    kernels::Q8Blocks at = in.xq;  // columns g ..
                    at.q += size_t{32} * static_cast<size_t>(g), at.s += g, at.e += g, at.columns = columns;
                    kernels::window_q4(parts, count, in.n, at, stream);
                } else {
                    kernels::Q8Columns at = in.xc;
                    at.q += size_t{32} * static_cast<size_t>(g), at.d += g, at.sum += g, at.columns = columns;
                    kernels::window_q8(parts, count, in.n, at, stream);
                }
            }
        }
    }

    void product(const Tensor& w, const float* in, int columns, float* y) {
        Input input{in, w.cols, columns};
        products(input, {{&w, y}});
    }

    // The target's head for rows 1 .. 15: on the window kernel of its tiles when the model tiled it, else gemm_q8.
    void head_product(const float* in, float* y) {
        const kernels::WindowPart part{head.data, head.rows, y};
        if (head.tiles && head.type == Type::Q4_K) {
            const kernels::Q8Blocks xq = kernels::q8_blocks_at(xb, E / 32, kDrafts);
            kernels::quantize_q8_blocks(in, nullptr, E, kDrafts, xq, stream);
            kernels::window_q4(&part, 1, E, xq, stream);
        } else if (head.tiles) {
            kernels::window_q8(&part, 1, E, q8_columns(in, E, kDrafts), stream);
        } else {
            kernels::gemm_q8(head.type, head.data, head.rows, head.cols, q8_columns(in, E, kDrafts), y, stream);
        }
    }

    void commit(const float* taps, int pos0, int n) {
        for (int g0 = 0; g0 < n; g0 += kCommit) {
            const int c = std::min(kCommit, n - g0);
            product(fc, taps + size_t(g0) * kTaps * static_cast<size_t>(E), c, ctx);
            kernels::rms_norm(ctx, E, f32(enc_norm), 0, nullptr, 0, ctxn, E, E, c, kEps, stream);
            Input xc{ctxn, E, c};
            for (int l = 0; l < kLayers; ++l) {
                const BdLayer& L = layers[static_cast<size_t>(l)];
                products(xc, {{&L.k, kraw}, {&L.v, vraw}});
                kernels::bd_store_context(kraw, vraw, f32(L.k_norm), ring_k(l), ring_v(l), kKvHeads, c, pos0 + g0,
                                          BlockDraft::kWindow, kEps, kTheta, stream);
            }
        }
    }

    // A sublayer's input side: u = norm(x), coef = its kernel projection, v = conv(u) (side 0).
    void prepare(const Tensor& norm_w, const Tensor& proj, const Tensor& base) {
        kernels::rms_norm(x, E, f32(norm_w), 0, nullptr, 0, u, E, E, kBlock, kEps, stream);
        product(proj, u, kBlock, coef);
        kernels::bd_conv(u, coef, f32(base), 0, v, false, E, kBlock, stream);
    }

    void draft(int32_t anchor, int position, Lattice& out) {
        embed(anchor, host);
        for (int r = 1; r < kBlock; ++r)
            std::memcpy(host + size_t(r) * E, mask_row.data(), sizeof(float) * static_cast<size_t>(E));
        TORCH_CUDA_CHECK(
            cudaMemcpyAsync(x, host, sizeof(float) * kBlock * static_cast<size_t>(E), cudaMemcpyHostToDevice, stream));
        for (int l = 0; l < kLayers; ++l) {
            const BdLayer& L = layers[static_cast<size_t>(l)];
            prepare(L.attn_norm, L.attn_proj, L.attn_base);
            Input vx{v, E, kBlock};
            products(vx, {{&L.q, q}, {&L.k, kb}, {&L.v, vb}});
            kernels::bd_norm_rope(q, f32(L.q_norm), kHeads, kBlock, position, kEps, kTheta, stream);
            kernels::bd_norm_rope(kb, f32(L.k_norm), kKvHeads, kBlock, position, kEps, kTheta, stream);
            kernels::bd_attention(q, kb, vb, ring_k(l), ring_v(l), att, kHeads, kKvHeads, kBlock, position,
                                  BlockDraft::kWindow, BlockDraft::kWindow, scratch, stream);
            product(L.o, att, kBlock, o);
            kernels::bd_conv(o, coef, f32(L.attn_base), 1, x, true, E, kBlock, stream);
            prepare(L.ffn_norm, L.ffn_proj, L.ffn_base);
            if (!q4_tiles(L.gate) && !q4_tiles(L.up) && !q4_tiles(L.down)) {
                const kernels::Q8Columns h = kernels::q8_columns_at(hq, FF / 32, kBlock);  // silu(gate v) * (up v)
                kernels::window_swiglu_q8(L.gate.data, L.up.data, FF, E, q8_columns(v, E, kBlock), h, stream);
                Input hx{nullptr, FF, kBlock, true, false, h};
                products(hx, {{&L.down, mo}});
            } else {
                Input fx{v, E, kBlock};
                products(fx, {{&L.gate, gq}, {&L.up, uq}});
                kernels::swiglu(gq, uq, gq, kBlock * FF, stream);
                Input hx{gq, FF, kBlock};
                products(hx, {{&L.down, mo}});
            }
            kernels::bd_conv(mo, coef, f32(L.ffn_base), 1, x, true, E, kBlock, stream);
        }
        // Rows 1 .. 15: the final norm, the head's candidates, the selector's gate and its lattice.
        kernels::rms_norm(x + E, E, f32(out_norm), 0, nullptr, 0, hn, E, E, kDrafts, kEps, stream);
        head_product(hn, logits);
        kernels::bd_top16(logits, n_vocab, kDrafts, ids, vals, stream);
        product(sel_hidden, hn, kDrafts, gate);
        kernels::bd_lattice(ids, vals, gate, anchor, sel_pred.data, sel_succ.data, lattice, kDrafts, stream);
        float* h_score = host;
        auto* h_ids = reinterpret_cast<int32_t*>(host + kDrafts * kTop * kTop);
        TORCH_CUDA_CHECK(
            cudaMemcpyAsync(h_score, lattice, sizeof(float) * kDrafts * kTop * kTop, cudaMemcpyDeviceToHost, stream));
        TORCH_CUDA_CHECK(cudaMemcpyAsync(h_ids, ids, sizeof(int32_t) * kDrafts * kTop, cudaMemcpyDeviceToHost, stream));
        TORCH_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::memcpy(out.score.data(), h_score, sizeof(float) * out.score.size());
        std::memcpy(out.cand.data(), h_ids, sizeof(int32_t) * out.cand.size());
    }
};

std::vector<int> BlockDraft::taps(const std::filesystem::path& file) {
    const gguf::File f = gguf::File::open(file, true);
    check_file(f);
    const std::vector<int> layers = Impl::taps_of(f);
    if (layers.size() != kTaps)
        throw Error("The block drafter file names no 5 target layers (dflash.target_layers).");
    return layers;
}

Reservation BlockDraft::reservation(const std::filesystem::path& file) {
    const gguf::File f = gguf::File::open(file, true);
    check_file(f);
    const int E = static_cast<int>(meta(f, "dflash.embedding_length"));
    const int FF = static_cast<int>(meta(f, "dflash.feed_forward_length"));
    const int n_vocab = static_cast<int>(f.tensor("selector_predecessor.weight")->shape[1]);
    return {"block drafter: weights, rings and activations", arena_bytes(f) + Impl::device_bytes(E, FF, n_vocab)};
}

BlockDraft::BlockDraft(const Matrix& token_embd, const Matrix& output, cudaStream_t stream,
                       const std::filesystem::path& file)
    : impl_(std::make_unique<Impl>(token_embd, output, stream, file)) {}

BlockDraft::~BlockDraft() = default;

void BlockDraft::checkpoint_rows(int end, std::vector<std::span<uint8_t>>& out) const {
    const size_t width = size_t{kKvHeads} * kHeadDim;  // a ring row's F16 values
    for (int l = 0; l < kLayers; ++l)
        for (uint16_t* ring : {impl_->ring_k(l), impl_->ring_v(l)})
            for (int pos = std::max(0, end - kWindow); pos < end;) {
                const int row = pos % kWindow, n = std::min(kWindow - row, end - pos);
                out.emplace_back(reinterpret_cast<uint8_t*>(ring + size_t(row) * width),
                                 size_t(n) * width * sizeof(uint16_t));
                pos += n;
            }
}

void BlockDraft::commit(const float* taps, int pos0, int n) {
    if (n <= 0)
        return;
    const auto start = Clock::now();
    impl_->commit(taps, pos0, n);
    commit_ms += ms_since(start);
    committed += n;
}

void BlockDraft::draft(int32_t anchor, int position, Lattice& out) {
    const auto start = Clock::now();
    impl_->draft(anchor, position, out);
    draft_ms += ms_since(start);
    ++passes;
}

}  // namespace torch::model

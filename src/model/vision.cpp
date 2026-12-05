#include "model/vision.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#include "core/cuda_check.h"
#include "core/error.h"
#include "formats/types.h"
#include "gguf/gguf.h"
#include "kernels/gemm/gemm.h"
#include "kernels/vision/vision.h"

namespace torch::model {
namespace {

// The encoder the kernels are written for: Qwen4-35B-A3B's (its config.json "vision_config").
constexpr int kDim = 1152, kHeads = 16, kFf = 4304, kLayers = 27, kMerge = 2;
constexpr int kFfPad = 4352;  // the MLP's width padded to a multiple of 64 (gemm_bf16_tc's K), with zero weights
constexpr int kQkv = 3 * kDim, kMerged = kMerge * kMerge * kDim;
constexpr float kRopeBase = 10000.0f;  // the vision rotary embedding's base (Qwen4MoeVisionConfig's default)
constexpr uint64_t kAlign = 256;

uint64_t align(uint64_t n) {
    return (n + kAlign - 1) / kAlign * kAlign;
}

int rows_pad(int patches) {
    return (patches + kernels::kVisionRows - 1) / kernels::kVisionRows * kernels::kVisionRows;
}

// Where each weight goes in the device arena; built once with a null base to size it.
struct Weights {
    float *patch_w, *patch_b, *pos;  // [kDim][768] (the two temporal kernels summed), [kDim], [side * side][kDim]
    struct Block {
        float *ln1_w, *ln1_b, *qkv_b, *out_b, *ln2_w, *ln2_b, *up_b, *down_b;
        uint8_t *qkv_w, *out_w, *up_w,
            *down_w;  // BF16 rows: [kQkv][kDim], [kDim][kDim], [kFfPad][kDim], [kDim][kFfPad]
    } blocks[kLayers];
    float *post_w, *post_b, *mm0_b, *mm2_b;
    uint8_t *mm0_w, *mm2_w;  // [kMerged][kMerged], [embd][kMerged]
};

// The device scratch of an image of up to max_tokens tokens.
struct Scratch {
    uint8_t* rgb;
    float *patches, *hidden, *hidden2, *normed, *big;
    uint16_t *q16, *k16, *v16;
};

// The next `bytes` of an arena at `base` (null: only counting them in `used`).
template <class T>
T* take(uint8_t* base, uint64_t& used, uint64_t bytes) {
    T* p = base ? reinterpret_cast<T*>(base + used) : nullptr;
    used += align(bytes);
    return p;
}

Weights lay_out(uint8_t* base, int side, int embd, uint64_t& used) {
    Weights w{};
    used = 0;
    const auto f32 = [&](uint64_t n) { return take<float>(base, used, n * 4); };
    const auto bf16 = [&](uint64_t rows, uint64_t cols) { return take<uint8_t>(base, used, rows * cols * 2); };
    w.patch_w = f32(uint64_t{kDim} * kernels::kVisionPatchValues), w.patch_b = f32(kDim);
    w.pos = f32(static_cast<uint64_t>(side) * static_cast<uint64_t>(side) * kDim);
    for (auto& b : w.blocks) {
        b.ln1_w = f32(kDim), b.ln1_b = f32(kDim), b.ln2_w = f32(kDim), b.ln2_b = f32(kDim);
        b.qkv_w = bf16(kQkv, kDim), b.qkv_b = f32(kQkv);
        b.out_w = bf16(kDim, kDim), b.out_b = f32(kDim);
        b.up_w = bf16(kFfPad, kDim), b.up_b = f32(kFfPad);
        b.down_w = bf16(kDim, kFfPad), b.down_b = f32(kDim);
    }
    w.post_w = f32(kDim), w.post_b = f32(kDim);
    w.mm0_w = bf16(kMerged, kMerged), w.mm0_b = f32(kMerged);
    w.mm2_w = bf16(static_cast<uint64_t>(embd), kMerged), w.mm2_b = f32(static_cast<uint64_t>(embd));
    return w;
}

Scratch lay_out_scratch(uint8_t* base, int max_tokens, uint64_t& used) {
    Scratch s{};
    used = 0;
    const uint64_t patches = uint64_t{4} * static_cast<uint64_t>(max_tokens);
    const uint64_t pad = static_cast<uint64_t>(rows_pad(static_cast<int>(patches)));
    s.rgb = take<uint8_t>(base, used,
                          static_cast<uint64_t>(max_tokens) * Vision::kPixelsPerToken * Vision::kPixelsPerToken * 3);
    s.patches = take<float>(base, used, patches * kernels::kVisionPatchValues * 4);
    s.hidden = take<float>(base, used, patches * kDim * 4);
    s.hidden2 = take<float>(base, used, patches * kDim * 4);
    s.normed = take<float>(base, used, patches * kDim * 4);
    s.big = take<float>(base, used, patches * std::max(kQkv, kFfPad) * 4);
    s.q16 = take<uint16_t>(base, used, pad * kHeads * kernels::kVisionHeadPad * 2);
    s.k16 = take<uint16_t>(base, used, pad * kHeads * kernels::kVisionHeadPad * 2);
    s.v16 = take<uint16_t>(base, used, pad * kHeads * kernels::kVisionHeadDim * 2);
    return s;
}

// The file's shape, checked against the encoder above: throws Error naming the first difference.
struct Checked {
    int side = 0;  // the learned position grid is side x side
};

Checked check(const gguf::File& f, int embd) {
    const auto fail = [&](const std::string& what) {
        throw Error(f.parts().empty() ? what : f.parts()[0].path.string() + ": " + what);
    };
    const auto key = [&](const char* name, int64_t want) {
        const auto v = f.get<int64_t>(name);
        if (!v || *v != want)
            fail(std::string(name) + " is " + (v ? std::to_string(*v) : "missing") + ", not " + std::to_string(want) +
                 ": this is not Qwen4-35B-A3B's vision encoder.");
    };
    if (f.get<std::string>("general.architecture") != "clip" ||
        f.get<std::string>("clip.projector_type") != "qwen3vl_merger")
        fail("not a vision encoder file of projector type qwen3vl_merger (an mmproj file of Qwen4-35B-A3B).");
    key("clip.vision.embedding_length", kDim);
    key("clip.vision.block_count", kLayers);
    key("clip.vision.attention.head_count", kHeads);
    key("clip.vision.feed_forward_length", kFf);
    key("clip.vision.patch_size", kernels::kVisionPatch);
    key("clip.vision.spatial_merge_size", kMerge);
    key("clip.vision.projection_dim", embd);
    const auto eps = f.get<float>("clip.vision.attention.layer_norm_epsilon");
    if (!eps || std::fabs(*eps - 1e-6f) > 1e-9f)
        fail("clip.vision.attention.layer_norm_epsilon is not 1e-6.");
    for (const char* name : {"clip.vision.image_mean", "clip.vision.image_std"}) {
        const auto v = f.get<std::vector<float>>(name);
        if (!v || v->size() != 3 || std::any_of(v->begin(), v->end(), [](float x) { return x != 0.5f; }))
            fail(std::string(name) + " is not 0.5 for each channel.");
    }
    if (const auto deep = f.get<std::vector<bool>>("clip.vision.is_deepstack_layers"))
        if (std::any_of(deep->begin(), deep->end(), [](bool b) { return b; }))
            fail("the file has deepstack layers, which the engine does not run.");
    const auto tensor = [&](const std::string& name, Type type, std::array<int64_t, 4> shape) {
        const gguf::TensorInfo* t = f.tensor(name);
        if (!t)
            fail("tensor " + name + " is missing.");
        if (t->type != static_cast<uint32_t>(type) || t->shape != shape)
            fail("tensor " + name + " does not have the expected shape and format.");
    };
    const gguf::TensorInfo* pos = f.tensor("v.position_embd.weight");
    if (!pos)
        fail("tensor v.position_embd.weight is missing.");
    const int side = static_cast<int>(std::lround(std::sqrt(static_cast<double>(pos->shape[1]))));
    tensor("v.position_embd.weight", Type::F32, {kDim, int64_t{side} * side, 1, 1});
    for (const char* name : {"v.patch_embd.weight", "v.patch_embd.weight.1"})
        tensor(name, Type::F32, {kernels::kVisionPatch, kernels::kVisionPatch, 3, kDim});
    tensor("v.patch_embd.bias", Type::F32, {kDim, 1, 1, 1});
    for (int l = 0; l < kLayers; ++l) {
        const std::string b = "v.blk." + std::to_string(l) + ".";
        for (const char* n : {"ln1.weight", "ln1.bias", "ln2.weight", "ln2.bias", "attn_out.bias", "ffn_down.bias"})
            tensor(b + n, Type::F32, {kDim, 1, 1, 1});
        tensor(b + "attn_qkv.weight", Type::BF16, {kDim, kQkv, 1, 1});
        tensor(b + "attn_qkv.bias", Type::F32, {kQkv, 1, 1, 1});
        tensor(b + "attn_out.weight", Type::BF16, {kDim, kDim, 1, 1});
        tensor(b + "ffn_up.weight", Type::BF16, {kDim, kFf, 1, 1});
        tensor(b + "ffn_up.bias", Type::F32, {kFf, 1, 1, 1});
        tensor(b + "ffn_down.weight", Type::BF16, {kFf, kDim, 1, 1});
    }
    tensor("v.post_ln.weight", Type::F32, {kDim, 1, 1, 1});
    tensor("v.post_ln.bias", Type::F32, {kDim, 1, 1, 1});
    tensor("mm.0.weight", Type::BF16, {kMerged, kMerged, 1, 1});
    tensor("mm.0.bias", Type::F32, {kMerged, 1, 1, 1});
    tensor("mm.2.weight", Type::BF16, {kMerged, embd, 1, 1});
    tensor("mm.2.bias", Type::F32, {embd, 1, 1, 1});
    return {side};
}

}  // namespace

struct Vision::Impl {
    int embd, max_tokens, side;
    cudaStream_t stream;
    uint8_t* arena = nullptr;
    uint8_t* scratch_base = nullptr;
    Weights w{};
    Scratch s{};

    Impl(const std::filesystem::path& file, int embd_, int max_tokens_, cudaStream_t stream_)
        : embd(embd_), max_tokens(max_tokens_), stream(stream_) {
        if (max_tokens < 1)
            throw Error("The vision encoder needs room for images of at least one token.");
        const gguf::File f = gguf::File::open(file);
        side = check(f, embd).side;
        uint64_t bytes = 0, scratch_bytes = 0;
        lay_out(nullptr, side, embd, bytes);
        lay_out_scratch(nullptr, max_tokens, scratch_bytes);
        try {
            TORCH_CUDA_CHECK(cudaMalloc(&arena, bytes));
            TORCH_CUDA_CHECK(cudaMalloc(&scratch_base, scratch_bytes));
            TORCH_CUDA_CHECK(cudaMemset(arena, 0, bytes));  // the MLP's padding rows and columns stay zero
            w = lay_out(arena, side, embd, bytes);
            s = lay_out_scratch(scratch_base, max_tokens, scratch_bytes);
            load(f);
        } catch (...) {
            release();
            throw;
        }
    }
    ~Impl() { release(); }
    void release() noexcept {
        cudaFree(arena);
        cudaFree(scratch_base);
        arena = scratch_base = nullptr;
    }

    // Tensor `name` of f as bytes.
    static std::vector<uint8_t> bytes_of(const gguf::File& f, const std::string& name) {
        const gguf::TensorInfo& t = *f.tensor(name);
        std::vector<uint8_t> out(t.nbytes);
        f.read(t, 0, t.nbytes, out.data());
        return out;
    }
    void put(void* dst, const std::vector<uint8_t>& src) const {
        TORCH_CUDA_CHECK(cudaMemcpy(dst, src.data(), src.size(), cudaMemcpyHostToDevice));
    }
    // rows of `cols` BF16 values into rows of `pitch` (the rest of each row stays zero)
    void put_rows(uint8_t* dst, const std::vector<uint8_t>& src, int rows, int cols, int pitch) const {
        TORCH_CUDA_CHECK(cudaMemcpy2D(dst, static_cast<size_t>(pitch) * 2, src.data(), static_cast<size_t>(cols) * 2,
                                      static_cast<size_t>(cols) * 2, static_cast<size_t>(rows),
                                      cudaMemcpyHostToDevice));
    }

    void load(const gguf::File& f) {
        {  // the two temporal halves of the patch kernel see the same frame twice: their sum is the kernel
            const auto a = bytes_of(f, "v.patch_embd.weight"), b = bytes_of(f, "v.patch_embd.weight.1");
            std::vector<float> sum(a.size() / 4);
            const auto* fa = reinterpret_cast<const float*>(a.data());
            const auto* fb = reinterpret_cast<const float*>(b.data());
            for (size_t i = 0; i < sum.size(); ++i)
                sum[i] = fa[i] + fb[i];
            TORCH_CUDA_CHECK(cudaMemcpy(w.patch_w, sum.data(), sum.size() * 4, cudaMemcpyHostToDevice));
        }
        put(w.patch_b, bytes_of(f, "v.patch_embd.bias"));
        put(w.pos, bytes_of(f, "v.position_embd.weight"));
        for (int l = 0; l < kLayers; ++l) {
            const std::string p = "v.blk." + std::to_string(l) + ".";
            Weights::Block& b = w.blocks[l];
            put(b.ln1_w, bytes_of(f, p + "ln1.weight"));
            put(b.ln1_b, bytes_of(f, p + "ln1.bias"));
            put(b.ln2_w, bytes_of(f, p + "ln2.weight"));
            put(b.ln2_b, bytes_of(f, p + "ln2.bias"));
            put(b.qkv_w, bytes_of(f, p + "attn_qkv.weight"));
            put(b.qkv_b, bytes_of(f, p + "attn_qkv.bias"));
            put(b.out_w, bytes_of(f, p + "attn_out.weight"));
            put(b.out_b, bytes_of(f, p + "attn_out.bias"));
            put(b.up_w, bytes_of(f, p + "ffn_up.weight"));  // rows kFf .. kFfPad - 1 stay zero
            put(b.up_b, bytes_of(f, p + "ffn_up.bias"));
            put_rows(b.down_w, bytes_of(f, p + "ffn_down.weight"), kDim, kFf, kFfPad);
            put(b.down_b, bytes_of(f, p + "ffn_down.bias"));
        }
        put(w.post_w, bytes_of(f, "v.post_ln.weight"));
        put(w.post_b, bytes_of(f, "v.post_ln.bias"));
        put(w.mm0_w, bytes_of(f, "mm.0.weight"));
        put(w.mm0_b, bytes_of(f, "mm.0.bias"));
        put(w.mm2_w, bytes_of(f, "mm.2.weight"));
        put(w.mm2_b, bytes_of(f, "mm.2.bias"));
    }

    int tokens(int width, int height) const {
        const int k = Vision::kPixelsPerToken;
        if (width < k || height < k || width % k != 0 || height % k != 0)
            throw Error("An image's width and height must be positive multiples of 32 pixels, not " +
                        std::to_string(width) + " x " + std::to_string(height) + ".");
        const int64_t n = int64_t{width / k} * (height / k);
        if (n > max_tokens)
            throw Error("A " + std::to_string(width) + " x " + std::to_string(height) + " image takes " +
                        std::to_string(n) + " tokens; the vision encoder takes at most " + std::to_string(max_tokens) +
                        ".");
        return static_cast<int>(n);
    }

    void gemm(const uint8_t* weights, int rows, int cols, const float* x, float* y, int columns) const {
        if (!kernels::gemm_bf16_tc(weights, rows, cols, x, y, columns, 0.0f, stream))
            throw Error("The vision encoder's product of width " + std::to_string(cols) + " is not supported.");
    }

    // TORCH_VISION_DUMP=DIR: the residual stream after the embedding and after each block, DIR/vision-L.f32
    // ([patches][1152] F32; L = 0 the embedding, L = b + 1 after block b). Slow: each one waits for the GPU.
    const char* dump_dir = std::getenv("TORCH_VISION_DUMP");
    void dump(const float* x, int patches, int layer) const {
        if (!dump_dir)
            return;
        std::vector<float> h(static_cast<size_t>(patches) * kDim);
        TORCH_CUDA_CHECK(cudaMemcpyAsync(h.data(), x, h.size() * 4, cudaMemcpyDeviceToHost, stream));
        TORCH_CUDA_CHECK(cudaStreamSynchronize(stream));
        const std::string path = std::string(dump_dir) + "/vision-" + std::to_string(layer) + ".f32";
        if (std::FILE* f = std::fopen(path.c_str(), "wb")) {
            std::fwrite(h.data(), 4, h.size(), f);
            std::fclose(f);
        }
    }

    // TORCH_VISION_ROWS=FILE[,FILE...]: the k-th image encoded takes its rows from the k-th file instead (tokens x
    // width F32), so the language model can be checked on another implementation's image rows (docs/development.md).
    int encoded = 0;
    bool rows_from_file(std::span<float> out) {
        const char* list = std::getenv("TORCH_VISION_ROWS");
        if (!list)
            return false;
        std::string files(list), path;
        for (int k = 0; k <= encoded; ++k) {
            const size_t comma = files.find(',');
            path = files.substr(0, comma);
            files = comma == std::string::npos ? "" : files.substr(comma + 1);
        }
        ++encoded;
        std::FILE* f = std::fopen(path.c_str(), "rb");
        const size_t n = f ? std::fread(out.data(), sizeof(float), out.size() + 1, f) : 0;
        if (f)
            std::fclose(f);
        if (n != out.size())
            throw Error("TORCH_VISION_ROWS: " + path + " does not hold this image's tokens x width F32 values.");
        return true;
    }

    void encode(const uint8_t* rgb, int width, int height, std::span<float> out) {
        const int n_tokens = tokens(width, height);
        if (out.size() != static_cast<size_t>(n_tokens) * static_cast<size_t>(embd))
            throw Error("The output of an image's encoding holds tokens x the model's width floats.");
        if (rows_from_file(out))
            return;
        const int rows = height / kernels::kVisionPatch, cols = width / kernels::kVisionPatch;
        const int patches = rows * cols, pad = rows_pad(patches);
        const size_t rgb_bytes = static_cast<size_t>(width) * static_cast<size_t>(height) * 3;
        TORCH_CUDA_CHECK(cudaMemcpyAsync(s.rgb, rgb, rgb_bytes, cudaMemcpyHostToDevice, stream));
        // rows past the image and dimensions 72-79 of the attention's inputs are zero
        TORCH_CUDA_CHECK(cudaMemsetAsync(s.q16, 0, size_t{2} * kHeads * pad * kernels::kVisionHeadPad, stream));
        TORCH_CUDA_CHECK(cudaMemsetAsync(s.k16, 0, size_t{2} * kHeads * pad * kernels::kVisionHeadPad, stream));
        TORCH_CUDA_CHECK(cudaMemsetAsync(s.v16, 0, size_t{2} * kHeads * pad * kernels::kVisionHeadDim, stream));
        kernels::vision_patches(s.rgb, width, height, s.patches, stream);
        float *x = s.hidden, *x2 = s.hidden2;
        kernels::vision_linear_f32(s.patches, patches, w.patch_w, kDim, kernels::kVisionPatchValues, w.patch_b, x,
                                   stream);
        kernels::vision_add_positions(x, w.pos, side, rows, cols, kDim, stream);
        dump(x, patches, 0);
        const float scale = 1.0f / std::sqrt(static_cast<float>(kernels::kVisionHeadDim));
        using kernels::VisionAct;
        for (const Weights::Block& b : w.blocks) {
            kernels::vision_layer_norm(x, b.ln1_w, b.ln1_b, s.normed, patches, kDim, 1e-6f, stream);
            gemm(b.qkv_w, kQkv, kDim, s.normed, s.big, patches);
            kernels::vision_bias_act(s.big, b.qkv_b, kQkv, patches, VisionAct::none, nullptr, stream);
            kernels::vision_rope_split(s.big, s.q16, s.k16, s.v16, patches, pad, cols, kHeads, kRopeBase, stream);
            kernels::attention_vision(s.q16, s.k16, s.v16, s.normed, patches, pad, kHeads, scale, stream);
            gemm(b.out_w, kDim, kDim, s.normed, x2, patches);
            kernels::vision_bias_act(x2, b.out_b, kDim, patches, VisionAct::none, x, stream);
            std::swap(x, x2);
            kernels::vision_layer_norm(x, b.ln2_w, b.ln2_b, s.normed, patches, kDim, 1e-6f, stream);
            gemm(b.up_w, kFfPad, kDim, s.normed, s.big, patches);
            kernels::vision_bias_act(s.big, b.up_b, kFfPad, patches, VisionAct::gelu_tanh, nullptr, stream);
            gemm(b.down_w, kDim, kFfPad, s.big, x2, patches);
            kernels::vision_bias_act(x2, b.down_b, kDim, patches, VisionAct::none, x, stream);
            std::swap(x, x2);
            dump(x, patches, static_cast<int>(&b - w.blocks) + 1);
        }
        // the merger: each window's four normed patches, which are consecutive, as one row of 4 x 1,152
        kernels::vision_layer_norm(x, w.post_w, w.post_b, s.normed, patches, kDim, 1e-6f, stream);
        gemm(w.mm0_w, kMerged, kMerged, s.normed, s.big, n_tokens);
        kernels::vision_bias_act(s.big, w.mm0_b, kMerged, n_tokens, VisionAct::gelu_erf, nullptr, stream);
        gemm(w.mm2_w, embd, kMerged, s.big, x2, n_tokens);
        kernels::vision_bias_act(x2, w.mm2_b, embd, n_tokens, VisionAct::none, nullptr, stream);
        TORCH_CUDA_CHECK(cudaGetLastError());
        TORCH_CUDA_CHECK(cudaMemcpyAsync(out.data(), x2, out.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
        TORCH_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
};

Vision::Vision(const std::filesystem::path& file, int embd, int max_tokens, CUstream_st* stream)
    : impl_(std::make_unique<Impl>(file, embd, max_tokens, stream)) {}

Vision::~Vision() = default;

Reservation Vision::reservation(const std::filesystem::path& file, int max_tokens) {
    const gguf::File f = gguf::File::open(file, true);
    const auto embd = f.get<int64_t>("clip.vision.projection_dim");
    const int side = check(f, embd ? static_cast<int>(*embd) : 0).side;
    uint64_t bytes = 0, scratch = 0;
    lay_out(nullptr, side, static_cast<int>(*embd), bytes);
    lay_out_scratch(nullptr, max_tokens, scratch);
    return {"vision encoder and room for an image of " + std::to_string(max_tokens) + " tokens", bytes + scratch};
}

int Vision::max_tokens() const noexcept {
    return impl_->max_tokens;
}

int Vision::embd() const noexcept {
    return impl_->embd;
}

int Vision::tokens(int width, int height) const {
    return impl_->tokens(width, height);
}

void Vision::encode(const uint8_t* rgb, int width, int height, std::span<float> out) {
    impl_->encode(rgb, width, height, out);
}

}  // namespace torch::model

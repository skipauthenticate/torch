// The block drafter on a synthetic context: commits `positions` positions of hashed taps (in two parts, the second
// starting mid-way through a 64-column group), drafts the block after them from `anchor`, and writes the lattice to
// OUT (int32 candidates [15][16], then float scores [15][16][16]). Then times `repeats` more draft passes and requires
// each lattice to be bitwise the first. Loads the drafter and the target's output head (4.4 GB); run by hand on the
// Orin:
//   block_draft_check DRAFTER TARGET OUT [positions] [anchor] [repeats]
// Its lattice is not compared with another implementation: on these taps a 1e-7 change to the inputs alone moves the
// final hidden state by 13% through the Q8 rounding of activations, so two correct implementations draft differently
// (checked 2026-12-20 against a float reference, stage by stage). The kernels' parity tests check the arithmetic, and
// acceptance on real text checks the drafts.
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <vector>

#include "core/cuda_check.h"
#include "gguf/gguf.h"
#include "model/block_draft.h"

using namespace torch;

namespace {

constexpr int kTaps = 5;

// Tap value j of position p: uniform in [-2, 2) from a 32-bit hash, exact in float (the reference computes the same).
float tap(uint32_t p, uint32_t j, uint32_t width) {
    uint32_t x = p * width + j;
    x ^= x >> 16, x *= 0x7feb352du, x ^= x >> 15, x *= 0x846ca68bu, x ^= x >> 16;
    return static_cast<float>(x >> 8) * 0x1p-22f - 2.0f;
}

model::Matrix matrix(const gguf::TensorInfo& t, const uint8_t* data) {
    return {static_cast<Type>(t.type), static_cast<int>(t.shape[1]), static_cast<int>(t.shape[0]), data};
}

}  // namespace

int main(int argc, char** argv) try {
    if (argc < 4) {
        std::fprintf(stderr, "usage: block_draft_check DRAFTER TARGET OUT [positions] [anchor] [repeats]\n");
        return 2;
    }
    const int positions = argc > 4 ? std::atoi(argv[4]) : 2100;
    const int32_t anchor = argc > 5 ? std::atoi(argv[5]) : 1000;
    const int repeats = argc > 6 ? std::atoi(argv[6]) : 20;
    const gguf::File target = gguf::File::open_model(argv[2]);
    const gguf::TensorInfo* embd = target.tensor("token_embd.weight");
    const gguf::TensorInfo* head = target.tensor("output.weight");
    if (!embd || !head)
        throw Error("The target has no token_embd.weight or output.weight.");
    void* h = nullptr;
    TORCH_CUDA_CHECK(cudaHostAlloc(&h, head->nbytes, cudaHostAllocMapped));
    target.read(*head, 0, head->nbytes, h);
    void* head_device = nullptr;
    TORCH_CUDA_CHECK(cudaHostGetDevicePointer(&head_device, h, 0));
    cudaStream_t stream;
    TORCH_CUDA_CHECK(cudaStreamCreate(&stream));
    model::BlockDraft draft(matrix(*embd, target.mapped(*embd).data()),
                            matrix(*head, static_cast<const uint8_t*>(head_device)), stream, argv[1]);

    const auto width = static_cast<uint32_t>(kTaps * embd->shape[0]);
    float* taps = nullptr;
    TORCH_CUDA_CHECK(cudaMallocManaged(&taps, sizeof(float) * width * static_cast<size_t>(positions)));
    for (uint32_t p = 0; p < static_cast<uint32_t>(positions); ++p)
        for (uint32_t j = 0; j < width; ++j)
            taps[p * width + j] = tap(p, j, width);
    const int first = positions / 2 + 5;
    draft.commit(taps, 0, first);
    draft.commit(taps + size_t{width} * first, first, positions - first);

    model::BlockDraft::Lattice lattice;
    draft.draft(anchor, positions, lattice);
    std::ofstream out(argv[3], std::ios::binary);
    out.write(reinterpret_cast<const char*>(lattice.cand.data()), sizeof(lattice.cand));
    out.write(reinterpret_cast<const char*>(lattice.score.data()), sizeof(lattice.score));
    if (!out)
        throw Error("Cannot write the lattice.");
    std::printf("greedy drafts:");
    for (const model::Drafted& d : lattice.greedy())
        std::printf(" %d (%.2f)", d.token, d.prob);
    std::printf("\ncommit of %d positions: %.1f ms\n", positions, draft.commit_ms);

    draft.draft_ms = 0;
    for (int r = 0; r < repeats; ++r) {
        model::BlockDraft::Lattice again;
        draft.draft(anchor, positions, again);
        if (again.cand != lattice.cand || again.score != lattice.score)
            throw Error("A repeated draft pass gave another lattice.");
    }
    if (repeats > 0)
        std::printf("draft pass: %.2f ms (mean of %d, bitwise repeatable)\n", draft.draft_ms / repeats, repeats);
    cudaFree(taps);
    cudaFreeHost(h);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "block_draft_check: %s\n", e.what());
    return 1;
}

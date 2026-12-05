// `torch vision`: encodes an image with the vision encoder alone and writes its tokens' input rows, for the encoder's
// reference check (tests/model/vision_reference.py) and its timing.
#include "model/vision.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "core/cuda_check.h"
#include "core/error.h"
#include "gguf/gguf.h"
#include "ppm.h"

namespace torch {
namespace {

constexpr const char* kUsage =
    "usage: torch vision [options] MMPROJ.gguf IMAGE.ppm\n"
    "\n"
    "Encodes IMAGE (a binary PPM whose sides are multiples of 32 pixels; tools/prepare_image.py writes one) with the\n"
    "vision encoder in MMPROJ and prints the time it took.\n"
    "\n"
    "options:\n"
    "  --out FILE     write the tokens' input rows to FILE: tokens x width F32 values, token after token\n"
    "  --repeat N     encode N times and print each time (default 1)\n";

}  // namespace

int vision(int argc, char** argv) {
    std::vector<std::filesystem::path> files;
    std::filesystem::path out_path;
    int repeat = 1;
    try {
        for (int i = 0; i < argc; ++i) {
            const std::string_view arg = argv[i];
            if (arg == "--help" || arg == "-h") {
                std::fputs(kUsage, stdout);
                return 0;
            }
            if (arg == "--out" || arg == "--repeat") {
                if (i + 1 >= argc)
                    throw Error(std::string(arg) + " needs a value.");
                const char* v = argv[++i];
                if (arg == "--out") {
                    out_path = v;
                } else {
                    repeat = std::atoi(v);
                    if (repeat < 1)
                        throw Error("--repeat takes a whole number of at least 1.");
                }
            } else if (arg.starts_with("--")) {
                throw Error("Unknown option " + std::string(arg) + ".");
            } else {
                files.emplace_back(arg);
            }
        }
        if (files.size() != 2) {
            std::fputs(kUsage, stderr);
            return 2;
        }
        const Rgb image = read_ppm(files[1]);
        const auto embd = gguf::File::open(files[0], true).get<int64_t>("clip.vision.projection_dim");
        if (!embd)
            throw Error(files[0].string() + " has no clip.vision.projection_dim: it is not a vision encoder file.");
        cudaStream_t stream = nullptr;
        TORCH_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        const int width = static_cast<int>(*embd);
        const int tokens =
            (image.width / model::Vision::kPixelsPerToken) * (image.height / model::Vision::kPixelsPerToken);
        model::Vision vision(files[0], width, std::max(tokens, 1), stream);
        std::vector<float> rows(static_cast<size_t>(vision.tokens(image.width, image.height)) *
                                static_cast<size_t>(width));
        for (int r = 0; r < repeat; ++r) {
            const auto start = std::chrono::steady_clock::now();
            vision.encode(image.pixels.data(), image.width, image.height, rows);
            const double ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            std::printf("encoded %d x %d pixels, %zu tokens: %.1f ms\n", image.width, image.height,
                        rows.size() / static_cast<size_t>(width), ms);
        }
        if (!out_path.empty()) {
            std::ofstream out(out_path, std::ios::binary);
            out.write(reinterpret_cast<const char*>(rows.data()), static_cast<std::streamsize>(rows.size() * 4));
            if (!out)
                throw Error("Cannot write " + out_path.string() + ".");
            std::printf("wrote %s\n", out_path.string().c_str());
        }
        cudaStreamDestroy(stream);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "torch vision: %s\n", e.what());
        return 1;
    }
}

}  // namespace torch

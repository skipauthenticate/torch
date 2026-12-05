// Binary PPM (P6, maxval 255) images for the command line's image inputs: tools/prepare_image.py writes them from any
// picture, resized the way torch_server resizes a request's images.
#pragma once

#include <cctype>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "core/error.h"

namespace torch {

struct Rgb {
    int width = 0, height = 0;
    std::vector<uint8_t> pixels;  // height rows of width pixels, 3 bytes (R, G, B) each
};

inline Rgb read_ppm(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    const std::string data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const auto fail = [&]() -> Rgb { throw Error(path.string() + " is not a binary PPM image (P6, maxval 255)."); };
    size_t at = 2;
    const auto number = [&]() {
        while (at < data.size() && (std::isspace(static_cast<unsigned char>(data[at])) || data[at] == '#')) {
            if (data[at] == '#')
                while (at < data.size() && data[at] != '\n')
                    ++at;
            else
                ++at;
        }
        long v = -1;
        while (at < data.size() && std::isdigit(static_cast<unsigned char>(data[at])) && v < 1 << 20)
            v = (v < 0 ? 0 : v * 10) + (data[at++] - '0');
        return v;
    };
    if (!in && data.empty())
        throw Error("Cannot read " + path.string() + ".");
    if (data.size() < 2 || data[0] != 'P' || data[1] != '6')
        return fail();
    Rgb out;
    const long w = number(), h = number(), maxval = number();
    if (w < 1 || h < 1 || w > 1 << 15 || h > 1 << 15 || maxval != 255 || at >= data.size() ||
        !std::isspace(static_cast<unsigned char>(data[at])))
        return fail();
    ++at;  // the one whitespace byte before the pixels
    const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h) * 3;
    if (data.size() - at < n)
        return fail();
    out.width = static_cast<int>(w), out.height = static_cast<int>(h);
    out.pixels.assign(data.begin() + static_cast<std::ptrdiff_t>(at),
                      data.begin() + static_cast<std::ptrdiff_t>(at + n));
    return out;
}

}  // namespace torch

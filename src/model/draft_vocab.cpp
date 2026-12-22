// The draft vocabulary file and the head ids it gives (model/draft.h), apart from the GPU code so that the unit tests
// run anywhere: tests/unit/draft_vocab_test.cpp.
#include <charconv>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

#include "core/error.h"
#include "model/draft.h"

namespace torch::model {

DraftVocab read_draft_vocab(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (!in)
        throw Error("Cannot read " + path.string() + ".");
    DraftVocab out;
    bool extra = false;
    int number = 0;
    for (std::string line; std::getline(in, line);) {
        ++number;
        const auto bad = [&] {
            return Error(path.string() + ":" + std::to_string(number) +
                         ": a draft vocabulary line is one token id, or the one line \"+\" before the extra ids.");
        };
        if (line == "+") {
            if (extra)
                throw bad();
            extra = true;
            continue;
        }
        int32_t id = -1;
        const char* end = line.data() + line.size();
        if (line.empty() || line[0] == '-' || std::from_chars(line.data(), end, id).ptr != end || id < 0)
            throw bad();
        (extra ? out.extra : out.ids).push_back(id);
    }
    return out;
}

std::vector<int32_t> head_ids(std::vector<DraftVariant>& variants, const DraftVocab& vocab) {
    if (vocab.extra.empty())
        return vocab.ids;
    int rows = 0;
    for (const DraftVariant& v : variants)
        if (v.head_rows > 0) {
            if (rows > 0 && v.head_rows != rows)
                throw Error("A draft vocabulary with extra rows takes variants of one head size.");
            rows = v.head_rows;
        }
    if (rows == 0 || rows > static_cast<int>(vocab.ids.size()))
        return vocab.ids;  // a full head, or one larger than the list (Draft reports it): no extra rows
    std::vector<int32_t> ids(vocab.ids.begin(), vocab.ids.begin() + rows);
    ids.insert(ids.end(), vocab.extra.begin(), vocab.extra.end());
    for (DraftVariant& v : variants)
        if (v.head_rows > 0)
            v.counted_rows = rows, v.head_rows = static_cast<int>(ids.size());
    return ids;
}

}  // namespace torch::model

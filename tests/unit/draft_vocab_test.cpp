// Checks the draft vocabulary file (model::read_draft_vocab): ids, and extra ids after a "+" line; and the head ids
// it gives (model::head_ids): the variant's head rows of the list, then the extra rows, which it does not count.
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "check.h"
#include "core/error.h"
#include "model/draft.h"

using namespace torch;
using model::DraftVariant;
using model::DraftVocab;

namespace {

std::filesystem::path write(const std::string& name, const std::string& text) {
    const auto path = std::filesystem::temp_directory_path() / ("draft_vocab_test-" + name + ".txt");
    std::ofstream(path) << text;
    return path;
}

bool throws(auto&& f) {
    try {
        f();
        return false;
    } catch (const Error&) {
        return true;
    }
}

}  // namespace

int main() {
    const DraftVocab plain = model::read_draft_vocab(write("plain", "5\n6\n7\n8\n"));
    CHECK((plain.ids == std::vector<int32_t>{5, 6, 7, 8}) && plain.extra.empty());
    const DraftVocab extra = model::read_draft_vocab(write("extra", "5\n6\n7\n8\n+\n9\n10\n"));
    CHECK((extra.ids == std::vector<int32_t>{5, 6, 7, 8}) && (extra.extra == std::vector<int32_t>{9, 10}));
    // One id or the one "+" a line, nothing else: a second or malformed marker, signs, two ids, blank lines.
    for (const char* text : {"5\nsix\n", "5\n+\n6\n+\n7\n", "5\n+5\n", "5\n++\n6\n", "5\n+ \n6\n", "5\n-6\n", "5\n-0\n",
                             "5 6\n", "5\n\n6\n", "5\n99999999999\n"})
        CHECK(throws([text] { model::read_draft_vocab(write("bad", text)); }));
    CHECK(throws([] { model::read_draft_vocab(std::filesystem::temp_directory_path() / "draft_vocab_test-none"); }));

    // Without extra ids: the list as it is, the variants untouched.
    std::vector<DraftVariant> variants(1);
    variants[0].head_rows = 3;
    CHECK(model::head_ids(variants, plain) == plain.ids);
    CHECK(variants[0].head_rows == 3 && variants[0].counted_rows == 0);
    // With them: the variant's rows of the list, then the extra ones, counting its own.
    CHECK((model::head_ids(variants, extra) == std::vector<int32_t>{5, 6, 7, 9, 10}));
    CHECK(variants[0].head_rows == 5 && variants[0].counted_rows == 3);
    // A full head, or one larger than the list, takes no extra rows.
    std::vector<DraftVariant> full(1);
    CHECK(model::head_ids(full, extra) == extra.ids && full[0].head_rows == 0 && full[0].counted_rows == 0);
    std::vector<DraftVariant> large(1);
    large[0].head_rows = 9;
    CHECK(model::head_ids(large, extra) == extra.ids && large[0].head_rows == 9 && large[0].counted_rows == 0);
    // Variants of different head sizes cannot share extra rows.
    std::vector<DraftVariant> two(2);
    two[0].head_rows = 2, two[1].head_rows = 3;
    CHECK(throws([&] { model::head_ids(two, extra); }));
    return test::test_exit_code();
}

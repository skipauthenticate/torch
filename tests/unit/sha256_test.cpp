// core/sha256.h against FIPS 180-4's example vectors, and a long input fed in uneven pieces.
#include "core/sha256.h"

#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

#include "check.h"

namespace {

std::string hex(const std::array<uint8_t, 32>& d) {
    std::string out;
    char buf[3];
    for (const uint8_t b : d) {
        std::snprintf(buf, sizeof buf, "%02x", b);
        out += buf;
    }
    return out;
}

std::string sha(std::string_view text) {
    return hex(torch::Sha256().add({reinterpret_cast<const uint8_t*>(text.data()), text.size()}).digest());
}

}  // namespace

int main() {
    CHECK(sha("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sha("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(sha("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
          "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    // a million 'a's, fed 1 + 63 + 1,000 + ... bytes at a time
    const std::vector<uint8_t> a(1000000, 'a');
    torch::Sha256 h;
    size_t at = 0;
    for (const size_t n : {size_t{1}, size_t{63}, size_t{1000}, size_t{64}, size_t{65}})
        h.add({a.data() + at, n}), at += n;
    h.add({a.data() + at, a.size() - at});
    CHECK(hex(h.digest()) == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
    return torch::test::test_exit_code();
}

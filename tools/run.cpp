// `torch run`: feeds token ids through the model one at a time, then decodes greedily, printing each step's most
// likely next tokens. It is the engine's M2 test driver: the model parity test (tests/model/) reads its --json output,
// and the residency test compares its --logits output byte for byte.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/budget.h"
#include "core/error.h"
#include "core/placement.h"
#include "model/block_draft.h"
#include "model/draft.h"
#include "model/model.h"
#include "model/vision.h"
#include "ppm.h"
#include "runtime/generator.h"

namespace torch {
namespace {

constexpr const char* kUsage =
    "usage: torch run [options] MODEL-00001-of-0000N.gguf --tokens ID,ID,...\n"
    "\n"
    "Feeds the tokens one at a time, then generates greedily, printing each step's top log-probabilities.\n"
    "The model's other shards are found next to shard 1 by their split names.\n"
    "\n"
    "  --tokens LIST   comma-separated prompt token ids, or @FILE to read them from FILE\n"
    "  -n N            tokens to generate after the prompt (default 16)\n"
    "  --stop-ids LIST stop generating after any of these token ids (comma-separated; it is kept)\n"
    "  --temperature T, --top-k K, --top-p P, --min-p P, --repetition-penalty R, --presence-penalty P,\n"
    "  --frequency-penalty F, --seed S\n"
    "                  sample instead of the greedy argmax (kernels/sampling/sample.h; temperature 1.0, top-k and "
    "top-p off\n"
    "                  unless given, a random seed when none is); the same seed gives the same tokens with and\n"
    "                  without --spec; penalties count this request's generated tokens only\n"
    "  --then LIST     another request after the first (repeatable): when its prompt extends the sequence so far,\n"
    "                  only its new tokens are fed (with --prefill, from the end of the last prefill: the tokens\n"
    "                  generated since are prefilled again with them); otherwise the sequence starts again\n"
    "  --cancel-after N  cancel each request after N generated windows (tests; Ctrl-C cancels between windows)\n"
    "  --cancel-prompt-after N  cancel the first request after N of its prompt's windows or prefill chunks (tests)\n"
    "  --top K         log-probabilities to print per step (default 5)\n"
    "  --context N     tokens the KV cache holds (default 2048, maximum 262144); above 2048 attention is sparse\n"
    "  --resident K    keep exactly experts 0 to K - 1 of every layer resident (residency tests)\n"
    "  --resident-total N  with --placement: stop the placement and the top-up after loading at N experts in total,\n"
    "                  in the same order, to compare runs at equal bytes (measurements)\n"
    "  --placement F   keep the experts most routed in route-count file F resident (default: every layer's first\n"
    "                  experts, as many as fit in memory)\n"
    "  --route-counts F  after the run, add how often each expert was routed for the generated tokens (not the\n"
    "                  prompt) to route-count file F\n"
    "  --lend-kv       keep more experts in the KV cache's unused tail, from position 16,384 of the context; before\n"
    "                  a window writes there, the experts in the next 16,384 positions' bytes stop being resident\n"
    "                  (the output is unchanged)\n"
    "  --lend-from P   --lend-kv from position P in steps of P (a multiple of 64; tests)\n"
    "  --logits FILE   write every step's raw F32 logits to FILE\n"
    "  --json FILE     write every step's top log-probabilities to FILE, one JSON object per line\n"
    "  --profile       print where decode time went: PLE rows, the GPU, expert reads, launches\n"
    "  --window T      feed the prompt T tokens at a time (1-8) as verify windows; every position's results must\n"
    "                  equal --window 1's bit for bit (generated tokens still go one at a time)\n"
    "  --checkpoint-at LIST  save block checkpoints at these token positions in each prompt that reaches them\n"
    "  --prefix-memory MiB   reserve device memory for checkpoints (default 0 for torch run)\n"
    "  --prefix-disk DIR     enable temporary disk checkpoints in a private directory\n"
    "  --prefix-disk-gib N   checkpoint disk limit in GiB (default 8 with --prefix-disk)\n"
    "  --prefill N     feed the prompt in prefill chunks of up to N tokens (1-4096), each kept whole; every\n"
    "                  position's state must equal --window 8's bit for bit; a chunk prints (and writes to --logits\n"
    "                  and --json) its last position only. Default with --quiet: 4096 unless --window or --accept is\n"
    "                  given; otherwise windows of --window tokens\n"
    "  --window-last N with --prefill, feed the prompt's last N tokens as windows (each position printed) and the\n"
    "                  rest as prefill chunks (model parity on prompts with images)\n"
    "  --accept K      keep only K tokens of each prompt window and run the next window from there (tests rollback)\n"
    "  --accept-from P apply --accept only to windows starting at position P or later (default 0)\n"
    "  --quiet         no per-step lines, and no logits copied to the host (for timing)\n"
    "  --swap N        after each generated window, up to N of the experts it read from the SSD become resident in\n"
    "                  place of the least recently routed ones of their layers (default 128; the output is unchanged)\n"
    "  --swap-prompt N at most N swaps after each of the prompt's windows (default 0)\n"
    "  --no-swap-when-full  when a window's misses fill the staging, drop the ones held so far instead of swapping\n"
    "                  them in then, within --swap's budget (the default, except with --lend-kv or --lend-from)\n"
    "  --fast-prefill  prefill's BF16 products on the tensor cores, the activations rounded to BF16: a shorter\n"
    "                  time to the first token, but prefill is not bitwise the windows, so the answer can differ\n"
    "  --no-lend-chunk  keep the prefill chunk's buffer idle between a prompt's end and the next prefill (by default\n"
    "                  it holds the experts the prompt routed most that are not resident; the output is unchanged)\n"
    "  --draft FILE    load the draft layer (tools/make_draft.py) and run it after every window: the KV-only\n"
    "                  pass at prompt positions, --draft-depth drafts at generated ones (M4 R3; the model's output\n"
    "                  is unchanged); or a block drafter (Muse Glimmer 1.5's DFlash-2 file), with --spec only\n"
    "  --draft-depth D drafts per generated token (default 3)\n"
    "  --spec D        generate speculatively: windows of the last token and up to D drafts (1-7; 1-15 with a\n"
    "                  block drafter) from the first draft variant, keeping the longest prefix the model agrees\n"
    "                  with (greedy; the same tokens as without)\n"
    "  --spec-policy P how many drafts a window verifies: fixed (all D), adaptive (the width that maximises\n"
    "                  expected tokens per millisecond, learned online; drafts all D first) or adaptive-stop (also\n"
    "                  stops drafting early; default adaptive-stop) or adaptive-tight (also stops once a draft would\n"
    "                  not be verified); with a block drafter every window verifies all its drafts\n"
    "                  In quiet greedy runs with prefill, adaptive policies can check longer passages from the\n"
    "                  prompt. D limits the draft model. The full model checks every copied token.\n"
    "  --carry-policy  with --then, the adaptive policy keeps what it learned from the request before (one process)\n"
    "  --vision FILE   load the vision encoder (the model's mmproj file) for --image\n"
    "  --image FILE    an image (binary PPM, sides multiples of 32 pixels: tools/prepare_image.py); repeatable. Each\n"
    "                  image token in a prompt (the template's <|image_pad|>) stands for the next image and becomes\n"
    "                  its (width / 32) x (height / 32) image tokens. Needs --vision and --prefill\n"
    "  --vision-max-tokens N  room for images of up to N tokens (default: the largest --image)\n"
    "  --draft-variants LIST  comma-separated HNORM:HEAD, HNORM stream or pooled, HEAD full or a number of\n"
    "                  --draft-vocab ids (default stream:full; with --spec on a pinned model file, stream with the\n"
    "                  shipped list's ids, at most 81,920); each keeps its own draft K/V cache\n"
    "  --check-draft-kv  with one draft variant, replay the final request and compare its active draft K/V rows\n"
    "                  bit for bit against an independent, one-row draft pass\n"
    "  --draft-vocab FILE  token ids, most frequent first, whitespace-separated (bench/draft_acceptance.py vocab;\n"
    "                  default with --spec on a pinned model file and no --draft-variants: the shipped list)\n"
    "  --acceptance-report FILE  print each variant's acceptance per depth and write it to FILE (JSON lines)\n";

using Clock = std::chrono::steady_clock;

std::atomic<model::Model*> g_cancel{nullptr};  // the model Ctrl-C cancels

void on_interrupt(int) {
    if (model::Model* m = g_cancel.load())
        m->cancel();
}

// Ctrl-C cancels the running request between windows while the guard lives.
struct CancelOnInterrupt {
    explicit CancelOnInterrupt(model::Model& m) {
        g_cancel = &m;
        std::signal(SIGINT, on_interrupt);
    }
    ~CancelOnInterrupt() {
        std::signal(SIGINT, SIG_DFL);
        g_cancel = nullptr;
    }
    CancelOnInterrupt(const CancelOnInterrupt&) = delete;
    CancelOnInterrupt& operator=(const CancelOnInterrupt&) = delete;
};

std::vector<int32_t> parse_tokens(std::string_view list) {
    std::vector<int32_t> out;
    while (!list.empty()) {
        const size_t comma = list.find(',');
        const std::string item(list.substr(0, comma));
        char* end = nullptr;
        const long v = std::strtol(item.c_str(), &end, 10);
        if (item.empty() || *end != '\0' || v < 0 || v > INT32_MAX)
            throw Error("--tokens takes comma-separated token ids, such as 760,6511,314.");
        out.push_back(static_cast<int32_t>(v));
        list = comma == std::string_view::npos ? std::string_view() : list.substr(comma + 1);
    }
    if (out.empty())
        throw Error("--tokens needs at least one token id.");
    return out;
}

int parse_count(const char* text, const char* option, int lo) {
    char* end = nullptr;
    const long v = std::strtol(text, &end, 10);
    if (*end != '\0' || v < lo || v > INT32_MAX)
        throw Error(std::string(option) + " takes a whole number of at least " + std::to_string(lo) + ".");
    return static_cast<int>(v);
}

// The calibration shipped for a pinned model file, by the name of its shard 1, in the source tree next to this
// binary's build folder or where scripts/install.sh puts it; empty for any other file. The same map as CALIBRATIONS
// in server/torch_server/__main__.py: keep them in step.
std::filesystem::path shipped_calibration(const std::filesystem::path& shard1) {
    static constexpr std::pair<std::string_view, std::string_view> kCalibrations[] = {
        {"Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf", "ed59f920"},
        {"Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf", "f5d175de-UD-IQ3_XXS"},
        {"Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf", "85a51187-Qwen4-UD-Q6_K_XL"},
        {"Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf", "38e9fe26-Qwen4-IQ3_XXS"},
    };
    std::error_code ec;
    const std::filesystem::path exe = std::filesystem::read_symlink("/proc/self/exe", ec);
    if (ec)
        return {};
    for (const auto& [file, folder] : kCalibrations) {
        if (shard1.filename().string() != file)
            continue;
        for (const char* root : {"../calibration", "../share/torch/calibration"})
            if (const auto dir = (exe.parent_path() / root / folder).lexically_normal();
                std::filesystem::is_directory(dir, ec))
                return dir;
    }
    return {};
}

std::vector<model::DraftVariant> parse_variants(std::string_view list) {
    std::vector<model::DraftVariant> out;
    while (!list.empty()) {
        const size_t comma = list.find(',');
        const std::string item(list.substr(0, comma));
        const size_t colon = item.find(':');
        const std::string hnorm = item.substr(0, colon),
                          head = colon == std::string::npos ? "" : item.substr(colon + 1);
        model::DraftVariant v;
        v.pooled_hnorm = hnorm == "pooled";
        if ((hnorm != "stream" && hnorm != "pooled") || head.empty())
            throw Error("--draft-variants takes HNORM:HEAD items, such as stream:full,pooled:40960.");
        v.head_rows = head == "full" ? 0 : parse_count(head.c_str(), "A draft head", 1);
        out.push_back(v);
        list = comma == std::string_view::npos ? std::string_view() : list.substr(comma + 1);
    }
    if (out.empty())
        throw Error("--draft-variants needs at least one variant.");
    return out;
}

std::string variant_name(const model::DraftVariant& v) {
    const int extra = v.counted_rows > 0 ? v.head_rows - v.counted_rows : 0;  // rows the probability does not count
    return std::string(v.pooled_hnorm ? "pooled" : "stream") + ":" +
           (v.head_rows ? std::to_string(v.head_rows - extra) : std::string("full")) +
           (extra ? "+" + std::to_string(extra) : std::string());
}

// Acceptance of one draft variant over the generated positions whose drafts all have a true token to compare with.
struct Acceptance {
    static constexpr double kBounds[] = {0.5, 0.7, 0.8, 0.9, 0.95, 0.99};  // draft-probability buckets
    static constexpr size_t kBuckets = std::size(kBounds) + 1;
    int steps = 0;
    std::vector<int> tried, accepted, lengths;  // per depth: drafted with every earlier draft right, and right
    int bucket_tried[kBuckets] = {}, bucket_accepted[kBuckets] = {};
    double kv_ms = 0, draft_ms = 0;
    int kv_positions = 0, draft_steps = 0;

    explicit Acceptance(int depth) : tried(depth), accepted(depth), lengths(depth + 1) {}

    // drafts[s] were made after decoding position first + s, so drafts[s][j] predicts sequence[first + s + 2 + j].
    void count(const std::vector<std::vector<model::Drafted>>& drafts, const std::vector<int32_t>& sequence,
               size_t first) {
        const size_t depth = tried.size();
        for (size_t s = 0; s < drafts.size(); ++s) {
            if (first + s + 1 + depth >= sequence.size())
                break;
            ++steps;
            size_t run = 0;
            for (size_t j = 0; j < depth; ++j) {
                const bool right = drafts[s][j].token == sequence[first + s + 2 + j];
                const size_t bucket = static_cast<size_t>(
                    std::upper_bound(std::begin(kBounds), std::end(kBounds), drafts[s][j].prob) - std::begin(kBounds));
                ++tried[j], ++bucket_tried[bucket];
                if (!right)
                    break;
                ++accepted[j], ++bucket_accepted[bucket], ++run;
            }
            ++lengths[run];
        }
    }
    double mean_accepted(size_t cap) const {
        double sum = 0;
        for (size_t n = 0; n < lengths.size(); ++n)
            sum += static_cast<double>(std::min(n, cap)) * lengths[n];
        return steps ? sum / steps : 0;
    }
};

struct Top {
    int32_t token;
    double logprob;
};

// The k most likely tokens and their log-probabilities; ties go to the lower token id, like the engine's argmax.
std::vector<Top> top_k(std::span<const float> logits, int k) {
    const float max = *std::max_element(logits.begin(), logits.end());
    double sum = 0;
    for (float x : logits)
        sum += std::exp(static_cast<double>(x) - max);
    const double log_sum = std::log(sum) + max;
    std::vector<int32_t> ids(logits.size());
    std::iota(ids.begin(), ids.end(), 0);
    k = std::min<int>(k, static_cast<int>(ids.size()));
    std::partial_sort(ids.begin(), ids.begin() + k, ids.end(), [&](int32_t a, int32_t b) {
        return logits[static_cast<size_t>(a)] > logits[static_cast<size_t>(b)] ||
               (logits[static_cast<size_t>(a)] == logits[static_cast<size_t>(b)] && a < b);
    });
    std::vector<Top> out;
    for (int i = 0; i < k; ++i)
        out.push_back(
            {ids[static_cast<size_t>(i)], logits[static_cast<size_t>(ids[static_cast<size_t>(i)])] - log_sum});
    return out;
}

}  // namespace

int run(int argc, char** argv) {
    std::optional<std::filesystem::path> shard1;
    std::vector<int32_t> prompt;
    std::vector<std::vector<int32_t>> turns;  // the requests after the first (--then)
    std::vector<int32_t> stop_ids;            // generation stops after any of these (--stop-ids)
    int cancel_after = 0;                     // generated windows before Model::cancel() (tests); 0: never
    int cancel_prompt_after = 0;              // the first request's prompt windows or chunks before it (tests)
    int generate = 16, top = 5, window = 1, keep = model::kMaxColumns, accept_from = 0;
    bool profile = false, quiet = false;
    std::filesystem::path route_counts_path;
    model::Options options;
    runtime::PrefixOptions prefix;
    std::vector<int32_t> checkpoint_at;
    options.swaps_per_window = 128;  // M8: with swaps when the staging fills, code review -3% to -6% against 32
    std::FILE* logits_file = nullptr;
    std::FILE* json_file = nullptr;
    int draft_depth = 3, spec = 0, swap_prompt = 0;
    bool sample = false;  // any sampling option given: sampled instead of greedy
    kernels::SamplingParams sampling;
    std::optional<uint64_t> seed;
    std::string spec_policy = "adaptive-stop";
    bool carry_policy = false;
    bool check_kv = false;
    // --window or --accept given; --draft-variants given
    bool windows_chosen = false, variants_given = false;
    std::filesystem::path draft_path, report_path;
    std::vector<model::DraftVariant> variants{{}};
    model::DraftVocab vocab;
    std::filesystem::path vocab_path;
    std::filesystem::path vision_path;
    std::vector<Rgb> images;
    int vision_max_tokens = 0;
    int window_last = 0;  // --window-last: the prompt's last tokens go as windows
    try {
        for (int i = 0; i < argc; ++i) {
            const std::string_view arg = argv[i];
            const auto value = [&]() -> const char* {
                if (i + 1 >= argc)
                    throw Error(std::string(arg) + " needs a value.");
                return argv[++i];
            };
            const auto tokens_of = [](const std::string& list) {
                if (!list.starts_with("@"))
                    return parse_tokens(list);
                std::ifstream in(list.substr(1));  // @FILE: the ids from a file, as bench/workloads/ writes them
                std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
                while (!text.empty() && (text.back() == '\n' || text.back() == ' '))
                    text.pop_back();
                if (!in && text.empty())
                    throw Error("Cannot read token ids from " + list.substr(1) + ".");
                return parse_tokens(text);
            };
            if (arg == "--tokens") {
                prompt = tokens_of(value());
            } else if (arg == "--then") {
                turns.push_back(tokens_of(value()));
            } else if (arg == "--stop-ids") {
                stop_ids = parse_tokens(value());
            } else if (arg == "--cancel-after") {
                cancel_after = parse_count(value(), "--cancel-after", 1);
            } else if (arg == "--cancel-prompt-after") {
                cancel_prompt_after = parse_count(value(), "--cancel-prompt-after", 1);
            } else if (arg == "-n") {
                generate = parse_count(value(), "-n", 0);
            } else if (arg == "--top") {
                top = parse_count(value(), "--top", 1);
            } else if (arg == "--context") {
                options.context = parse_count(value(), "--context", 1);
            } else if (arg == "--resident") {
                options.resident = parse_count(value(), "--resident", 0);
            } else if (arg == "--resident-total") {
                options.resident_total = parse_count(value(), "--resident-total", 0);
            } else if (arg == "--placement") {
                options.placement = value();
            } else if (arg == "--lend-kv") {
                options.lend_from = options.lend_from > 0 ? options.lend_from : 16384;
            } else if (arg == "--lend-from") {
                options.lend_from = parse_count(value(), "--lend-from", 64);
            } else if (arg == "--route-counts") {
                route_counts_path = value();
            } else if (arg == "--logits") {
                const char* path = value();
                if (!(logits_file = std::fopen(path, "wb")))
                    throw Error(std::string("Cannot write ") + path + ".");
            } else if (arg == "--json") {
                const char* path = value();
                if (!(json_file = std::fopen(path, "w")))
                    throw Error(std::string("Cannot write ") + path + ".");
            } else if (arg == "--window") {
                window = std::atoi(value());
                if (window < 1 || window > model::kMaxColumns)
                    throw Error("--window takes 1 to " + std::to_string(model::kMaxColumns) + " tokens.");
                windows_chosen = true;
            } else if (arg == "--checkpoint-at") {
                checkpoint_at = parse_tokens(value());
                if (std::find(checkpoint_at.begin(), checkpoint_at.end(), 0) != checkpoint_at.end())
                    throw Error("Checkpoint positions start at one.");
            } else if (arg == "--prefix-memory") {
                prefix.memory_bytes = static_cast<uint64_t>(parse_count(value(), "--prefix-memory", 0)) * kMiB;
            } else if (arg == "--prefix-disk") {
                prefix.directory = value();
            } else if (arg == "--prefix-disk-gib") {
                prefix.disk_bytes = static_cast<uint64_t>(parse_count(value(), "--prefix-disk-gib", 1)) * kGiB;
            } else if (arg == "--prefill") {
                options.prefill_columns = std::atoi(value());
                if (options.prefill_columns < 1 || options.prefill_columns > model::kMaxPrefillColumns)
                    throw Error("--prefill takes 1 to " + std::to_string(model::kMaxPrefillColumns) + " tokens.");
            } else if (arg == "--accept") {
                keep = std::atoi(value());
                if (keep < 1)
                    throw Error("--accept takes a number of tokens of at least 1.");
                windows_chosen = true;
            } else if (arg == "--accept-from") {
                accept_from = std::atoi(value());
                windows_chosen = true;
            } else if (arg == "--profile") {
                profile = true;
            } else if (arg == "--quiet") {
                quiet = true;
            } else if (arg == "--draft") {
                draft_path = value();
            } else if (arg == "--check-draft-kv") {
                check_kv = true;
            } else if (arg == "--spec") {
                spec = parse_count(value(), "--spec", 1);
            } else if (arg == "--swap") {
                options.swaps_per_window = parse_count(value(), "--swap", 0);
            } else if (arg == "--carry-policy") {
                carry_policy = true;
            } else if (arg == "--swap-when-full" || arg == "--no-swap-when-full") {
                options.swap_when_full = arg == "--swap-when-full";
            } else if (arg == "--lend-chunk" || arg == "--no-lend-chunk") {
                options.lend_chunk = arg == "--lend-chunk";
            } else if (arg == "--fast-prefill") {
                options.fast_prefill = true;
            } else if (arg == "--swap-prompt") {
                swap_prompt = parse_count(value(), "--swap-prompt", 0);
            } else if (arg == "--temperature" || arg == "--top-p" || arg == "--min-p" ||
                       arg == "--repetition-penalty" || arg == "--presence-penalty" || arg == "--frequency-penalty") {
                char* end = nullptr;
                const char* text = value();
                const float v = std::strtof(text, &end);
                if (*end != '\0' || !std::isfinite(v) || v < 0.0f)
                    throw Error(std::string(arg) + " takes a number of at least 0.");
                (arg == "--temperature"          ? sampling.temperature
                 : arg == "--top-p"              ? sampling.top_p
                 : arg == "--min-p"              ? sampling.min_p
                 : arg == "--repetition-penalty" ? sampling.repetition_penalty
                 : arg == "--presence-penalty"   ? sampling.presence_penalty
                                                 : sampling.frequency_penalty) = v;
                sample = true;
            } else if (arg == "--top-k") {
                sampling.top_k = parse_count(value(), "--top-k", 0);
                sample = true;
            } else if (arg == "--seed") {
                char* end = nullptr;
                const char* text = value();
                seed = std::strtoull(text, &end, 10);
                if (*end != '\0' || *text == '-')
                    throw Error("--seed takes a whole number.");
                sample = true;
            } else if (arg == "--spec-policy") {
                spec_policy = value();
                if (spec_policy != "fixed" && spec_policy != "adaptive" && spec_policy != "adaptive-stop" &&
                    spec_policy != "adaptive-tight")
                    throw Error("--spec-policy takes fixed, adaptive, adaptive-stop or adaptive-tight.");
            } else if (arg == "--draft-depth") {
                draft_depth = parse_count(value(), "--draft-depth", 1);
            } else if (arg == "--draft-variants") {
                variants = parse_variants(value());
                variants_given = true;
            } else if (arg == "--draft-vocab") {
                vocab_path = value();
                vocab = model::read_draft_vocab(vocab_path);
            } else if (arg == "--acceptance-report") {
                report_path = value();
            } else if (arg == "--vision") {
                vision_path = value();
            } else if (arg == "--image") {
                images.push_back(read_ppm(value()));
            } else if (arg == "--window-last") {
                window_last = parse_count(value(), "--window-last", 1);
            } else if (arg == "--vision-max-tokens") {
                vision_max_tokens = parse_count(value(), "--vision-max-tokens", 1);
            } else if (arg == "--help" || arg == "-h") {
                std::fputs(kUsage, stdout);
                return 0;
            } else if (arg.starts_with("-") || shard1) {
                std::fprintf(stderr, "torch run: unexpected argument %s\n\n%s", argv[i], kUsage);
                return 2;
            } else {
                shard1 = argv[i];
            }
        }
        if (!shard1 || prompt.empty()) {
            std::fputs(kUsage, stderr);
            return 2;
        }
        if (!prefix.directory.empty() && !prefix.disk_bytes)
            prefix.disk_bytes = 8 * kGiB;
        prefix.reserve(options.reserve);
        if (!checkpoint_at.empty() && !prefix.enabled())
            throw Error("Enable a prefix cache to save checkpoint positions.");
        options.model = *shard1;
        if (quiet && (logits_file || json_file))
            throw Error("--quiet copies no logits, so it cannot be combined with --logits or --json.");
        options.logits = !quiet;
        options.prefer_argmax = quiet && !sample && generate >= 16;
        const int swap_generate = options.swaps_per_window;  // --swap-prompt sets the prompt's windows apart
        if (swap_prompt >= 0)
            options.swaps_per_window = swap_prompt;
        const bool drafting = !draft_path.empty();
        if (spec > 0 && (!drafting || variants.size() != 1))
            throw Error("--spec needs --draft and one --draft-variants variant.");
        if (drafting)
            options.taps = model::Draft::taps(draft_path);
        const int most_drafts = options.taps.empty() ? model::kMaxColumns - 1 : model::BlockDraft::kDrafts;
        if (spec > most_drafts || (!options.taps.empty() && (spec == 0 || check_kv)))
            throw Error("--spec takes 1 to " + std::to_string(most_drafts) +
                        " drafts; a block drafter runs with --spec only.");
        if (spec > 0)
            draft_depth = spec;
        // As the server: quiet runs read prompts in the widest chunks unless their windows were chosen, and
        // speculative runs on a pinned model file draft from the shipped vocabulary.
        if (quiet && options.prefill_columns == 0 && !windows_chosen)
            options.prefill_columns = model::kMaxPrefillColumns;
        if (spec > 0 && !variants_given && vocab.ids.empty())
            if (const std::filesystem::path dir = shipped_calibration(options.model); !dir.empty()) {
                vocab_path = dir / "draft-vocab.txt";
                vocab = model::read_draft_vocab(vocab_path);
                variants[0].head_rows = static_cast<int>(std::min<size_t>(vocab.ids.size(), 81920));  // as the server
            }
        if (check_kv && (!drafting || variants.size() != 1))
            throw Error("--check-draft-kv needs one draft variant.");
        if (options.prefill_columns > 0 && (keep < model::kMaxColumns || accept_from > 0))
            throw Error("--prefill keeps whole chunks: it cannot be combined with --accept.");
        if (!turns.empty() && (!route_counts_path.empty() || !report_path.empty()))
            throw Error("--then cannot be combined with --route-counts or --acceptance-report.");
        turns.insert(turns.begin(), prompt);
        // with --check-draft-kv, a second copy of the variant takes the fresh pass
        const std::vector<int32_t> head = model::head_ids(variants, vocab);  // the list's rows, then its extra ones
        if (!vocab_path.empty() && drafting)
            std::printf("draft head: %s from %s\n", variant_name(variants[0]).c_str(), vocab_path.c_str());
        const std::vector<model::DraftVariant> draft_variants =
            check_kv ? std::vector{variants[0], variants[0]} : variants;
        if (drafting)
            options.reserve.push_back(
                model::Draft::reservation(options.model, draft_path, draft_variants, options.context));
        if (!images.empty() && (vision_path.empty() || options.prefill_columns < 1))
            throw Error("--image needs --vision and --prefill.");
        for (const Rgb& im : images)
            vision_max_tokens = std::max(vision_max_tokens, (im.width / model::Vision::kPixelsPerToken) *
                                                                (im.height / model::Vision::kPixelsPerToken));
        if (!vision_path.empty()) {
            options.images = true;
            vision_max_tokens = std::max(vision_max_tokens, 1);
            options.reserve.push_back(model::Vision::reservation(vision_path, vision_max_tokens));
        }

        const auto load_start = Clock::now();
        model::Model m(options);
        const CancelOnInterrupt interrupts(m);
        std::unique_ptr<model::Draft> draft;
        if (drafting)
            draft = std::make_unique<model::Draft>(m, draft_path, draft_variants, head, options.context);
        std::unique_ptr<model::Vision> vision;
        if (!vision_path.empty())
            vision = std::make_unique<model::Vision>(vision_path, m.config().n_embd, vision_max_tokens, m.stream());
        const double load_s = std::chrono::duration<double>(Clock::now() - load_start).count();
        std::printf("%s", m.budget().table().c_str());
        std::printf("loaded in %.1f s; MemAvailable now %.2f GiB\n\n", load_s,
                    static_cast<double>(mem_available()) / static_cast<double>(kGiB));

        runtime::Generator gen(m, draft.get(), static_cast<int>(variants.size()), options.prefill_columns, prefix);
        gen.set_vision(vision.get());
        std::vector<int32_t> sequence;
        RouteCounts routes_at_prompt_end{};
        for (size_t turn = 0; turn < turns.size(); ++turn) {
            prompt = turns[turn];
            runtime::Request request;
            if (!images.empty()) {  // each image token of the prompt stands for the next image's tokens
                std::vector<int32_t> expanded;
                for (const int32_t t : prompt) {
                    if (t != m.config().image_token) {
                        expanded.push_back(t);
                        continue;
                    }
                    if (request.images.size() == images.size())
                        throw Error("The prompt has more image tokens than --image images.");
                    const Rgb& im = images[request.images.size()];
                    request.images.push_back({im.pixels.data(), im.width, im.height, expanded.size()});
                    expanded.insert(expanded.end(), static_cast<size_t>(vision->tokens(im.width, im.height)), t);
                }
                if (request.images.size() != images.size())
                    throw Error("The prompt has fewer image tokens than --image images.");
                prompt = std::move(expanded);
            }
            request.prompt = prompt;
            if (window_last > 0) {
                if (options.prefill_columns < 1 || static_cast<size_t>(window_last) >= prompt.size())
                    throw Error("--window-last needs --prefill and fewer tokens than the prompt has.");
                request.stable = prompt.size() - static_cast<size_t>(window_last);
            }
            request.max_tokens = generate;
            request.stop_ids = stop_ids;
            request.spec = spec;
            if (spec > 0 && !sample && spec_policy != "fixed")
                request.copy_depth = std::max(0, m.copy_window_limit() - 1);
            request.policy = spec_policy;
            request.carry_policy = carry_policy;
            request.draft_depth = draft_depth;
            request.swaps_after_prompt = swap_generate;  // --swap-prompt sets the prompt's windows apart
            for (auto pos : checkpoint_at)
                if (static_cast<size_t>(pos) <= prompt.size())
                    request.checkpoints.emplace_back(static_cast<size_t>(pos), PrefixKind::block);
            request.window = window, request.keep = keep, request.accept_from = accept_from;
            request.cancel_after = cancel_after;
            request.sample = sample, request.sampling = sampling, request.seed = seed;
            request.cancel_prompt_after = turn == 0 ? cancel_prompt_after : 0;
            model::ExpertStats at_turn_start{}, at_prompt_end{};  // expert hits and misses when the prompt was in
            model::DecodeTimes times_at_prompt_end{};
            runtime::Observer observer;
            observer.on_start = [&](const runtime::Resume& resume) {
                if (turn > 0) {
                    if (resume.rewound && prefix.enabled())
                        std::printf("\nrestored a prefix of %zu tokens\n", resume.at);
                    else if (resume.rewound)
                        std::printf(
                            "\nback to the end of the last prefill at position %zu: the %zu tokens fed since are "
                            "dropped\n",
                            resume.at, resume.fed - resume.at);
                    if (resume.at == 0 && options.lend_from > 0)
                        std::printf("\nafter the reset, %d experts in the KV cache's lent tail\n",
                                    m.expert_stats().tenants);
                    std::printf("\nturn %zu: %zu new prompt tokens after %zu already in the sequence\n", turn + 1,
                                prompt.size() - resume.at, resume.at);
                }
                at_turn_start = m.expert_stats();
            };
            if (!quiet)
                observer.on_window = [&](size_t i, size_t kept, size_t width, bool chunked, double ms) {
                    const std::vector<int32_t>& seq = gen.sequence();
                    for (size_t t = chunked ? kept - 1 : 0; t < kept; ++t) {  // a chunk has its last position's
                        const size_t at = i + t;
                        const std::span<const float> logits = m.logits(chunked ? 0 : static_cast<int>(t));
                        const std::vector<Top> best = top_k(logits, top);
                        std::printf("pos %4zu  in %6d  ->", at, seq[at]);
                        for (const Top& top_entry : best)
                            std::printf("  %6d %8.4f", top_entry.token, top_entry.logprob);
                        std::printf("   (%.1f ms%s)\n", ms,
                                    chunked     ? " for the chunk"
                                    : width > 1 ? " for the window"
                                                : "");
                        if (logits_file)
                            std::fwrite(logits.data(), sizeof(float), logits.size(), logits_file);
                        if (json_file) {
                            std::fprintf(json_file, "{\"pos\": %zu, \"token\": %d, \"top\": [", at, seq[at]);
                            for (size_t j = 0; j < best.size(); ++j)
                                std::fprintf(json_file, "%s[%d, %.7g]", j ? ", " : "", best[j].token, best[j].logprob);
                            std::fprintf(json_file, "]}\n");
                        }
                    }
                };
            // The prompt's routing predicts the generation's poorly (code in, English out), so --route-counts records
            // only the generated tokens: the counts when the prompt was in are subtracted at the end.
            observer.on_prompt_end = [&] {
                at_prompt_end = m.expert_stats();
                times_at_prompt_end = m.decode_times();
                if (!route_counts_path.empty())
                    routes_at_prompt_end = m.route_counts();
            };
            const runtime::Result res = gen.generate(request, observer);
            if (prefix.enabled())
                std::printf(
                    "prefix checkpoint: cached %zu, tier %d, restore %.6f s, parked %llu bytes, memory %d, disk %d\n",
                    res.resume.at, static_cast<int>(res.prefix.tier), res.prefix.restore_seconds,
                    static_cast<unsigned long long>(res.prefix.parked_bytes), res.prefix.in_memory, res.prefix.on_disk);
            sequence = res.sequence;
            const bool cancelled = res.cancelled;
            const double prompt_s = res.prompt_s, decode_ms = res.decode_ms;
            const int decoded = res.decoded, windows = res.windows, extended = res.extended;
            const size_t n_variants = res.variants.size();
            std::vector<Acceptance> acceptance(n_variants, Acceptance(draft_depth));
            for (size_t v = 0; v < n_variants; ++v) {
                const runtime::DraftStats& st = res.variants[v];
                acceptance[v].kv_ms = st.kv_ms, acceptance[v].draft_ms = st.draft_ms;
                acceptance[v].kv_positions = st.kv_positions, acceptance[v].draft_steps = st.draft_steps;
            }
            std::vector<model::Drafted> scratch;
            const int ring = std::min(options.context, model::kDraftWindow);
            if (check_kv && extended >= 0 && turn + 1 == turns.size()) {
                const int farthest =
                    std::max(m.position() - 1, std::min(extended + draft_depth - 1, options.context - 1));
                const int first = std::max(0, farthest + 1 - ring);
                m.reset();
                for (int q = 0; q <= extended;) {
                    // Replay the prompt with the same arithmetic. Each reference draft row still runs by itself.
                    const bool chunk = options.prefill_columns > 0 && q < static_cast<int>(prompt.size()) &&
                                       (prefix.enabled() || first > 0 || options.fast_prefill);
                    const int count =
                        chunk
                            ? std::min({options.prefill_columns, extended + 1 - q, static_cast<int>(prompt.size()) - q})
                            : 1;
                    const auto ids = std::span(sequence).subspan(static_cast<size_t>(q), static_cast<size_t>(count));
                    if (!(chunk ? m.prefill(ids) : m.decode(ids.front())))
                        throw Error(m.error());
                    for (int t = std::max(0, first - q); t < count; ++t) {
                        if (chunk)
                            m.stage_residuals(t, 1);
                        draft->run(1, q + t, std::span(&sequence[static_cast<size_t>(q + t + 1)], 1), 0, scratch);
                    }
                    q += count;
                }
                const int same = draft->first_kv_difference(0, 1, extended - first + 1, first);
                const int end = std::min({extended + 1 + draft_depth, options.context, first + ring});
                const int beyond = draft->first_kv_difference(0, 1, end - first, first);
                std::printf(
                    "draft K/V after %d windows: rows %d-%d %s a fresh KV-only pass over the accepted history "
                    "(first difference including the %d rows after them: row %d)\n",
                    spec ? windows : decoded, first, extended, same < 0 ? "equal, bit for bit," : "DIFFER from",
                    end - extended - 1, beyond);
                if (same >= 0)
                    throw Error("The draft K/V differs from a fresh pass at row " + std::to_string(same) + ".");
            }

            if (quiet) {  // the generated ids, so a run's output can be compared and hashed
                std::printf("generated tokens:");
                for (size_t i = prompt.size(); i < sequence.size(); ++i)
                    std::printf("%s%d", i == prompt.size() ? " " : ",", sequence[i]);
                std::printf("\n");
            }
            const model::ExpertStats s = m.expert_stats();
            {
                const model::DecodeTimes t = m.decode_times();
                const int gen_windows = std::max(spec > 0 ? windows : decoded, 1);
                std::printf(
                    "\ngeneration: %llu routed hits, %llu misses, read in %.1f ms; %llu swaps (%llu when the staging "
                    "filled), %.1f ms (%.2f ms per window); the prompt's: %llu swaps, %.1f ms\n",
                    static_cast<unsigned long long>(s.hits - at_prompt_end.hits),
                    static_cast<unsigned long long>(s.misses - at_prompt_end.misses),
                    t.expert_reads - times_at_prompt_end.expert_reads,
                    static_cast<unsigned long long>(t.swaps - times_at_prompt_end.swaps),
                    static_cast<unsigned long long>(t.swaps_when_full - times_at_prompt_end.swaps_when_full),
                    t.swap_ms - times_at_prompt_end.swap_ms, (t.swap_ms - times_at_prompt_end.swap_ms) / gen_windows,
                    static_cast<unsigned long long>(times_at_prompt_end.swaps), times_at_prompt_end.swap_ms);
                if (prompt_s > 0)  // the prompt is in
                    std::printf(
                        "prompt: %llu routed hits, %llu misses; %llu experts read for prefill chunks\n",
                        static_cast<unsigned long long>(at_prompt_end.hits - at_turn_start.hits),
                        static_cast<unsigned long long>(at_prompt_end.misses - at_turn_start.misses),
                        static_cast<unsigned long long>(at_prompt_end.prefill_reads - at_turn_start.prefill_reads));
            }
            const int generated =
                sequence.size() > prompt.size() ? static_cast<int>(sequence.size() - prompt.size()) : 0;
            std::printf("\nprompt %zu tokens, generated %d%s%s", prompt.size(), generated,
                        cancelled ? " (cancelled)" : "", res.stopped ? " (stopped at a stop id)" : "");
            if (res.stopped)
                std::printf("; the stop id was token %d of its window's %d", res.stop_column + 1, res.stop_window);
            if (decoded > 0)
                std::printf(": %.2f tok/s (%.1f ms per token)", 1000.0 * decoded / decode_ms, decode_ms / decoded);
            std::printf(
                "\nexperts: %d of %d resident; %llu routed hits, %llu misses (%.1f%% hits); %llu hedged reads\n",
                s.resident, s.experts, static_cast<unsigned long long>(s.hits),
                static_cast<unsigned long long>(s.misses),
                100.0 * static_cast<double>(s.hits) / static_cast<double>(std::max<uint64_t>(s.hits + s.misses, 1)),
                static_cast<unsigned long long>(s.hedged));
            if (options.lend_from > 0)
                std::printf("of them in the KV cache's lent tail: %d\n", s.tenants);
            std::printf("MemAvailable at the end %.2f GiB\nprompt in %.3f s (%s %d)\n",
                        static_cast<double>(mem_available()) / static_cast<double>(kGiB), prompt_s,
                        options.prefill_columns > 0 ? "prefill chunks of" : "window",
                        options.prefill_columns > 0 ? options.prefill_columns : window);
            std::FILE* report = report_path.empty() ? nullptr : std::fopen(report_path.string().c_str(), "w");
            if (!report_path.empty() && !report)
                throw Error("Cannot write " + report_path.string() + ".");
            if (spec > 0 && windows > 0) {
                const double first = acceptance[0].draft_ms;  // the drafts after the prompt's last token
                const double gen_ms = res.spec_ms + first;
                std::printf(
                    "speculative (%s): %zu tokens in %d windows of the last token and up to %d drafts, %.2f verified "
                    "on "
                    "average: %.2f tokens per window, "
                    "%.2f tok/s (%.1f ms per window: verify and accept %.1f, draft %.1f, host %.1f)\n",
                    spec_policy.c_str(), static_cast<size_t>(generated), windows, spec,
                    static_cast<double>(res.verified_drafts) / windows,
                    static_cast<double>(res.window_tokens) / windows, 1000.0 * generated / gen_ms,
                    res.spec_ms / windows, res.verify_ms / windows, (res.extend_ms + first) / windows,
                    (res.spec_ms - res.verify_ms - res.extend_ms) / windows);
                std::printf("speculative acceptance by depth (accepted / verified with the earlier drafts accepted):");
                size_t depths = res.depth_tried.size();
                while (depths > static_cast<size_t>(spec) && !res.depth_tried[depths - 1])
                    --depths;
                for (size_t j = 0; j < depths; ++j)
                    std::printf(" %d/%d", res.depth_accepted[j], res.depth_tried[j]);
                std::printf("\n");
            }
            if (sample)
                std::printf("sampled: seed %llu\n", static_cast<unsigned long long>(res.seed));
            for (size_t v = 0; v < n_variants && spec == 0; ++v) {
                Acceptance& a = acceptance[v];
                a.count(res.variants[v].drafts, sequence, prompt.size() - 1);
                const std::string name = variant_name(variants[v]);
                std::printf("draft %s: %d steps of %d drafts; accepted at each depth, given the earlier ones:",
                            name.c_str(), a.steps, draft_depth);
                for (int j = 0; j < draft_depth; ++j)
                    std::printf(" %.1f%%", 100.0 * a.accepted[static_cast<size_t>(j)] /
                                               std::max(a.tried[static_cast<size_t>(j)], 1));
                std::printf(
                    "\n  mean accepted drafts %.2f of 3, %.2f of %d; KV-only pass %.2f ms per prompt position; "
                    "drafting %.1f ms per step\n",
                    a.mean_accepted(3), a.mean_accepted(static_cast<size_t>(draft_depth)), draft_depth,
                    a.kv_ms / std::max(a.kv_positions, 1), a.draft_ms / std::max(a.draft_steps, 1));
                if (report) {
                    const auto list = [&](const int* x, size_t n) {
                        std::string text = "[";
                        for (size_t k = 0; k < n; ++k)
                            text += (k ? ", " : "") + std::to_string(x[k]);
                        return text + "]";
                    };
                    std::fprintf(report,
                                 "{\"variant\": \"%s\", \"depth\": %d, \"prompt_tokens\": %zu, \"generated\": %zu, "
                                 "\"steps\": %d, \"tried\": %s, \"accepted\": %s, \"lengths\": %s, "
                                 "\"prob_tried\": %s, \"prob_accepted\": %s, \"kv_ms\": %.3f, \"kv_positions\": %d, "
                                 "\"draft_ms\": %.3f, \"draft_steps\": %d}\n",
                                 name.c_str(), draft_depth, prompt.size(), sequence.size() - prompt.size(), a.steps,
                                 list(a.tried.data(), a.tried.size()).c_str(),
                                 list(a.accepted.data(), a.accepted.size()).c_str(),
                                 list(a.lengths.data(), a.lengths.size()).c_str(),
                                 list(a.bucket_tried, Acceptance::kBuckets).c_str(),
                                 list(a.bucket_accepted, Acceptance::kBuckets).c_str(), a.kv_ms, a.kv_positions,
                                 a.draft_ms, a.draft_steps);
                }
            }
            if (report)
                std::fclose(report);
        }
        if (!route_counts_path.empty()) {
            RouteCounts counts = m.route_counts();
            if (!routes_at_prompt_end.counts.empty())
                for (size_t e = 0; e < counts.counts.size(); ++e)
                    counts.counts[e] -= routes_at_prompt_end.counts[e];
            if (std::filesystem::exists(route_counts_path))
                counts.add(RouteCounts::read(route_counts_path));
            counts.write(route_counts_path);
            std::printf("route counts added to %s\n", route_counts_path.string().c_str());
        }
        if (profile) {
            const model::DecodeTimes t = m.decode_times();
            const double steps = static_cast<double>(std::max<size_t>(sequence.size(), 1));
            std::printf(
                "decode time per token over %zu steps: %.2f ms; PLE rows %.2f (slowest %.1f, %llu over 5 ms, %llu "
                "hedged), "
                "waiting for the GPU %.2f (expert reads during it %.2f), launches and other host work %.2f\n",
                sequence.size(), t.total / steps, t.ple / steps, t.ple_max, static_cast<unsigned long long>(t.ple_slow),
                static_cast<unsigned long long>(t.ple_hedged), t.gpu / steps, t.expert_reads / steps,
                (t.total - t.ple - t.gpu) / steps);
        }
    } catch (const Error& e) {
        std::fflush(stdout);
        std::fprintf(stderr, "torch run: %s\n", e.what());
        return 1;
    }
    if (logits_file)
        std::fclose(logits_file);
    if (json_file)
        std::fclose(json_file);
    return 0;
}

}  // namespace torch

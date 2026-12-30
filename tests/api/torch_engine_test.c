/* The C API end to end on the real model (the Orin only; not in ctest): written in C against include/torch_engine.h,
 * linked with libtorch_engine.so.
 *
 *   torch_engine_test MODEL DRAFT VOCAB PROMPT.tokens
 *     sessions: turn 2 rewinds to turn 1's stable length (cached_tokens), and its ids equal the same turn 2 on a fresh
 *     handle, greedy and seeded; cancel from another thread mid-prefill and mid-decode, then the same request equals an
 *     uncancelled run; constrained requests (ABI 8): an all-allowed mask gives the unconstrained one-token tokens,
 *     greedy and seeded, each the callback's unmasked token, and a mask of the even ids only even ones; continuing
 *     requests (ABI 9) equal reading their tokens in again; log-probabilities (ABI 10) leave the ids as they are, and
 *     a continued request's written tokens get the ones reading them in again gives. PROMPT is a chat prompt ending in
 *     the 7-token generation prompt (bench/workloads/).
 *   torch_engine_test MODEL DRAFT VOCAB PROMPT.tokens --bench SPEC PLACEMENT
 *     one request of 256 greedy tokens at the benchmark's settings (context 262,144, prefill 4,096, swaps 128): decode
 * tok/s and resident experts, for A/B runs against torch run. */
#include "torch_engine.h"

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAX_IDS 300000
#define GEN 32

static int failed = 0;
static void check(int ok, const char* what) {
    printf("%-72s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok)
        failed = 1;
}

static int32_t* read_ids(const char* path, int32_t* n) {
    FILE* f = fopen(path, "r");
    if (!f) {
        fprintf(stderr, "cannot read %s\n", path);
        exit(2);
    }
    int32_t* ids = malloc(sizeof(int32_t) * MAX_IDS);
    long v;
    *n = 0;
    while (*n < MAX_IDS && fscanf(f, "%ld", &v) == 1) {
        ids[(*n)++] = (int32_t)v;
        if (fgetc(f) == EOF)
            break;
    }
    fclose(f);
    return ids;
}

/* A request's output and the cancel trigger: another thread cancels once `fed` passes cancel_fed or `count` passes
 * cancel_count. */
typedef struct {
    int32_t tokens[4096];
    int32_t count;
    int32_t fed;
    int32_t cancel_fed, cancel_count;
    int triggered;
    pthread_mutex_t lock;
    pthread_cond_t wake;
    torch_engine* engine;
    int done;
} Run;

static int on_tokens(void* user, const int32_t* t, int32_t n) {
    Run* r = user;
    pthread_mutex_lock(&r->lock);
    for (int32_t i = 0; i < n && r->count < 4096; ++i)
        r->tokens[r->count++] = t[i];
    if (r->cancel_count < 0 && r->count >= -r->cancel_count && !r->triggered) /* from this thread, at once */
        r->triggered = 1, torch_engine_cancel(r->engine);
    if (r->cancel_count > 0 && r->count >= r->cancel_count && !r->triggered)
        r->triggered = 1, pthread_cond_signal(&r->wake);
    pthread_mutex_unlock(&r->lock);
    return 0;
}

static int on_progress(void* user, int32_t fed, int32_t prompt) {
    Run* r = user;
    (void)prompt;
    pthread_mutex_lock(&r->lock);
    r->fed = fed;
    if (r->cancel_fed > 0 && fed >= r->cancel_fed && !r->triggered)
        r->triggered = 1, pthread_cond_signal(&r->wake);
    pthread_mutex_unlock(&r->lock);
    return 0;
}

static void* canceller(void* user) {
    Run* r = user;
    pthread_mutex_lock(&r->lock);
    while (!r->triggered && !r->done)
        pthread_cond_wait(&r->wake, &r->lock);
    pthread_mutex_unlock(&r->lock);
    if (r->triggered)
        torch_engine_cancel(r->engine);
    return NULL;
}

static const int32_t kStop[2] = {248044, 248046};

/* The constrained requests' masks (ABI 8): every token, the even ids (the stop ids are even), or none: stop. */
enum { MASK_ALL, MASK_EVEN, MASK_STOP };
static int mask_mode, mask_calls;
static int32_t unmasked_seen[GEN]; /* each call's unmasked token */
static int on_allowed(void* user, uint32_t* allowed, int32_t words, int32_t unmasked) {
    (void)user;
    if (mask_calls < GEN)
        unmasked_seen[mask_calls] = unmasked;
    ++mask_calls;
    memset(allowed, mask_mode == MASK_ALL ? 0xff : 0x55, sizeof(uint32_t) * (size_t)words);
    return mask_mode == MASK_STOP;
}

/* Log-probabilities (ABI 10): the entries a request reported, by sequence index from lp_base, and whether they came
 * in order without gaps. */
#define TOP 5
static int32_t lp_base, lp_count, lp_order;
static torch_engine_logprob lp_got[4096][1 + TOP];
static void on_logprobs(void* user, int32_t index, const torch_engine_logprob* entries, int32_t n) {
    (void)user;
    lp_order &= index == lp_base + lp_count;
    for (int32_t i = 0; i < n && lp_count < 4096; ++i, ++lp_count)
        memcpy(lp_got[lp_count], entries + i * (1 + TOP), sizeof lp_got[0]);
}
static void lp_reset(int32_t base) {
    lp_base = base, lp_count = 0, lp_order = 1;
}
/* The first entries hold the tokens ids[0 .. n): each a log-probability, its top ones in order, the token's own the
 * first of them when greedy. */
static int lp_valid(const int32_t* ids, int32_t n, int greedy) {
    int ok = lp_order && lp_count >= n;
    for (int32_t i = 0; i < n && ok; ++i) {
        const torch_engine_logprob* x = lp_got[i];
        ok &= x[0].token == ids[i] && x[0].logprob <= 0.0f && x[1].logprob >= x[0].logprob;
        ok &= !greedy || (x[1].token == x[0].token && x[1].logprob == x[0].logprob);
        for (int j = 2; j <= TOP; ++j)
            ok &= x[j].logprob <= x[j - 1].logprob && (x[j].logprob < x[j - 1].logprob || x[j].token > x[j - 1].token);
    }
    return ok;
}

static torch_engine_params params(int sample, uint64_t seed, int speculative) {
    torch_engine_params p;
    memset(&p, 0, sizeof p);
    p.struct_size = sizeof p;
    p.max_tokens = GEN;
    p.speculative = speculative;
    p.sample = sample;
    p.temperature = 1.0f, p.top_k = 20, p.top_p = 0.95f, p.repetition_penalty = 1.0f;
    p.has_seed = 1, p.seed = seed;
    p.stop_ids = kStop, p.n_stop_ids = 2;
    return p;
}

/* Runs one request; with cancel_fed or cancel_count > 0 a second thread cancels it there, with cancel_count < 0 the
 * tokens callback once -cancel_count tokens are in. */
static torch_engine_status run(torch_engine* e, const int32_t* ids, int32_t n, int32_t stable,
                               const torch_engine_params* p, Run* r, torch_engine_stats* s, int32_t cancel_fed,
                               int32_t cancel_count) {
    memset(r, 0, sizeof *r);
    pthread_mutex_init(&r->lock, NULL);
    pthread_cond_init(&r->wake, NULL);
    r->engine = e, r->cancel_fed = cancel_fed, r->cancel_count = cancel_count;
    pthread_t thread;
    pthread_create(&thread, NULL, canceller, r);
    memset(s, 0, sizeof *s);
    s->struct_size = sizeof *s;
    const torch_engine_status status = torch_engine_generate(e, ids, n, stable, p, on_tokens, on_progress, r, s);
    pthread_mutex_lock(&r->lock);
    r->done = 1;
    pthread_cond_signal(&r->wake);
    pthread_mutex_unlock(&r->lock);
    pthread_join(thread, NULL);
    if (status != TORCH_ENGINE_OK && status != TORCH_ENGINE_CANCELLED)
        printf("generate: status %d: %s\n", (int)status, torch_engine_error(e));
    return status;
}

static int same(const Run* a, const Run* b) {
    return a->count == b->count && memcmp(a->tokens, b->tokens, sizeof(int32_t) * (size_t)a->count) == 0;
}

/* Every token of a run with an all-allowed mask was the callback's unmasked token. */
static int drew_unmasked(const Run* b) {
    return b->count <= GEN && memcmp(unmasked_seen, b->tokens, sizeof(int32_t) * (size_t)b->count) == 0;
}

static torch_engine* open_engine(const char** argv, int32_t context, int32_t prefill, const char* placement,
                                 int32_t swaps, uint32_t options_size) {
    torch_engine_options o;
    memset(&o, 0, sizeof o);
    o.struct_size = options_size;
    o.model = argv[1], o.draft = argv[2], o.draft_head_rows = 0; /* every row of VOCAB ("-": the full vocabulary) */
    o.draft_vocab = strcmp(argv[3], "-") ? argv[3] : NULL;
    o.placement = placement, o.context = context, o.prefill_columns = prefill, o.swaps_per_window = swaps;
    char error[512];
    torch_engine* e = NULL;
    if (torch_engine_open(&o, &e, error, sizeof error) != TORCH_ENGINE_OK) {
        fprintf(stderr, "open: %s\n", error);
        exit(1);
    }
    return e;
}

/* Turn 2's prompt: turn 1 up to its stable length, the answer as history, the 14 ids before turn 1's stable length
 * as a second message, turn 1's generation prompt (ids of the prompt file: any model's vocabulary holds them). */
static int32_t turn2(const int32_t* p1, int32_t n1, int32_t stable1, const Run* answer, int32_t* out) {
    const size_t gen = (size_t)(n1 - stable1);
    int32_t n = 0;
    memcpy(out, p1, sizeof(int32_t) * (size_t)stable1), n = stable1;
    for (int32_t i = 0; i < answer->count; ++i)
        if (answer->tokens[i] != kStop[0] && answer->tokens[i] != kStop[1])
            out[n++] = answer->tokens[i];
    memcpy(out + n, p1 + stable1 - 14, sizeof(int32_t) * 14), n += 14;
    memcpy(out + n, p1 + stable1, sizeof(int32_t) * gen), n += (int32_t)gen;
    return n;
}

int main(int argc, const char** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: torch_engine_test MODEL DRAFT VOCAB|- PROMPT.tokens [--bench SPEC PLACEMENT]\n");
        return 2;
    }
    if (torch_engine_abi_version() != TORCH_ENGINE_ABI_VERSION) {
        fprintf(stderr, "library ABI %u, header %d\n", torch_engine_abi_version(), TORCH_ENGINE_ABI_VERSION);
        return 1;
    }
    int32_t n1 = 0;
    int32_t* p1 = read_ids(argv[4], &n1);
    static Run a, b;
    torch_engine_stats s;

    if (argc >= 8 && strcmp(argv[5], "--bench") == 0) {
        torch_engine* e = open_engine(argv, 262144, 4096, argv[7], 128, sizeof(torch_engine_options));
        torch_engine_params p = params(0, 0, atoi(argv[6]));
        p.max_tokens = 256, p.n_stop_ids = 0;
        if (run(e, p1, n1, n1 - 7, &p, &a, &s, 0, 0) != TORCH_ENGINE_OK)
            return 1;
        printf("bench: %d tokens, %.2f tok/s, %.2f tokens per window, prompt %.1f s, %d of %d resident\n",
               s.generated_tokens, s.generated_tokens / s.decode_seconds, s.tokens_per_window, s.prompt_seconds,
               s.resident_experts, s.total_experts);
        printf("generated tokens:");
        for (int32_t i = 0; i < a.count; ++i)
            printf("%s%d", i ? "," : " ", a.tokens[i]);
        printf("\n");
        torch_engine_close(e);
        return 0;
    }

    const int32_t stable1 = n1 - 7;
    int32_t* p2 = malloc(sizeof(int32_t) * MAX_IDS);
    int32_t* q2 = malloc(sizeof(int32_t) * MAX_IDS);
    static Run g1, g2, s1, s2;

    /* Handle A: two greedy turns, then two sampled turns (speculative). */
    torch_engine* e = open_engine(argv, 16384, 512, NULL, 0, offsetof(torch_engine_options, fast_prefill));
    torch_engine_params greedy = params(0, 0, 1), sampled1 = params(1, 5, 1), sampled2 = params(1, 6, 1);
    check(run(e, p1, n1, stable1, &greedy, &g1, &s, 0, 0) == TORCH_ENGINE_OK && g1.count > 0, "turn 1, greedy");
    const int32_t n2 = turn2(p1, n1, stable1, &g1, p2);
    check(run(e, p2, n2, n2 - 7, &greedy, &g2, &s, 0, 0) == TORCH_ENGINE_OK, "turn 2, greedy");
    printf("  turn 2: %d prompt tokens, %d cached (turn 1's stable %d), %d generated\n", s.prompt_tokens,
           s.cached_tokens, stable1, s.generated_tokens);
    check(s.cached_tokens == stable1, "turn 2 rewinds to turn 1's stable length (cached_tokens)");
    check(torch_engine_reset(e) == TORCH_ENGINE_OK, "reset");
    check(run(e, p1, n1, stable1, &sampled1, &s1, &s, 0, 0) == TORCH_ENGINE_OK, "turn 1, seeded");
    const int32_t m2 = turn2(p1, n1, stable1, &s1, q2);
    check(run(e, q2, m2, m2 - 7, &sampled2, &s2, &s, 0, 0) == TORCH_ENGINE_OK && s.cached_tokens == stable1,
          "turn 2, seeded, cached_tokens = turn 1's stable");
    torch_engine_close(e);

    /* Handle B, fresh: the same turn 2 requests, then cancels. */
    e = open_engine(argv, 16384, 512, NULL, 0, offsetof(torch_engine_options, prefix_memory_bytes));
    check(run(e, p2, n2, n2 - 7, &greedy, &a, &s, 0, 0) == TORCH_ENGINE_OK && s.cached_tokens == 0 && same(&a, &g2),
          "turn 2 greedy on a fresh handle = through the session");
    torch_engine_reset(e);
    check(run(e, q2, m2, m2 - 7, &sampled2, &a, &s, 0, 0) == TORCH_ENGINE_OK && same(&a, &s2),
          "turn 2 seeded on a fresh handle = through the session");
    torch_engine_reset(e);
    check(run(e, p1, n1, stable1, &greedy, &a, &s, 1, 0) == TORCH_ENGINE_CANCELLED && a.count == 0 && a.fed < stable1,
          "cancel from another thread mid-prefill");
    printf("  cancelled at position %d of %d\n", a.fed, n1);
    check(run(e, p1, n1, stable1, &greedy, &b, &s, 0, 0) == TORCH_ENGINE_OK && same(&b, &g1),
          "then the same request = an uncancelled run");
    printf("  it kept %d tokens\n", s.cached_tokens);
    /* cancels after the first token: from another thread the cancel can come after the next window's pass started */
    check(run(e, p1, n1, stable1, &greedy, &a, &s, 0, 1) == TORCH_ENGINE_CANCELLED && a.count < g1.count,
          "cancel from another thread mid-decode (greedy)");
    check(run(e, p1, n1, stable1, &greedy, &b, &s, 0, 0) == TORCH_ENGINE_OK && same(&b, &g1),
          "then the same request = an uncancelled run");
    check(run(e, p1, n1, stable1, &sampled1, &a, &s, 0, 1) == TORCH_ENGINE_CANCELLED && a.count < s1.count,
          "cancel from another thread mid-decode (seeded)");
    printf("  cancelled after %d of %d tokens, %.2f tokens per window\n", a.count, s1.count, s.tokens_per_window);
    /* a cancel made before the next window's pass (here in the tokens callback, after the first token) ends the
     * request without that window, whatever the drafts */
    check(run(e, p1, n1, stable1, &greedy, &a, &s, 0, -1) == TORCH_ENGINE_CANCELLED && a.count == 1,
          "cancel from the tokens callback: no window after it (greedy)");
    check(run(e, p1, n1, stable1, &sampled1, &b, &s, 0, -1) == TORCH_ENGINE_CANCELLED && b.count == 1,
          "cancel from the tokens callback: no window after it (seeded)");
    printf("  %d and %d tokens\n", a.count, b.count);
    check(run(e, p1, n1, stable1, &sampled1, &b, &s, 0, 0) == TORCH_ENGINE_OK && same(&b, &s1),
          "then the same request = an uncancelled run");
    /* ABI 8: constrained requests run one token at a time, speculative or not. */
    torch_engine_params one = params(0, 0, 0), masked = params(0, 0, 1), one_seeded = params(1, 5, 0),
                        masked_seeded = params(1, 5, 1);
    masked.allowed = masked_seeded.allowed = on_allowed;
    mask_mode = MASK_ALL, mask_calls = 0;
    check(run(e, p1, n1, stable1, &one, &a, &s, 0, 0) == TORCH_ENGINE_OK && same(&a, &g1),
          "greedy one token at a time = speculative");
    check(run(e, p1, n1, stable1, &masked, &b, &s, 0, 0) == TORCH_ENGINE_OK && same(&a, &b) && mask_calls == b.count &&
              s.tokens_per_window == 1.0 && drew_unmasked(&b),
          "an all-allowed mask: the same tokens, one a window, a mask each, each the unmasked token");
    check(run(e, p1, n1, stable1, &one_seeded, &a, &s, 0, 0) == TORCH_ENGINE_OK && same(&a, &s1),
          "seeded one token at a time = speculative");
    mask_calls = 0;
    check(run(e, p1, n1, stable1, &masked_seeded, &b, &s, 0, 0) == TORCH_ENGINE_OK && same(&a, &b) && drew_unmasked(&b),
          "an all-allowed mask, seeded: the same tokens, each the unmasked draw");
    mask_mode = MASK_EVEN;
    int even = 1;
    for (int k = 0; k < 2; ++k) {
        check(run(e, p1, n1, stable1, k ? &masked_seeded : &masked, &b, &s, 0, 0) == TORCH_ENGINE_OK && b.count > 0,
              k ? "a mask of the even ids, seeded" : "a mask of the even ids, greedy");
        for (int32_t i = 0; i < b.count; ++i)
            even &= b.tokens[i] % 2 == 0;
    }
    check(even, "  draws only even ids");
    mask_mode = MASK_STOP, mask_calls = 0;
    check(run(e, p1, n1, stable1, &masked, &b, &s, 0, 0) == TORCH_ENGINE_OK && b.count == 0 && mask_calls == 1 &&
              s.finish == TORCH_ENGINE_FINISH_STOP,
          "a mask callback that stops: no token, finish stop");
    torch_engine_params abi7 = masked;
    abi7.speculative = 0, abi7.struct_size = offsetof(torch_engine_params, allowed);
    check(run(e, p1, n1, stable1, &abi7, &b, &s, 0, 0) == TORCH_ENGINE_OK && same(&b, &g1) && mask_calls == 1,
          "ABI 7 params size: no mask read");
    /* ABI 9: a request that continues the last one in place (its prompt, its tokens, then written ones) reads only
     * the tokens after what the slot read, and generates what reading them in again gives, greedy and seeded. */
    static const int32_t kWritten[3] = {198, 198, 760};
    static int32_t c1[MAX_IDS];
    for (int k = 0; k < 2; ++k) {
        torch_engine_params first = k ? sampled1 : greedy, again = first, cont = first;
        first.n_stop_ids = 0, again.n_stop_ids = 0, cont.n_stop_ids = 0;
        cont.continues = 1;
        check(run(e, p1, n1, stable1, &first, &a, &s, 0, 0) == TORCH_ENGINE_OK && a.count == GEN,
              k ? "a request to continue, seeded" : "a request to continue, greedy");
        memcpy(c1, p1, sizeof(int32_t) * (size_t)n1);
        memcpy(c1 + n1, a.tokens, sizeof(int32_t) * (size_t)a.count);
        memcpy(c1 + n1 + a.count, kWritten, sizeof kWritten);
        const int32_t m = n1 + a.count + 3;
        check(run(e, c1, m, stable1, &cont, &b, &s, 0, 0) == TORCH_ENGINE_OK && s.cached_tokens >= m - 4 &&
                  s.cached_tokens <= m - 3,
              "  continued in place: cached = the generated tokens read (not the written ones)");
        check(run(e, c1, m, stable1, &again, &a, &s, 0, 0) == TORCH_ENGINE_OK && s.cached_tokens == stable1 &&
                  same(&a, &b),
              "  = the same ids read in again from the stable prompt");
        check(run(e, c1, m, stable1, &cont, &a, &s, 0, 0) == TORCH_ENGINE_OK && s.cached_tokens == stable1 &&
                  same(&a, &b),
              "  continuing a sequence the slot no longer holds reads it in again");
        torch_engine_params abi8 = cont;
        abi8.struct_size = offsetof(torch_engine_params, continues);
        check(run(e, c1, m, stable1, &abi8, &a, &s, 0, 0) == TORCH_ENGINE_OK && s.cached_tokens == stable1 &&
                  same(&a, &b),
              "  ABI 8 params size: continues not read");
    }
    /* ABI 10: log-probabilities leave the ids as they are, greedy and seeded, speculative; a continued request's
     * written tokens get the log-probabilities reading them in again gives, also when the last request stopped at a
     * stop id its window had read past (the slot then kept that row). */
    static torch_engine_logprob lp_first[4096][1 + TOP];
    int kept_rows = 0, in_place = 0;
    for (int k = 0; k < 2; ++k) {
        torch_engine_params lp = k ? sampled1 : greedy;
        lp.on_logprobs = on_logprobs, lp.top_logprobs = TOP;
        lp_reset(n1);
        check(run(e, p1, n1, stable1, &lp, &a, &s, 0, 0) == TORCH_ENGINE_OK && same(&a, k ? &s1 : &g1) &&
                  lp_count == a.count && lp_valid(a.tokens, a.count, !k),
              k ? "log-probabilities, seeded: the same ids, an entry each"
                : "log-probabilities, greedy: the same ids, "
                  "an entry each");
        torch_engine_params abi9 = lp;
        abi9.struct_size = offsetof(torch_engine_params, on_logprobs);
        lp_reset(n1);
        check(
            run(e, p1, n1, stable1, &abi9, &a, &s, 0, 0) == TORCH_ENGINE_OK && same(&a, k ? &s1 : &g1) && lp_count == 0,
            "  ABI 9 params size: none reported");
        for (int j = 0; j < 12; ++j) { /* stop at the j-th token: windows end there or read past it */
            const int32_t stop = (k ? s1 : g1).tokens[j];
            torch_engine_params first = lp, cont = lp, again = lp;
            first.stop_ids = cont.stop_ids = again.stop_ids = &stop, first.n_stop_ids = 1;
            cont.n_stop_ids = again.n_stop_ids = 0;
            cont.continues = 1;
            if (run(e, p1, n1, stable1, &first, &a, &s, 0, 0) != TORCH_ENGINE_OK || a.count < 1)
                continue;
            memcpy(c1, p1, sizeof(int32_t) * (size_t)n1);
            memcpy(c1 + n1, a.tokens, sizeof(int32_t) * (size_t)a.count);
            memcpy(c1 + n1 + a.count, kWritten, sizeof kWritten);
            const int32_t m = n1 + a.count + 3;
            cont.logprobs_from = again.logprobs_from = m - 3;
            lp_reset(m - 3);
            /* in place, or read again when the stop's window read two or more tokens past it */
            const int ok = run(e, c1, m, stable1, &cont, &b, &s, 0, 0) == TORCH_ENGINE_OK &&
                           (s.cached_tokens >= m - 4 || s.cached_tokens == stable1);
            kept_rows += s.cached_tokens == m - 3, in_place += s.cached_tokens == m - 4;
            memcpy(lp_first, lp_got, sizeof lp_got[0] * (size_t)lp_count);
            const int32_t counted = lp_count;
            lp_reset(m - 3);
            check(ok && run(e, c1, m, stable1, &again, &a, &s, 0, 0) == TORCH_ENGINE_OK && same(&a, &b) &&
                      counted == 3 + b.count && lp_count == counted && lp_valid(kWritten, 3, 0) &&
                      memcmp(lp_first, lp_got, sizeof lp_got[0] * (size_t)counted) == 0,
                  "  continued: the written tokens' and the answer's entries = reading them in again");
        }
    }
    printf("  of 24 continued requests: %d in place, %d in place at a row the slot kept\n", in_place, kept_rows);
    torch_engine_params bad = greedy;
    bad.on_logprobs = on_logprobs, bad.top_logprobs = TORCH_ENGINE_MAX_TOP_LOGPROBS + 1;
    check(run(e, p1, n1, stable1, &bad, &a, &s, 0, 0) == TORCH_ENGINE_INVALID, "top_logprobs past the limit: INVALID");
    bad.top_logprobs = 0, bad.logprobs_from = stable1;
    check(run(e, p1, n1, stable1, &bad, &a, &s, 0, 0) == TORCH_ENGINE_INVALID,
          "log-probabilities of stable prompt tokens: INVALID");
    /* ABI 11: a logit bias, added to the raw logits before the argmax or the draw; log-probabilities stay raw. */
    {
        torch_engine_params lp = greedy;
        lp.on_logprobs = on_logprobs, lp.top_logprobs = TOP;
        lp_reset(n1);
        check(run(e, p1, n1, stable1, &lp, &a, &s, 0, 0) == TORCH_ENGINE_OK && same(&a, &g1) && lp_count > 0,
              "logit bias: the unbiased entries");
        torch_engine_logprob raw[1 + TOP];
        memcpy(raw, lp_got[0], sizeof raw);
        const int32_t banned = g1.tokens[0];
        const float down = -100.0f;
        torch_engine_params biased = lp;
        biased.logit_bias_ids = &banned, biased.logit_bias_values = &down, biased.n_logit_bias = 1;
        lp_reset(n1);
        check(run(e, p1, n1, stable1, &biased, &b, &s, 0, 0) == TORCH_ENGINE_OK && b.count > 0 &&
                  b.tokens[0] == raw[2].token && lp_got[0][0].token == raw[2].token &&
                  lp_got[0][0].logprob == raw[2].logprob &&
                  memcmp(&lp_got[0][1], &raw[1], sizeof raw - sizeof raw[0]) == 0 && s.tokens_per_window == 1.0,
              "-100 on the greedy first token: the runner-up, its raw log-probability, one token a window");
        const int32_t pushed = g1.tokens[g1.count / 2];
        const float up = 100.0f;
        for (int k = 0; k < 2; ++k) {
            torch_engine_params on = k ? sampled1 : greedy;
            on.logit_bias_ids = &pushed, on.logit_bias_values = &up, on.n_logit_bias = 1;
            int all = run(e, p1, n1, stable1, &on, &b, &s, 0, 0) == TORCH_ENGINE_OK && b.count > 0;
            for (int32_t i = 0; i < b.count; ++i)
                all &= b.tokens[i] == pushed;
            check(all, k ? "+100 on a token, seeded: only that token" : "+100 on a token, greedy: only that token");
        }
        torch_engine_params empty = greedy, abi10 = greedy;
        empty.logit_bias_ids = &pushed, empty.logit_bias_values = &up, empty.n_logit_bias = 0;
        check(run(e, p1, n1, stable1, &empty, &b, &s, 0, 0) == TORCH_ENGINE_OK && same(&b, &g1) &&
                  s.tokens_per_window > 1.0,
              "no bias entries: the same ids, speculative");
        abi10.logit_bias_ids = &pushed, abi10.logit_bias_values = &up, abi10.n_logit_bias = 1;
        abi10.struct_size = offsetof(torch_engine_params, logit_bias_ids);
        check(run(e, p1, n1, stable1, &abi10, &b, &s, 0, 0) == TORCH_ENGINE_OK && same(&b, &g1),
              "  ABI 10 params size: no bias read");
        const int32_t twice[2] = {pushed, pushed}, outside = 1 << 30;
        const float values[2] = {1.0f, 2.0f}, nan = NAN;
        torch_engine_params wrong = greedy;
        wrong.logit_bias_ids = twice, wrong.logit_bias_values = values, wrong.n_logit_bias = 2;
        int invalid = run(e, p1, n1, stable1, &wrong, &b, &s, 0, 0) == TORCH_ENGINE_INVALID;
        wrong.logit_bias_ids = &outside, wrong.n_logit_bias = 1;
        invalid &= run(e, p1, n1, stable1, &wrong, &b, &s, 0, 0) == TORCH_ENGINE_INVALID;
        wrong.logit_bias_ids = &pushed, wrong.logit_bias_values = &nan;
        invalid &= run(e, p1, n1, stable1, &wrong, &b, &s, 0, 0) == TORCH_ENGINE_INVALID;
        check(invalid, "a repeated id, an id past the vocabulary, a NaN value: INVALID");
    }
    /* ABI 3's params size checks long copied passages with any nonzero speculative (2,
     * TORCH_ENGINE_SPECULATIVE_BUFFERED, is the same as 1); an older caller's nonzero means "on": windows of at most
     * 8 tokens and the same ids. 256 tokens, so a long copy could start (it needs 24 copied tokens, then 63 still to
     * generate); a repetition prompt shows the ABI 3 contrast. */
    torch_engine_params on = params(0, 0, 1), old2 = params(0, 0, TORCH_ENGINE_SPECULATIVE_BUFFERED), new2 = old2;
    on.max_tokens = old2.max_tokens = new2.max_tokens = 256;
    old2.struct_size = offsetof(torch_engine_params, checkpoints);
    static Run c;
    torch_engine_reset(e);
    check(run(e, p1, n1, stable1, &on, &a, &s, 0, 0) == TORCH_ENGINE_OK, "256 tokens, speculative 1");
    torch_engine_reset(e);
    const torch_engine_status old_status = run(e, p1, n1, stable1, &old2, &b, &s, 0, 0);
    const double old_window = s.tokens_per_window;
    check(old_status == TORCH_ENGINE_OK && same(&a, &b) && old_window <= 8.0,
          "previous params size: speculative 2 is on, without long copies");
    torch_engine_reset(e);
    check(run(e, p1, n1, stable1, &new2, &c, &s, 0, 0) == TORCH_ENGINE_OK && same(&a, &c),
          "ABI 3 params size: speculative 2 checks long copies, same ids");
    printf("  tokens per window: previous size %.2f, ABI 3 buffered %.2f\n", old_window, s.tokens_per_window);
    check(torch_engine_forget(e) == TORCH_ENGINE_OK, "forget all checkpoints");
    const uint32_t old_stats = offsetof(torch_engine_stats, restored_tier);
    torch_engine_params old = greedy;
    old.struct_size = offsetof(torch_engine_params, checkpoints);
    old.n_checkpoints = -1; /* An older caller ends before this field. */
    old.max_tokens = 1;
    memset(&s, 0xa5, sizeof s);
    s.struct_size = old_stats;
    check(torch_engine_generate(e, p1, 1, 1, &old, NULL, NULL, NULL, &s) == TORCH_ENGINE_OK && s.cached_tokens == 0 &&
              s.generated_tokens == 1,
          "generate with the previous parameter and result sizes");
    check(torch_engine_last_stats(e, &s) == TORCH_ENGINE_OK && s.struct_size == old_stats,
          "read the previous result size");
    int intact = 1;
    for (size_t i = old_stats; i < sizeof s; ++i)
        intact &= ((const unsigned char*)&s)[i] == 0xa5;
    check(intact, "the previous result size leaves the caller's next bytes intact");
    torch_engine_close(e);
    free(p1), free(p2), free(q2);
    printf("%s\n", failed ? "FAILED" : "all ok");
    return failed;
}

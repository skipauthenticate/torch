/* A stand-in for libtorch_engine.so with the same C API (include/torch_engine.h) and no model, for the server's tests
 * on any machine: deterministic tokens, the session rule, windows, chunks, callbacks and cancel as the engine has them,
 * and up to options.slots requests at once (one session for all of them).
 *
 * options.model names a text file of comma-separated token ids, read again at every request: the answer, cut at
 * max_tokens and after a stop id (greedy or sampled alike). A prompt that ends with the answer's first two or more ids
 * (the start of a call the server wrote) gets the rest of it, as a model would go on. Windows of TORCH_STUB_WINDOW
 * tokens when speculative (default 4), else 1; TORCH_STUB_DELAY_MS milliseconds after each prefill chunk and window
 * (default 0). With a vision file (any path), a request may hold images, checked as the engine checks them; each
 * image's tokens then count as ids drawn from a hash of its pixels when prompts are matched, as the engine's do. A
 * constrained request (ABI 8: params.allowed, whose unmasked token is the answer's next one) goes one token a window,
 * each the answer's next one when the mask allows it, else the lowest allowed id (counted as refused). A continuing
 * request (ABI 9: params.continues) whose ids extend the last request's prompt and generated tokens counts what that
 * one read as cached, the last generated token not included, as the engine reads only the rest. Log-probabilities
 * (ABI 10: params.on_logprobs) are stub_logprob()'s, the top ones the token's and the next ids' one less each. A
 * request with a logit bias (ABI 11) goes one token a window, the tokens unchanged. The torch_stub_* functions let a
 * test see the last request. */
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "torch_engine.h"

#define MAX_IDS 300000

enum { MAX_PREFIXES = 12 };
struct saved_prefix {
    int32_t* ids;
    int32_t n;
    int kind;
    unsigned age;
};

struct torch_engine {
    char answer_path[4096];
    int has_draft, cache, disk_only, vision_tokens; /* vision_tokens: the largest image, 0 without a vision file */
    struct saved_prefix prefixes[MAX_PREFIXES];
    unsigned age;
    int32_t context, prefill, window, delay_ms;
    int32_t* sequence; /* the session: what was fed, and how much of it the next request may keep */
    int32_t n_sequence, stable, slots;
    int32_t fed; /* ABI 9: the positions the last request read, its prompt and all but its last generated token */
    atomic_int cancels, busy; /* torch_engine_cancel() calls; requests running */
    char error[256];
    torch_engine_stats last;
};

static atomic_int running;                        /* requests in torch_engine_generate */
static atomic_flag state_lock = ATOMIC_FLAG_INIT; /* the session, the saved prefixes and last_request */
static void lock_state(void) {
    while (atomic_flag_test_and_set(&state_lock))
        ;
}
static void unlock_state(void) {
    atomic_flag_clear(&state_lock);
}

static struct {
    int32_t ids[MAX_IDS], n, stable, generated, stop_ids[64];
    int32_t checkpoints[MAX_IDS];
    uint8_t kinds[MAX_IDS];
    torch_engine_params params; /* its stop_ids point at the copy above: the caller's array is gone after the call */
    int cancelled_by_progress, stopped_by_tokens, requests, refused, cached;
    int32_t images[64][4], n_images; /* width, height, start, a hash of the pixels */
    int32_t bias_ids[1024], n_bias;
    float bias_values[1024];
} last_request;

enum { IMAGE_TOKEN = 248056, VOCAB = 248320 };

/* FNV-1a over an image's size and pixels */
static uint32_t image_hash(const torch_engine_image* im) {
    uint32_t h = 2166136261u;
    const uint8_t* bytes[3] = {(const uint8_t*)&im->width, (const uint8_t*)&im->height, im->rgb};
    const size_t sizes[3] = {sizeof im->width, sizeof im->height, (size_t)im->width * (size_t)im->height * 3};
    for (int k = 0; k < 3; ++k)
        for (size_t i = 0; i < sizes[k]; ++i)
            h = (h ^ bytes[k][i]) * 16777619u;
    return h;
}

static void pause_ms(int32_t ms) {
    if (ms > 0) {
        struct timespec t = {ms / 1000, (long)(ms % 1000) * 1000000L};
        nanosleep(&t, NULL);
    }
}

static int32_t env_int(const char* name, int32_t fallback) {
    const char* v = getenv(name);
    return v && *v ? (int32_t)atoi(v) : fallback;
}

uint32_t torch_engine_abi_version(void) {
    return TORCH_ENGINE_ABI_VERSION;
}

static int last_fast_prefill = -1;

torch_engine_status torch_engine_open(const torch_engine_options* o, torch_engine** engine, char* error,
                                      size_t error_size) {
    const int abi1 = o && o->struct_size == offsetof(torch_engine_options, fast_prefill); /* ends before it */
    const int abi2 = o && o->struct_size == offsetof(torch_engine_options, prefix_memory_bytes);
    const int abi3 = o && o->struct_size == offsetof(torch_engine_options, vision);
    const int abi4 = o && o->struct_size == offsetof(torch_engine_options, slots);
    const int abi5 = o && o->struct_size == offsetof(torch_engine_options, slot_contexts);
    const int abi6 = o && o->struct_size == offsetof(torch_engine_options, kv_tokens);
    if (!o || !engine ||
        (o->struct_size != sizeof(torch_engine_options) && !abi1 && !abi2 && !abi3 && !abi4 && !abi5 && !abi6) ||
        !o->model || o->context < 1 || o->prefill_columns < 1) {
        if (error && error_size)
            snprintf(error, error_size, "stub: bad options");
        return TORCH_ENGINE_INVALID;
    }
    torch_engine* e = calloc(1, sizeof *e);
    snprintf(e->answer_path, sizeof e->answer_path, "%s", o->model);
    e->has_draft = o->draft != NULL;
    if (!abi1 && !abi2) {
        e->cache = o->prefix_memory_bytes || (o->prefix_disk_dir && o->prefix_disk_bytes);
        e->disk_only = o->prefix_memory_bytes == 0 && o->prefix_disk_bytes;
    }
    e->context = o->context, e->prefill = o->prefill_columns;
    e->slots = abi1 || abi2 || abi3 || abi4 || o->slots < 1 ? 1 : o->slots > 8 ? 8 : (int32_t)o->slots;
    if (!abi1 && !abi2 && !abi3 && !abi4 && !abi5 && o->slot_contexts) /* the largest slot's */
        for (int32_t i = 0; i < e->slots; ++i)
            e->context = o->slot_contexts[i] > e->context ? o->slot_contexts[i] : e->context;
    if (!abi1 && !abi2 && !abi3 && o->vision)
        e->vision_tokens = o->vision_max_tokens > 0 ? o->vision_max_tokens : 1024;
    last_fast_prefill = abi1 ? 0 : o->fast_prefill != 0;
    e->window = env_int("TORCH_STUB_WINDOW", 4), e->delay_ms = env_int("TORCH_STUB_DELAY_MS", 0);
    e->sequence = malloc(sizeof(int32_t) * MAX_IDS);
    *engine = e;
    return TORCH_ENGINE_OK;
}

static int32_t read_answer(const char* path, int32_t* out, int32_t cap) {
    FILE* f = fopen(path, "r");
    int32_t n = 0;
    long v;
    if (!f)
        return 0;
    while (n < cap && fscanf(f, "%ld", &v) == 1) {
        out[n++] = (int32_t)v;
        if (fgetc(f) == EOF)
            break;
    }
    fclose(f);
    return n;
}

static void remember(torch_engine* e, const int32_t* ids, int32_t n, int kind) {
    struct saved_prefix* slot = NULL;
    for (int i = 0; i < MAX_PREFIXES; ++i) {
        struct saved_prefix* p = &e->prefixes[i];
        if (p->n == n && p->kind == kind && !memcmp(p->ids, ids, (size_t)n * sizeof(*ids))) {
            p->age = ++e->age;
            return;
        }
        if (!slot || (!p->n && slot->n) ||
            (p->n && slot->n && (p->kind > slot->kind || (p->kind == slot->kind && p->age < slot->age))))
            slot = p;
    }
    int32_t* copy = malloc((size_t)n * sizeof(*ids));
    if (!copy)
        return;
    memcpy(copy, ids, (size_t)n * sizeof(*ids));
    free(slot->ids);
    *slot = (struct saved_prefix){copy, n, kind, ++e->age};
}

/* A token's log-probability at a sequence index, and the entries of n tokens from index on (1 + top each). */
static float stub_logprob(int32_t index, int32_t token) {
    return -0.125f * (float)((index + token) % 8);
}
static void send_logprobs(const torch_engine_params* p, void* user, int32_t index, const int32_t* tokens, int32_t n) {
    torch_engine_logprob entries[64 * (1 + TORCH_ENGINE_MAX_TOP_LOGPROBS)];
    int32_t k = 0;
    for (int32_t i = 0; i < n && i < 64; ++i) {
        const float lp = stub_logprob(index + i, tokens[i]);
        entries[k++] = (torch_engine_logprob){tokens[i], lp};
        for (int32_t j = 0; j < p->top_logprobs; ++j)
            entries[k++] = (torch_engine_logprob){(tokens[i] + j) % VOCAB, lp - (float)j};
    }
    p->on_logprobs(user, index, entries, n < 64 ? n : 64);
}

/* A constrained request's next token: the answer's when the mask allows it, else the lowest allowed id (refused), or
 * -1 when none is. */
static int32_t allowed_token(const uint32_t* mask, int32_t token) {
    if (token >= 0 && token < VOCAB && mask[token / 32] >> (token % 32) & 1u)
        return token;
    for (int32_t t = 0; t < VOCAB; ++t)
        if (mask[t / 32] >> (t % 32) & 1u) {
            ++last_request.refused;
            return t;
        }
    return -1;
}

static int valid_stats(uint32_t size) {
    return size == sizeof(torch_engine_stats) || size == offsetof(torch_engine_stats, restored_tier);
}
static void copy_stats(torch_engine_stats* out, const torch_engine_stats* in) {
    const uint32_t size = out->struct_size;
    memcpy(out, in, size);
    out->struct_size = size;
}

torch_engine_status torch_engine_generate(torch_engine* e, const int32_t* ids, int32_t n_ids, int32_t stable,
                                          const torch_engine_params* p, torch_engine_on_tokens on_tokens,
                                          torch_engine_on_progress on_progress, void* user, torch_engine_stats* stats) {
    if (!e)
        return TORCH_ENGINE_INVALID;
    if (atomic_fetch_add(&e->busy, 1) >= e->slots) {
        atomic_fetch_sub(&e->busy, 1);
        return TORCH_ENGINE_BUSY;
    }
    torch_engine_status status = TORCH_ENGINE_OK;
    if (!ids || n_ids < 1 || n_ids > MAX_IDS || stable < 0 || stable > n_ids || !p ||
        (p->struct_size != sizeof(torch_engine_params) &&
         p->struct_size != offsetof(torch_engine_params, logit_bias_ids) &&
         p->struct_size != offsetof(torch_engine_params, on_logprobs) &&
         p->struct_size != offsetof(torch_engine_params, continues) &&
         p->struct_size != offsetof(torch_engine_params, allowed) &&
         p->struct_size != offsetof(torch_engine_params, images) &&
         p->struct_size != offsetof(torch_engine_params, checkpoints)) ||
        p->max_tokens < 1 || (stats && !valid_stats(stats->struct_size)) || (p->n_stop_ids > 0 && !p->stop_ids) ||
        (p->speculative && !e->has_draft) || n_ids + p->max_tokens > e->context) {
        snprintf(e->error, sizeof e->error, "stub: invalid request");
        atomic_fetch_sub(&e->busy, 1);
        return TORCH_ENGINE_INVALID;
    }
    const int marks = p->struct_size >= offsetof(torch_engine_params, images) ? p->n_checkpoints : 0;
    const int n_images = p->struct_size >= offsetof(torch_engine_params, allowed) ? p->n_images : 0;
    const torch_engine_on_allowed allowed =
        p->struct_size >= offsetof(torch_engine_params, continues) ? p->allowed : NULL;
    const int continues = p->struct_size >= offsetof(torch_engine_params, on_logprobs) && p->continues;
    const int logprobs = p->struct_size >= offsetof(torch_engine_params, logit_bias_ids) && p->on_logprobs;
    const int n_bias = p->struct_size == sizeof(*p) ? p->n_logit_bias : 0;
    if (n_bias < 0 || n_bias > 1024 || (n_bias && (!p->logit_bias_ids || !p->logit_bias_values))) {
        snprintf(e->error, sizeof e->error, "stub: invalid logit bias");
        atomic_fetch_sub(&e->busy, 1);
        return TORCH_ENGINE_INVALID;
    }
    if (logprobs && (p->top_logprobs < 0 || p->top_logprobs > TORCH_ENGINE_MAX_TOP_LOGPROBS ||
                     (p->logprobs_from && p->logprobs_from != n_ids &&
                      (p->logprobs_from <= (stable ? stable : n_ids) || p->logprobs_from > n_ids)))) {
        snprintf(e->error, sizeof e->error, "stub: invalid log-probabilities");
        atomic_fetch_sub(&e->busy, 1);
        return TORCH_ENGINE_INVALID;
    }
    /* the ids as prompts are matched: each image's tokens hold ids drawn from a hash of its pixels */
    int32_t* keyed = malloc(sizeof(int32_t) * (size_t)n_ids);
    memcpy(keyed, ids, sizeof(int32_t) * (size_t)n_ids);
    lock_state();
    int bad_image = n_images < 0 || n_images > 64 || (n_images && (!p->images || !e->vision_tokens));
    for (int i = 0, end = 0; i < n_images && !bad_image; ++i) {
        const torch_engine_image* im = &p->images[i];
        const int32_t n = im->width > 0 && im->height > 0 && im->width % 32 == 0 && im->height % 32 == 0
                              ? (im->width / 32) * (im->height / 32)
                              : 0;
        bad_image =
            !im->rgb || n < 1 || n > e->vision_tokens || im->start < end || im->start + n > (stable ? stable : n_ids);
        for (int32_t j = 0; j < n && !bad_image; ++j)
            bad_image = ids[im->start + j] != IMAGE_TOKEN;
        if (bad_image)
            break;
        const uint32_t h = image_hash(im);
        for (int32_t j = 0; j < n; ++j)
            keyed[im->start + j] = (int32_t)(0x80000000u | ((h + (uint32_t)j) & 0x7fffffffu));
        last_request.images[i][0] = im->width, last_request.images[i][1] = im->height;
        last_request.images[i][2] = im->start, last_request.images[i][3] = (int32_t)h;
        end = im->start + n;
    }
    if (bad_image) {
        unlock_state();
        free(keyed);
        snprintf(e->error, sizeof e->error, "stub: invalid images");
        atomic_fetch_sub(&e->busy, 1);
        return TORCH_ENGINE_INVALID;
    }
    last_request.n_images = n_images;
    const int32_t* sent = ids; /* as the caller sent them; the rest matches `keyed` */
    ids = keyed;
    int bad_marks = marks < 0 || marks > n_ids || (marks && (!p->checkpoints || !p->checkpoint_kinds));
    for (int i = 0; i < marks && !bad_marks; ++i)
        bad_marks = p->checkpoints[i] < 1 || p->checkpoints[i] > (stable ? stable : n_ids) ||
                    (p->checkpoint_kinds[i] != 1 && p->checkpoint_kinds[i] != 2);
    if (bad_marks) {
        unlock_state();
        free(keyed);
        atomic_fetch_sub(&e->busy, 1);
        return TORCH_ENGINE_INVALID;
    }
    const int cancels = atomic_load(&e->cancels); /* a cancel before this request does not stop it */
    atomic_fetch_add(&running, 1);
    if (stable == 0)
        stable = n_ids;
    memcpy(last_request.ids, sent, sizeof(int32_t) * (size_t)n_ids);
    last_request.n = n_ids, last_request.stable = stable, last_request.generated = 0;
    memset(&last_request.params, 0, sizeof last_request.params);
    memcpy(&last_request.params, p, p->struct_size);
    last_request.params.images = NULL;
    last_request.n_bias = n_bias;
    if (n_bias) {
        memcpy(last_request.bias_ids, p->logit_bias_ids, sizeof(int32_t) * (size_t)n_bias);
        memcpy(last_request.bias_values, p->logit_bias_values, sizeof(float) * (size_t)n_bias);
    }
    last_request.params.logit_bias_ids = last_request.bias_ids;
    last_request.params.logit_bias_values = last_request.bias_values;
    if (marks) {
        memcpy(last_request.checkpoints, p->checkpoints, (size_t)marks * sizeof(int32_t));
        memcpy(last_request.kinds, p->checkpoint_kinds, (size_t)marks);
        last_request.params.checkpoints = last_request.checkpoints;
        last_request.params.checkpoint_kinds = last_request.kinds;
    }
    last_request.params.n_stop_ids = p->n_stop_ids < 0 ? 0 : p->n_stop_ids < 64 ? p->n_stop_ids : 64;
    if (last_request.params.n_stop_ids > 0)
        memcpy(last_request.stop_ids, p->stop_ids, sizeof(int32_t) * (size_t)last_request.params.n_stop_ids);
    last_request.params.stop_ids = last_request.stop_ids;
    last_request.cancelled_by_progress = 0, last_request.stopped_by_tokens = 0, ++last_request.requests;
    last_request.refused = 0;

    /* the session: keep the previous request's stable prefix when this prompt starts with it */
    int32_t cached = 0;
    if (e->stable > 0 && n_ids >= e->stable && memcmp(ids, e->sequence, sizeof(int32_t) * (size_t)e->stable) == 0)
        cached = e->stable;
    const int in_place =
        continues && e->fed > 0 && n_ids > e->fed && memcmp(ids, e->sequence, sizeof(int32_t) * (size_t)e->fed) == 0;
    if (in_place)
        cached = e->fed;
    int tier = cached ? 1 : 0;
    if (e->cache && !in_place)
        for (int i = 0; i < MAX_PREFIXES; ++i) {
            struct saved_prefix* entry = &e->prefixes[i];
            const int32_t n = entry->n;
            if (n <= cached || n >= n_ids || n > stable || memcmp(ids, entry->ids, (size_t)n * sizeof(*ids)))
                continue;
            cached = n;
            tier = (n <= e->stable && !memcmp(e->sequence, ids, (size_t)n * sizeof(*ids))) ? 1 : (e->disk_only ? 3 : 2);
            entry->age = ++e->age;
        }
    unlock_state();
    int32_t fed = cached, generated = 0, cancelled = 0, stopped = 0;
    int finish = TORCH_ENGINE_FINISH_LENGTH;
    clock_t t0 = clock();
    /* the prompt: chunks up to stable, then windows of 8 */
    while (fed < n_ids) {
        fed += fed < stable ? (stable - fed < e->prefill ? stable - fed : e->prefill)
                            : (n_ids - fed < 8 ? n_ids - fed : 8);
        pause_ms(e->delay_ms);
        if (atomic_load(&e->cancels) != cancels || (on_progress && on_progress(user, fed, n_ids))) {
            cancelled = 1;
            status = TORCH_ENGINE_CANCELLED, finish = TORCH_ENGINE_FINISH_CANCELLED;
            break;
        }
    }
    double prompt_s = (double)(clock() - t0) / CLOCKS_PER_SEC;
    if (status == TORCH_ENGINE_OK && logprobs && p->logprobs_from > 0 && p->logprobs_from < n_ids)
        send_logprobs(p, user, p->logprobs_from, ids + p->logprobs_from, n_ids - p->logprobs_from);
    int32_t* answer = malloc(sizeof(int32_t) * MAX_IDS);
    int32_t* drawn = malloc(sizeof(int32_t) * MAX_IDS); /* the generated tokens, for a continuing request */
    const int32_t count = status == TORCH_ENGINE_OK ? read_answer(e->answer_path, answer, MAX_IDS) : 0;
    uint64_t seed = p->has_seed ? p->seed : (uint64_t)time(NULL) * 2654435761u;
    int32_t at = 0;
    for (int32_t k = count < n_ids ? count : n_ids; k >= 2 && !at; --k)
        if (!memcmp(answer, ids + n_ids - k, sizeof(int32_t) * (size_t)k))
            at = k;
    const int32_t window = p->speculative && !allowed && !n_bias ? e->window : 1;
    int32_t windows = 0;
    uint32_t mask[(VOCAB + 31) / 32]; /* the tokens allowed next */
    while (status == TORCH_ENGINE_OK && generated < p->max_tokens && count > 0) {
        int32_t out[64], n = 0, stop = 0;
        if (allowed && allowed(user, mask, (VOCAB + 31) / 32, answer[at % count])) { /* unmasked: the answer's */
            stopped = 1;
            finish = TORCH_ENGINE_FINISH_STOP;
            break;
        }
        while (n < window && generated + n < p->max_tokens && !stop) {
            out[n] = answer[(at++) % count];
            if (allowed && (out[n] = allowed_token(mask, out[n])) < 0) {
                snprintf(e->error, sizeof e->error, "stub: no token allowed");
                status = TORCH_ENGINE_ERROR;
                break;
            }
            for (int32_t i = 0; i < p->n_stop_ids; ++i)
                stop |= out[n] == p->stop_ids[i];
            ++n;
        }
        if (status != TORCH_ENGINE_OK)
            break;
        for (int32_t k = 0; k < n && n_ids + generated + k < MAX_IDS; ++k)
            drawn[generated + k] = out[k];
        if (logprobs)
            send_logprobs(p, user, n_ids + generated, out, n);
        generated += n, ++windows;
        if (on_tokens && on_tokens(user, out, n)) {
            stopped = 1;
            finish = TORCH_ENGINE_FINISH_STOP;
            break;
        }
        if (stop) {
            finish = TORCH_ENGINE_FINISH_STOP;
            break;
        }
        pause_ms(e->delay_ms);
        if (generated < p->max_tokens &&
            (atomic_load(&e->cancels) != cancels || (on_progress && on_progress(user, n_ids + generated, n_ids)))) {
            cancelled = 1;
            status = TORCH_ENGINE_CANCELLED, finish = TORCH_ENGINE_FINISH_CANCELLED;
        }
    }
    free(answer);
    lock_state();
    last_request.generated = generated;
    last_request.cancelled_by_progress = cancelled, last_request.stopped_by_tokens = stopped;
    /* what the next request may keep: the stable prefix, when the whole prompt was fed */
    memcpy(e->sequence, ids, sizeof(int32_t) * (size_t)n_ids);
    e->stable = status == TORCH_ENGINE_OK ? stable : 0;
    const int32_t kept = generated < MAX_IDS - n_ids ? generated : MAX_IDS - n_ids;
    memcpy(e->sequence + n_ids, drawn, sizeof(int32_t) * (size_t)kept);
    e->fed = status == TORCH_ENGINE_OK && kept > 0 ? n_ids + kept - 1 : 0;
    last_request.cached = cached;
    free(drawn);
    torch_engine_stats s;
    memset(&s, 0, sizeof s);
    s.struct_size = sizeof s;
    s.prompt_tokens = n_ids, s.cached_tokens = cached, s.generated_tokens = generated, s.finish = finish;
    s.seed = seed, s.prompt_seconds = prompt_s > 0 ? prompt_s : 1e-6, s.decode_seconds = 1e-3 * (windows + 1);
    s.tokens_per_window = windows ? (double)generated / windows : 1.0;
    s.resident_experts = 100, s.total_experts = 24576;
    if (e->cache && status == TORCH_ENGINE_OK) {
        for (int i = 0; i < marks; ++i)
            remember(e, ids, p->checkpoints[i], p->checkpoint_kinds[i]);
        remember(e, ids, stable, 2);
    }
    s.restored_tier = tier;
    for (int i = 0; i < MAX_PREFIXES; ++i)
        if (e->prefixes[i].n) {
            if (e->disk_only)
                ++s.checkpoints_disk;
            else
                ++s.checkpoints_memory;
        }
    e->last = s;
    unlock_state();
    free(keyed);
    if (stats)
        copy_stats(stats, &s);
    atomic_fetch_sub(&running, 1);
    atomic_fetch_sub(&e->busy, 1);
    return status;
}

void torch_engine_cancel(torch_engine* e) {
    if (e)
        atomic_fetch_add(&e->cancels, 1);
}

torch_engine_status torch_engine_reset(torch_engine* e) {
    if (!e)
        return TORCH_ENGINE_INVALID;
    int idle = 0;
    if (!atomic_compare_exchange_strong(&e->busy, &idle, e->slots)) /* no request starts meanwhile */
        return TORCH_ENGINE_BUSY;
    e->stable = 0;
    for (int i = 0; i < MAX_PREFIXES; ++i) {
        free(e->prefixes[i].ids);
        e->prefixes[i] = (struct saved_prefix){0};
    }
    atomic_store(&e->busy, 0);
    return TORCH_ENGINE_OK;
}

torch_engine_status torch_engine_forget(torch_engine* e) {
    return torch_engine_reset(e);
}

const char* torch_engine_error(const torch_engine* e) {
    return e ? e->error : "";
}

torch_engine_status torch_engine_last_stats(const torch_engine* e, torch_engine_stats* stats) {
    if (!e || !stats || !valid_stats(stats->struct_size))
        return TORCH_ENGINE_INVALID;
    copy_stats(stats, &e->last);
    return TORCH_ENGINE_OK;
}

void torch_engine_close(torch_engine* e) {
    if (e) {
        for (int i = 0; i < MAX_PREFIXES; ++i)
            free(e->prefixes[i].ids);
        free(e->sequence);
        free(e);
    }
}

/* For the tests: the last request as the stub saw it. */
TORCH_ENGINE_API int32_t torch_stub_last_ids(int32_t* out, int32_t cap) {
    const int32_t n = last_request.n < cap ? last_request.n : cap;
    memcpy(out, last_request.ids, sizeof(int32_t) * (size_t)n);
    return last_request.n;
}
TORCH_ENGINE_API int32_t torch_stub_last_cached(void) {
    return last_request.cached;
}
TORCH_ENGINE_API int32_t torch_stub_last_stable(void) {
    return last_request.stable;
}
TORCH_ENGINE_API void torch_stub_last_params(torch_engine_params* p) {
    *p = last_request.params;
}
TORCH_ENGINE_API int32_t torch_stub_last_generated(void) {
    return last_request.generated;
}
TORCH_ENGINE_API int torch_stub_last_cancelled(void) {
    return last_request.cancelled_by_progress;
}
TORCH_ENGINE_API int torch_stub_last_stopped(void) {
    return last_request.stopped_by_tokens;
}
TORCH_ENGINE_API int torch_stub_running(void) {
    return atomic_load(&running);
}
TORCH_ENGINE_API int torch_stub_last_fast_prefill(void) { /* of the last torch_engine_open */
    return last_fast_prefill;
}
TORCH_ENGINE_API int torch_stub_requests(void) {
    return last_request.requests;
}
/* The last constrained request's tokens that the mask refused (each replaced by the lowest allowed id). */
TORCH_ENGINE_API int torch_stub_last_refused(void) {
    return last_request.refused;
}
/* The last request's logit bias (ABI 11): ids and values into the arrays; returns how many. */
TORCH_ENGINE_API int32_t torch_stub_last_bias(int32_t* ids, float* values, int32_t cap) {
    for (int32_t i = 0; i < last_request.n_bias && i < cap; ++i)
        ids[i] = last_request.bias_ids[i], values[i] = last_request.bias_values[i];
    return last_request.n_bias;
}
/* The last request's images: (width, height, start, pixel hash) each into out; returns how many. */
TORCH_ENGINE_API int32_t torch_stub_last_images(int32_t* out, int32_t cap) {
    for (int32_t i = 0; i < last_request.n_images && 4 * i + 3 < cap; ++i)
        memcpy(out + 4 * i, last_request.images[i], sizeof last_request.images[i]);
    return last_request.n_images;
}

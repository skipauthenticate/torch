/* The engine's C API (milestone M7): token ids in, token ids out, for torch_server and other callers; with a vision
 * encoder (ABI 4), a prompt's images too: their pixels, and their tokens' place among the ids.
 *
 * One handle holds one loaded model and runs up to `slots` requests at a time (ABI 5), each in a slot of its own
 * whose tokens are the ones it would get alone; their windows share the GPU's passes. A request feeds chunks up to
 * the stable prompt length and windows after it. With checkpoint storage, it can restore the longest matching prefix
 * from an earlier request. Without extra storage it can rewind its slot's previous stable prompt.
 * stats.cached_tokens counts the tokens it restored. Sampling with a seed gives the same tokens with or without
 * speculation. A request can restrict each generated token to the ones its caller allows (ABI 8), for answers that must
 * follow a grammar. A request can continue its slot's last one in place (ABI 9), for tokens the caller writes into the
 * model's answer, and report its tokens' log-probabilities (ABI 10), and add a bias to chosen tokens' logits (ABI 11).
 * Calls return a status. torch_engine_error() describes the calling thread's last failure. Each struct starts with its
 * size. The library accepts the sizes from ABI 1 to 11.
 *
 * Thread safety: torch_engine_generate() may be called from up to `slots` threads at once, and torch_engine_cancel(),
 * torch_engine_error() and torch_engine_last_stats() from any thread; torch_engine_reset() and torch_engine_forget()
 * return BUSY while a request runs. Callbacks run on the thread that called torch_engine_generate(). */
#ifndef TORCH_ENGINE_H
#define TORCH_ENGINE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__)
#define TORCH_ENGINE_API __attribute__((visibility("default")))
#else
#define TORCH_ENGINE_API
#endif

#define TORCH_ENGINE_ABI_VERSION 11
#define TORCH_ENGINE_SPECULATIVE_BUFFERED 2

typedef enum torch_engine_status {
    TORCH_ENGINE_OK = 0,
    TORCH_ENGINE_ERROR = 1,     /* the engine failed: see torch_engine_error() */
    TORCH_ENGINE_INVALID = 2,   /* an argument is out of range or a struct size does not match */
    TORCH_ENGINE_CANCELLED = 3, /* torch_engine_cancel() or the progress callback stopped the request */
    TORCH_ENGINE_BUSY = 4       /* every slot is running a request */
} torch_engine_status;

typedef enum torch_engine_finish {
    TORCH_ENGINE_FINISH_LENGTH = 0, /* max_tokens generated */
    TORCH_ENGINE_FINISH_STOP = 1,   /* a stop id, or the token callback returned nonzero */
    TORCH_ENGINE_FINISH_CANCELLED = 2
} torch_engine_finish;

typedef struct torch_engine torch_engine;

typedef struct torch_engine_options {
    uint32_t struct_size;     /* sizeof(torch_engine_options) */
    const char* model;        /* shard 1 (MODEL-00001-of-0000N.gguf); the others are found next to it */
    const char* draft;        /* the draft-layer file, or NULL: no speculation */
    const char* draft_vocab;  /* the draft head's token list (NULL: the full vocabulary) */
    int32_t draft_head_rows;  /* rows of the draft head taken from draft_vocab (0: all of them) */
    const char* placement;    /* a route-count file for the resident experts, or NULL */
    int32_t context;          /* tokens the KV cache holds, 1 to 262,144 (each slot's) */
    int32_t prefill_columns;  /* the widest prefill chunk, 1 to 4,096 */
    int32_t lend_kv;          /* nonzero: the KV cache's unused tail holds experts until the sequence reaches it */
    int32_t swaps_per_window; /* experts made resident after each generated window (0: none; torch_server uses 128).
                               * Without lend_kv, the misses a window holds when its staging fills are swapped in then,
                               * within this budget. */
    int32_t fast_prefill;     /* nonzero: prefill's BF16 products on the tensor cores with the activations rounded to
                               * BF16 (ABI 2): a shorter time to the first token, but prefill is then not bitwise the
                               * one-token path, so a greedy answer can differ. A caller built for ABI 1 passes
                               * struct_size = offsetof(torch_engine_options, fast_prefill) and gets the exact path. */
    uint64_t prefix_memory_bytes; /* ABI 3: extra device memory for saved prefixes. Zero keeps the single turn slot. */
    const char* prefix_disk_dir;  /* optional private directory owned by the server user, mode 0700 */
    uint64_t prefix_disk_bytes;   /* maximum disk bytes. Give both directory and size to enable disk copies. */
    const char* vision; /* ABI 4: the vision encoder file (the model's mmproj), or NULL: prompts without images */
    int32_t vision_max_tokens; /* ABI 4: the largest image it takes, in tokens (0: 1,024); its activations' memory */
    int64_t slots; /* ABI 5 (64 bits, so that the struct's size differs from ABI 4's, padding included): requests
                    * that run at once (0: one), 1 to 8, each with a KV cache of `context` tokens. The saved
                    * prefixes are the slots' together. */
    const int32_t* slot_contexts; /* ABI 6: each slot's context instead of `context` (`slots` values, or NULL), for
                                   * example one long slot and three shorter ones; sizes that differ must all be above
                                   * 2,048 tokens. A request takes a slot its prompt fits in. */
    int64_t kv_tokens; /* ABI 7: paged KV (0: off): the slots' K/V rows come from one pool of this many positions (a
                        * multiple of 256; contexts multiples of 256 and above 2,048), a page of 256 positions at a time
                        * as requests grow. A slot that runs no request keeps its pages until another slot needs them;
                        * its saved prefixes are parked first. A request whose window finds no free page ends there,
                        * as at max_tokens. */
} torch_engine_options;
/* ABI 4: an image of a prompt. Its (width / 32) x (height / 32) tokens are ids[start ..], each the model's image
 * token (<|image_pad|>, 248056), row by row of the 32-pixel grid; the engine gives them the encoder's rows and the
 * model's 2-D positions. A later request with the same image at the same place reuses the state saved after it. */
typedef struct torch_engine_image {
    const uint8_t* rgb; /* height rows of width pixels, 3 bytes (R, G, B) each, read during torch_engine_generate */
    int32_t width;      /* pixels, a multiple of 32 */
    int32_t height;     /* pixels, a multiple of 32 */
    int32_t start;      /* the index in ids of its first token */
} torch_engine_image;

/* ABI 8: before a constrained request draws each generated token, fills allowed[0 .. words) with the tokens it may be,
 * one bit each (token t: bit t % 32 of allowed[t / 32]; words = (the model's vocabulary + 31) / 32), and returns 0;
 * nonzero stops the request there (finish STOP). The other tokens' logits become -infinity, so the argmax and the
 * sampler pick an allowed token. Set at least one bit. unmasked is the token the request would draw there without the
 * mask: the argmax, or for a sampled request the draw over every logit with the random number the masked draw uses. */
typedef int (*torch_engine_on_allowed)(void* user, uint32_t* allowed, int32_t words, int32_t unmasked);

/* ABI 10: a token and its log-probability: the natural log of its probability under the model, the F32 log-softmax of
 * the raw logits over the vocabulary's used ids, before temperature, penalties, top_k, top_p, min_p and a constrained
 * request's mask. */
typedef struct torch_engine_logprob {
    int32_t token;
    float logprob;
} torch_engine_logprob;
#define TORCH_ENGINE_MAX_TOP_LOGPROBS 20

/* ABI 10: the entries of n tokens, those at index, index + 1, ... of the request's sequence (ids, then the generated
 * tokens): for each, the token and its log-probability, then the top_logprobs most likely tokens and theirs (the most
 * likely first, the lower id at ties). The prompt's tokens from logprobs_from come in one call, before the first
 * generated token's; each generated token's come just before on_tokens gets it. */
typedef void (*torch_engine_on_logprobs)(void* user, int32_t index, const torch_engine_logprob* entries, int32_t n);

typedef struct torch_engine_params {
    uint32_t struct_size; /* sizeof(torch_engine_params) */
    int32_t max_tokens;   /* tokens to generate, at least 1 */
    int32_t speculative;  /* nonzero enables the draft, and long copied passages for callers that pass the ABI 3
                           * size (TORCH_ENGINE_SPECULATIVE_BUFFERED is the same as 1); an older size checks short
                           * ones. */
    int32_t sample;       /* zero: greedy (the argmax); nonzero: sampled with the fields below */
    float temperature;    /* 0 is greedy; penalties still apply */
    int32_t top_k;        /* 0: off */
    float top_p;          /* 1: off */
    float min_p;          /* 0: off */
    float repetition_penalty, presence_penalty, frequency_penalty; /* over this request's generated tokens */
    int32_t has_seed;                                              /* zero: a random seed, returned in stats.seed */
    uint64_t seed;
    const int32_t* stop_ids; /* generation stops after any of these (kept in the output) */
    int32_t n_stop_ids;
    const int32_t* checkpoints; /* ABI 3: additional prompt positions in (0, stable], in any order */
    int32_t n_checkpoints;
    const uint8_t* checkpoint_kinds;  /* 1 for a shared system/tools block, 2 for a turn */
    const torch_engine_image* images; /* ABI 4: the prompt's images in prompt order, inside its stable part */
    int32_t n_images;
    torch_engine_on_allowed allowed; /* ABI 8: called with the user pointer of torch_engine_generate (NULL: every
                                      * token allowed). Such a request generates one token at a time: speculative has
                                      * no effect. */
    int32_t continues; /* ABI 9: nonzero when ids are a slot's last request (its prompt and the tokens it generated)
                        * followed by more tokens, such as the start of a call the caller writes after the model's
                        * reasoning: the request takes that slot and reads only the tokens after the ones the slot has
                        * read, instead of reading its generated tokens in again. The tokens it generates are the same
                        * either way. When no free slot holds that sequence any more (another request took it), the
                        * request reads its prompt as it would without the flag. */
    torch_engine_on_logprobs on_logprobs; /* ABI 10: reports the tokens' log-probabilities, called with the user
                                           * pointer of torch_engine_generate (NULL: none). The tokens are the same
                                           * either way. */
    int32_t top_logprobs;  /* 0 to TORCH_ENGINE_MAX_TOP_LOGPROBS: the most likely tokens reported with each token */
    int32_t logprobs_from; /* the index in ids of the first prompt token reported, after the stable length, such as
                            * the tokens a caller writes into the model's answer (the next turn's prompt then holds
                            * them); 0 or n_ids: the generated tokens only. */
    /* ABI 11: values[j] (finite) added to the raw logit of token ids[j] (distinct, below the vocabulary's used size)
     * before each generated token is chosen: before temperature, penalties, sampling filters and `allowed`.
     * Log-probabilities stay the raw logits'. Such a request generates one token at a time: speculative has no effect.
     * 0: none. */
    const int32_t* logit_bias_ids;
    const float* logit_bias_values;
    int32_t n_logit_bias;
} torch_engine_params;

typedef struct torch_engine_stats {
    uint32_t struct_size; /* sizeof(torch_engine_stats) */
    int32_t prompt_tokens;
    int32_t cached_tokens; /* prompt tokens restored from a saved prefix */
    int32_t generated_tokens;
    int32_t finish;           /* torch_engine_finish */
    uint64_t seed;            /* the seed a sampled request used */
    double prompt_seconds;    /* the prompt's chunks and windows: the time to the first token */
    double decode_seconds;    /* the generated tokens' windows */
    double tokens_per_window; /* speculative: generated tokens per verify window */
    int32_t resident_experts, total_experts;
    uint64_t expert_hits, expert_misses; /* routed experts found resident or read from the SSD, over the handle */
    int32_t restored_tier;               /* ABI 3: 0 none, 1 active rows, 2 memory, 3 disk */
    double restore_seconds;
    uint64_t parked_bytes; /* saved positional rows before this request overwrote them */
    int32_t checkpoints_memory, checkpoints_disk;
} torch_engine_stats;

/* New tokens of the running request; returning nonzero stops it after them (finish STOP). */
typedef int (*torch_engine_on_tokens)(void* user, const int32_t* tokens, int32_t n);
/* After each prefill chunk and each window: positions fed so far and the prompt's length; nonzero cancels. */
typedef int (*torch_engine_on_progress)(void* user, int32_t fed, int32_t prompt_tokens);

TORCH_ENGINE_API uint32_t torch_engine_abi_version(void);

/* Loads the model (tens of seconds). On failure returns a status, *engine stays NULL and error (when error_size > 0)
 * holds the reason. */
TORCH_ENGINE_API torch_engine_status torch_engine_open(const torch_engine_options* options, torch_engine** engine,
                                                       char* error, size_t error_size);

/* Runs one request: ids[0 .. n_ids) is the whole prompt (the conversation so far), stable (0 to n_ids; 0: n_ids) the
 * length a later turn's prompt will share (the template rendered without the generation prompt). Writes the
 * generated tokens through on_tokens (may be NULL) and the request's numbers to *stats (may be NULL). It takes a free
 * slot: the one whose last prompt this one continues furthest, else the one least recently used; BUSY when there is
 * none. With slots of different contexts (slot_contexts), the free slots that hold the prompt and max_tokens come
 * first, then those that hold the prompt (max_tokens is then cut to the slot's room), the smaller first at equal
 * reach; when only a busy slot holds the prompt, the call waits for it; INVALID when no slot does. With paged KV
 * (kv_tokens), the prompt's pages are taken first, from idle slots when too few are free; the call waits while busy
 * slots hold them, and INVALID when the pool is smaller than the prompt. */
TORCH_ENGINE_API torch_engine_status torch_engine_generate(torch_engine* engine, const int32_t* ids, int32_t n_ids,
                                                           int32_t stable, const torch_engine_params* params,
                                                           torch_engine_on_tokens on_tokens,
                                                           torch_engine_on_progress on_progress, void* user,
                                                           torch_engine_stats* stats);

/* From any thread: the running requests stop before their next window or chunk (a speculative request once its drafts
 * for the next window are made, before that window's pass) and return TORCH_ENGINE_CANCELLED. Without a running
 * request it does nothing. */
TORCH_ENGINE_API void torch_engine_cancel(torch_engine* engine);

/* Starts new, empty sequences in every slot and drops every saved prefix: the checkpoints in memory and on disk
 * (their files close and disappear) and the previous turns'. The next request feeds its whole prompt. Returns BUSY
 * while a request runs on this handle. */
TORCH_ENGINE_API torch_engine_status torch_engine_reset(torch_engine* engine);

/* ABI 3: the same as torch_engine_reset(), under a name that says what it drops. */
TORCH_ENGINE_API torch_engine_status torch_engine_forget(torch_engine* engine);

/* The calling thread's last failure on this handle, or "". Valid until the thread's next call on it. */
TORCH_ENGINE_API const char* torch_engine_error(const torch_engine* engine);

/* The numbers of the calling thread's last request. */
TORCH_ENGINE_API torch_engine_status torch_engine_last_stats(const torch_engine* engine, torch_engine_stats* stats);

TORCH_ENGINE_API void torch_engine_close(torch_engine* engine);

#ifdef __cplusplus
}
#endif

#endif /* TORCH_ENGINE_H */

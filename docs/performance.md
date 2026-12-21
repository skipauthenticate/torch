# Performance model

Decode on the Orin is limited by memory bandwidth: each generated token needs a fixed set of weights plus the
experts it routes to, and the GPU can stream about 180 GB/s. This page turns that into numbers, so every kernel and
every milestone has a target we can check.

Sizes on this page are in GB (10^9 bytes) so they divide by GB/s; file sizes elsewhere are in GiB. **[file]**,
**[M2]**, **[M3]**, **[M4]** and **[est]** mean what they mean in [architecture.md](architecture.md).

## Bytes per token

From the GSQ-RCO IQ3_S file (per decoded token, before speculation):

| What is read | Bytes | Notes |
| --- | ---: | --- |
| Attention and indexer, DeltaNet, shared experts, PLE layer | ~2.3 GB | every token; 1.46 + 0.44 + 0.14 + 0.06 GiB [file] |
| Hyper-connection mixers and router (BF16) | ~1.4 GB | every token; 1.30 GiB [file] |
| Output head (Q6_K) | ~0.5 GB | every token; 0.49 GiB [file] |
| **Fixed per pass** | **~4.2 GB** | read once per verify window, however many tokens it holds |
| Routed experts, 10 of 512 per layer | ~1.0 GB per token | 2.0-2.3 MB each [file]; grows with the window, minus overlap |
| Indexer scoring (pooled keys, F16) | 0.8 MB per 1,024 tokens of context, per window | 25 MB at 32K, 0.2 GB at 262K [est] |
| Selected K/V (2,048 cells, 12 layers, F16) | ~50 MB per token | flat with context [est] |
| PLE rows and token embedding | 1.4 KB + 1.4 KB per token | SSD latency, not bandwidth |

**Autoregressive ceiling**: ~5.2 GB a token at 180 GB/s is ~35 tok/s at short context, ~30 tok/s at 262K.

## What speculation buys

A verify window of T tokens reads the fixed 4.2 GB once, plus the union of the experts its tokens route to. With A
tokens accepted per window on average:

| Scenario | T | A accepted | GB per window | Ideal tok/s at 180 GB/s |
| --- | ---: | ---: | ---: | ---: |
| Autoregressive | 1 | 1.0 | 5.2 | 35 |
| MTP chain on code review (today's acceptance) | 4 | 2.7 | ~7.5 | ~65 |
| MTP chain, longer accepted run | 8 | 4.5 | ~10.5 | ~77 |
| Copy mode on repetitive text | 8 | 8.0 | ~9 | ~160 |

Each extra column is assumed to add ~0.76 GB of new experts (about 7.6 of a token's 10 experts per layer are new to the
window [est]). M4 measures the overlap on our workloads. Real kernels reach 80-90% of streaming bandwidth at best, and
the window also pays for drafting and bookkeeping, so the realistic targets are lower than the ideal column.

## Memory budget

The owner's board has about 47 GiB available to the engine (other software runs on it). Reservations at full
262,144-token capacity [est]:

| Item | Size | Note |
| --- | ---: | --- |
| Non-expert weights, including `token_embd` | 4.2 GiB | always resident |
| Draft layer (IQ4_XS experts, Q8_0 rest) | ~1.3 GiB | 2.5 GiB if all Q8_0 [est] |
| KV cache, 12 attention layers, F16 | 6.0 GiB | 24 MiB per 1,024 tokens; allocated up front for `--context` (M6) |
| Draft-layer KV, F16 | 32 MiB | a ring of the last 16,384 positions (M6) |
| Indexer pooled keys, F16, 12 layers | 0.19 GiB | 64 B per token per layer |
| DeltaNet state x2, conv history, operand log | 0.25 GiB | 113 MB per state copy |
| CUDA graph segments, 16 window shapes | ~0.5 GiB | ~30 MiB per window shape [est] |
| Miss staging (2 layers in flight x 160 experts x 2.3 MB) | 0.75 GiB | mapped pinned memory |
| PLE row cache | 0.25 GiB | |
| Activations, prefill chunk workspace, logits | 0.5-1.0 GiB | chunk-size dependent; prefill never materializes every token's logits |
| CUDA context, allocator slack | 0.5 GiB | |
| **Non-expert total at 262K** | **~15.8 GiB** | |
| **Experts resident at 262K** | **~31 GiB: 67%, ~16,400 of 24,576** | |
| **Experts resident at a 4,096-token context** | **~38 GiB: 82%, ~20,000** | the KV, indexer and draft-KV reservations are 0.1 GiB |

MemAvailable on the development board was 24-29 GiB on 2026-11-03 with other software running [M2]; the engine reads
it at start and prints its own version of this table.

## Prefill

Prefill is compute-bound on this board, not SSD-bound as first estimated: a 4,096-token chunk reads its ~4,950
non-resident experts (~10 GB) in the background while ~13.7 s of GPU work runs (architecture decision 11; M8 below). The
race's review prompt 1 (4,096 tokens, `--context 262144`, `calib-g-spec.txt`, one chunk), GPU seconds per stage from
CUDA events (`TORCH_PREFILL_STAGES=1`), on the Orin, before and after the tuning round of 2026-11-13. Its three kept
commits measured, one run each: cfc67c8 20.3 s (GEMM tree nodes padded against bank conflicts), 51c7338 18.7 s (BF16
passes staged as one sequence, so the 10240 x 320 mixer up projection leaves the one-column kernel; BF16 5.02 s),
af4641e 17.8 s (two 256-thread int8 GEMM blocks an SM; experts 5.36 to 4.57 s). The experts stage varies by about 0.1 s
between runs (the read-ahead).

| Stage | 2026-11-12, ac29367 | 2026-11-13, af82794 (final) |
| --- | ---: | ---: |
| Dense int8 products | 4.38 | 3.54 |
| BF16 x F32 products | 6.58 | 5.04 |
| Routed experts | 6.91 | 4.48 |
| Attention and the indexer | 1.24 | 1.24 |
| DeltaNet | 0.91 | 0.91 |
| Everything else | 1.11 | 1.11 |
| **GPU total** | **21.13** | **16.32** |
| **Prompt, wall clock** | **22.6 s (181 tok/s)**, twice | **17.7 s (231 tok/s)**, twice |

Before prefill the race prompts took 76-82 s in windows of 8 (147.7 s for review prompt 1 with the draft layer's
pass). The goal was 1,000 prompt tok/s at 4,096; after the int8 kernels were measured it was reset in writing to ~350.
The measured 231 misses it.

Memory: the chunk's activations are 1.55 GiB at 4,096 columns, the read-ahead pools 0.34 GiB and the
session snapshot 0.11 GiB, each its own budget line. Long prompts run at about the same rate: 131,001 tokens took
854.7 s (153 tok/s) and 262,040 took 1,763.6 s (149 tok/s) on 2026-11-11, before the BF16 tuning (the needles below).

## v0.5.0 against v0.4.0

A Jetson AGX Orin 64 GB ran v0.4.0 and the v0.5.0 code at `90136a0` on 2026-11-19 and 2026-11-20. Each process used the
shipped placement and draft vocabulary for its model file. The context limit was 262,144 tokens. Both servers set a 9
GiB free-memory floor. The v0.5.0 build reserved zero extra bytes for shared prompts.

The first pair ran v0.4.0 first. Each server received one warm-up request and nine timed requests. Each timed request
read 4,096 uncached input tokens and generated 256 output tokens. The table gives the median of three requests per
workload.

| Model file | Workload | v0.4.0 input/s | v0.5.0 input/s | v0.4.0 output/s | v0.5.0 output/s |
| --- | --- | ---: | ---: | ---: | ---: |
| IQ3_S | Code review | 288.13 | 303.97 | 36.86 | 36.94 |
| IQ3_S | Prose | 271.05 | 284.55 | 32.99 | 33.16 |
| IQ3_S | Repetition | 272.13 | 284.82 | 50.90 | 70.17 |
| UD-IQ3_XXS | Code review | 288.06 | 350.37 | 35.12 | 36.62 |
| UD-IQ3_XXS | Prose | 271.32 | 323.47 | 33.52 | 33.87 |
| UD-IQ3_XXS | Repetition | 272.64 | 324.62 | 47.56 | 69.54 |

The second pair ran v0.5.0 first. Across the two orders, 9,216 output token IDs matched and 36 complete answers
matched. Single-token generation reproduced every standard answer on both files. The detailed measurements include the
decoded text hashes, each request, the allocated experts, server startup, time to first output and the longest output
intervals. They also cover streaming clients, multiple turns, independent prompts, and a run with exactly 14,000
resident experts on each side.

The multi-turn runs matched 28 of 28 answers. On the first 10,000-token conversation, time to first output on IQ3_S
changed from 38.52 to 36.68 seconds. On UD-IQ3_XXS it changed from 38.37 to 32.21 seconds.

Six new prompts tested the fixed engine on inputs outside the original benchmark. The two builds matched on 1,536 output
token IDs. Prompt processing was faster on 6 of six requests. IQ3_S generation on the new prose request changed from
36.01 to 35.88 tokens/s.

Across all eight comparisons per file, 142 of 142 paired requests returned identical answers. The builds agreed at
29,352 of 29,352 output token positions. These totals include repeated prompts and compare fast mode with fast mode.

- **IQ3_S.** The board passed 13 unit tests and 13 GPU result tests. The large-operation test measured 36 of 61
  operations below 153 GB/s. The small-operation test measured 476 launches and 1.911 ms per token. The mean divergence
  from the reference was 0.00143. The limit was 0.00328. Both builds returned the same five highest token scores at all
  298 measured positions.
- **UD-IQ3_XXS.** The board passed 13 unit tests and 13 GPU result tests. The large-operation test measured 18 of 33
  operations below 153 GB/s. The small-operation test measured 529 launches and 1.567 ms per token. The mean divergence
  from the reference was 0.00249. The limit was 0.00596. Both builds returned the same five highest token scores at all
  298 measured positions.

A separate 4,096-token code review test read 17.7 GB from storage on IQ3_S and 18.3 GB on UD-IQ3_XXS. The selected
expert weights outside memory accounted for 14.6 GB and 15.1 GB. At these placements, reading those weights in 2.048
seconds would require 7.13 and 7.35 GB/s. The best measured rates for random 2 MiB reads were 5.88 and 5.81 GB/s on the
two model files. The detailed results give storage traffic for prose and repetition at the same memory floor.

A lossless compression test sampled 432 blocks of expert weights from each model file. It saved 0.97% on IQ3_S and 0.77%
on UD-IQ3_XXS, before block metadata.

A separate test compared 73,728 decoded expert rows per file across three layers. Every sampled row was distinct within
its projection.

On UD-IQ3_XXS repetition, the median longest pause between output groups increased from 125.61 to 162.83 ms in the first
order and from 126.82 to 146.26 ms in the second. Both model files also kept fewer resident experts in both standard
runs. On streamed IQ3_S code review, generation measured 36.39 tokens/s on v0.4.0 and 35.93 tokens/s on v0.5.0.
The median longest gap at the client measured 133.11 ms and 174.00 ms. The release stays in draft because of the
bandwidth and timing results. All three workloads also missed the long-term goals of 200 generated tokens/s and 2,000
uncached input tokens/s. [Per-request measurements, exact output comparisons, and GPU
timings](../bench/results/2026-11-19-90136a0-qualification.json)

With 14,000 resident experts in both builds, the median longest pause on IQ3_S code review increased from 150.41 to
183.32 ms. On UD-IQ3_XXS repetition it increased from 179.05 to 209.24 ms. The per-window measurements give the time
spent submitting GPU work and waiting for it to finish.

A trial skipped attention index work when the prompt selected every earlier block. It matched v0.5.0 on 18 of 18
answers. Prompt processing was faster in 6 of six workload measurements. Generation slowed in 4 of six.

Another test gave the verifier the next 255 correct tokens from each of three reference answers. It used 14,000 resident
experts and tested three group sizes. Code review reached 89.73 verified tokens/s on IQ3_S and 91.07 on UD-IQ3_XXS. The
highest rates across all three answers were 139.67 and 170.23 verified tokens/s. Timing covered verification alone.

With 14,000 resident experts, the server tested 16, 24 and 32 workers for storage reads in both orders. The comparison
used 16 workers as the reference. With 24 workers, 2 of six requests met two conditions in both orders. Generation was
at least as fast and the longest pause at the client was at least as short. With 32 workers, 2 of six requests met both
conditions.

A streamed trial limited draft length during the first 64 output tokens. It matched 18 of 18 answers. Generation rate
and longest client pause both matched or improved on v0.4.0 in 3 of six workload medians.

The IQ3_S lower bounds in the v0.5.0 README are 33.2 generated tokens/s and 358 input tokens/s with fast prefill. The
earlier release listed 33.7 and 359 tokens/s for these two values. The paired runs on this page compare both builds
during the same test session. [v0.4.0
measurements](https://github.com/skipauthenticate/torch/blob/v0.4.0/README.md#speed)

The optional fast prompt test used nine additional uncached requests per file. The following rates give the median for
code review, prose, and repetition, in that order. IQ3_S measured 391.00, 358.12, 360.74 tokens/s. UD-IQ3_XXS measured
365.01, 338.16, 337.29 tokens/s.

## Fresh prompt and generation tests

On 2026-11-19, a Jetson AGX Orin 64 GB ran v0.4.0 and a trial build at `c4abe94`. The trial server reserved 2 GiB for
shared prompts and could check 256 copied positions together. Both servers had a 262,144-token context and a 9 GiB
free-memory floor. Each process ran one warm-up and then nine requests with the supplied placement and draft vocabulary.
Every timed request read 4,096 uncached input tokens and produced 256 output tokens. Prompt processing (PP) and
generation rates are tokens per second. Each row gives the median of three requests.

| Model file | Workload | v0.4.0 PP | Trial PP | v0.4.0 generation | Trial generation |
| --- | --- | ---: | ---: | ---: | ---: |
| IQ3_S | Code review | 285.28 | 299.96 | 36.18 | 33.84 |
| IQ3_S | Prose | 268.66 | 281.41 | 32.50 | 32.19 |
| IQ3_S | Repetition | 269.45 | 282.20 | 49.43 | 99.07 |
| UD-IQ3_XXS | Code review | 286.86 | 289.70 | 33.53 | 32.88 |
| UD-IQ3_XXS | Prose | 270.46 | 271.59 | 31.39 | 31.91 |
| UD-IQ3_XXS | Repetition | 270.60 | 272.16 | 46.78 | 103.69 |

All 4,608 output token IDs and answers matched v0.4.0 and single-token greedy generation. Code review generation slowed
on both model files. A separate test kept long checks enabled and set the extra cache to zero. IQ3_S repetition rose
from 49.15 to 105.56 tokens/s. Its median longest pause between output groups rose from 0.138 to 2.129 seconds. v0.5.0
uses short checks and no extra cache memory by default.

Both files passed 13 unit tests and 13 GPU output tests. Each model reference test checked 160 positions. Mean
divergence was 0.00143 on IQ3_S against a limit of 0.00328. On UD-IQ3_XXS it was 0.00249 against 0.00596. The 153 GB/s
kernel bandwidth goal, which v0.4.0 also misses, was missed for 35 of 61 large operations on IQ3_S and 18 of 33 on
UD-IQ3_XXS. The small-operation tests passed for both files.

The eight-token attention check at position 1,800 counts 4.29 MB. Its two dense products use about 355 million 32-bit
floating-point operations. Meeting the bandwidth limit with this calculation would require 12.65 trillion operations per
second. A device test measured 5.10 trillion. A separate memory read test measured 180 GB/s. At the long-term goal of
2,000 uncached input tokens/s, a 4,096-token prompt must finish in 2.048 seconds. The results file includes the times
for each part of a real prompt.
[Per-request rates, output hashes, and GPU checks](../bench/results/2026-11-19-c4abe94-verification.json)

## Saved prompts

On 2026-11-19, a Jetson AGX Orin 64 GB ran two conversations on IQ3_S with the same system message and tools. A title
request used a different system message between turns. Each server ran seven requests at each prefix length. The client
timed the first visible output. The times include the work to save or restore a prefix.

| Shared tokens | Request | Release first output | Cache first output | Tokens restored |
| ---: | --- | ---: | ---: | ---: |
| 2,073 | First conversation | 8.83 s | 10.47 s | 0 |
| 2,073 | New conversation | 8.73 s | 2.28 s | 2,073 |
| 2,073 | Return after a title | 8.77 s | 1.40 s | 2,183 |
| 2,073 | Third turn | 8.82 s | 1.41 s | 2,211 |
| 10,000 | First conversation | 38.34 s | 39.91 s | 0 |
| 10,000 | New conversation | 38.35 s | 2.07 s | 10,000 |
| 10,000 | Return after a title | 38.40 s | 1.33 s | 10,110 |
| 10,000 | Third turn | 38.50 s | 1.38 s | 10,138 |

The 2 GiB cache restored the complete previous turn on all six returns. All 14 requests matched their own fresh release
process. The 1 GiB trial kept the shared 10,000 tokens and sometimes discarded the rest of the turn. The 1.25 and 1.5
GiB trials also lost the last turn in the longer series. The first conversation took longer because the engine split its
prompt at the system boundary. Disk storage requires an explicit directory.

In a separate test, each server ran nine fresh requests. The release held 17,548 experts in memory. The cache build held
16,508. Both processes kept a 9 GiB free-memory floor. The following times and rates are medians of three requests per
workload. All 2,304 generated token IDs matched the release and greedy decoding.

| Workload | Release tokens/s | Cache tokens/s | Release prompt | Cache prompt | Release total | Cache total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Code review | 36.94 | 36.50 | 14.158 s | 14.241 s | 21.100 s | 21.266 s |
| Prose | 33.50 | 32.70 | 15.023 s | 15.127 s | 22.703 s | 22.971 s |
| Repetition | 51.08 | 50.22 | 14.991 s | 15.099 s | 20.081 s | 20.219 s |

At five prefix lengths from 300 to 70,000 tokens, all three cache sources matched five full output score vectors from a
fresh release run in both prompt modes. The model reference checks passed for both supported files. Both the release and
the cache build missed the kernel bandwidth requirements. The benchmark file includes the per-request times, responses,
token hashes, expert counts, cache-size comparisons and bandwidth results.
[Benchmark results](../bench/results/2026-11-19-9dc2360-prefix-cache.json)

## Qwen4-35B-A3B

Bytes read per decoded token before speculation, from the files' tensor tables [file] (the dense matrices and the
output head once, 8 routed experts per layer; the indexer, the token embedding and the n-gram rows left out):

| File | Weights | Dense | Routed experts | Per token |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.8-Flash-Next IQ3_S, for comparison | 51.0 GiB | 4.14 GB | 0.98 GB | 5.12 GB |
| UD-Q8_K_XL (BF16 attention, DeltaNet, shared experts and mixer up rows; Q8_0 experts) | 37.7 GiB | 4.01 GB | 1.07 GB | 5.08 GB |
| UD-Q6_K_XL (Q8_0 dense; Q6_K experts) | 28.3 GiB | 2.53 GB | 0.83 GB | 3.36 GB |
| UD-Q4_K_XL, not run | 23.0 GiB | 2.41 GB | 0.67 GB | 3.08 GB |
| GSQ-RCO IQ3_XXS (IQ1_M to IQ3_S experts; K-quant attention and DeltaNet, a Q6_K head) | 14.5 GiB | 1.89 GB | 0.38 GB | 2.27 GB |

All 10,240 experts of either file stay resident, so nothing is read from the SSD but the n-gram rows. Measured on the
Orin on 2026-12-04 with Torch 0.6.0 and `bench/run_workloads.py` (the 1,455-1,529-token benchmark prompts, 256 greedy
tokens, medians of three; speculative: the file's own draft layer, `--spec 5 --spec-policy adaptive-stop`, a 40,960-row
draft head):

| File | Code review | Prose | Repetition | One token at a time |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.8-Flash-Next IQ3_S | 39.6 | 43.6 | 64.0 | 25.3 |
| Qwen4 UD-Q8_K_XL | 40.7 | 39.8 | 70.7 | 28.0 |
| Qwen4 UD-Q6_K_XL | 50.7 | 51.8 | 92.4 | 37.3 |

A 4,096-token prompt in prefill chunks of 4,096 (`torch run --prefill 4096 --context 8192`, three runs each, all
within 0.1 s; Torch 0.7.0 with 0.6.0 in parentheses, and UD-Q8_K_XL with 0.6.0 only: its file was not on the board
for 0.7.0):

| File | Default | `--fast-prefill` |
| --- | ---: | ---: |
| Qwen3.8-Flash-Next IQ3_S | 13.3 s (13.4 s) | 10.4 s (10.5 s) |
| Qwen4 UD-Q8_K_XL | (13.8 s) | (7.5 s) |
| Qwen4 UD-Q6_K_XL | 5.3 s (6.8 s) | 5.1 s (6.7 s) |

UD-Q8_K_XL's dense matrices are BF16, which the default prefill multiplies with F32 activations on the CUDA cores;
`--fast-prefill` takes them to the tensor cores. UD-Q6_K_XL's are Q8_0, which the default already multiplies on the
int8 tensor cores, so the flag changes little there.

The release figures for UD-Q6_K_XL use the nine 4,096-token server prompts of the release benchmark rendered with
Qwen4's template (4,107 tokens each: it adds a system line for thinking off), in one `torch run` process with a
262,144-token context and F16 KV. Torch 0.7.0: decode 53.9 tok/s on code review, 53.8 on prose and 115.9 on
repetition (medians; 51.4 to 116.0 over the nine requests), 38.3 tok/s one token at a time. Every request generated
the same ids with speculation on and off, and the same ids as 0.6.0. The prompt, read with the draft layer as the
server reads it (in a separate session the same day, one generated token): 5.6 s on code review and 5.8 s on prose
and repetition by default, 5.5 and 5.6 s with `--fast-prefill` (medians of three; 733 and 747 tokens/s at best).
Without the draft layer it takes 0.2-0.3 s less.

Torch 0.8.4 on the same prompts (2026-12-07, the release build): decode 54.2 tok/s on code review, 54.0 on prose and
120.0 on repetition (medians; 52.25 to 120.42 over the nine requests; a second run gave 53.97, 53.65 and 120.93),
38.5 tok/s one token at a time. Every request generated the same ids as 0.7.0, with speculation on and off. The prompt
takes 5.6 s on code review, 5.7 s on prose and 5.7 to 5.8 s on repetition by default, 5.4 and 5.5 s with
`--fast-prefill` (medians of three, two runs each; 733 and 761 tokens/s at best). `torch run` checks at most 5 copied
tokens a window with these options. The server checks 7, and since 0.8.3 up to 256 at once
([long copied passages](#long-copied-passages-for-every-request)), which these figures leave out.

Torch 0.8.5 on the same prompts (2026-12-07, the release build with the draft file it installs, Qwen's updated
layer): decode 62.6 tok/s on code review, 61.3 on prose and 123.9 on repetition (medians; 55.44 to 124.41 over the
nine requests; a second run gave 62.47, 61.25 and 124.01), 38.4 tok/s one token at a time. Every request generated
the same ids as 0.8.4, with speculation on and off. The prompt takes as long as with 0.8.4: 5.6 s on code review and
5.7 s on prose and repetition by default, 5.4 and 5.5 s with `--fast-prefill` (733 and 761 tokens/s at best). The
runs for the release, with a build from before it, gave 62.4, 61.4 and 123.5
([the updated draft layer](#qwens-updated-draft-layer-and-the-window-policy-085)).

Torch 0.6.0 on the same prompts: decode 51.5, 51.3 and 109.4 tok/s (48.3 to 109.5 over the nine requests), 36.4 tok/s
one token at a time; the prompt in 7.0 s on code review and 8.0 s on prose and repetition, 6.8 and 7.8 s with
`--fast-prefill` (587 and 604 tokens/s at best). Of the 1.4 to 2.2 s that 0.7.0 saves on a prompt, 1.0 s is each
mixer's 4 inject rows running in one launch per chunk instead of one per 8 columns. On prose and repetition another
0.9 s is the n-gram rows: the read pool's buffer search made their reads take 1.2 s instead of 0.3 s, and the second
layer waited for them. The rest is the short-row kernel taking the experts' Q6_K down projections, and the mixers'
down and inject rows sharing one quantized input.

### The GSQ-RCO IQ3_XXS file

ISTA DASLab's file ([model-files.md](model-files.md#the-gsq-rco-iq3_xxs-file)) against UD-Q6_K_XL with the README's
command (the nine prompts of `bench/speed/`, two runs, each file with its own shipped 40,960-row vocabulary), one
build, one session on the Orin on 2026-12-18. Medians in tok/s, tokens per window in parentheses; the `--fast-prefill`
column from the same prompts with one generated token:

| File, draft layer | Code review | Prose | Repetition | Prompt | Prompt, `--fast-prefill` |
| --- | ---: | ---: | ---: | ---: | ---: |
| UD-Q6_K_XL, `mtp-Qwen4-35B-A3B-Q8_0.gguf` | 73.4 (2.97) | 69.7 (2.38) | 395.7 (42.5) | 1,078 | 1,105 |
| GSQ-RCO IQ3_XXS, `mtp-Qwen4-35B-A3B-Q8_0.gguf` | 78.4 (2.74) | 70.7 (2.22) | 225.6 (15.9) | 812 | 842 |
| GSQ-RCO IQ3_XXS, its own `blk.40` (Q4_K) | 77.2 (2.70) | 71.2 (2.24) | 224.1 (15.9) | 786 | 815 |

Both draft layers gave the same tokens; the installer passes the Q8_0 file. On review-1 (`TORCH_DECODE_STAGES=1`):

- **Decoding** gains less than the bytes would give (2.27 GB a token against 3.36): one token at a time, a window
  takes 21.8 ms of GPU time against 24.3. The dense matrices take 6.7 ms against 9.2; the routed and shared experts
  5.5 ms against 6.4 for 0.38 GB against 0.83, since decoding the IQ grids costs more than reading the bytes.
- **The output head** is Q6_K, which the bounded search for the highest score did not take in 0.8.18 (it reads 286
  MB of the Q8_0 head's 540): every window read all 417 MB. 2.55 ms a window against 1.68 one token at a time, 3.0 ms
  of a 31.6 ms speculative window against 1.8 of 37.0. The search now takes Q6_K heads
  ([Find the highest score with fewer weight reads](#find-the-highest-score-with-fewer-weight-reads)): on review-1
  the head takes 1.68 ms a token instead of 2.54, and 2.42 ms instead of 3.98 in windows of six columns.
- **Prompts** take 5.1 s against 3.8 s: the prompt kernels of the IQ formats and the K-quants are slower than those of
  Q8_0 and Q6_K. Per stage (`TORCH_PREFILL_STAGES=1`, review-1, 2026-12-19): the dense matrices take 1,727 ms against
  1,067, the experts 1,592 against 1,145 and the BF16 matrices 271 against 166; attention, DeltaNet and the rest take
  the same. The file's K-quant and IQ4_XS rows of 2,048 and 4,096 values now take the wide prompt kernel, with Q4_K's
  and Q5_K's scale products made as the rows are decoded (one session on 2026-12-20, the same tokens): the dense
  matrices take 1,363 ms instead of 1,728 and the prompt 4.50 s instead of 4.88, and the README command's prompts run
  at 877 tok/s instead of 814 (911 instead of 843 with `--fast-prefill`). Qwen3.8 IQ3_S's Q4_K and Q5_K rows of 2,560
  and 6,144 values gain the same formula: on a 4,096-token prompt its dense matrices take 2,273 ms instead of 2,448.
  The routed experts' IQ formats also take the prompt kernels of Q6_K experts: the down rows of 512 values the one
  in which every lane holds one unit of a row, gate, up and SwiGLU one launch. One layer's experts over 4,096
  columns (synthetic weights, 8 routes a column) take 25.4 ms instead of 36.7 in IQ3_S, 27.0 instead of 37.1 in
  IQ3_XXS, 28.5 instead of 39.5 in IQ2_S, 28.5 instead of 39.2 in IQ2_XS, 25.3 instead of 36.7 in IQ2_XXS and 28.0
  instead of 46.6 in IQ1_M (Q6_K: 27.6). On review-1 (one session on 2026-12-20, the same tokens) the experts take
  1,080 ms instead of 1,594 and the prompt 3.98 s instead of 4.51; the README command's prompts run at 989 tok/s
  instead of 876 (1,032 instead of 911 with `--fast-prefill`; the release gates of 0.9.0 and 0.8.20).
- **Repetition**: on repetition-3 both files copy 42.5 tokens a window, and this file's window takes 117.6 ms against
  107.0. On repetition-1 and -2 its answers leave the copied passage (15.9 and 4.0 tokens a window).
- **Fused expert launches**: the experts now run in `moe_gate_up` and `moe_down` as Q6_K's do
  ([architecture](architecture.md#3-experts-grouped-across-the-window)). On review-1 against 0.8.18 (one session on
  2026-12-19, the same tokens), the experts' stages (gate and up, down, the shared expert and the combine) take 4.35
  ms a window instead of 5.46 one token at a time, 6.23 instead of 7.95 at two columns, 9.66 instead of 12.42 at four
  and 16.82 instead of 21.15 at eight: about 87 GB/s against 69, where Q6_K's read 130. A speculative run decodes
  76.2 tok/s against 66.5, and the README command 89.6 tok/s on code review, 80.8 on prose and 238.7 on repetition
  (0.8.18's release gate: 79.6, 72.7 and 227.5).

### Images

The vision encoder alone (`torch vision MMPROJ IMAGE.ppm --repeat N`, Torch 0.8.0 on the Orin on 2026-12-05; a photo
resized by `tools/prepare_image.py`):

| Image | Tokens | Patches | Encoding |
| --- | ---: | ---: | ---: |
| 576 x 416 | 234 | 936 | 137 ms |
| 640 x 480 | 300 | 1,200 | 176 ms |
| 1,152 x 864 | 972 | 3,888 | 660 ms |
| 1,664 x 1,248 | 2,028 | 8,112 | 1,856 ms |
| 2,336 x 1,760 | 4,015 | 16,060 | 5,469 ms |

At 972 tokens the 27 blocks take 191 ms in attention, 124 ms in the qkv products, 166 ms in the MLP's up and 116 ms in
its down products, and 46 ms in the output product and norms; the products run at 6 to 9 TFLOPS on the tensor cores.
Attention grows with the square of the patches: at 4,015 tokens it is 3.5 s of the 5.5. `--vision-max-tokens`
(default 1,024) keeps an image at or below the third row.

A chat request with a 640 x 488 JPEG (300 image tokens, 339 in all, thinking off) through `torch_server` with the
draft layer and a 262,144-token context: 0.98 s to the first token, decoding, resizing and encoding the image
included, then 52.5 tok/s. A next turn that sends the image again restores the 326 tokens of the first turn's prompt
and takes 0.25 s to its first token. `torch run` on the 576 x 416 photo (266 tokens) prefills in 0.7 s, the encoding
included.

Text runs as before, with or without the encoder loaded: on a 4,107-token prompt (262,144-token context, 24 generated
tokens) the logits equal Torch 0.7.0's byte for byte, and the nine release prompts generate the same ids, speculative
and one token at a time, at the same speed. Without `--vision` the rotary kernels are the same code as 0.7.0's (a
template parameter picks the M-RoPE ones). The release race on 2026-12-05, against two runs of 0.7.0 (the release's
of 2026-12-04, and one the same night):

| UD-Q6_K_XL, tok/s | 0.7.0 | 0.7.0, same night | 0.8.0 |
| --- | ---: | ---: | ---: |
| Code review | 53.9 | 53.4 | 53.9 |
| Prose | 53.8 | 53.7 | 53.7 |
| Repetition | 115.9 | 115.7 | 115.6 |
| One token at a time, mean of nine | 38.32 | 38.37 | 38.31 |

The prompts' times are equal to the tenth of a second (5.3 to 5.8 s). The two 0.7.0 runs differ by as much as either
differs from 0.8.0; run one after the other, one prompt one token at a time, 0.7.0 gave 38.07, 38.10 and
38.04 tok/s on review-1 and 0.8.0 38.10, 38.11 and 38.08.

Qwen3.8-Flash-Next IQ3_S is unchanged too: the kernel harness's decode kernels take 36.54 and 36.61 ms per token with
0.7.0 and 36.55 and 36.62 with 0.8.0 (each of the 38 kernels within 0.7.0's own spread between two runs), and
one token at a time after the review-1 prompt, with 12,000 experts resident in both, 0.7.0 decodes 18.30, 18.19 and
18.54 tok/s and 0.8.0 18.44, 18.47 and 18.47, with the prompt in 14.0 to 14.1 s.

### Agent clients

Agent clients sample (the model's recommended temperature 1.0, top_k 20, top_p 0.95), send 30 or more tools and think
at a high effort. Through `torch_server` on 2026-12-05, a 20,131-token prompt with DeepSeek Harness's 31 tools and 900
generated tokens (the server's own decode rate; seed 7, so every build generates the same tokens):

| UD-Q6_K_XL, tok/s (tokens per window) | Write a module | Explain a document |
| --- | ---: | ---: |
| Sampled, the request agents send | 49.8 (1.71) | 49.9 (1.73) |
| Greedy | 54.6 (1.84) | 57.8 (1.98) |
| One token at a time | 38.0 | 38.1 |

A window of the last token and its drafts costs about 26 ms with no drafts and 34 ms with them: the dense matrices
are read once a window, every column adds its 8 routed experts (about 3.6 ms) and every draft a draft-layer step.
A sampled draft is accepted when it equals the request's own draw, which happens less often than a greedy draft
equals the argmax: 1.71 tokens a window against 1.84.

Until 0.8.1 a sampled request never checked copied passages. From 0.8.1 it does: an answer that copies a file (a
400-token answer repeating a Python file with a function renamed, thinking off) decodes at 106 and 115 tok/s sampled
(6.2 and 7.0 tokens a window, two seeds), where 0.8.0 decoded 61 and 59 tok/s (2.6 and 2.5), and at 113 tok/s greedy
(0.8.0: 111). On text that copies nothing the speed is the same: 49.7 and 50.2 tok/s on the two prompts above, and on
a 400-token answer writing code 57.4 and 56.2 tok/s (0.8.0: 57.3 and 58.2). The same seed gives the same tokens with
speculation on and off for every one of these requests.

DeepSeek Harness (`dsh --profile headless`, thinking at its highest effort, the default sampling) on three coding
tasks in a copy of the server's Python package (rename a helper across a file, write a rate limiter with its tests,
add type hints to a module): 44,325 generated tokens at 52.3 tok/s with 0.8.0, and 48,072 at 55.6 tok/s with sampled
copies (54.1, 57.1 and 54.7 tok/s per task against 52.1, 52.7 and 51.9). The steps that write a file gain the most:
67.9 and 75.9 tok/s, against 55.2 and 55.0. The rate is each request's generated tokens over the time from its first
streamed token to its last, from the client's session log.

#### Long copied passages for every request

Until 0.8.2 only a buffered greedy request that set `torch.long_copy` checked more than seven copied tokens at once,
and a wrong token cost the whole check. From 0.8.3 every request does, once a passage has given 48 tokens in short
checks:
one prefill chunk of 64 positions, then 128, then 256, and a chunk that meets an edit keeps the tokens before it.
Through `torch_server` on 2026-12-06, streamed, the server's own decode rate, seed 7. Every request's token ids
equal 0.8.2's, and the two checked against one token at a time equal those:

| UD-Q6_K_XL, tok/s (tokens per window) | 0.8.2 | 0.8.3 |
| --- | ---: | ---: |
| Rewrite a 2,300-token Python file with a function renamed, sampled | 117.6 (7.0) | 258.9 (40.6) |
| The same through a `write_file` tool call, sampled | 113.8 (6.7) | 237.8 (29.8) |
| The same, greedy | 119.5 (7.0) | 270.9 (39.9) |
| Add type hints to a 1,100-token file (an edit every few lines), sampled | 105.2 (5.7) | 104.6 (6.2) |
| Write new code, 500 tokens, sampled | 56.2 (2.0) | 56.2 (2.0) |
| Think about a file at high effort, 700 tokens, sampled | 45.8 (1.7) | 45.7 (1.7) |

The rewrite takes 12.6 s instead of 23.5 s, its 3.5 s of prompt included. A checked chunk of 64 positions takes about
0.30 s, one of 128 0.44 s and one of 256 0.63 s (0.68 s when it meets an edit), against 68 ms for a window of 8: 213,
290 and 400 tokens a second against 118. In the rewrite, 12 chunks gave 2,068 of the 2,354 tokens and two of them met
an edit, after 223 and 245 tokens. In the type hints, three chunks ran and two met an edit early (46 of 128 tokens,
28 of 64): each of those cost about 0.1 s more than short checks, which is why the gate doubles after them.
The routed experts take 0.30 s of a 256-position chunk (2,048 routes a layer over its 256 experts; a 4,096-token prompt
chunk spends 0.09 s per 256 tokens there): the next thing to speed up for these chunks and for prompt chunks of this
size.

Tried and dropped: drafts drawn from the draft layer's own distribution with the request's random numbers (an exact
proposal, and the target's own draw whenever the two distributions are equal: 2,000 of 2,000 seeds in a test, against
780 for the argmax). On real text it accepted fewer drafts than the argmax (1.63 tokens a window against 1.72 on the
module), as the draft layer is less confident than the model it drafts for, and halving its temperature only matched
the argmax.

#### Routed experts in chunks of 64 to 256 tokens (0.8.4)

0.8.4 takes 16 to 20% off the routed experts of such a chunk, with the same bits. A chunk sends each token to 8 of a
layer's 256 experts, so most experts get few of its tokens: 59% of a 256-token chunk's buckets hold 8 columns or
fewer (78% at 128 tokens, 85% at 64), and the kernels ran every bucket's last pass at its full 32 columns. The gate,
up and down kernels now skip the 8-column tiles past a bucket's last column (about 10 of the 16 points at 256
tokens). The down projection also fetches an item's rows as one run and has the next item's first rows cross beside
the products of the one before: an item's raw rows are 28% of its time, nothing of them is cached, and a warp's
copies of rows queue, so the cost follows the copies a warp issues and not the bytes. The 4,107-token review prompt
in chunks, GPU time by stage (`TORCH_PREFILL_STAGES=1`), both builds in one batch on 2026-12-07:

| Chunk, ms | Experts, 0.8.3 | 0.8.4 | | Whole prompt, 0.8.3 | 0.8.4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64 tokens (65 chunks) | 13,471 | 10,763 | -20.1% | 19,531 | 16,826 |
| 128 (33) | 8,321 | 6,749 | -18.9% | 13,256 | 11,686 |
| 256 (17) | 5,169 | 4,330 | -16.2% | 9,441 | 8,606 |

A 256-token chunk takes 506 ms instead of 555 (255 of them in the experts instead of 304) and a 64-token chunk 259
instead of 300. The dense stage keeps its time, and a chunk of 4,096 tokens gains 6% in the experts (1,499 to
1,413 ms for the prompt, measured on 0.8.2, whose kernels 0.8.3 kept). The six requests above again, both builds in
one batch, token ids equal:

| UD-Q6_K_XL, tok/s (tokens per window) | 0.8.3 | 0.8.4 |
| --- | ---: | ---: |
| Rewrite a 2,300-token Python file with a function renamed, sampled | 259.3 (40.6) | 276.7 (40.6) |
| The same through a `write_file` tool call, sampled | 237.6 (29.8) | 254.3 (29.8) |
| The same, greedy | 271.5 (39.9) | 289.9 (39.9) |
| Add type hints to a 1,100-token file (an edit every few lines), sampled | 105.3 (6.2) | 106.8 (6.2) |
| Write new code, 500 tokens, sampled | 56.2 (2.0) | 56.2 (2.0) |
| Think about a file at high effort, 700 tokens, sampled | 45.9 (1.7) | 45.9 (1.7) |

The rewrite takes 11.9 s instead of 12.5 s, its prompt included. Tried and dropped, each measured: a warp that only
fetches (a 9th or 17th warp caps the kernel at 96 registers and the products spill), fetch lanes inside each warp
(experts 5,869 ms against 4,721: a warp's `cp.async` groups complete in order, so a wait forces all its older
copies), row copies spread between the products' lanes (down 2,044 ms against 1,541), fetching ahead for gate and up
(at most 2.5% at 256 tokens, nothing at 64 and 128) and one 256-thread block an SM (1.5 times slower).

#### Qwen's updated draft layer and the window policy (0.8.5)

Qwen released an updated multi-token-prediction layer on 2026-12-07 ([model files](model-files.md#qwen4-35b-a3b)).
Its later drafts are accepted far more often, and the window policy of 0.8.4 left most of that unused. On code review
it almost never verified a third draft, which the updated layer gets accepted 65 to 87% of the time after two accepted
ones. Two causes:

- Each width's cost followed its own moving average, starting from seeds measured on the Qwen3.8 file (50 ms plus 16
  a draft, against about 27 plus 6 to 8 here), and a width the policy rarely chose kept its seed.
- One acceptance rate per probability bucket mixed first drafts with later ones.

Capping the drafts at 3 showed the gap (code review 59.8 tok/s sampled, against 55.4 with the cap of 5) but cost
repetition 17% (102.2 against 122.4), where all five drafts are accepted; a policy that stops drafting once a draft
would not be verified (`adaptive-tight`) did worse (46.3). 0.8.5 prices a window from a cost line fitted to every
recent window and learns acceptance per depth (the first draft, the second, the third and later), a deeper depth
starting from the shallower one's rate.

The race prompts, 256 tokens each after a warmup, `--spec 5 --spec-policy adaptive-stop` and the shipped draft
vocabulary: 0.8.4 as installed (shard 1's earlier layer) against 0.8.5 (the updated layer's file), one process each,
on 2026-12-07. Medians of three, tok/s (tokens per window); sampled is the model's defaults (temperature 1.0, top-k
20, top-p 0.95) with seed 7. Token ids equal 0.8.4's on all 20 requests:

| UD-Q6_K_XL | Code review | Prose | Repetition |
| --- | ---: | ---: | ---: |
| Sampled, 0.8.4 | 53.5 (1.77) | 51.2 (1.98) | 118.5 (5.69) |
| Sampled, 0.8.5 | 59.8 (2.71) | 53.8 (2.20) | 122.2 (5.93) |
| Greedy, 0.8.4 | 54.1 (1.78) | 54.1 (1.78) | 120.1 (5.69) |
| Greedy, 0.8.5 | 62.4 (2.91) | 61.4 (2.41) | 123.5 (5.93) |

The updated layer alone, with 0.8.4's policy, gave 56.9, 51.5 and 122.2 sampled and 60.6, 55.4 and 124.0 greedy. A
sampled window drafts more now (3.7 ms of drafting on average against 1.9) and verifies more (3.35 drafts against
2.48, the repetition prompts included).

#### Faster prompts and decoding (0.8.6)

0.8.6 takes less time in the prompt's Q8_0 matrices, routed experts and attention, and in decoding's experts, mixers
and draft layer. Every output stays bitwise what it was: the logits of the 4,107-token code review prompt and 16
generated tokens are byte-identical to 0.8.5's, and the parity tests check each new path against the one it replaces.

Prompts:

- The Q8_0 matrices of rows of 2,048, 4,096 and 8,192 values (the attention and DeltaNet projections, the shared
  expert and the mixers' down projections) take items of 64 rows (32 at 8,192) whose decoded weights stay in shared
  memory for a whole column range, so the activations are read once per 64 rows instead of once per 16, and each warp
  runs its outputs' whole canonical tree in registers instead of a tree through shared memory: 8,192 x 2,048 at 4,096
  columns 11.2 -> 19.9 TOPS, the mixers' 256 x 8,192 down projections 3.20 -> 1.27 ms a call. Narrow matrices (the 32
  rows of beta and alpha) keep the earlier kernel, which is faster there.
- The routed experts' gate, up and SwiGLU run as one launch per pass; the scales' sign is kept with `prmt`'s
  sign-replicate selector, each thread owns a fixed set of decode tasks, and the raw rows are staged 240 bytes apart so
  a warp's 8 rows fall in distinct banks (one layer at 4,096 tokens: 22.9 -> 18.4 ms).
- Attention over the indexer's cells has a kernel for prefill batches with 8 query heads a KV head: one block takes a
  column of a KV head, keeps every chunk's weights in shared memory and merges the chunks itself, so the merge pass
  and its 36 MB of scratch a batch are gone. The indexer scores a batch in one launch and selects with 256 threads a
  column; batches are an eighth of the chunk (512 at 4,096). One layer of a 4,096-token chunk: 75.2 -> 46.7 ms.

Decoding:

- A window's routed experts and shared expert take two launches a layer: gate and up (routed Q6_K or Q8_0 and the
  shared Q8_0 rows) and down with the shared down and the combine, each tile decoded once for every column that routed
  it. The expert gate builds its tables without a serial pass over the routes.
- The hyper-connection mixers' norm loads its weights with its inputs and writes the quantized input itself (no
  quantize launch), and their Q8_0 down projection takes every column in one pass.
- The draft layer uses the trunk's fused mixer and expert launches, runs q, k and v in one launch and the router with
  the shared gate in another, and its head rows are re-laid at load into a layout of three aligned loads a unit.

GPU time by stage for the 4,107-token review prompt in one chunk of 4,096, warm (`TORCH_PREFILL_STAGES=1`, three
reads of the prompt in one process, the draft layer loaded as the server loads it), 2026-12-08:

| ms a prompt | Dense | Experts | Attention | DeltaNet | BF16 | Other | Total | Wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.8.5 | 1,623 | 1,408 | 755 | 426 | 272 | 838 | 5,322 | 5.6 s |
| 0.8.6 | 990 | 1,182 | 469 | 423 | 272 | 832 | 4,168 | 4.4 s |

A one-token window (stage events on, 128 windows of review-1): 27.94 -> 26.00 ms, the experts 8.74 -> 7.14 ms and the
mixers 3.98 -> 3.57.

The release race (the nine 4,107-token prompts in one `torch run` process, 256 greedy tokens each,
`--spec 5 --spec-policy adaptive-stop`, the draft file the installer downloads), 0.8.5 against the 0.8.6 release
build on 2026-12-08, medians of three, tok/s. Every request generated the same ids as 0.8.5, with speculation on and
off:

| UD-Q6_K_XL | Code review | Prose | Repetition | One token at a time |
| --- | ---: | ---: | ---: | ---: |
| 0.8.5 | 62.6 | 61.3 | 123.9 | 38.4 |
| 0.8.6 | 69.8 | 65.8 | 143.2 | 41.1 |

A second run gave 69.7, 65.9 and 142.7. The prompt takes 4.4 s on code review and 4.5 s on prose and repetition by
default, 4.2 and 4.3 s with `--fast-prefill` (933 and 978 tokens/s at best; 0.8.5: 5.6, 5.7, 5.4 and 5.5 s).

Through the server, the requests of [long copied passages](#long-copied-passages-for-every-request), both versions
with the draft file the installer downloads (tok/s, tokens per window in parentheses; ids equal 0.8.5's on every
request):

| UD-Q6_K_XL | 0.8.5 | 0.8.6 |
| --- | ---: | ---: |
| Rewrite a 2,300-token Python file with a function renamed, sampled | 227.0 (28.4) | 239.8 (28.4) |
| The same through a `write_file` tool call, sampled | 215.6 (26.2) | 225.6 (26.2) |
| The same, greedy | 236.3 (28.4) | 250.5 (28.4) |
| Add type hints to a 1,100-token file, sampled | 116.5 (8.1) | 130.1 (8.1) |
| Write new code, 500 tokens, sampled | 77.1 (4.5) | 86.6 (4.5) |
| Think about a file at high effort, 700 tokens, sampled | 47.4 (2.3) | 51.8 (2.3) |

With the earlier draft layer (0.8.4, shard 1's) the sampled rewrite kept 40.6 tokens a window and ran at 277.0 tok/s;
with Qwen's updated layer it keeps 28.4.

#### Long copied passages start sooner (0.8.7)

With Qwen's updated draft layer (0.8.5) the sampled rewrite kept 28.4 tokens a window where shard 1's layer kept 40.6.
The same wide checks ran, but later in the passage: a passage that reached the prompt's end-of-turn token was not
copied at all (218 tokens in 27 short windows), a draft window started the count of windows that continue a passage
again, and a check that began a few tokens before the file's first change lost and doubled the gate. From 0.8.7 a
passage is cut before its first stop id instead of skipped, the windows whose tokens continue it count whether they
drafted or copied, and the gate starts at 24 copied tokens instead of 48 (it still doubles after a check that loses).
Only which windows run changes: every request generates the same tokens.

| UD-Q6_K_XL | 0.8.6 | 0.8.7 |
| --- | ---: | ---: |
| Rewrite a 2,300-token Python file with a function renamed, sampled | 239.4 (28.4) | 303.5 (65.4) |
| The same through a `write_file` tool call, sampled | 225.5 (26.2) | 282.3 (54.3) |
| The same, greedy | 249.7 (28.4) | 320.0 (65.4) |
| Add type hints to a 1,100-token file, sampled | 130.1 (8.1) | 148.1 (15.3) |
| Write new code, 500 tokens, sampled | 87.0 (4.5) | 87.4 (4.5) |
| Think about a file at high effort, 700 tokens, sampled | 52.4 (2.3) | 52.9 (2.3) |

Tokens per second through the server (tokens per window), both builds in one stop of the board. The race prompts
generate the same tokens at the same speed: code review 70.1, prose 66.6 and repetition 142.9 tok/s (0.8.6: 69.8,
65.8 and 143.2).

#### Where a sampled window's time goes (0.8.2)

A sampled window on the prose prompt (seed 7, the server's settings) takes 34.0 ms: 32.1 verifying and accepting, 2.0
drafting. The adaptive policy verifies one draft (69% accepted) and is right to: always two drafts gave 47.3 tok/s and
three 42.9, against its 49.5, since every further column reads its own 8 routed experts (about 4.5 ms) and a draft step
(1.8 ms). The kernel harness (`torch_bench_kernels MODEL --columns T`) puts the kernels of a 2-column window at 28.4 ms:

| T = 2 | ms a window | % of the 180 GB/s ceiling |
| --- | ---: | ---: |
| Routed gate and up, Q6_K | 6.22 | 76 |
| DeltaNet q, k, v, z, beta and alpha (one launch) | 5.19 | 87 |
| Routed down, Q6_K | 3.38 | 70 |
| Output head | 3.08 | 98 |
| The rest (37 kinds of launch) | 10.5 | |

Until 0.8.2 the harness read Qwen3.8's tensor names and timed none of Qwen4's merged matrices (`attn_qkv_gate`,
`ssm_beta_alpha`, `hc_*_down_inject`): 1 GB of the 3.36 GB a token reads.

0.8.2 changes, every output bitwise as before (`gemv_test` with Qwen4's shapes; 24,000 draws of the sampler against
0.8.1's):

| Change | Before | After |
| --- | ---: | ---: |
| The sampler at top_k <= 64 (an agent's top_k 20 and top_p 0.95), a 2-column window | 1,168 us | 492 us |
| Routed down, Q6_K, all of a window's columns a pass (at most 4), T = 3 / 4 / 8 | 125 / 154 / 282 us | 114 / 143 / 245 us |
| Routed gate and up, Q6_K, two rows a lane group from 4 columns, T = 3 / 4 | 203 / 255 us | 191 / 235 us |
| Qwen4's merged mixer down projections in one pass up to 4 columns, T = 3 | 25.6 us | 18.6 us |

A sampled request on the 20,131-token prompt with 31 tools (seed 7, so the same tokens): 51.5 tok/s writing the module
and 51.6 explaining (0.8.1: 49.7 and 50.2). 400-token answers, two seeds: prose 53.8 and 50.1 (51.3 and 48.2), new code
58.4 and 57.9 (57.4 and 56.2), a copied file 109 and 119 (106 and 115). DeepSeek Harness on the three coding tasks:
57,838 tokens at 59.7 tok/s (57.8, 61.0 and 59.0 per task; one run each, which varies by about 5%).

Tried and dropped, all exact: decoding a Q6_K half block (four units) a lane, which loads a third of the words but needs
shuffles to keep the sums' order, and read the activations four units apart (gate and up 26% slower at T = 3; the down
rows 1-2% faster); three and four rows a lane group (gate and up 303 and 219 us at T = 3: register spills), and two at
T = 2 (173 against 155 us).

### Prompt processing in the Qwen4 draft layer

Multi-token prediction (MTP) uses a draft layer to propose tokens for the full model to check.
During prompt processing, the draft layer already knows the next token. It only needs to store
attention keys and values. For eight adjacent positions, it can write all eight rows in one operation.
It uses the original separate writes if a group crosses the end of the circular buffer.

For Qwen4 with the Q8_0 draft layer, each position has four input vectors of 2,048 values.
One matrix multiplication now processes all 32 vectors together. It uses the space for prediction
scores while that space is free. The calculation keeps the order of the sums for each vector.

On 2026-12-13, I compared this change with af35b60 on a 64 GB Jetson AGX Orin.
I used Qwen4-35B-A3B UD-Q6_K_XL with its Q8_0 draft file. Each process ran one warm-up
and the nine standard 4,107-token prompts. Each answer used 256 greedy tokens.
The settings were --context 262144, --prefill 4096, --draft-variants stream:40960,
--spec 5 and --spec-policy adaptive-stop. I reversed the run order for the second comparison.

The table gives median tokens per second for 18 prompts and six answers per type.

| Measurement | Before | After | Change |
|---|---:|---:|---:|
| Prompt processing | 962.71 | 979.16 | +1.71% |
| Code review | 69.625 | 69.565 | -0.09% |
| Prose | 66.365 | 66.045 | -0.48% |
| Repeated text | 143.20 | 143.10 | -0.07% |

All 18 prompts took less time. Total prompt time fell from 75.94 to 74.71 seconds.
The generation medians fell slightly. Total generation time changed from 56.12 to 56.11 seconds.
These runs did not establish a generation speed improvement.

All 4,608 output token IDs matched. In a separate test on three prompts, I compared the raw
32-bit scores for 32 positions per prompt with single-token generation. All 95,354,880 bytes matched.

### Skip drafts past the output limit

When a request has room for one more token, the full model can predict it directly.
Each additional position can use one draft. The prompt predicts the first output token.
For a two-token answer, the draft layer only needs to update its attention keys and values.

On the same Jetson, I compared this change with 6d28cf2 at the settings above. I took the first
129 tokens of each of the nine prompts and requested two output tokens. I excluded one warm-up.
Each request finished sooner and produced the same tokens.

| Median time for two tokens | Before | After |
|---|---:|---:|
| Generation, including the initial drafts | 30.28 ms | 24.42 ms |
| Prompt and generation together | 378.40 ms | 370.32 ms |

The combined time counts the initial drafts once. The generation rate rose from 66.06 to
81.91 tokens per second for these short answers. For the 256-token answers, the changes
were small. Review went from 69.40 to 69.90 tokens per second, prose from 65.99 to 66.39
and repeated text from 142.95 to 142.46. All 2,304 output tokens matched the release.

The test `batch_test budget MODEL CONTEXT DRAFT VOCAB PROMPT.tokens` checks the output
limit with fixed and adaptive draft counts. It compares each answer with direct generation.
It tests both greedy selection and sampling with a fixed seed.

### Expert calculations and the prompt mixer on Qwen4

The Q6_K expert weights use 210 bytes for each 256 values. The Q8_0 shared expert uses
34 bytes for each 32 values. For the 2,048 inputs, 512 outputs and eight routes of Qwen4,
the first expert calculation can use fixed row sizes of 1,680 and 2,176 bytes.
The other dimensions and formats still use the general calculation.

During prompt processing, the mixer combines four streams of 2,048 values.
It can now store the quantized results directly in the column order for the matrix products.
The scale still rounds to half precision before conversion to a 32-bit float. The test in
`hc_test` compares the residuals, scales, integer values, sums and padding with the two-step
calculation at 64, 257 and 4,096 positions.

I tested this change on the Jetson with the nine full prompts and the same settings as above.
The comparison used 431a5b2 as its starting point. All 2,304 output tokens matched 0.8.14.
The Jetson also passed `hc_test`, `norm_test`, `gemv_test` and `gemm_test`.

| Median tokens per second | Before | After |
|---|---:|---:|
| Fresh prompts | 975.71 | 985.73 |
| Code review | 69.96 | 70.19 |
| Prose | 66.57 | 66.51 |
| Repeated text | 143.18 | 145.20 |

Eight of nine prompts finished faster. Total generation time fell by 0.24 seconds.
The small drop in the prose median needs further measurements.

### Check a copied reply in one final pass

A greedy reply can continue a passage from the prompt. After at least 24 copied tokens in a row,
Torch checks whether the reply has matched that passage from its first token. If the whole
continuation fits, Torch can verify the remaining positions together. The full model predicts
every token. At a difference, Torch keeps the matching prefix and the corrected token.

The command-line test now uses the server's long copy checks for quiet greedy runs with
adaptive speculation and exact prefill. The original command-line limit was five copied tokens
at `--spec 5`. This difference explains most of the gain for repeated text. A future edit in a
copied passage can still waste work. The measurements below do not predict the speed of edits.

I compared all 248,320 raw scores at each of the 2,304 output positions against direct generation.
All 2,288,517,120 bytes matched. This included three final checks of 219 positions each.
I excluded score recording from the timing runs.

These are median tokens per second over two runs of nine prompts per build.
Both builds used the same timer and the settings in the draft layer comparison above.

| Measurement | 0.8.14 code | Combined changes | Change |
|---|---:|---:|---:|
| Prompt processing | 962.714 | 984.645 | +2.28% |
| Code review | 69.625 | 70.385 | +1.09% |
| Prose | 66.365 | 66.570 | +0.31% |
| Repeated text | 143.200 | 380.560 | +165.75% |

All 4,608 output token IDs matched. The time for nine requests averaged 66.03 seconds
before the changes and 61.59 seconds after them. Small differences, especially on prose,
can result from run-to-run variation.

### Prepare the Qwen4 draft cache from the prompt workspace

When the main model finishes a group of 4,096 prompt tokens, its workspace still contains the input
embeddings and hidden states. The draft layer can use the embedding of token t + 1 directly with the
hidden state at t. The large pass computes 4,032 key and value rows. It uses existing temporary storage.
The last 64 positions still use groups of up to eight. Torch uses the small groups for image chunks,
multiple slots, unsupported draft weights and chunks that need the workspace for expert weights.

I ran two comparisons in opposite orders on the same Jetson with the settings above. The large pass
reduced prompt time on all 18 requests. I then repeated the large pass on the second build. The table
gives median rates in tokens per second. The first comparison used a prototype. The second and third
runs used the new implementation.

| Run | Fresh prompt | Review | Prose | Repeated text |
|---|---:|---:|---:|---:|
| First comparison, large pass | 1,017.35 | 69.76 | 66.02 | 380.33 |
| First comparison, small groups | 985.79 | 70.02 | 63.18 | 381.89 |
| Second comparison, small groups | 985.79 | 69.33 | 66.65 | 380.33 |
| Second comparison, large pass | 1,019.27 | 70.77 | 64.67 | 380.27 |
| Repeat, large pass | 1,017.34 | 69.72 | 66.67 | 381.41 |

The large pass saved about 1.2 seconds of prompt time per nine requests. Generation varied in both
directions. All 6,912 generated tokens from the large passes matched the installed release. A separate
test compared 25,165,824 bytes of key and value rows from three prompts with the original calculation.
All bytes matched. The draft cache test in `batch_test` also compares both normalization methods
against processing one position at a time.

### Overlap two ordered sums in the recurrent calculation

For each input position, DeltaNet first uses a key to read the state. It then updates the state
and uses a query to compute the output. The next key is available when the model checks a group
of tokens. Each updated state value can contribute to two sums in the same loop.

- The current output uses the updated value and the current query.
- The next position reads that same value with its own key.

Each sum visits the 128 elements in the original order. The GPU keeps three sets of keys and
queries in shared memory. This lets the threads publish the next position while the preceding
iteration can still read two sets. The final position discards the extra sum.

This change applies to groups of at least two positions with 16 key heads and 32 value heads.
Single positions and calls that also return gate values use the existing calculation. The code
also keeps the existing calculation when a device pointer specifies the group size.

On the Jetson AGX Orin I compared the output bytes and the final state bytes for 12 group sizes.
All bytes matched. For the isolated calculation, I took the median of nine trials for each size.

| Positions | Before, microseconds | After, microseconds | Speed gain |
|---|---:|---:|---:|
| 2 | 29.32 | 22.58 | 29.8% |
| 8 | 46.94 | 41.21 | 13.9% |
| 219 | 560.04 | 461.98 | 21.2% |
| 4,096 | 9,780.58 | 8,194.41 | 19.4% |

I ran two full comparisons with the same settings as the preceding table. I reversed the test
order for the second comparison. The rates below are medians in tokens per second.

| Version | Fresh prompt | Review | Prose | Repeated text |
|---|---:|---:|---:|---:|
| Before (774e2af) | 1,018.79 | 69.94 | 66.56 | 381.42 |
| With overlapping sums | 1,031.13 | 70.33 | 66.76 | 383.42 |

All 18 prompts took less time. Generation took less time on 14 of 18 requests. The two runs
together saved 0.90 seconds of prompt time and 0.12 seconds of generation time. Small differences
in generation speed can result from timing variation. A third run of the new code gave 1,028.32,
70.13, 66.77 and 384.85 tokens per second respectively.

All 6,912 generated token numbers from the three runs matched the installed 0.8.14 program. A
separate test compared the checksum of all 2,288,517,120 bytes of prediction scores with direct
generation. The checksums matched. The 384 tokens in a separate sampling run also matched the
installed version (temperature 1, top-p 0.95, top-k 20, seed 7).

### Small groups of Qwen4 experts

Qwen4 assigns eight experts to each token. An expert is a part of the model that processes selected tokens.
A short prompt or the last part of a long prompt can give each expert only a few tokens.

For these small groups, each block of threads reads 16 rows of Q6_K weights. Each group of 32 threads
decodes the values it needs. It multiplies them by eight inputs at a time. Each output keeps the original
order of floating-point operations. The first and last partial lines use two-byte reads so that a matrix
can start at any two-byte offset in a 16-byte line.

The code uses the number of experts in the current pass only when the processor already has that count.
For the gate and up matrices, the limit is 2,048 assignments and an average of 20 assignments per expert.
For the down matrix, the limit is 512 and an average of eight. Larger groups keep the existing calculation.

I tested the change on a Jetson AGX Orin with Qwen4-35B-A3B UD-Q6_K_XL. I used the same draft
settings as the preceding test. Each request had a fresh prompt of 4,107 tokens and 256 output
tokens. The prompt ran in two groups of 4,096 and 11 tokens. The last group used the new code.
During generation, only the long checks of proposed copies used the new code.

I repeated each of nine requests with the same proposal decisions in both versions. The first
request of each pair supplied the times for the draft policy in the second request. I alternated
which version ran first. I measured each request with its own timer. The table gives medians
in tokens per second.

| Calculation | Fresh prompt | Review | Prose | Repeated text |
|---|---:|---:|---:|---:|
| Previous | 1,030.99 | 70.06 | 66.69 | 386.74 |
| Small groups | 1,035.89 | 70.08 | 66.90 | 392.09 |

Each version used 582 checks. The new version saved 164 milliseconds across all nine prompts.
All the prompts took less time. Generation saved 40 milliseconds in total. Two prose replies took
longer. Small changes in review and prose speeds can result from timing variation.

In two ordinary comparisons, I reversed the run order. All 18 prompts finished faster. Together
they saved 342 milliseconds. Generation saved 60 milliseconds, with 10 of 18 replies faster.
The median generation speeds changed by −0.26% for review, −0.04% for prose and +0.55% for
repeated text. The number of proposals and checks varied between runs.

I ran the new code three times with the ordinary draft policy. All 6,912 output tokens matched
Torch 0.8.14. A separate check gave the same checksum for 2,288,517,120 bytes of prediction
scores as direct generation. The Jetson passed the matrix tests, including tests with expert
matrices at all eight two-byte offsets in a 16-byte line.
All 384 output tokens in a sampling test also matched the release (temperature 1, top-p 0.95,
top-k 20 and seed 7).

### Expert outputs for one to eight tokens on Qwen4

The down projection converts each expert's result back to 2,048 values. The Qwen4 calculation
uses 512 inputs for each of eight selected experts and one shared expert. Its eight versions
use the exact number of tokens in the group. This lets the compiler calculate the distances
between rows and between the results for each token. The order of the products and sums
stays the same.

I tested this calculation on the Jetson AGX Orin. I used the expert selections from eight
layers and requests. Each entry below uses the sum of median times from the eight cases.
I compared the output bytes for each case with separate calculations of the expert results
and the weighted sum.

| Tokens in the group | Speed gain for the down projection | Smallest gain in the eight cases |
|---|---:|---:|
| 1 | 1.9% | 1.5% |
| 2 | 1.7% | 1.3% |
| 3 | 2.2% | 1.4% |
| 4 | 2.4% | 1.6% |
| 5 | 2.7% | 1.8% |
| 6 | 3.6% | 2.2% |
| 7 | 4.2% | 2.4% |
| 8 | 5.4% | 3.2% |

The outputs matched in all 64 cases. The matrix tests also passed when all tokens selected
the same eight experts and each token could assign each expert a different rank.

I compared the new calculation with revision `492f88f` on a Jetson AGX Orin. I used
Qwen4-35B-A3B UD-Q6_K_XL, a context of 262,144 tokens and exact prompt calculations in
groups of 4,096. The Q8_0 draft used 40,960 vocabulary rows and up to five proposals.
Each run used a warm-up, then three requests of each type. Each request had 4,107 fresh
input tokens and 256 output tokens. The rates are medians in tokens per second.

| Version | Fresh prompt | Review | Prose | Repeated text |
|---|---:|---:|---:|---:|
| Previous, two runs | 1,035.67 | 70.02 | 66.045 | 387.87 |
| New, three runs | 1,035.26 | 70.68 | 66.79 | 389.36 |

I ran one comparison in each order. Generation took less time in 17 of 18 requests. One
repeated reply took 21 milliseconds longer. Across the 18 requests, generation saved
about 414 milliseconds. Prompt processing took 43 milliseconds longer in total. This
change affects the short verification groups only. The prompt code stays the same.

Timing affects how many proposals the draft makes. I ran two more comparisons that
used the same proposal decisions within each pair. Generation took less time for 16
of 18 requests and saved about 109 milliseconds in total (0.22%). The time fell for
each of the three types of text in aggregate. These tests do not establish the speed
for every request.

All 6,912 tokens from the three ordinary runs matched Torch 0.8.14. All 384 sampled
tokens with seed 7 also matched. In a separate test, the SHA-256 checksum matched
the release calculation for 2,288,517,120 bytes of prediction scores across all
2,304 output positions. The timed tests did not write the scores.

### Qwen4 prompt attention and recurrent updates

I used the same nine requests and settings as in the expert output test above.
Each request started with an empty context. The first four rates are medians
in tokens per second. For the last rate, I divided the total number of output
tokens by the total time for generation.

| Work | Torch 0.8.14 | Before both changes | Both changes |
|---|---:|---:|---:|
| Fresh prompt | 962.71 | 1,035.26 | 1,044.14 |
| Code review | 69.625 | 70.68 | 70.74 |
| Prose | 66.365 | 66.79 | 66.875 |
| Repeated text | 143.20 | 389.36 | 389.44 |
| All replies | 82.10 | 94.68 | 94.72 |

The three columns use two, three and two runs, respectively. The ordinary draft
checks use at most six positions. Neither change applies to those checks. The
changes can run when Torch checks a long passage from the prompt. The timing
of earlier checks can also change the decisions of the draft model.

#### Attention for the first 6,144 positions on Qwen4

Attention reads earlier positions to calculate each new token. For the first 2,048 positions,
all the complete groups of four positions fit in the index. Torch can use the position numbers
directly. After that point, it reads the selected groups from the index. Both calculations
use a fixed row width when 16 query heads share two pairs of key and value heads and the
cache occupies one continuous range of memory. Other layouts use the original calculation.

I measured both versions of the attention calculation on the Jetson AGX Orin for seven rounds
per case. I compared all output bytes. All 150 cases matched. Two cases with 24 tokens took
longer. The new code only runs for groups of at least 32 tokens that end within the first
6,144 positions. All 110 cases in this range were faster.

| Positions visible at the end of the group | Cases | Median speed gain | Smallest speed gain |
|---|---:|---:|---:|
| Up to 2,048 | 44 | 3.76% | 2.40% |
| 2,049 to 6,144 | 66 | 2.98% | 0.84% |


I compared the prompt times with and without this change twice. I ran the
previous version between the two tests. In total the 18 prompts took 313
milliseconds less. Generation took 19.5 milliseconds more. The next change
uses this version of attention.

#### Share the update and decay factors in each recurrent head

Each head uses 128 threads to update different columns of the same state matrix.
For a given token, all 128 threads use the same update and decay factors. Each thread
can compute both factors for one token. The threads store the factors for up to 128
tokens in shared memory. They finish using the previous group before writing a new group.

I tested this change on a Jetson AGX Orin with 16 key heads and 32 value heads.
The test compared every output and final state byte at 32 sizes from two to 4,096
positions. All matched. I kept the previous calculation below eight positions.
The shared calculation ran faster at all 26 sizes from eight positions up.
These speed gains apply to the recurrent step alone. Each comparison used the
median of nine measurements per version.

| Positions | Speed gain |
|---|---:|
| 8 | 1.5% |
| 11 | 1.6% |
| 128 | 6.0% |
| 129 | 5.7% |
| 219 | 6.8% |
| 4,096 | 7.5% |

For this step I also ran the previous version between the two tests. All 18
prompts and all 18 complete requests took less time. The prompts saved 358
milliseconds in total. The replies saved 407 milliseconds in total. Four replies
took longer.

#### Repeat the same draft decisions

I repeated the nine requests with the same 580 checks and 2,369 proposals in
each version. All nine prompts took less time with each change. The first change
saved 176 milliseconds on prompts. The second saved another 155 milliseconds.
Together they saved 67 milliseconds on generation. Most of the difference came
from one prose reply. Three individual replies took longer. The total time fell
for all nine requests. The measurements do not establish a speed gain for every input.

All 4,608 generated tokens in the two ordinary tests of both changes matched
Torch 0.8.14. The 384 sampled tokens with seed 7 also matched. In a separate
test, the SHA-256 checksum matched all 2,288,517,120 bytes of prediction scores
for 2,304 output positions.

### Update the 30 recurrent layers together on Qwen4

After checking proposed tokens, the model keeps the accepted part of the
group. Each recurrent layer already has the inputs for those positions.
A single launch can update the history of all 30 layers. If a proposal
failed, the same launch also rebuilds the state after the last accepted
token. It uses the same order of products, sums and rounding as the
original calculation. The model already has the output vectors, so the
update can omit the sums that produce those vectors.

This path applies to groups of one to eight accepted tokens in a 40-layer
model with full attention every fourth layer, 16 key heads, 32 value heads
and 128 values per head. The other layouts keep the previous path.

I used the same nine requests and settings as above on the Jetson AGX Orin.
I ran the previous version (510820a) once between two runs of this change.
Each request started with an empty context. Rates are in tokens per second.
The first four rows give medians. The last row divides the total number
of tokens by the total time to generate the replies.

| Work | Torch 0.8.14 | Before | After |
|---|---:|---:|---:|
| Fresh prompt | 962.71 | 1,042.33 | 1,043.96 |
| Code review | 69.625 | 70.76 | 70.845 |
| Prose | 66.365 | 66.93 | 67.41 |
| Repeated text | 143.20 | 389.76 | 389.805 |
| All replies | 82.10 | 94.88 | 95.21 |

The change applies during generation. The small difference in prompt
speed may be timing variation. The two runs saved 170 milliseconds in
generation compared with twice the time of the middle run. Eight of 18
individual replies took longer. The number of proposals can change when
the times change.

I repeated the tests twice with identical proposal decisions in each
pair. I reversed the order in the second pair. The first pair checked
2,379 proposals in 580 groups. The second checked 2,388 in 577 groups.
Generation saved 100 and 99 milliseconds respectively. Fifteen of 18
replies took less time. The combined rate rose from 94.47 to 94.85 tokens
per second, a gain of 0.41%. The gain can vary across inputs.

The table below gives the median time in microseconds for the update
alone. I used CUDA graphs to repeat the same sequence of operations on
the graphics processor. I measured each case 15 times with five repeats
per measurement.

| Tokens kept | History before | History after | State and history before | State and history after |
|---|---:|---:|---:|---:|
| 1 | 223.38 | 92.21 | 931.16 | 699.58 |
| 2 | 91.55 | 53.38 | 978.95 | 732.02 |
| 4 | 97.91 | 58.82 | 1,093.45 | 769.53 |
| 8 | 98.13 | 58.37 | 1,306.34 | 821.17 |

All eight sizes passed byte comparisons for both the history and the
state. The 4,608 output tokens in the two ordinary tests matched Torch
0.8.14. The separate score test matched the SHA-256 checksum for all
2,288,517,120 bytes of prediction scores at 2,304 output positions.
All 384 sampled tokens in a separate run with seed 7 also matched.

### Reuse equal inputs in a fresh Qwen4 prompt

The first layer can start with many copies of the same token.
Its mixer and four projections use the token number alone.
Torch calculates them once for each distinct token in a large text group.
It restores every position before the convolution uses earlier inputs.
It also restores the full input vectors for the draft model.

The second layer uses a table of per-layer embeddings (PLE).
The current token and its two predecessors determine which rows to read.
Equal triples always select the same rows, including across an end marker.
Torch can calculate one normalized key and one value for each distinct
triple. It restores the original order before it uses the query and gate.

Both methods require at least 1,024 input positions. Each uses the first
256 positions to check for repeats. The first method stops the search
above 192 distinct tokens. The second stops above 224 distinct triples.
Both use existing space in the prompt buffers. A method that needs more
than half the positions keeps the original calculation.

For a full group of 4,096 positions with many table reads, the reader
can give the graphics processor part of the input early. Torch starts
the key and value products while the reader finishes the other rows.
In that case Torch keeps one table input per position. The two parts
cover separate ranges. Neither method requires a previous request.

### Matrix reads for Qwen4

In a short check, a group of 32 threads handles two adjacent weight
rows. The two rows use the same group of input values. Each row retains
the original arithmetic order. Eight-bit matrices with 2,048 or 4,096
inputs per row (any multiple of 1,024) use one calculation for groups
of two to eight tokens. Only the blocks that fit on the GPU at once
run. Each block copies the token inputs once, then works through its
share of the rows. An earlier calculation for these matrices slowed
down at three, four, seven and eight tokens.

I timed each launch alone with `torch_bench_kernels` on synthetic
weights in pinned memory, as the engine holds them. I ran two passes
in opposite orders on the Jetson AGX Orin. The table gives the mean
times in microseconds and the change in a group's kernel time. The
outputs matched the one-token calculation byte for byte.

| Tokens in the group | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ssm_out`, `attn_output` (41 a group), before | 61.5 | 65.7 | 72.7 | 57.6 | 57.3 | 82.4 | 80.9 |
| After | 55.5 | 56.2 | 56.7 | 57.7 | 58.5 | 59.4 | 67.5 |
| Output head, before | 3,082 | 3,123 | 3,477 | 3,101 | 3,178 | 3,464 | 3,665 |
| After | 3,065 | 3,061 | 3,058 | 3,060 | 3,068 | 3,090 | 3,103 |
| Kernel time of a group, ms | -0.26 | -0.45 | -1.07 | -0.04 | -0.06 | -1.32 | -1.11 |

For the prompt mixer with 8,192 inputs, each group can read its inputs
directly. No other group needs the temporary copy.

### Find the highest score with fewer weight reads

A quiet greedy run needs the winning token and its score. For Qwen4,
the output matrix has 248,320 rows of 2,048 weights. Each group of
32 eight-bit weights has its own 16-bit scale. Reading the complete
matrix takes 540,344,320 bytes per check.

Torch can build a second table that holds the four leading bits of
each weight and the original scales. Each signed weight is between
its truncated value and that value plus 15. The truncated value has
its low four bits set to zero. For example, the value −1 becomes −16.
The calculation selects the end of this range that gives the larger
product. It accounts for the sign of the scale. The integer sums fit
in 32 bits. The scale products and the additions follow the original
order. Each result is an upper bound on the full score.

1. Calculate a bound for each row.
2. Take the row with the largest bound. Calculate its full score.
3. Calculate the full score of each row whose bound can equal or
   exceed that score. The best row is in this set.
4. Select the largest score. If scores are equal, select the lowest
   token number.

The first pass reads 286,064,640 bytes of weights and scales.
The number of full rows to check depends on the input. In a tie
the calculation can still need every row.

A Q6_K output matrix, as in the GSQ-RCO IQ3_XXS file, takes
417,177,600 bytes. Each weight is a six-bit value minus 32. Each
group of 16 weights has an eight-bit scale, and each group of 256
has a 16-bit scale. The second table keeps the four leading bits
of each value and both scales: 290,037,760 bytes. A value lies
between its truncated value and that value plus 3. For each group
of 16, the bound takes the end that gives the larger product, from
the signs of both scales. The full scores repeat the arithmetic of
the normal Q6_K calculation, so the result is the same.

The command line requests this calculation for quiet greedy runs
of at least 16 output tokens. The engine requires one sequence,
the Q8_0 or Q6_K output format and the dimensions above. The extra
storage takes about 273 MiB, or 277 MiB for Q6_K. Torch reserves
it only if all experts fit and the free memory stays above the
normal margin. Without this space, Torch reads the complete output
matrix as before.

The index applies to short verification windows. Prompt processing,
long copied passages, sampled command line requests and requests for
all prediction scores keep the full calculation. If a caller asks
to sample after an indexed check, Torch can restore all scores from
the saved input values. The server keeps its existing settings.

### Measurements for the new prompt calculations and score search

I tested Qwen4-35B-A3B UD-Q6_K_XL on the Jetson AGX Orin. Each of
nine requests started with an empty context. Each request had 4,107
input tokens and 256 generated tokens. I used a context limit of
262,144, prompt groups of 4,096 and the adaptive-stop policy with
up to five proposals. The Q8_0 draft layer used 40,960 rows.
The command line selected the highest score at each position.

I ran c9e3815 between two runs of this change. I used two runs of
Torch 0.8.14 as the original reference. I excluded each warm-up
request. The first four rows give medians in tokens per second.
The last row divides total generated tokens by total generation time.

| Work | Torch 0.8.14 | c9e3815 | New code | Change from 0.8.14 |
|---|---:|---:|---:|---:|
| Fresh prompt | 962.714 | 1,044.891 | 1,067.480 | +10.88% |
| Review | 69.625 | 70.330 | 73.555 | +5.64% |
| Prose | 66.365 | 67.560 | 69.650 | +4.95% |
| Repeated text | 143.200 | 390.360 | 395.100 | +175.91% |
| All replies | 82.104 | 95.100 | 98.255 | +19.67% |

Prompt processing took less time in 18 of 18 comparisons with c9e3815.
Generation took less time in 17 of 18 comparisons with c9e3815.
The whole request took less time in 18 of 18 comparisons with c9e3815.
The number of proposals can change with small timing differences.
The results apply to these requests and settings.

The two timed runs matched the 4,608 output tokens from the release.
I also repeated the nine requests with score recording enabled.
That test used the new selection and restored the full scores from
the saved inputs. The checksum matched all 2,288,517,120 bytes of
the original scores. I excluded this extra calculation from the timings.

I also ran the command line without the timers on one prompt of each
kind. All 384 greedy output tokens matched, as did all 384 sampled tokens
with seed 7, temperature 1, top-p 0.95 and top-k 20.

### Measurements for `torch run`'s server defaults

Torch 0.8.16 reads prompts in 4,096-token chunks in quiet `torch run` runs, and drafts from the shipped vocabulary
with `--spec` on a shipped model file, as the server does. I compared it with the installed 0.8.15 on the Jetson AGX
Orin at MAXN on 2026-12-14. The rates are medians in generated tokens per second:

| Qwen4-35B-A3B UD-Q6_K_XL | Code review | Prose | Repetition |
| --- | ---: | ---: | ---: |
| Issue #41's command, 0.8.15 | 56.4 | 55.1 | 125.1 |
| Issue #41's command, 0.8.16 | 70.3 | 68.2 | 342.8 |
| README prompts with only the draft file, 0.8.16 | 73.4 | 69.8 | 395.3 |
| README command, 0.8.15, one run | 73.2 | 69.8 | 394.6 |
| `bench/speed_table.py`, 0.8.16, two runs | 73.2 | 69.9 | 395.9 |

Issue #41's command is `bench/run_workloads.py` from 0.8.15, a fresh process per prompt, with only the draft file,
`--spec 5 --spec-policy adaptive-stop` and `--swap 32`. Its requests generated the same tokens with both versions,
and so did the README prompts. `bench/speed_table.py` read the prompts at 1,070 tokens per second, and at 1,093 with
`--fast-prefill`.

A sampled request (temperature 0.7, seed 7, `--spec 5`) generated the same tokens with the shipped vocabulary as with
the full draft head, at 63.2 instead of 50.0 tok/s. A quiet `--route-counts` run wrote a byte-identical file, and its
prompt took 1.7 s instead of 33.4 s.

Qwen3.8-Flash-Next IQ3_S drafts from its 81,920-row list. On the repository's 1.5K-token prompts, against 0.8.15 with
`--prefill 4096` and the full head, code review went from 35.1 to 38.9 and prose from 38.6 to 41.6, with the same
tokens. Repetition, best of two alternating runs of each version, was 0.0% to 0.9% faster per prompt.

### Cheaper speculative windows

Four changes shorten a speculative window on Qwen4-35B-A3B. None of them changes a token.

**The draft head.** The draft layer scores the 40,960 rows of the shipped vocabulary in Q8_0, 89 MB a draft step.
At load Torch now re-lays these rows, in the same bytes, into the four high bits of every weight, the four low bits
and the block scales. A draft step then finds its winner as the quiet greedy head does (see "Find the highest score
with fewer weight reads"): bounds from the high bits for every row, then full scores for the rows that can still win.
The winner is the same row with the same score. The probability that the window policy reads comes from the full
scores of the rows that could win and, for the others, from their high bits with the low bits at their mean. The
policy can then verify a different number of drafts, but every token is still the main model's. The head of a draft
step went from 524-534 to 334 us.

**The sampler.** With top_k at most 64 (an agent's top_k 20), the softmax pass also counts how far below the highest
value each scaled logit is, in eighths. The top-k values lie in the first bins that hold top_k values, and a value two
bins below the top-k-th is at least an eighth below every top-k value, so its probability is strictly smaller. When
those bins hold at most 1,024 values, the kernel ranks them alone and draws as before, from the same probabilities in
the same order. It skips the selection over the whole vocabulary and the write of the full probability array. 24,192
cases (108,864 draws) give the same hash as 0.8.16's sampler. Time a window, top_k 20, top_p 0.95, temperature 0.6:

| Columns | 1 | 2 | 4 | 6 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.8.16, us | 425 | 434 | 490 | 654 | 783 |
| Now, us | 248 | 243 | 305 | 355 | 374 |

**The PLE rows.** A window's graph now runs in two parts. The first part runs layer 0. Meanwhile the host reads the
window's PLE rows from the SSD (16 direct reads a column). The second part copies them and runs layers 1 to 39.
Before, the host read the rows before it launched the window. This saves about 0.8 ms a window.

**The recurrent state.** A window of several columns no longer writes the 30 recurrent states (60 MB). Once the main
model has accepted n tokens, Torch replays the n kept columns from the window's saved inputs, with the same kernel and
arithmetic as the replay of a cut window before, so the state is the same bit for bit. The replay runs on a second
stream of lower priority, beside the draft layer's passes, which read none of the state. The next window, prompt
chunk, rewind and saved prefix wait for it. Before, a window wrote its states, and a cut window replayed its kept
columns before the drafting started. This saves about 0.3 ms a window. A whole window that nobody accepts, such as the
few prompt tokens the server feeds after the stable part of a prompt, is replayed before the next window instead.

I compared this change with 0.8.16 on the Jetson AGX Orin at MAXN on 2026-12-18, with each build run twice in
alternating order during one production stop. The README race used `bench/speed_table.py`'s command (a warm-up, then
nine prompts of 256 greedy tokens each with the draft file and the 40,960-row head). The table gives each run's
median in generated tokens per second:

| Build | Code review | Prose | Repetition |
| --- | ---: | ---: | ---: |
| 0.8.16 | 73.09, 73.69 | 70.03, 69.95 | 395.66, 395.90 |
| This change | 76.77, 76.55 | 72.30, 71.58 | 401.03, 402.07 |

Taken as the mean over the three prompts of each kind, the change was +4.0% on code review, +3.7% on prose and
+1.3% on repetition. A code review window (review-1) went from 40.0-42.1 ms to 38.4 ms. All four runs generated the
same tokens. In the same stop:

1. One token at a time: 43.7-44.5 tok/s became 44.3-45.1, with the same tokens.
2. Prompt times stayed within 0.02 s of 0.8.16's, both by default and with `--fast-prefill`.
3. Four slots decoding together (`tests/model/batch_test speed`, the race prompts, 256 tokens each): 102.0 tok/s for
   0.8.16 and 102.1 for this change. In three alternating rounds in a later stop, 0.8.16 gave 101.5, 101.4 and 100.8,
   and this change gave 102.6, 103.3 and 103.2 (+1.8%). Its passes took 9,133-9,193 ms of the 1,024 tokens' windows
   against 9,484-9,555.

An earlier stop with profiling showed where a code review window's time went. Drafting took 5.5 ms with 0.8.16 and
4.8 ms with this change. Verification took 34.7 ms and 33.4 ms.

Sampled thinking text (the conv fixture with thinking on, temperature 0.6, top_p 0.95, top_k 20, 1,000 tokens, seeds
1 and 2, through a loopback server with production's flags), two alternating runs of each in one stop, decode tok/s.
The last three rows are one build with the changes switched by environment variables that the final code does not
have:

| Build | Seed 1 | Seed 2 |
| --- | ---: | ---: |
| 0.8.16 | 62.49, 62.51 | 69.18, 69.10 |
| All four changes | 65.36, 64.90 (+4.2%) | 72.28, 71.89 (+4.3%) |
| Without the recurrent state change | 64.57, 64.84 (+3.5%) | 71.73, 71.88 (+3.9%) |
| Replaying cut windows only, beside the drafting | 64.88, 64.83 (+3.8%) | 71.86, 72.03 (+4.1%) |

Every run generated the same tokens per seed.

At long context, through the same server, I ran one sampled request of 512 tokens for each build, with seed 1:

| Prompt | 0.8.16 | This change | Prompt time, both |
| --- | ---: | ---: | ---: |
| 32,837 tokens | 57.96 tok/s | 59.40 tok/s (+2.5%) | 33.7 s |
| 131,141 tokens | 52.20 tok/s | 55.08 tok/s (+5.5%) | 146.1 s |

Each pair generated the same tokens.

Qwen3.8-Flash-Next IQ3_S through the server, one round of its race prompts each, generated the same tokens. Decoding
went from 39.67 to 40.25 tok/s on code review, from 36.45 to 37.23 on prose and from 130.50 to 138.46 on repetition.
The second server had 983 more resident experts, so part of this can be residency.

The logits of review-1 (UD-Q6_K_XL) and of the Qwen3.8 IQ3_S check have the same hashes as 0.8.16's. The parity
tests, `copy_window_test` on both models, `torch_engine_test`, the board gates (four requests with a picture, 14 of 14
equal to one at a time) and `batch_test` requests, windows and block pass.

### Several requests at once

`--slots N` (architecture decision 16), UD-Q6_K_XL with the draft file, every expert resident, 2026-12-08 and (0.8.8) 2026-12-09.

Decoding, slots of 65,536 tokens (`tests/model/batch_test speed`): each slot takes a race prompt (review-1, prose-1,
repetition-1, review-2) and one token, then every slot decodes 256 more at once, with the server's request settings:

| Slots | Together, tok/s | Each, tok/s | 0.8.7 together | Free memory after loading (0.8.7) |
| --- | ---: | --- | ---: | ---: |
| 1 | 64.9 | 64.9 | 63.5 | 23.6 GiB |
| 2 | 83.5 | 41.7, 44.8 | 61.1 | 21.9 GiB |
| 4 | 100.0 | 25.0, 25.3, 28.5, 25.5 | 82.1 | 18.8 GiB |

Since 0.8.8 every request drafts while others decode: up to 8/N - 1 drafts each (N requests), stopping once the chance
that all are accepted falls below 0.35, and the pass verifies each request's first column, then the drafts most likely
accepted across the requests while each pays for its column, up to eight. The requests' draft passes run at once, so
the draft head is read once. Two requests verify 2.3 to 2.7 tokens a window each, four 1.7 to 1.95. In 0.8.7 each
request verified one column while others decoded.

Slots of different sizes (0.8.9, `--contexts 262144,65536,65536,65536`): four requests decode 100.6 tok/s together
(25.4, 25.6, 30.4, 25.2) and 15.67 GiB stays free after loading; through the server with vision, 12 of 12 requests
four at a time give the ids of one at a time.

Paged KV (0.8.10, `--slots 4 --context 262144 --kv-tokens 131072`): four requests decode 100.8 tok/s together (26.3,
25.7, 28.2, 25.2) and 18.48 GiB stays free after loading, as with four unpaged slots of 65,536. Four requests in
slots of 262,144 sharing a 24,576-position pool, so that their pages interleave: 672 greedy and 672 sampled tokens
equal to each alone unpaged.

An agent's subagents (`board_gates.py agents 4`, a loopback server with `--context 65536 --prefix-memory-gib 2`): four
streamed requests at once, sampled as agents send them, 256 tokens at most. Their 21,564-token prompts differ only in
the task at the end (a 20,700-token system message and ten tools come first). First tokens, in seconds, and the four
answers' tokens per second together:

| | Nothing saved yet | The prompt saved |
| --- | --- | --- |
| `--slots 4` | 26.1 to 27.2; 23.5 tok/s | 0.6 to 1.6; 77.0 tok/s (0.8.7: 62.8) |
| `--slots 1` | 25.8 to 36.6; 20.8 tok/s | 0.7 to 11.5; 56.0 tok/s |

With nothing saved, the first request reads the whole prompt and the three that start with it wait for its system
blocks, then copy their rows from its slot. In both rows the prompt's last system block (the tools and the system
message, 21,544 tokens) is a saved prefix. Before this, the server saved the first block only (the tools, 821
tokens), and every new conversation read the 20,700-token system message again (about 22 s).

Every request's tokens are its tokens alone (0.8.7; 0.8.8 again: windows of one to four columns cut by acceptance, 672
greedy and 672 sampled speculative tokens with drafts in the pass, each equal to its request alone). Four slots of 8,192 or 65,536 tokens, requests started 0.4 s apart,
greedy and sampled (one with a repetition penalty): 672 tokens equal to each run alone, and the 65,536-token slots'
equal to one 262,144-token slot's. 32 one-token windows of four slots together: every logit byte equal to each alone.
Through the server with four slots, 14 requests (one with a picture) four at a time: the ids of one at a time. A saved
prefix restored from another slot's rows: the tokens of a run without it.

## Measured so far

On the development Orin (JetPack 7, MAXN, GPU at 1.3 GHz), 2026-11-03 and 2026-11-04 [M2]:

- GPU streaming (`torch_bench_memory`, 1 GiB buffers, the best launch shape of a sweep, GPU at 1,300 MHz, MAXN),
  2026-11-04: read 179.8 GB/s from device memory, 179.9 GB/s from mapped pinned memory and 181.4 GB/s from registered
  memory; copy (both directions counted) 185.3, 180.9 and 188.0 GB/s. The best reads keep 4 independent 16-byte loads
  in flight per thread in 2 blocks of 512 threads per SM; one load per thread reaches only ~155 GB/s. 180 GB/s is the
  streaming bandwidth the M3 kernel gates are measured against.
- SSD `O_DIRECT` random reads (`torch_bench_ssd`, issued as 128 KiB preads, as the engine reads), 2026-11-04:

  | Read | Depth 1 | Depth 4 | Depth 16 |
  | --- | ---: | ---: | ---: |
  | 2 MiB: median ms, GB/s | 1.56, 1.33 | 3.41, 2.62 | 5.98, 5.39 |
  | 4 KiB: median ms | 0.093 | 0.093 | 0.101 |

  Single reads larger than the SSD's 128 KiB transfer limit (WD_BLACK SN850X) sometimes left one request
  uncompleted until the driver's 30 s timeout (11 of 3,000 reads at depth 1). 128 KiB reads did not in 9,000 tries,
  but in M3's longer runs about one in 240,000 did, and once a 4 KiB PLE read; the engine therefore issues any read
  still pending after 50 ms a second time (`runtime/hedged_reads.h`) [M3].
- Free memory: MemAvailable was 24-29 GiB while other software used the board and 50-51 GiB with it idle. With 51
  GiB the budget keeps 437-439 of 512 experts per layer resident (85%) and loads in 16-20 s.
- M3 probes, 2026-11-04: a GPU-to-host request through mapped memory and back takes 7.6 us median without a read
  (`bench/miss_roundtrip.cu`), 0.97 ms with one 1.5-2.7 MB expert read and 2.6 ms (p99 8.9) with ten; a host
  synchronization per layer took 21.2 us median, 144 us p99. A replayed CUDA graph costs about 1.1 us per kernel
  (`bench/graph_gaps.cu`); launching a token's ~2,000 kernels one by one took 64 ms of host time.
- Free memory after loading: MemAvailable fell 37.5 GiB for a planned 45 GiB (loading also frees page cache and idle
  memory that MemAvailable did not count at start), so the engine measures it again and fills it with experts down
  to the floor plus 1.5 GiB: 24,000-24,200 of 24,576 resident (98%), runs ending with 7.2-7.7 GiB available [M3].
- **M3 decode**, 2026-11-04 at commit 2611c30 (`bench/results/2026-11-04-2611c30.json`; the three workloads of
  [benchmarking.md](benchmarking.md) on their M3 prompts of 1,455-1,520 tokens, 256 generated tokens, greedy, medians
  of three requests): **code review 25.41, prose 25.68, repetition 24.32 tok/s**, at 99.94-100% routed hits with
  ~23,900 of 24,576 experts resident; MemAvailable 6.7-8.6 GiB at the end of each request. A token is one CUDA graph
  of 1,107 kernels: 36.8 ms of kernel time (`bench/results/kernels-2026-11-04-2611c30.json`, mean 148.6 GB/s, 83%
  of the ceiling) of ~39.4 ms per generated token; the rest is ~1 us per graph node and the 0.35 ms PLE read before
  each token. Per kernel class, at the start of M3 (`kernels-2026-11-04-790ecbf.json`) and at its end:

  | Kernel | GB/s before | GB/s after | ms per token before | after |
  | --- | ---: | ---: | ---: | ---: |
  | BF16 mixer up projections, 10240 x 320 | 93 | 169 | 6.85 | 3.79 |
  | BF16 mixer down projections + inject | 119 | 164 | 5.49 | 3.95 |
  | Routed gate+up, IQ2_S / IQ3_XXS / IQ3_S | 71 / 79 / 83 | 122 / 142 / 142 | 7.40 | 4.24 |
  | Routed down, IQ4_NL / Q2_0 | 93 / 64 | 158 / 134 | 4.59 | 2.63 |
  | Output head, Q6_K | 140 | 165 | 3.73 | 3.17 |
  | Other quantized matrices (attention, DeltaNet, shared expert) | 133 | 150 | 16.01 | 14.10 |
  | Decode attention at position 1,800 | 8 | 90 | 5.50 | 0.50 |
  | Launches under 1 MiB (count) | 1,463 | 573 | 5.88 | 2.26 |
  | **Total** (launches) | 2,044 | 1,107 | **55.5** | **36.8** |

  A re-run of the starting point later the same day measured 53.1 ms (its BF16 up projections at 132 GB/s), so the
  first row's "before" is partly harness variance. M3's gates were not all met: 29 launch classes of 1 MiB or more
  stay below 85% of the ceiling (most at 150-152 GB/s; IQ2_S gate+up at 122 is limited by its codebook lookups, the
  shared expert's grouped gate+up at 113-128, attention at 90), the launches under 1 MiB take 2.26 ms (gate 2 ms),
  and code review runs at 25.4 tok/s (gate 27). M3 merged with these numbers by the maintainer's decision; both gates
  carry to M4, whose multi-column kernels rewrite these paths [M3].
- Eager decode (M2, one token per step, one host round trip per layer): 7.77 tok/s, 128.8 ms per token, generating
  64 tokens after a 5-token prompt at 85% expert hits. Per token: 41.5 ms waiting for the GPU up to each router,
  71.8 ms reading the ~71 missed experts (about 1 ms each), 12.7 ms other host work. With every expert read from the
  SSD, a token takes 0.42-0.55 s.

## M4: verify windows and the draft layer

Measured on the development Orin (JetPack 7, MAXN, GPU at 1.3 GHz) on 2026-11-05 [M4]. Prompts are the M3 prompts of
1,455-1,520 tokens and 256 generated tokens, unless stated otherwise.

### Window cost by width

The kernel harness (`bench/kernels.cu --columns T`), ms per window, at position 1,800 for attention:

| Part of a window | T = 1 | T = 2 | T = 4 | T = 8 |
| --- | ---: | ---: | ---: | ---: |
| Dense matrices (every matrix but the routed experts) | 26.3 | 28.4 | 34.3 | 52.5 |
| Routed experts, routes drawn uniformly from 256 (almost no sharing) | 6.97 | 16.1 | 31.8 | not measured |
| Attention, 12 layers (`attention_decode`) | 0.51 | 0.80 | 1.42 | 2.63 |
| DeltaNet recurrence, 36 layers (`gdn`) | 1.30 | 1.50 | 1.88 | 2.67 |
| The whole window, end to end (model, not harness) | 40.3 | 51.0 | 73.6 | 123.5 |

- The end-to-end row is the model itself, teacher-forced (`torch run --window T`, review prompt 1, `calib.txt`),
  measured with stage timestamps on 2026-11-05 before the window down projection and the two-row dense kernels.
- The routed-expert row was measured before the down projection read each unique expert once; real windows share
  experts between columns, which that row does not.
- Every dense kernel at 8 columns takes less than twice its 4-column time. The output head (Q6_K, 248,320 x 2,560)
  takes 3,156 us at T = 1, 3,277 at 2, 3,989 at 4 and 5,662 at 8.
- The 6,144-wide Q6_K projections take 85.2 us at T = 1 and 125.2 at T = 4, since a lane group takes two rows at 3
  and 4 columns.

### The draft layer

- **Acceptance**: eager, one column, from the 9 benchmark prompts, 128 generated tokens, at depth 7. Acceptance at
  depth j is given every earlier draft right; "mean (3)" counts the leading right drafts of 3. It was measured with the
  8-bit draft file and the full head (`bench/draft_acceptance.py`):

  | Workload | d1 | d2 | d3 | d7 | Mean (3) | Mean (7) |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: |
  | Code review | 85.1 | 80.6 | 78.7 | 75.6 | 2.08 | 3.18 |
  | Prose | 83.7 | 78.9 | 74.2 | 62.7 | 1.99 | 2.85 |
  | Repetition | 100.0 | 99.7 | 98.1 | 91.1 | 2.98 | 6.32 |

  - One RMS over all four streams instead of one per stream: depth 1 falls from 89.6% to 86.0% over all workloads.
  - The 40,960-row head subset: 2.33 against 2.35 accepted drafts of 3.
  - A draft's own probability predicts its acceptance: 65% of drafts have p >= 0.99, and 98% of those are accepted,
    against 29-31% below p = 0.5.
- **Tokens per window**, greedy speculation with 3 drafts on all of them: code review 2.99, prose 3.15, repetition
  3.97. The generated ids are the same as without speculation on all nine prompts.
- **Drafting time per window**, 3 drafts, the IQ4 draft file:
  - 7.5 ms eager.
  - 6.6 ms eager with fc_hidden read once per pass (the four streams as four columns).
  - 6.2 ms with the passes as CUDA graphs, measured against 6.6 eager in the same session.
  - With the adaptive-stop policy and up to 5 drafts: 4.6-5.8 ms on prose.
- **The IQ4 draft file** against the all-Q8_0 one, the same binary on the review prompts: 33.75 / 31.92 / 30.15 ->
  35.45 / 33.48 / 31.68 tok/s; 636 more trunk experts resident and about half the misses.

### Residency during generation

`--swap N`: after each window, up to N missed experts take the slots of the least recently routed ones. On the
review prompts, each prompt running every setting in one session, tok/s and misses during generation:

| Prompt | No swaps | --swap 8 | --swap 16 | --swap 32 | --swap 16 --swap-prompt 0 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Code review 1 | 32.72 (1,674) | 32.89 (1,319) | 36.08 (756) | 36.32 (684) | 36.10 (622) |
| Code review 2 | 31.47 (1,616) | 29.69 (1,982) | 32.44 (957) | 33.26 (847) | 33.78 (729) |
| Code review 3 | 27.94 (2,546) | 29.68 (1,808) | 31.48 (1,134) | 31.85 (1,006) | 32.01 (924) |

- In a later session, `--swap 32 --swap-prompt 0` beat `--swap 16 --swap-prompt 0` on all three prompts (35.14
  against 34.39 tok/s on the mean), and became the benchmark setting.
- Swaps cost 0.25-0.40 ms per generated window. A swap was 0.4 ms while `cudaMemcpyAsync` copied between two mapped
  pinned buffers on the CPU, and is about 0.05 ms as a GPU copy kernel.
- The prompt's own swaps did not help.
- Trunk residency varies by up to ~1,300 experts between runs of a session, with whatever else holds memory at load,
  which is worth about +-2% tok/s.

### The sampler

`sample_columns` with penalties, top-k, top-p and min-p takes 1.11 ms per window at T = 1, 1.20 at T = 4 and 1.57 at
T = 8, and with temperature only 0.23, 0.33 and 0.46 ms. Each column is one block, and its sweeps over the 1 MB of
probabilities are latency-bound.

### M4 decode

The benchmark command is `bench/run_workloads.py` with `--placement calib-spec.txt` and `--spec-args "--draft DRAFT
--draft-variants stream:40960 --draft-vocab VOCAB --spec 5 --spec-policy adaptive-stop --swap 32 --swap-prompt 0"`.
Medians of three requests:

| Workload | Speculative tok/s | Tokens per window | One token at a time |
| --- | ---: | ---: | ---: |
| Code review | 37.23 | 2.63 | 24.15 |
| Prose | 40.32 | 2.93 | 24.42 |
| Repetition | 53.85 | 5.71 | 23.75 |

- Measured on 2026-11-08 at 9dd7fb8 (`bench/results/2026-11-08-9dd7fb8-spec.json` and `2026-11-08-9dd7fb8.json`).
  The generated ids of all nine requests are identical with and without speculation.
- Residency decides much of code review's speed. In these runs MemAvailable was 14.9 GiB after loading, the
  top-up filled it to ~22,800-22,900 resident experts, and 99.95-99.98% of routes hit. On 2026-11-05 the same
  configuration loaded ~20,700 experts and code review measured a 35.5 median. Compare runs within one session.
- The one-token column uses `calib.txt`; the speculative one uses `calib-spec.txt`, route counts from the held-out
  calibration prompts decoded speculatively (`run_workloads.py --calibrate`).

## M5: host time per window

M4 left about 1.1 ms of host work per token that M3 did not have: the bench profile showed PLE rows 1.05 ms and other
host work 0.48 ms per token, against M3's 0.32 and 0.13. M5 removed it:

- A window's PLE rows (16 per column) are read as one batch of parallel reads instead of column after column.
- A single-chunk read wakes one read worker instead of all of them. Waking all of them for every 4 KiB PLE row made
  them contend: the batched reads alone were slower until this change.
- A window's commit (convolution history, the DeltaNet replay when a window is cut, the PLE ring) launches as one CUDA
  graph per (state parity, kept columns, replay) instead of about 70 launches: 0.30 to 0.02 ms of host time per window.

Prompt 1 of each workload, the M4 binary against M5's in one board session, alternating, 2026-11-09 (ids identical):

| Workload | M4 tok/s | M5 tok/s | PLE rows, ms per token | Other host work, ms per token |
| --- | ---: | ---: | --- | --- |
| Code review | 40.37 | 40.17 | 1.07 to 0.32 | 0.49 to 0.21 |
| Prose | 40.09 | 41.37 | 1.05 to 0.35 | 0.50 to 0.22 |
| Repetition | 53.51 | 55.95 | 1.04 to 0.32 | 0.45 to 0.15 |

One token at a time, M3's binary (d0e0a13) against M5's in one session: code review 24.67 and 24.51, prose 25.24 and
24.97, repetition 23.84 and 24.00 tok/s. M4's one-token regression (3.3-3.6%) is down to ~1%, with ~165 fewer experts
resident in the M5 runs (23,194 against 23,358).

Measured and not kept (2026-11-09):

- **Copy proposals** (prompt lookup: propose the continuation of the longest earlier match of the last tokens):
  repetition fell from 53.70 to 39.59 tok/s. 46 of 49 windows verified a copy, but windows took 131.8 ms against
  105.7 and kept 5.27 tokens against 5.71. Reverted.
- **A draft-expert subset** (`--draft-experts 256`: only the most-routed draft experts resident): frees 0.64 GiB for
  ~308 trunk experts, but prose loses drafts; mean +0.4%, inside the run-to-run noise.
- **Int8 tensor cores for Q6_K at 1-8 columns** (prototype, bitwise equal to the one-column result): 2560x6144 at
  1 / 4 / 8 columns takes 107.4 / 98.2 / 104.3 us against dp4a's 88.5 / 113.0 / 157.3. Faster from 3 columns; it
  moves to M6 with the other formats, where prefill needs the same kernels.
- `--spec 7` on repetition: +1.3%.

### M5 decode

Same command and placements as M4 decode. Medians of three requests:

| Workload | Speculative tok/s | Tokens per window | One token at a time |
| --- | ---: | ---: | ---: |
| Code review | 38.23 | 2.63 | 24.41 |
| Prose | 41.31 | 2.87 | 24.85 |
| Repetition | 55.98 | 5.71 | 23.93 |

- Measured on 2026-11-09 at 090d839 (`bench/results/2026-11-09-090d839-spec.json` and `2026-11-09-090d839.json`).
  The generated ids of all nine requests are identical with and without speculation.
- 22,400-22,530 experts resident in the speculative runs (M4's: ~22,850), 99.92-99.97% of routes hit.
- With 6.7 GiB taken before loading (what a 262,144-token context's F16 KV, draft-layer KV and pooled indexer keys
  will need), the same binary measured code review at 35.43 tok/s (median of three; 19,100-19,400 resident) against
  38.70 without, in one session: about 1 tok/s per 1,000 resident experts.

### Placement from generated tokens

The placement ranks experts by a route-count file. Until 2026-11-09 the calibration counted every prompt position
as well as the generated tokens: `calib-spec.txt` held 14,729 positions, about 92% of them prompt tokens (9 held-out
prompts of ~1,500 tokens, 128 generated each). A prompt's routing predicts its generation's poorly: on the three code
review prompts, the review's English uses different experts from the code it reads. `--route-counts` now records only
the generated tokens, and `run_workloads.py --calibrate` generates 256 tokens per held-out prompt.

Static misses of the generated tokens of the three review benchmark prompts (offline, from per-request route counts):

| Placement | 19,400 resident | 22,950 resident |
| --- | --- | --- |
| Prompts and generated tokens (old) | 3,870 / 3,090 / 4,010 | 419 / 205 / 338 |
| Generated tokens only | 739 / 865 / 1,722 | 77 / 122 / 237 |
| Old counts blended half and half with the request's own prompt routing | 5,300 / 4,150 / 5,201 | 478 / 274 / 380 |

Measured with the tool's own files (`--calibrate` on the held-out prompts), the old placement against the new one,
alternating in one session on 2026-11-09 with 6.7 GiB taken first (~19,800 resident), ids identical:

| Review request | Old placement | Generation-only | Generation misses |
| --- | ---: | ---: | --- |
| 1 | 38.38 | 39.51 | 1,074 to 336 |
| 2 | 35.93 | 37.62 | 1,133 to 399 |
| 3 | 34.98 | 36.49 | 1,241 to 678 |

The median rises 4.7%. An earlier A/B, with a placement built offline from the same kind of counts and without the
6.7 GiB, measured review +2.8% (median of three), prose 1 +1.7% and repetition 1 +3.2%. The full benchmark with the
tool's files (`bench/results/2026-11-09-calibgen-spec.json` and `2026-11-09-calibgen.json`, a different session from
M5's with ~700 fewer experts resident at the same MemAvailable) measured speculative review 38.26, prose 42.05 and
repetition 56.85 tok/s, and one token at a time 24.99, 25.08 and 25.15; generation misses fell 40-90% on every
request except review 3 (speculative 255 to 281). The prompt misses more, which lengthens prefill.

6.7 GiB is what a 262,144-token context's F16 KV, draft-layer KV and pooled indexer keys will take. Also measured
there and not kept: `--swap 64` and `--swap 128` (medians 35.65 and 35.70 against 35.58 with 32).

## M6: long context

Attention above 2,048 tokens of context is sparse: the indexer keeps each column's 512 best 4-token blocks plus the open
tail (decision 10). One layer's attention per window, from `bench/sparse_attention.cu` (CUDA events, graphs over 12
layers' caches, random inputs), times 12 layers, ms per window, measured on 2026-11-10:

| Columns | Dense at position 2,040 | Sparse at 3,848 | Difference | Sparse at 32,000 | Sparse at 262,000 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.55 | 1.22 | +0.67 | 1.51 | 4.10 |
| 4 | 1.54 | 2.48 | +0.94 | 3.34 | 8.74 |
| 8 | 2.93 | 4.12 | +1.19 | 5.26 | 11.02 |

Per layer, us, the same runs:

| Tokens, columns | BF16 projections | Score | Select | Attention over the cells |
| --- | ---: | ---: | ---: | ---: |
| 3,848, 1 / 4 / 8 | 20.9 / 34.9 / 51.0 | 4.8 / 13.9 / 18.9 | 10.6-10.8 | 53.9 / 133.1 / 242.8 |
| 32,000, 1 / 4 / 8 | 20.9 / 35.0 / 50.0 | 16.4 / 50.1 / 56.4 | 18.4-18.6 | 58.8 / 164.4 / 296.3 |
| 262,000, 1 / 4 / 8 | 20.9 / 34.7 / 50.3 | 112.9 / 350.7 / 365.6 | 124.1-124.9 | 67.6 / 201.8 / 351.0 |

- Gate K4 (a sparse window at 4,096 within 1 ms of the dense window at 2,048) passes at 1 and 4 columns. At 8 it is
  0.1-0.4 ms over (this bench, and same-token model runs plus the bench's dense 4K-2K difference), because of the
  indexer's BF16 projections at 8 columns: the multi-column BF16 kernel, shared with the mixers.
- Scoring reads the pooled keys: 16.8 MB per layer at 262,144 tokens, ~112 us at 150 GB/s, which the 1-column score
  reaches. Windows of 3 or more columns use a kernel that reads each key once for all columns (444 -> 351 us at 4
  columns); the F32 arithmetic of 8 columns is ~100 us per layer at the GPU's peak [est]. Select is 124 us per layer at
  262,144 (186 before the change of 2026-11-10).
- The same 4,096-token prompt, positions 3,600-4,096, sparse against dense attention: 115.22 against 116.25 ms per
  window at 8 columns, 72.59 against 72.96 at 4 (one session, 22,900 experts resident).
- `--context 262144` reserves 6.19 GiB for the KV cache and indexer keys and leaves 19,303 of 24,576 experts resident
  (78.5%; 22,466 at `--context 4096`); MemAvailable 7.42 GiB at the end. A 4,096-token prompt's logits are bitwise
  those of `--context 4096` at all 4,096 positions, and window 8 is bitwise window 1.
- Parity with the reference runtime (F16 KV, teacher forcing, 32 greedy steps each): 4,046 tokens 32/32 top-1 and mean
  KL 0.00255, 4,028 tokens 32/32 and 0.00115, 32,700 tokens 31/32 plus one near-tie (Torch's choice 0.10 nats
  below the reference's own in the reference's ranking) and 0.00210 (the gate then, 0.0041). On 2026-11-16 the long
  prompts got their own threshold, 0.00292; Torch measured 0.00193 against it (development.md, "Model parity").
- The draft layer attends to the last 16,384 positions from a K/V ring (`src/model/draft.h`): its budget line is
  1.49 GiB at `--context 262144` (2.00 GiB with a full cache). On the three race review prompts (4,096 tokens, 256
  greedy tokens, `--context 262144`, placement `calib-g-spec.txt`) the ids with speculation equal the one-token run's:
  29.84 / 29.33 / 30.74 tok/s at 2.34 / 1.98 / 2.76 tokens per window, against 22.62 / 22.59 / 22.55 one token at a
  time, 18,025-18,168 experts resident. Past the ring's wrap (a 16,500-token review prompt, 64 tokens, `calib.txt`)
  the ids also agree, at 2.79 tokens per window and 21.71 tok/s (17,881 resident).
- With the draft layer the prompt now goes in windows of 8 too: review prompt 1 in 147.7 s instead of 319.0 at
  window 1, the draft's K/V rows bitwise those of a one-token pass (`--check-draft-kv`). The race's prose and
  repetition prompts (4,096 tokens, 256 greedy tokens, `--context 262144`; speculation with `calib-g-spec.txt`, one
  token at a time with `calib-g.txt`), ids identical in all six:

| Prompt | Speculative tok/s | Tokens per window | Generation misses | One token at a time | Its misses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prose 1 / 2 / 3 | 32.85 / 32.30 / 30.45 | 2.11 / 2.18 / 2.09 | 495 / 543 / 621 | 23.81 / 23.86 / 23.85 | 450 / 418 / 427 |
| Repetition 1 / 2 / 3 | 42.62 / 44.90 / 43.62 | 4.71 / 4.98 / 4.02 | 1,218 / 1,315 / 1,223 | 23.36 / 23.30 / 23.30 | 758 / 783 / 710 |

  18,877-19,616 experts resident in the speculative runs, 19,520-19,531 one token at a time; prompts in 76-82 s.
- `--lend-kv` (a second number, not the headline): the bytes of positions 16,384-262,143 in every attention layer's K
  rows, V rows and pooled keys hold ~2,990 more experts (5.80 GiB) until a window writes there. Race review prompts,
  `--context 262144`, speculation, `calib-g-spec.txt`, without and with it back to back (ids identical in all six):

| Review | Without: tok/s | Resident | Generation misses | With: tok/s | Resident (lent) | Generation misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 28.94 | 17,994 | 3,051 | 32.51 | 20,929 (2,990) | 796 |
| 2 | 29.16 | 17,875 | 3,011 | 31.98 | 20,805 (2,988) | 835 |
| 3 | 29.03 | 17,366 | 4,360 | 34.12 | 20,338 (2,993) | 1,020 |

  Median 29.03 to 32.51 tok/s (+12%). The top-up after loading varied from 514 to 1,167 experts between runs
  (MemAvailable after loading 9.98-11.24 GiB). A prompt that crosses the lend mark (16,500 tokens, `--lend-from 2048`,
  the mark moved 8 times) gives bitwise the logits of the run without lending at every position.
- Needle in a haystack (`bench/needle.py`: the workloads' synthetic prose, one sentence with a 7-digit number at a
  depth, a question): 32,700 prompt tokens at `--context 32768`, window 8, `calib-g.txt`, 32 greedy tokens. The answer
  comes first at depths 10, 50 and 90%; prompts in 792.7, 781.0 and 775.9 s (about 41 tokens per second). With
  prefill (chunks of 4,096, `calib-g.txt`, 32 greedy tokens, 2026-11-11, before the BF16 tuning), the answer comes
  first at depth 50% at 131,001 tokens (`--context 131072`, prompt 854.7 s) and at 262,040 tokens (`--context
  262144`, prompt 1,763.6 s). GPU seconds at 262,040: dense 280, BF16 618, experts 448, attention 198, DeltaNet 58,
  other 70. MemAvailable stayed at 7.35 GiB or above (the floor is 6). Depths 10 and 90% were not run at 128K and
  256K.
- Prefill against windows of 8 (review prompt 1, `--context 4096`, 8 generated tokens, logits byte for byte at every
  chunk end and every generated step): 300 tokens in chunks of 300, 64 and 37, and 64 with `--resident 256`; 2,200
  tokens in chunks of 512, 333 and 4,096 (across the 2,051/2,052 edge). All equal, and so are: `--spec` with
  `--check-draft-kv` (ids and draft K/V); `--lend-from 1024` at `--context 16384`, the mark crossed inside chunks
  with 173 experts lent; `--resident 0`; `--then` against windows of 8 with `--then`.
- The race prompts with prefill (2026-11-13 at 51c7338, chunks of 4,096, `--context 262144`, `calib-g-spec.txt`, 256 greedy
  tokens, `--swap 32 --swap-prompt 0`): in all nine, the ids one token at a time and with speculation equal the ids
  of the window-path runs of 2026-11-09. Prompts in 18.2-18.8 s one token at a time and 19.4-20.0 s with the draft
  layer's pass. Decode, one token at a time: prose 23.67-23.73, repetition 22.97-23.02, review 22.44-22.68 tok/s.
  Speculative: prose 32.13 / 31.56 / 30.11, repetition 40.05 / 42.89 / 43.25, review 28.75 / 29.72 / 31.29 tok/s.
- Race round 2 (2026-11-13, af82794, the race's rules: the nine 4,096-token prompts, 256 greedy tokens, `--context
  262144`, one process per request with the load excluded, prefill in one chunk of 4,096): median decode 30.25 tok/s on
  code review, 31.37 on prose and 42.38 on repetition; time to first token 18.8-19.0 s (216-218 prompt tok/s; 92-242 s
  on the window path in round 1); the speculative ids equal the one-token ids in all nine. With `--lend-kv`, a labeled
  second number: 32.20 / 32.67 / 46.99 tok/s, time to first token 18.3-18.6 s.
- Sessions (`torch run --then`): on review prompt 1, a second turn of 29 new tokens after 4,128 takes 0.6 s of prompt
  against 131.7 s for a fresh run of the same 4,157 tokens, and generates the same 32 ids; so do the cancelled
  (`--cancel-after 3`) and speculative variants. With prefill, a second turn rewinds to the end of the last chunk and
  prefills the generated tokens again with its new ones. Turn 1 is 1,024 tokens and 8 generated; turn 2 adds 500
  and prefills 508 in 4.2 s, against 12.5 s for a fresh prefill of the 1,532 tokens. Turn 2's rows equal the fresh
  run's byte for byte, at chunks of 512 and 37, with `--spec` (ids), with lending (the mark crossed in turn 2), and
  after a request cancelled between chunks (`--cancel-prompt-after`).
- Memory at `--context 262144`: MemAvailable falls by the device buffers' 5.9 GiB at cudaMalloc already, and they are
  zeroed once at allocation, so the top-up after loading counts no untouched KV. During a 32,700-token prompt
  MemAvailable stayed at 6.73 GiB or above.
- Measured from 2026-11-09 to 2026-11-13; the final numbers are at commit af82794.

## M7: the C API, the server and sampling

Measured on 2026-11-13 at f1e1b8b, in one session on the Orin, with the race's settings (the nine 4,096-token race
prompts, `--context 262144`, `--prefill 4096`, `calib-g-spec.txt`, `--swap 32 --swap-prompt 0`, 256 tokens). Each
request is its own process: per prompt, the frozen M6 binary (af82794), this build's `torch run` and a `torch_server`
started for that one request, in turn. **The board's memory moved during the session**: another user's session was on
the board, and the experts added after loading went from 0 (the M6 binary and `torch run` on review 1 and 2) to
2,500-3,400 (every later run). Decode follows the resident count, about 1 tok/s per 1,000 experts, so compare within a
row. Resident experts are at the end of the request (the server's from its `torch` field).

Greedy and speculative, tok/s (resident experts):

| Prompt | M6 binary | `torch run` | `torch_server` |
| --- | ---: | ---: | ---: |
| Review 1 | 26.09 (15,593) | 25.88 (15,616) | 25.64 (15,478) |
| Review 2 | 25.77 (15,617) | 25.45 (15,610) | 29.93 (18,735) |
| Review 3 | 31.33 (18,930) | 29.82 (18,020) | 30.23 (18,382) |
| Prose 1 | 31.97 (18,901) | 31.07 (18,439) | 30.84 (17,726) |
| Prose 2 | 31.23 (18,771) | 30.64 (18,505) | 30.80 (17,994) |
| Prose 3 | 29.93 (18,922) | 30.07 (18,719) | 30.54 (18,598) |
| Repetition 1 | 41.80 (18,504) | 41.06 (18,550) | 42.05 (18,810) |
| Repetition 2 | 39.32 (18,931) | 43.61 (18,557) | 38.09 (17,998) |
| Repetition 3 | 42.92 (18,629) | 43.16 (18,044) | 43.72 (18,067) |
| **Median** review / prose / repetition | 26.09 / 31.23 / 41.80 | 25.88 / 30.64 / 43.16 | 29.93 / 30.80 / 42.05 |

The ids of all 27 requests are equal, prompt by prompt, and equal the window path's of 2026-11-09. Where the resident
counts are close the three are within 2% (prose 3, repetition 1 and 3); the medians differ by the residency swings
(review). Prompts took 18.6-19.8 s.

Sampled at the model file's defaults (temperature 1.0, top_k 20, top_p 0.95), `torch run`, seeds 1 and 2, speculative
and one token at a time in turn; median of the 3 prompts x 2 seeds per workload, tok/s:

| Workload | Speculative | One token at a time |
| --- | ---: | ---: |
| Review | 29.48 | 18.00 |
| Prose | 28.93 | 21.85 |
| Repetition | 42.11 | 19.43 |

In every pair the speculative ids equal the one-token ids (18 pairs); 2,102-3,226 experts were added after loading
(one run 1,155). The repetition pairs ran an hour later in the session, after a run of them was stopped at the 6 GiB
MemAvailable floor. Sampled speculation is 1.3-2.2x one token at a time. Against greedy speculation in the same session
at similar residency it is 1-7% lower on review (29.48 against 29.82-31.33) and prose (28.93 against 30.07-31.07) and
about equal on repetition (42.11 against 41.06-43.61).

Thinking on (the template's default, `reasoning_effort` left out of the race request bodies), through the server,
seed 1, 256 tokens, all of them reasoning: speculative 24.81 / 28.11 / 28.02 tok/s against one token at a time 23.30 /
24.51 / 24.60 on review 1, prose 1 and repetition 1 (17,410 resident), ids equal; 2.52 / 1.95 / 1.84 tokens per
window. The gain (6-15%) is smaller than with thinking off.

The race as its rule 5 says: one `torch_server` process (251350b plus a server change that only reports expert hits
and misses), a 3-token warmup, then the nine race requests in order (review, prose, repetition, three each), greedy,
256 tokens, plain configuration (no lending), `--context 262144`. Experts made resident by swaps stay resident from
one request to the next. Measured on 2026-11-13 22:26-22:38 PST, 17,040 resident, then in the same session the frozen
M6 binary started once per request as race rounds 1 and 2 ran it (17,150 falling to 16,526 resident), tok/s:

| Request | One server process | M6 binary, a process each |
| --- | ---: | ---: |
| Review 1 / 2 / 3 | 27.82 / 31.92 / 35.07 | 27.54 / 27.20 / 28.96 |
| Prose 1 / 2 / 3 | 29.58 / 33.53 / 32.52 | 30.79 / 29.92 / 28.40 |
| Repetition 1 / 2 / 3 | 39.46 / 46.22 / 49.61 | 37.84 / 39.83 / 38.62 |
| **Medians** | **31.92 / 32.52 / 46.22** | **27.54 / 29.92 / 38.62** |

All nine answers have the same ids as race round 2's. The first request of each workload starts from the previous
workload's experts and pays for it (prose 1: 29.58 against 30.79 fresh); the next ones gain. Prefill chunks of 1,024
instead of 4,096 under the same harness gave 583 more resident experts but medians within one pass's noise
(+0.8% / +1.0% / -1.2%) and prompts of 23.9-24.8 s instead of 19.5, so 4,096 stays the default.

`tools/check_orin.sh` at f1e1b8b: unit and kernel parity tests, model parity (mean KL 0.00211), graph = eager and the
residency identity pass; the kernel gates carried from M3 are missed (35 launch classes of 1 MiB or more below 85% of
the ceiling, launches under 1 MiB 2.30 ms against 2). `ctest`: every unit and parity test passes.

## M8: the code-review benchmark

Measured on 2026-11-13 and 2026-11-14 on the Jetson AGX Orin 64 GB with the benchmark's settings: nine chat requests of
4,096 prompt tokens each (three code review, three prose, three repetitive text), 256 greedy tokens each, F16 KV for
262,144 tokens allocated up front, prefill chunks of 4,096. They run in one process, a short warmup first, then code
review 1-3, prose 1-3 and repetition 1-3 in that order, so the experts that swaps make resident carry from one request
to the next. MemAvailable before loading was 50.4-50.7 GiB in every session, but what the top-up could fill after
loading moved by up to ~1,650 experts within a session (15,960-18,240 resident; another user's session was on the
board). Decode follows the resident count (about 0.72 tok/s per 1,000 experts), so A/B runs either pin the count with
`torch run --resident-total N` (equal bytes) or alternate ABBA at a free fill. One pair resolves about 1% of total
decode time on review (two identical passes at 17,000 experts differed by 1.0%) and about 5% of generation misses. In
every run below, all nine answers have the same generated ids as v0.1.0's.

**Where a code-review window goes** (one `torch run --then` process in that order, 16,888 resident, measured with
temporary timing instrumentation; ms per speculative window):

| Request | Window | GPU compute | Miss stall | Draft | Host | Tokens per window | Misses per window (re-missed) | tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Review 1 | 81.0 | 58.0 | 16.7 | 4.9 | 1.4 | 2.28 | 28.6 (36%) | 27.94 |
| Review 2 | 73.5 | 58.0 | 8.7 | 5.6 | 1.3 | 2.42 | 13.3 (17%) | 32.81 |
| Review 3 | 76.3 | 60.6 | 8.5 | 5.8 | 1.3 | 2.71 | 12.5 (3%) | 35.28 |

Review 2, the median, is compute-bound: GPU compute is ~39-40 ms for one column plus ~9 ms for each more. Its misses are
mostly cold (82-92% first in the request). With no misses at all it would run at ~37.3 tok/s [est].

**Swaps when the staging fills.** The staging holds 80 experts for a whole window, and a miss that did not fit used to
drop every miss held so far, so a wide window kept only its last layers' experts. Now the I/O thread swaps the held
misses in first (CPU copies: GPU work queued from that thread while the window waits on it never runs). One process,
equal bytes, total decode time of the three review requests:

| Experts | Swap 32 (old) | Swap 64 | Swap 128 | Swap 64 + when full | Swap 128 + when full |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16,000 | 25.50 s | 25.20 / 25.15 s | | 24.89 s | 24.02 s (-5.8%) |
| 15,500 | 25.87 / 25.81 s | | 26.00 / 25.75 s | | 25.15 / 24.82 s (-3.3%) |

Review generation misses fall 27-56%; at 15,500 prose is -0.9% and repetition -5.9%. Most of the gain carries across
requests: review 2 needs about half the misses after review 1 kept its own. Without the swaps when full, 128 swaps a
window change nothing.

**Draft head rows.** The draft scores a subset of the output head, ordered by the calibration prompts' generated ids.
6.8% of the code-review answers' tokens fall outside 40,960 rows (1.0% outside 81,920). Depth-1 acceptance on the
benchmark's answers (accepted drafts of 3 in parentheses) and the cost of a draft step (eager, 7 steps):

| Head rows | Review | Prose | Repetition | Draft ms per 7 steps |
| ---: | --- | --- | --- | ---: |
| 40,960 | 79.8% (1.82) | 72.7% (1.38) | 95.2% (2.64) | 12.2 |
| 81,920 | 83.8% (1.96) | 75.5% (1.48) | 98.4% (2.82) | 16.0 |
| 102,400 | 84.3% (1.98) | 77.1% (1.54) | 100.0% (2.92) | 17.9 |

Through the server in the benchmark's order (~16,400 resident, two passes each), 81,920 rows took review 1-3 from 25.07
/ 24.95 s to 24.28 / 24.18 s (-3.1%) and the review median from 31.6-31.9 to 33.5-33.9; 102,400 rows were no better.

**Both together**, one process at 15,500 experts, ABBA: swap 128 with swaps when full and the 81,920-row head against
the old defaults took review from 26.03 to 23.98 s (-7.9%; median 30.7 to 34.0), prose -1.5% and repetition -9.6%.

**Window kernels** (review 2's GPU compute by window width, from a stage timeline in the window graphs): an IQ3_XXS grid
with its signs applied, BF16 rows of short matrices read directly, and 192-unit dense rows on a whole warp at 3-4
columns took width 2 from 50.4 to ~49.9 ms and width 3 from 59.5 to ~58.3 ms. The remaining gap to 85% of the bandwidth
ceiling is ~3 ms a window, in steps of 0.1-0.4 ms; the kernel gates carried from M3 are still missed.

**Mixers and dense products at 2-6 columns** (the same stage timeline; one `torch_server` process per pass with a
warmup and code review 1-3, passes in the order before, after, after, before, ~17,000 experts resident). Width 4 was the
most common width on code review 2 in three of the four passes (44-50 of ~97 windows; width 3 in the fourth), then
width 2 (35-37). Three changes, each bitwise the
previous kernels:

- a mixer's up projection and its collapse into the block input run as one launch (`gemv_bf16_collapse`): 97 launches
  fewer a window;
- the dense group launches at two rows a lane group (3-8 columns), and `ssm_out` and `attn_output` at 3-4 columns, run
  only the blocks that stay resident, each staging the columns' activations once while its warps loop over the rows;
- a mixer's down projection with its inject rows reads its activations directly at 2 columns.

| Width | GPU compute per window | Dense stage | Mixers stage |
| ---: | --- | --- | --- |
| 2 | 50.01-50.08 -> 49.59-49.67 ms | 15.34-15.37 -> 15.33-15.34 | 10.07-10.09 -> 9.77-9.78 |
| 3 | 58.31-58.69 -> 57.58-57.90 | 16.36 -> 15.66-15.68 | 10.65 -> 10.53-10.54 |
| 4 | 66.41-66.52 -> 64.67-65.07 | 17.74-17.75 -> 16.66 | 11.83-11.85 -> 11.66-11.67 |
| 6 | 87.46-87.53 -> 85.99-86.56 | 21.73-21.75 -> 20.84-20.86 | 15.07-15.11 -> 14.62-14.66 |

Over the nine requests (one pass each, 16,972 and 17,003 experts resident) decode time went from 22.39 to 22.21 s on
code review, 23.43 to 23.22 s on prose and 15.70 to 15.55 s on repetitive text, about 1%, which one pair cannot
separate from noise; the generated ids are v0.1.0's on all nine. The kernel harness at one column now counts 1,010
launches a token, 476 of them under 1 MiB taking 2.05 ms (was 573 taking 2.29 ms). Measured and not kept: 32 lanes a
row for group launches at 2-3 columns, the looping launch for one-row groups, for the 16-lane dense kernel (the output
head slower) and at 5-8 columns for `ssm_out`, 256-chunk staging segments or one block per SM for the mixer's down
projection, and loading all of a short BF16 row's chunks before the first product (the router slower).

**The prefill chunk's buffer lent to experts during decode.** The chunk's 1.47 GiB device buffer is idle once the prompt
is in. It now holds the ~760 non-resident experts the prompt routed most, read at the prompt's end and taken back before
the next prefill (this is scratch memory, not the KV cache). One server process in the benchmark's order, two pairs:
review -4.1%, prose -1.6%, repetition -1.4% total decode time, +0.43 s to the first token. Lending the next experts of
the calibration ranking instead gave +0.9% / -1.2% / -1.5%.

**Time to the first token.** Code review 1 alone (4,096 tokens, `torch run`, two runs each), then the server in the
benchmark's order:

| Change | Review 1 prompt | Of it, GPU prefill |
| --- | ---: | ---: |
| Base (lending on) | 19.3 / 19.4 s | 16.45 / 16.54 s |
| The M6 near-miss GEMM changes (SwiGLU, Q8 and re-layout over a pass's slots only; down's route indices loaded early; BF16 GEMM warps as 16 x 2 groups) | 19.0 / 19.1 s | 16.11 / 16.14 s |
| The draft's K/V-only pass over a chunk as multi-column passes (up to 8 positions) instead of one position at a time | 18.3 / 18.3 s | 16.09-16.11 s |
| Each distinct PLE row read and dequantized once (code prompts repeat their n-grams: 6,968 distinct rows of 4,096 positions x 16 on review 1) | 17.1 / 17.2 s | 16.20 / 16.23 s |

The SSD serves the PLE rows' 4 KiB reads at ~47,000 a second whatever the thread count, so fewer reads is the lever:
1.39 s -> 0.15 s on review 1. Overlapping the chunk lend's reads with the draft's last K/V pass saves another ~0.3 s.
Through the server: review 19.7 -> 17.1 s, prose and repetition 19.6 -> 18.7 s (their PLE rows repeat less: 81%
distinct). The prefill stays bitwise against windows of 8 (300 and 2,200 tokens), the draft K/V bitwise against a fresh
pass, ids unchanged, decode unchanged within noise.

**Prompt speed on the exact path, continued (2026-11-14, evening).** GPU times per call site (CUDA events around each
launch site of the chunk, in a build with extra timing) showed small kernels around the GEMMs costing far more than
their work, and the GPU idle inside the experts stage while it waited for SSD reads. Code review 1 (4,096 tokens),
`torch run` as above; the first rows each in their own run of the model, the last three alternating in one session at
~15,385 resident experts (the resident count varies by 1,000-2,000 experts between model loads, and the experts stage
with it):

| Change | Review 1 prompt | Prose 1 | Repetition 1 | Of review 1, GPU prefill |
| --- | ---: | ---: | ---: | ---: |
| Base (de2bf53) | 16.8 / 16.8 s | 18.2 s | 18.3 s | 16.17 / 16.20 s |
| The shared expert's gate and up on the tensor cores (in prefill they still ran the 8-column window kernel) | 16.1 / 16.1 s | 17.7 s | 17.6 s | 15.47 / 15.51 s |
| The experts' SwiGLU and Q8 one thread a unit instead of a warp (587 -> 145 ms); activation gathers through shared memory (264 -> 71 ms; q8_to_columns 63 -> 33 ms) | 15.4 / 15.4 s | 16.4 s | 16.4 s | 14.81 / 14.81 s |
| K <= 640 down projections (IQ4_NL, Q2_0) with each output's tree in one warp: routed downs 1,356 -> 859 ms, the shared expert's 88 -> 51 ms | 15.0 / 15.1 s | 16.2 s | 16.2 s | 14.42 / 14.44 s |
| The resident experts as their own pass after the read-ahead's two pools (the GPU had waited 518 ms for reads) | 14.6 / 14.5 s | 15.5 s | 15.5 s | 13.97 / 13.92 s |
| The rows past a BF16 product's last whole tile (a mixer's 4 inject rows, the router's shared gate) a warp a column instead of a 64-row tile | 14.3 / 14.3 / 14.4 s | 15.3 s | 15.3 s | 13.71-13.77 s |

GPU seconds by stage, base -> final: dense int8 3.53 -> 2.65, BF16 4.83 -> 4.61, routed experts 4.55 -> 3.19, attention
1.24, DeltaNet 0.91, everything else 1.12; total 16.18 -> 13.73. `--fast-prefill` gains the same: code review 1 12.9 ->
10.6 s, prose 1 and repetition 1 14.2 -> 11.5 s (one run each, one session, the final stack before the last row).
Through the server in the benchmark's order (one process each, same session, 2026-11-14 21:55-22:03):

| Prompt seconds | Code review 1-3 | Prose 1-3 | Repetition 1-3 | Decode medians (tok/s) | Ids equal to v0.1.0's |
| --- | --- | --- | --- | --- | ---: |
| de2bf53 | 17.34 / 17.22 / 17.20 | 18.84 / 18.85 / 18.86 | 18.82 / 18.88 / 18.79 | 36.24 / 32.48 / 50.14 | 9 of 9 |
| This change set | 14.55 / 14.49 / 14.44 | 15.48 / 15.48 / 15.41 | 15.49 / 15.42 / 15.51 | 36.01 / 32.52 / 49.98 | 9 of 9 |

No decode code changed; the medians differ within one pass's noise (an earlier session before the last row: 37.43 /
33.39 / 51.54 against 37.42 / 33.38 / 51.62). Every change keeps the prefill bitwise against windows of 8 (300 and 2,200
tokens) and the draft K/V bitwise. Tried and dropped, measured: gemm_bf16 at two blocks an SM (tree levels 2-4 in shared
memory, stages of 4 chunks): 1.5x slower; gemm_bf16 with each stage unrolled as one sequence: slower on every shape;
loading a single word of x or w per value instead of 16 or 8 bytes: no faster (the kernel is bound by latency at 192
registers, not by shared memory); without the tree folds mixer up would be 12% faster, so pairing the folds could save
~0.1 s; prefetching each GEMM block's next rows into L2: no change; the down kernel at 256 threads (914 ms) and 1,024
threads (741 ms) against 512 (707 ms). Read-ahead pools of 2 x 128 also remove the read wait, but take 0.32 GiB (~100
resident experts) from decode.

**`--fast-prefill` (opt-in; the default stays the exact path).** The prefill's BF16 products (the hyper-connection
mixers, the router and the other BF16 projections) on the tensor cores, activations rounded to BF16, F32 accumulation
(`kernels::gemm_bf16_tc`, 128 x 64 tiles, K 64 at a time). Code review 1 alone: the BF16 stage 4.82 -> 0.88 s, the
prompt 16.7 -> 12.7 s. Through the server in the benchmark's order (2026-11-14, one pass each, same session):

| Prompt seconds | Code review 1-3 | Prose 1-3 | Repetition 1-3 | Answers equal to v0.1.0's |
| --- | --- | --- | --- | ---: |
| Default (exact) | 17.00 / 16.88 / 16.81 | 18.36 / 18.37 / 18.44 | 18.38 / 18.35 / 18.38 | 9 of 9 |
| `--fast-prefill` | 13.13 / 13.03 / 12.97 | 14.47 / 14.47 / 14.44 | 14.43 / 14.39 / 14.39 | 2 of 9 |

Its error against the exact prefill on the nine benchmark prompts (chunks of 1,024, 16 tokens one at a time): logits at
the 36 chunk ends within 2.73 (mean |difference| 0.118, KL median 1.6e-3, max 0.23); generated steps while both runs saw
the same tokens within 4.70 (mean 0.096, KL median 1.3e-4, max 0.023). Model parity against the reference: mean KL
0.00158 (the default 0.00211; gate 0.0041). Against the references of 2026-11-16: 0.00179 (the default 0.00143;
gate 0.00328) on the IQ3_S file; on the UD-IQ3_XXS file 0.00430 (gate 0.00596) with one top-1 miss that is not a
near-tie, so it fails there. The answers that change diverge at a near-tie in three of the four checked
(top-2 logit margin 0.002 to 0.09) and at a 0.50 margin in one. Deterministic, and the same at chunks of 4,096, 2,048
and 1,024 (`tools/check_orin.sh` checks 1,100, 550 and 275); `gemm_test` checks each product against the exact sum
within 2^-8 x sum |w x|. Decode is unchanged.

**The window policy** (until 0.8.4; [0.8.5](#qwens-updated-draft-layer-and-the-window-policy-085) learns acceptance
per depth and a cost line). It picks how many drafts to verify from learned acceptance by draft probability and the
measured cost of each width. Variants, one process at 15,500 experts with the new defaults, total review time:

| Policy | Review | Prose | Repetition |
| --- | ---: | ---: | ---: |
| Fresh per request (default) | 23.82 s | 24.79 s | 16.77 s |
| Carried across requests (an earlier A/B, before the window kernels) | +8.4% | | |
| Carried, and drafting stops once a draft would not be verified (the same earlier A/B) | +11.6% | | |
| Fresh, drafting stops once a draft would not be verified | +2.7% | -0.6% | -1.1% |
| Carried acceptance rates, costs from the seeds each request | +0.3% | +0.1% | -0.6% |
| One draft wider every 16th window | +0.8% | -0.3% | +0.4% |

A carried policy locks at one draft a window: it updates the cost only of the width it uses, so the stall-heavy wide
windows of the first request keep wider widths expensive forever. The default stays a fresh policy per request.

**Where drafting time goes** (review 2, graph mode, events): a draft step is 1.69-1.72 ms of GPU time and 1.74 ms of
wall time, so launches and syncs cost ~0.05 ms. A full draft pass reads the layer's weights once for one column: head
rows 0.53 ms, attention and its projections 0.46, the three mixers 0.37, experts 0.28, input 0.15. A window drafts ~2.7
times and verifies ~2.2 drafts. After a window with a rejected draft the trunk's commit runs on the same stream first
(~0.6 ms a window that the draft's timer counts). The prompt's draft K/V pass took 0.96 s of each 4,096-token prompt as
one-column passes.

**Old against new defaults through `torch_server`** (the benchmark's order, free fill, one build with the window
kernels; old: `--swaps 32 --draft-head-rows 40960`, TORCH_SWAP_WHEN_FULL=0; the v0.1.0 release's own build as the third
arm; order A B C C B A), total decode time and median tok/s:

| Pass | Resident | Review | Prose | Repetition | First token |
| --- | ---: | --- | --- | --- | ---: |
| A old defaults | 16,677 / 16,517 | 24.45 / 24.33 s, 32.76 / 32.41 | 24.12 / 24.18 s | 17.18 / 17.33 s | 19.4 s |
| B new defaults | 16,619 / 16,602 | 22.93 / 23.28 s, 35.31 / 34.64 | 24.25 / 24.07 s | 16.21 / 16.15 s | 19.3 s |
| C v0.1.0 | 16,347 / 16,219 | 24.92 / 25.34 s, 32.36 / 31.52 | 24.67 / 24.73 s | 17.78 / 17.63 s | 19.5 s |

The new defaults: review -5.3% against the old ones on the same build and -8.0% against v0.1.0 (C loaded ~300 fewer
experts), prose 0.0% / -2.2%, repetition -6.2% / -8.6%.

**With the chunk buffer lent** (same server harness, B L L B, the board's free memory rose ~1,650 experts between the
pairs, so compare within a pair):

| Pass | Resident | Review | Prose | Repetition | First token |
| --- | ---: | --- | --- | --- | ---: |
| B, not lent | 16,078 | 23.74 s, median 34.34 | 24.59 s, 31.90 | 16.48 s, 48.54 | 19.59 s |
| L, lent | 16,358 | 22.90 s, median 36.04 | 23.86 s, 32.00 | 16.10 s, 48.88 | 19.79 s |
| L, lent | 18,241 | 21.72 s, median 37.27 | 23.08 s, 33.16 | 15.27 s, 50.77 | 19.36 s |
| B, not lent | 17,726 | 22.40 s, median 36.31 | 23.64 s, 32.45 | 15.99 s, 50.09 | 19.09 s |

Code review median with every M8 change: 36.04 tok/s at ~16,300 resident and 37.27 at ~18,200.

## Targets

Speed numbers are **goals**. The **gates** a milestone must pass are the correctness and kernel bandwidth checks that
`tools/check_orin.sh` runs ([development.md](development.md)). A milestone may close below a speed goal with the measured number written in its pull
request; it may not close with a failed gate.

| Milestone | Code review | Prose | Repetition | Prompt tok/s at 4,096 |
| --- | ---: | ---: | ---: | ---: |
| M3, autoregressive | 30 (gate: >= 27) | | | |
| M4, verify windows + MTP | 45 | | | |
| M5, copy mode + residency | 50 | 40 | 100 | |
| M6, long context | | | | 1,000 (about 4 s to the first token); reset to ~350 |

M4 measured 37.2 on code review against its goal of 45; the goal carries to M5.

M5 measured 38.2 on code review against 50, 41.3 on prose against 40 and 56.0 on repetition against 100. The
review and repetition goals carry forward with the int8 tensor-core kernels, which move to M6.

M6's prompt goal of 1,000 tok/s at 4,096 was reset in writing to ~350 once the int8 kernels were measured. M6
measured 231 (17.7 s for the race's 4,096-token review prompt, 2026-11-13): missed.

M3's 30 tok/s is 86% of the physical ceiling across roughly a thousand launches, which is why its gate is 27:
that is ambitious [est]. M3 measured 25.4 on code review (25.7 prose, 24.3 repetition) and merged below its gate by
the maintainer's decision; the gate carries to M4.

# Changelog

All notable changes are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and versions follow [Semantic Versioning](https://semver.org/).

## [0.9.4] - 2027-01-01

### Added

- `torch-server --allowed-hosts NAME ...` allows more `Host` names on a loopback address, for a proxy that passes
  its caller's `Host` on (`'*'` turns the check off), and `--max-body-mib` sets the largest request body (default
  16 MiB) (#61).

### Changed

- Muse Glimmer 1.5 UD-Q4_K_XL drafts with a 4-bit block drafter: its product matrices in Q4_K on the model's own grid
  (one scale and one min per 256 values), which the window kernels' 4-bit tiles multiply. It keeps about as many drafts
  as the Q8_0 drafter and takes 16.6 ms a window instead of 26.4: the README's race 32.3 -> 34.2 tok/s, six prompts of
  our own 42.1 -> 45.5 (sampled 36.9 -> 38.6); 1.23 GiB less memory. `tools/make_glimmer_draft.py` writes it from the
  repository's BF16 drafter, and `scripts/install.sh --quant Glimmer-UD-Q4_K_XL` builds it. The generated tokens are the
  same as without drafts. The Q8_0 drafter file still loads.
- A prompt longer than the context is refused with "The prompt of N tokens exceeds the available context size of M
  tokens.", wording that agent clients look for to shorten a session (#60).

### Fixed

- Tool-call arguments written as `True`, `False` or `None` count as `true`, `false` and `null` where the schema
  allows a boolean or null; before, they stayed strings (#62).

## [0.9.3] - 2026-12-30

### Added

- `n` up to 128 on `/v1/chat/completions`: choice i is the answer the request alone gives (greedy choices are one
  run; sampled choice i uses seed + i), sampled choices run at once in free slots, and `usage` counts every choice
  ([server.md](docs/server.md)).
- `logit_bias` on `/v1/chat/completions` (OpenAI's format: up to 1,024 token ids, -100 to 100 added to the raw
  logits before the token is chosen). Such a request decodes one token at a time; log-probabilities stay the raw
  model's. C API ABI 11: `logit_bias_ids`, `logit_bias_values` and `n_logit_bias`. Requests without a bias give the
  same tokens and logits as before.
- `POST /v1/completions`: a prompt (a string or token ids) as it is, without the chat template, with max_tokens,
  sampling, stop, seed, n, logit_bias, streams, legacy `logprobs` and `echo` ([server.md](docs/server.md)).
- `GET /metrics` with the new `--metrics` flag (off by default): requests, engine runs, prompt, cached and generated
  tokens, prefill and decode seconds, slots, busy slots and queue length in Prometheus' text format, never request
  content.

### Fixed

- `torch_engine_cancel()` ends a speculative request before its next window's pass, once that window's drafts are
  made, instead of after it: a cancel let up to one more window of tokens through (about 30 with Glimmer's block
  drafter). Uncancelled requests give the same tokens and logits.
- The server's exported tokenizer folder is removed on SIGTERM (a systemd stop) as well as on a normal exit, and a
  start removes the folders of servers that were killed outright. Before, every stop left about 12 MB in the
  temporary directory.

## [0.9.2] - 2026-12-29

### Added

- `logprobs` and `top_logprobs` (0 to 20) on `/v1/chat/completions`, in answers and streams: each token's
  log-probability under the model, from the raw logits before temperature, penalties, sampling filters and a grammar
  ([server.md](docs/server.md)). C API ABI 10: `on_logprobs`, `top_logprobs` and `logprobs_from`. The tokens are the
  same with it on or off, and a request without it runs as fast as before; with it on, drafted decoding is up to
  about 3% slower at `top_logprobs` 20.
- `reasoning.max_tokens` limits thinking: at the limit the server writes `</think>` and the answer follows
  ([server.md](docs/server.md)). Not for Muse Glimmer 1.5.

### Fixed

- Qwen4-35B-A3B answers keep `<think>`, `<tool_call>` and the other format tags where the server shows what the model
  wrote: a malformed or cut-off call, a call with `tool_choice` `none` or without tools, a tag inside the reasoning,
  in answers and streams alike. Its tokenizer marks those tags as special, and they came back as nothing.
- The server tests pass with Qwen4-35B-A3B's and Muse Glimmer's tokenizers, and CI runs them with both; the C API test
  runs on every model.

## [0.9.1] - 2026-12-28

### Added

- Each answer carries `timings` (cached and read prompt tokens, prompt and generation time and speed), in the
  response and in a stream's finish chunk ([server.md](docs/server.md)).
- C API ABI 9: `torch_engine_params.continues`. A request whose ids are its slot's last request followed by written
  tokens takes that slot and reads only the new tokens, instead of reading its generated tokens in again. When no free
  slot holds the sequence, it reads them in again as before.
- `TORCH_PREFILL_STAGES=1` prints GPU time per block, and `torch_bench_experts` times one layer's routed prompt
  launches on synthetic weights.

### Changed

- Forced tool calls and JSON answers after thinking continue in place: the pause after `</think>` on Qwen4-35B-A3B
  UD-Q6_K_XL went from 6.1 s to 0.04 s for 1K tokens of reasoning and from 49.2 s to 0.05 s for 8K, with the same
  tokens.
- Faster prompts on Qwen4-35B-A3B: the routed gate and up kernel (16 warps, staggered experts, from 768 columns),
  DeltaNet's recurrence (keys kept in registers), gated norm (a warp a head) and convolution (a warp a head, sliding
  columns), the activation quantize (four blocks a warp) and the mixer up rows (the residual loaded with the
  activations). The README command's prompts run at 1,171 tok/s instead of 1,079 (+8.6%), and 1,203 instead of 1,106
  with `--fast-prefill`; GSQ-RCO IQ3_XXS prompts at 1,052 instead of 989, and Qwen3.8-Flash-Next prompts are about
  2.5% faster. The outputs are the same, bit for bit.

## [0.9.0] - 2026-12-21

### Added

- Muse Glimmer 1.5 30B (`muse-glimmer`, its Q8_0 and UD-Q4_K_XL files), text only, in `torch run`, the C API and the
  server: a dense forward pass beside the hybrid models' (its 39 sliding-window blocks and 13 full-attention blocks, the
  attention gate, the norms after each block, the head's softcap), windows of 1 to 8 columns and prompt chunks, each
  bitwise the one-column result. New kernels (`kernels/window`): Q8_0 matrices, and Q4_K ones whose super-blocks keep
  one scale and one min, re-laid at load for the int8 tensor cores and multiplied by 1 to 64 columns, or by a whole
  prompt chunk in one launch (`chunk_q4`, `chunk_q8`: on a 3,235-token chunk's products 47.5 TOPS for UD-Q4_K_XL and
  26.1 for Q8_0, against 33.8 and 14.9 in slices of 64 columns); attention for 128-dimension heads over the whole
  context or a window on the F16 tensor cores, a prompt chunk's in one launch (`chunk_attention`: 3,235 columns from
  position 0 in 6.40 ms with full attention and 5.85 ms with a window, against 8.84 and 8.35). Also the query and key
  norms with the rotation and the K/V store in one launch, a block's closing norm with the residual add and the next
  norm in one launch, and the logit softcap. See [docs/glimmer.md](docs/glimmer.md).
- `scripts/install.sh --quant Glimmer-UD-Q4_K_XL` (or `Glimmer-Q8_0`) installs Muse Glimmer 1.5's file and its block
  drafter from `unsloth/Muse-Glimmer-1.5-30B-GGUF` at a pinned revision, sha256-checked
  ([docs/model-files.md](docs/model-files.md#muse-glimmer-15-30b)).
- `torch inspect --export-tokenizer` writes the `inkling2` tokenizer (Muse Glimmer's).
- The server reads Muse Glimmer's messages: reasoning, content and tool calls by recipient, its `reasoning_effort`
  levels, its stop tokens and the model card's sampling defaults; a named `tool_choice` forces a call, and
  `response_format` gives a JSON answer (one grammar over its messages). Tool results keep their `tool_call_id` and
  `name`, and calls in the history their `id`, which its template needs to name each result's function.
- Speculative decoding for Muse Glimmer 1.5 with its DFlash-2 drafter file (`torch run --draft FILE --spec D`, D up to
  15, and the server's `--draft`; one slot): the model copies the residual entering five of its blocks
  (`Options::taps`), and the drafter proposes a lattice of tokens a pass from them; each window verifies a tree of its
  31 likeliest drafts in one checked chunk and keeps the path the model's own predictions accept. The output is
  unchanged, greedy and sampled; on the UD-Q4_K_XL file and review-1 of the speed prompts, 4.18 tokens a window and
  31.9 tok/s. See [docs/glimmer.md](docs/glimmer.md).
- `tools/model_report.py`: what a GGUF model asks of the engine, from its header alone: its tensors by role, the
  formats the engine does not dequantize, the bytes a generated token reads, KV bytes by block kind, the memory fit at
  a context, the decode roofline for windows of 1 to 16 tokens, the prompt FLOPs a token and the named control tokens;
  with `--values`, the range of every 1-D tensor by role, read from the whole file; `--template FILE` writes the chat
  template ([development.md](docs/development.md#inspecting-a-model-file)).
- The README's nine speed prompts as text (`bench/speed/prompts.json`) and `bench/speed/make_tokens.py`, which writes
  them for any model with its own chat template and tokenizer; `bench/speed_table.py --prompts DIR` runs them, and
  `--draft` is optional. Qwen4-35B-A3B's files are unchanged: the tool writes them byte for byte. A template that
  writes today's date gets a fixed one ([benchmarking.md](docs/benchmarking.md#the-readmes-speed-table)).
- `tests/tools/tokenizer_export_test.py --against BASE_TOKENIZER_JSON DIR`: a model's exported tokenizer against its
  base model's tokenizer.json, for any model and without goldens: the vocabulary, every id's decoding, and the ids of
  the test's texts and chats and of the speed prompts ([development.md](docs/development.md#inspecting-a-model-file)).
- `bench/tune_kernels.py`, a kernel tuning harness for any model: every matrix of the file at verify-window widths 1 to
  64 and on prompt chunks of 256 to 4,096, in GB/s, TOPS and as a share of its roofline, saved as JSON and compared with
  a saved baseline. `torch_bench_kernels` gains `--matrices` (every 2-D weight alone on the kernel its format takes, for
  any architecture), windows wider than 8 columns there, and `--prefill N` (`gemm_q8` on a chunk of N columns)
  ([development.md](docs/development.md#benchmarks)).
- [adding-a-model.md](docs/adding-a-model.md): the steps from a new GGUF file to a README row, each with its
  acceptance check.
- `torch inspect --check`: reads a model's config and binds every weight by name and shape as loading does, without
  the GPU, so a file the loader refuses fails in under a second
  ([development.md](docs/development.md#inspecting-a-model-file)).

### Changed

- `gemv_q8` runs a window whose activations do not fit shared memory as several launches, each column bitwise its own
  as before. No shape of the Qwen models is affected.
- The adaptive window policy takes up to 15 drafts (was 7); the Qwen models' requests still ask for 5 or 7.
- `tests/model/make_reference.py` accepts a step where a token `ignore_eos` bans (each end-of-generation token, which
  the server's response lists) is the most likely: the server then takes the next token. `parity.py compare --prefill
  N` reads each prompt in prefill chunks of N tokens and only the continuation in windows (long prompts on a dense
  model). `make_reference.py --forced` scores the server on an existing reference's own continuation, one token a
  request, so two runs of the reference compare at every position.
- Prompts of the GSQ-RCO IQ3_XXS file run faster. Its routed experts (IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and
  IQ3_S) take the prompt kernels that Q6_K experts take: one for the down rows of 512 values, in which every lane holds
  one unit of a row, and one launch for gate, up and SwiGLU. On review-1 (4,107 tokens) the experts take 1,080 ms
  instead of 1,594 and the prompt 3.98 s instead of 4.51; the README command's prompts run at 989 tok/s instead of 876,
  and 1,032 instead of 911 with `--fast-prefill` (the release gates of 0.9.0 and 0.8.20). The outputs are the same, bit for bit.
- Faster verify windows on Qwen4-35B-A3B. Q8_0 matrices whose rows hold a multiple of 1,024 values (Qwen4's 2,048
  and 4,096) use one kernel at every window of 2 to 8 tokens: the eight-column kernel, run in only the blocks that
  stay resident, each looping over the rows. It replaces a kernel of two rows a warp that slowed at 3, 4, 7 and 8
  tokens. `ssm_out` and `attn_output` (2048x4096, 41 launches a window) take 56.7 us at 4 tokens instead of 72.7, and
  59.4 instead of 82.4 at 7; the output head takes 3,058 us at 4 tokens instead of 3,477. A window's kernel time
  falls 1.07 ms at 4 tokens (3.0%) and 1.32 ms at 7. At 6 tokens the two matrices take 58.5 us instead of 57.3
  (0.05 ms a window) and the head saves 0.11 ms. Every column is still bitwise its one-column product. With the
  README command, two runs of each build against 0.8.19's, review decodes 77.4 tok/s instead of 76.6 (+1.0%), prose
  73.6 instead of 72.2 (+2.0%) and repetition 402.3 instead of 398.2 (+1.0%), and four slots together 103.7 instead
  of 102.3 (+1.4%). The tokens are the same.
- Sampled answers on Qwen4-35B-A3B keep more of their drafts. `draft-vocab.txt` can list extra ids after a line
  `+`, which the draft head scores after the list's rows. Qwen4-35B-A3B UD-Q6_K_XL's list keeps its 40,960 rows and
  adds 442 ids common in sampled thinking text; its calibration README lists them, and the 13 left out because they
  would change the speed prompts' drafts. Sampled answers decode 3.0% faster at temperature 0.6 and 3.1% at 1.0, and
  the README's speed prompts draft as before. The outputs are the same, bit for bit.

## [0.8.20] - 2026-12-20

### Changed

- The GSQ-RCO IQ3_XXS file decodes faster: its experts (IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S) run in
  the two fused launches Q6_K experts use, with the format's grid in shared memory. On review-1 the experts take 4.35
  ms a window instead of 5.46 one token at a time, and 16.82 instead of 21.15 at eight columns. The README command
  decodes 89.6 tok/s on code review (79.6 in 0.8.18's release gate), 79.3 on prose (72.7) and 240.2 on repetition
  (227.5); a sampled server at temperature 1.0 writes 101.4 tok/s instead of 94.1 and thinks at 72.9 instead of
  67.4. The tokens are the same.
- Greedy command-line runs of the GSQ-RCO IQ3_XXS file find each token's highest score with fewer weight reads, as
  Q8_0 output heads already did: a 277 MiB index of its Q6_K head (the four leading bits of each weight and both
  scales) bounds every row's score, and only the rows that could still win are read in full. On review-1 the head
  takes 1.68 ms a token instead of 2.54 one token at a time, and 2.42 ms instead of 3.98 in windows of six columns.
  The tokens are the same.
- Prompts of the GSQ-RCO IQ3_XXS file and of Qwen3.8 IQ3_S run faster. The file's K-quant and IQ4_XS rows of 2,048 and
  4,096 values (its attention and DeltaNet matrices) take the wide prompt kernel that Qwen3.8's rows of 2,560 and
  6,144 values took, and Q4_K and Q5_K rows keep each scale's product with `d` and each minimum's with `dmin`, which
  are exact in F32, so a unit's formula takes 4 F32 operations instead of 7. On review-1 (4,107 tokens) the file's
  dense matrices take 1,363 ms instead of 1,728 and the prompt 4.50 s instead of 4.88; its prompts in the README
  command run at 876 tok/s instead of 813, and 911 instead of 842 with `--fast-prefill` (0.8.18's release gate).
  Qwen3.8's dense matrices take 2,273 ms instead of 2,448. The outputs are the same, bit for bit.

## [0.8.19] - 2026-12-18

### Added

- JSON answers: `/v1/chat/completions` takes `response_format` `json_object` and `json_schema`, and the answer's
  content is then JSON of that schema unless `max_tokens` cuts it. Before each token the server works out the tokens
  that can continue the JSON with llguidance (a new server dependency, pinned with hashes), and the engine draws only
  from those, one token at a time. With tools the answer is tool calls when the model starts one (text it writes
  first is not returned), else the JSON. With thinking on, the JSON follows the model's reasoning. See
  [docs/server.md](docs/server.md#json-answers).
- C API ABI 8: `torch_engine_params.allowed`, a callback that gives the tokens a request may draw next, told the token
  the request would draw without them. The library still takes the struct sizes of ABI 1 to 7, and requests without
  the callback run as before.

## [0.8.18] - 2026-12-18

### Added

- Qwen4-35B-A3B GSQ-RCO IQ3_XXS from ISTA DASLab as an install choice: `scripts/install.sh --quant Qwen4-IQ3_XXS`
  (40.2 GB with its vision encoder and UD-Q6_K_XL's draft file). Its routed experts take 1.75 to 3.44 bits per
  weight, a format per layer, so a generated token reads 2.27 GB against UD-Q6_K_XL's 3.36. With the README's command
  and this release it decodes 79.6 tok/s on code review and 72.7 on prose, against UD-Q6_K_XL's 76.7 and 72.2, but
  reads prompts at 813 tok/s against 1,080 and decodes repetition at 227.5 against 399.5: its answers follow copied
  passages less often. On the parity prompts its mean KL from UD-Q8_K_XL is 0.0547, against UD-Q6_K_XL's 0.0126.
- The IQ2_XXS, IQ2_XS and IQ1_M formats, which the routed experts of ISTA DASLab's GSQ-RCO IQ3_XXS Qwen4-35B-A3B
  use: CPU dequantization, the decode and prompt kernels, and parity tests. The other formats' kernels are unchanged:
  every shipped file's output is the same, bit for bit.

### Changed

- Speculative windows on Qwen4-35B-A3B take less time, with the same tokens. The draft layer finds its winning row
  from four-bit bounds (its head 0.53 to 0.33 ms a step). The sampler draws a small top-k from the values near the top
  alone (0.49 to 0.31 ms for a 4-column window at top_k 20). The host reads a window's PLE rows while the GPU runs
  layer 0. A window with drafts leaves its recurrent state to the replay of its kept columns, which runs beside the
  drafting.
- On the Jetson AGX Orin, compared with 0.8.16 in alternating runs: the README race was +4.0% on code review, +3.7%
  on prose and +1.3% on repetition. Sampled thinking text through the server (temperature 0.6, top_p 0.95, top_k
  20) was +4.2% and +4.3% on two seeds, and +5.5% after a 131,141-token prompt. One token at a time was about +1.2%
  and four slots together +1.8%. Prompt times did not change. Every request generated the same tokens as with
  0.8.16. See the [measurements](docs/performance.md#cheaper-speculative-windows).

## [0.8.17] - 2026-12-18

### Added

- `tool_choice` `required` and a named function (`{"type": "function", "function": {"name": NAME}}`) in
  `torch_server`. Before, both were refused with 400. The server writes the start of the call, `<tool_call>` and
  `<function=` with the name when it is known, and the model writes the rest. With thinking on, the call starts after
  the model's reasoning. Clients that force a call for structured output, such as Instructor and Pydantic AI, now
  work. See [Tool calls](docs/server.md#tool-calls).
- On the Jetson AGX Orin, Qwen4-35B-A3B UD-Q6_K_XL and Qwen3.8-Flash-Next IQ3_S returned the forced call, with
  arguments of the schema's types, in all eight test requests each: thinking on and off, greedy and sampled, streamed
  and not, one tool or two. Requests that force no call run as in 0.8.16.

## [0.8.16] - 2026-12-14

### Changed

- `torch run --quiet` reads prompts in chunks of 4,096 tokens, as the server does, unless `--prefill`, `--window` or
  `--accept` is given. Before, a quiet run without `--prefill` read its prompt one token at a time and left out the
  long copy checks.
- `torch run --spec` on a pinned model file drafts from the shipped vocabulary, as the server does, unless
  `--draft-variants` or `--draft-vocab` is given. Before, every draft step read the whole draft head.
- `torch run` prints prompt times to the millisecond instead of to 0.1 s, so `bench/speed_table.py` can tell the
  README's two prompt columns apart.
- On the Jetson AGX Orin with Qwen4-35B-A3B UD-Q6_K_XL, the command from issue #41 (`bench/run_workloads.py` with
  only the draft file, `--spec 5 --spec-policy adaptive-stop` and `--swap 32`) went from 56.4 / 55.1 / 125.1 to
  70.3 / 68.2 / 342.8 generated tokens per second on code review, prose and repetition. Every request generated the
  same tokens as 0.8.15, greedy and sampled. See the
  [measurements](docs/performance.md#measurements-for-torch-runs-server-defaults).

## [0.8.15] - 2026-12-13

### Changed

- Torch processes fresh Qwen4 prompts faster. It reuses identical input calculations within a prompt and prepares
  draft keys and values in larger groups. It also reduces memory reads for attention and expert calculations.
- Torch checks a complete matching passage in one pass when that passage can finish a greedy reply. The main model
  still verifies every token. For eligible quiet command-line runs, Torch uses upper bounds to exclude output rows
  that cannot win. It uses the original weights for all remaining rows. Sampling keeps the full score calculation.
- On the Jetson AGX Orin, Qwen4-35B-A3B UD-Q6_K_XL processed 1,067.48 fresh prompt tokens per second, up 10.88%
  from 0.8.14. Generation improved by 5.64% on code review, 4.95% on prose and 175.91% on repeated text.
  All 4,608 timed output tokens matched 0.8.14. A separate test matched every byte of the prediction scores
  at 2,304 positions. See the [test settings and results](docs/performance.md#measurements-for-the-new-prompt-calculations-and-score-search).

## [0.8.14] - 2026-12-11

### Added

- Model files whose vector tensors (norms, a PLE convolution) are stored as BF16 now load: the engine widens them to
  F32 at load, exactly, as it does F16 ones. Before, such a file stopped with "the engine expects F32 or F16". The
  shipped files have no BF16 vectors and load and run as in 0.8.13.

## [0.8.13] - 2026-12-10

### Changed

- Faster Qwen3.8-Flash-Next prompts, with the same results (the logits of three warm 4,096-token prompts and 16
  generated tokens are byte-identical, and the race prompts generate the same tokens): on IQ3_S a 4,096-token code
  review prompt is read in 11.7 s (0.8.12: 13.3). The BF16 products of a chunk run on wider tiles, a mixer's up
  projection and collapse run in one launch, and the PLE key product fits the chunk workspace; K-quant and IQ4_XS
  dense products of 256 or more columns decode each row's scales once; and prompt attention runs Qwen3.8's 24 heads in
  launches of 8 and 4.
- Faster Qwen3.8-Flash-Next decoding, with the same tokens: a window's routed down products, shared expert down and
  combine run in one launch (the MoE stage of a 1- to 6-column window: 9.4 to 8.8 ms at 1, 32.7 to 27.9 ms at 6), and
  the draft head reads its 2,560-wide rows from the planar layout below 8 slots. Qwen4-35B-A3B runs the same kernels
  as 0.8.12.
- KV lending (`torch_server --lend-kv`) is on by default for the shipped Qwen3.8-Flash-Next files with one slot and no
  `--kv-tokens`: the KV cache's unused tail holds about 4,000 more experts (17,037 resident in the race prompts, 21,094 to 21,750 lent). `--no-lend-kv` turns it off. Prefix
  checkpoints now work at any length with lending: a restore takes back the lent rows it needs.
- Qwen4-35B-A3B prompts are slightly faster (its BF16 indexer and PLE products use the new kernels), same results.

## [0.8.12] - 2026-12-09

### Changed

- Faster Qwen4-35B-A3B prompts, with the same results (the logits of a 4,107-token prompt and 16 generated tokens are
  byte-identical, and the race prompts generate the same tokens): on UD-Q6_K_XL a 4,107-token code review prompt is
  read in 3.92 s (0.8.11: 4.18), and 8,192- and 65,536-token prompts at 1,029 and 946 tok/s (981 and 902). The PLE
  gate runs as one launch a chunk instead of one a token; the mixers' norm writes the quantized input the down and
  inject products read; a mixer's up projection and collapse run in one launch, its inputs fetched ahead into L2; and
  chunks under 1,536 tokens run the routed experts' gate, up and SwiGLU as separate launches, which is faster there.

## [0.8.11] - 2026-12-09

### Added

- Several slots for models whose experts do not all fit, such as Qwen3.8-Flash-Next IQ3_S: a pass serves its
  columns' misses together. With 4 slots of 32,768 tokens paged from 32,768 positions, 4 requests decode 40.4 tok/s
  together against 26.5-30.2 for one alone; each request's tokens are the same as alone, swaps on.

## [0.8.10] - 2026-12-09

### Added

- Paged KV: `torch_server --kv-tokens N` (the C API's `kv_tokens`, ABI 7) gives the slots' K/V rows from one pool of N
  positions, a page of 256 at a time, so `--slots 4 --context 262144 --kv-tokens 131072` leaves 18.5 GiB free after
  loading, as four unpaged slots of 65,536 do, and decodes four requests at 100.8 tok/s together. An idle slot's pages
  go to another request when it needs them, its saved prefixes parked first. Tokens are the same as unpaged.

## [0.8.9] - 2026-12-09

### Added

- Slots of different sizes: `torch_server --contexts 262144,65536,65536,65536` (the C API's `slot_contexts`, ABI 6)
  gives one long slot and three shorter ones; each request takes a free slot that holds it, the smaller first, with
  the same tokens it gets alone. One slot of 262,144 tokens and three of 65,536 decode four requests at
  100.6 tok/s together and leave 15.7 GiB free after loading (four of 65,536: 18.8 GiB).

## [0.8.8] - 2026-12-09

### Changed

- Several requests at once speculate: while others decode, each request drafts and the pass verifies the drafts most
  likely accepted across the requests, with the same tokens; the requests' draft passes run at once. Slots of 65,536
  tokens decode 83.5 tok/s together with two requests (0.8.7: 61.1) and 100.0 with four (82.1); four agent requests
  sharing a saved 21,700-token prompt 77.0 tok/s together (62.8).

## [0.8.7] - 2026-12-09

### Added

- Several requests at once: `torch_server --slots N` (the C API's `slots`, ABI 5) runs up to 8 requests together,
  each in a slot with its own KV cache of `--context` tokens and the same tokens it gets alone, bit for bit; their
  windows share the GPU's passes over the weights. Four slots of 65,536 tokens decode 82.1 tok/s together (one request
  alone: 63.5). Four agent requests that share a 21,500-token system prompt and tools get their first tokens after
  0.9 to 1.8 s once it is saved (one slot: 0.6 to 12.5 s), and the three that start with the first wait for its system
  prompt instead of reading it again. Saved prefixes serve every slot; while others decode, a prompt is read in
  chunks of 512 tokens that take at most about half of the GPU's time
  ([performance](docs/performance.md#several-requests-at-once)).

### Changed

- Long copied passages run their wide checks sooner, with the same tokens: a passage is cut before its first stop id
  instead of skipped, the windows that continue it count whether they drafted or copied, and the gate starts at 24
  copied tokens (it was 48). Rewriting a 2,300-token file through the server: 303.5 tok/s sampled (0.8.6: 239.4),
  320.0 greedy (249.7); adding type hints 148.1 (130.1); new code and thinking unchanged
  ([performance](docs/performance.md#long-copied-passages-start-sooner-087)).

### Fixed

- The server saved only the first system block of a prompt as a reusable prefix. Qwen4-35B-A3B's chat template
  renders the tools and the system message as two blocks, so a new conversation with the same system prompt read it
  again (20,700 tokens: about 22 s); the last leading system block is now saved instead.

## [0.8.6] - 2026-12-08

### Changed

- Faster Qwen4-35B-A3B prompts and decoding, with the same results: the logits of a 4,107-token prompt and 16
  generated tokens are byte-identical to 0.8.5's, and the race prompts and server requests generate the same tokens.
  On UD-Q6_K_XL a 4,107-token code review prompt is read in 4.4 s (0.8.5: 5.6), or 4.2 s with `--fast-prefill`
  (5.4); with speculation the race prompts decode at 69.8 tok/s on code review (62.6), 65.8 on prose (61.3) and 143.2
  on repetition (123.9), and at 41.1 one token at a time (38.4). Through the server, rewriting a 2,300-token file
  runs at 240 tok/s sampled (227) ([performance](docs/performance.md#faster-prompts-and-decoding-086)).
  - Prompts: the Q8_0 matrices of rows of 2,048, 4,096 and 8,192 values keep 64 decoded rows in shared memory for a
    whole column range, each warp running its outputs' whole canonical tree in registers; the routed experts' gate,
    up and SwiGLU run as one launch; attention over the indexer's cells has a kernel for prefill batches that merges
    its chunks itself, and the indexer scores a batch in one launch.
  - Decoding: a window's routed and shared experts take two launches a layer instead of about nine; the expert gate
    builds its tables without a serial pass; the hyper-connection mixers' norm writes the quantized input itself and
    their down projection takes every column in one pass; the draft layer uses the trunk's fused launches and its
    head rows are re-laid at load.

### Fixed

- Q8_0 routed experts (Qwen4-35B-A3B UD-Q8_K_XL) rounded a one-column SwiGLU product differently from the verify
  windows, so greedy output with speculation on could differ from speculation off. The one-column product now rounds
  as the windows do.

## [0.8.5] - 2026-12-07

### Changed

- Qwen4-35B-A3B drafts with Qwen's updated multi-token-prediction layer of December 7, which the installer downloads
  as a file of its own (`mtp-Qwen4-35B-A3B-Q8_0.gguf`, 2.0 GB; the shards stay as they are), and the window policy
  prices windows and drafts anew, with the same tokens. On UD-Q6_K_XL the race prompts decode, sampled, at 59.8 tok/s
  on code review (0.8.4: 53.5), 53.8 on prose (51.2) and 122.2 on repetition (118.5); greedy at 62.4 (54.1), 61.4
  (54.1) and 123.5 (120.1) ([performance](docs/performance.md#qwens-updated-draft-layer-and-the-window-policy-085)).
  - The window policy learns acceptance per draft depth (the first draft, the second, the third and later; a deeper
    depth starts from the shallower one's rate) and prices a window from a cost line fitted to every recent window,
    so a width it rarely chooses no longer keeps a stale seed cost.
  - Shard 1 still works as `--draft`: it drafts with the earlier layer.

## [0.8.4] - 2026-12-07

### Changed

- Faster Qwen4-35B-A3B prompts in chunks of 64 to 256 tokens, with the same results: the routed experts take 16 to
  20% less time (a 4,107-token prompt in chunks of 256: 8.6 s against 9.4). Long copied passages are checked as such
  chunks: on UD-Q6_K_XL a sampled, streamed request that rewrites a 2,300-token file decodes at 277 tok/s (0.8.3:
  259), through a tool call at 254 (238), greedy at 290 (271). Requests that copy little or nothing keep their speed
  ([performance](docs/performance.md#routed-experts-in-chunks-of-64-to-256-tokens-084)).
  - The routed experts' kernels skip the 8-column tiles past a bucket's last column: at 256 tokens a chunk, 59% of
    the experts' buckets hold 8 columns or fewer.
  - The experts' down projection fetches an item's rows as one aligned run instead of a run a row, and the next
    item's first rows cross beside its products.

## [0.8.3] - 2026-12-07

### Changed

- Every request with speculation checks long copied passages, up to 256 positions at once, with the same tokens:
  streamed, sampled and tool-call requests too (0.8.2: buffered greedy text that set `torch.long_copy`). On
  Qwen4-35B-A3B UD-Q6_K_XL a sampled, streamed request that rewrites a 2,300-token file decodes at 259 tok/s (0.8.2:
  118), through a tool call at 238 (114), greedy at 271 (120). Requests that copy little or nothing keep their speed
  ([performance](docs/performance.md#long-copied-passages-for-every-request)).
  - After 48 copied tokens in short checks, a passage is checked in prefill chunks of 64, 128, then 256 positions. A
    sampled request's chunk draws every position with the request's seed, as its windows do.
  - A chunk that meets a wrong token keeps the tokens before it (0.8.2 went back to the state before the chunk and
    fed them again in short checks). It replays each DeltaNet layer over the kept columns from inputs it holds until
    the check: 0.24 GiB more memory when prefill chunks are on.
  - `torch.long_copy` and `TORCH_ENGINE_SPECULATIVE_BUFFERED` are accepted and no longer change anything. Requests
    with a repetition, presence or frequency penalty keep the short checks.

## [0.8.2] - 2026-12-05

### Changed

- Faster sampled decoding, with the same tokens. On Qwen4-35B-A3B UD-Q6_K_XL a sampled request decodes 3-5% faster:
  51.5 and 51.6 tok/s on a 20,131-token prompt with 31 tools (0.8.1: 49.7 and 50.2, seed 7), and DeepSeek Harness's
  three coding tasks ran at 59.7 tok/s (0.8.1: 55.6) ([performance](docs/performance.md#agent-clients)).
  - The sampler applies top-p, min-p and the draw to the top-k tokens alone when top_k is at most 64 (the top-k set and
    the top-p prefix are prefixes of one order): 0.49 ms for a 2-column window with top_k 20 and top_p 0.95, against
    1.17. 24,000 draws over eight settings equal 0.8.1's.
  - In verify windows, Qwen4's Q6_K routed down projections take all of a window's columns in one pass (at most 4),
    its gate and up projections take two rows a lane group from 4 columns, and its merged mixer down projections take
    up to 4 columns in one pass: 1.2 ms less for a 3-column window. Each output is bitwise the same (`gemv_test`, now
    with Qwen4's shapes).
- `torch_bench_kernels` times Qwen4's merged matrices (the DeltaNet input group of four parts and the mixer down
  projections with their inject rows), the 1 GB of a token's 3.36 GB it missed, and its group launch of four parts no
  longer writes past its parts.

## [0.8.1] - 2026-12-05

### Changed

- Sampled requests check copied passages too, as greedy ones did: when the last eight tokens match earlier text, a
  window verifies the next seven tokens of that passage against the request's own draws, so the tokens are the same
  with the same seed. Agent clients sample, and their edits copy the files they read: through DeepSeek Harness on
  Qwen4-35B-A3B UD-Q6_K_XL (three coding tasks, thinking at its highest effort), decoding went from 52.3 to 55.6 tok/s,
  and an answer that copies a file decodes at 106-115 tok/s sampled instead of 59-61
  ([performance](docs/performance.md#agent-clients)).
- Copied passages are found anywhere in the prompt and the answer, not only in the last 16,384 tokens.

## [0.8.0] - 2026-12-05

### Added

- Images for Qwen4-35B-A3B. The server takes `image_url` parts with base64 data URLs in user messages
  (`torch_server --vision mmproj-BF16.gguf`, the model's vision encoder from its repository; `--vision-max-tokens`,
  default 1,024), `torch run` takes `--vision` and `--image` (binary PPM; `tools/prepare_image.py` writes one), and the
  C API takes images in `torch_engine_params` (ABI 4). The installer downloads and verifies the encoder for Qwen4 and
  passes it to `torch-server`. ([architecture decision 15](docs/architecture.md), [server](docs/server.md#images))
  - The encoder runs on the GPU: 0.18 s for a 300-token image and 0.66 s for 972 tokens on the Orin. Its products run
    on the tensor cores with BF16 inputs, its attention with F16 inputs; its rows are closer to a float32 computation
    than the second implementation's.
  - Image tokens take the model's M-RoPE positions in attention, the indexer and the draft layer. A prompt without
    images gives the same logits as before, bit for bit, at the same speed: without `--vision` the rotary kernels are
    0.7.0's code, and the release race decodes 53.9, 53.7 and 115.6 tok/s (0.7.0: 53.9, 53.8 and 115.9; 53.4, 53.7 and
    115.7 in a second run) with the same ids ([performance](docs/performance.md#images)).
  - A saved prompt prefix holds images by a SHA-256 of their pixels: a later turn with the same image reuses the
    state after it, and an image is encoded only when a prompt chunk needs it.
  - Model parity on prompts with images (`tests/model/reference-qwen4-ud-q6_k_xl-images.json`): mean KL 0.029
    against the second implementation, whose own spread on them is 0.024, gate 0.05; greedy tokens agree at 94 of 96
    positions and the other two are near-ties.
- `torch vision` encodes an image alone, for timing and for the encoder's numpy reference
  (`tests/model/vision_reference.py`).
- `torch run --window-last N` feeds a prompt's last N tokens as windows after prefill chunks.
- The server needs Pillow (in `server/requirements.txt`, imported only when an image comes).

## [0.7.0] - 2026-12-04

### Changed

- Faster Qwen4-35B-A3B, with the same tokens. On the Jetson AGX Orin with the nine 4,107-token release prompts
  (262,144-token context), UD-Q6_K_XL decodes 53.9 tok/s on code review (0.6.0: 51.5), 53.8 on prose (51.3) and 115.9
  on repetition (109.4), 38.3 tok/s one token at a time (36.4), and reads the prompt in 5.6 s on code review (7.0) and
  5.8 s on prose and repetition (8.0) ([performance](docs/performance.md#qwen4-35b-a3b)).
- Decoding:
  - The mixers' up projection and collapse share one launch at rank 256 too, as they did at Qwen3.8's 320.
  - Q8_0 matrices that read one input share a launch (DeltaNet's qkv, gate, beta and alpha; attention's q, k and v),
    and the shared expert's Q8_0 gate and up run with their SwiGLU in one.
  - The draft head takes the first 40,960 rows of the Qwen4 file's vocabulary instead of 81,920, since its Q8_0 rows
    are read at every draft step. The server's head takes as many rows as the shipped list has, at most 81,920.
- Prompts:
  - `gemm_q8` takes row counts that are not a multiple of 16 (its last tile repeats the last row and stores only the
    real ones), so each mixer's 4 inject rows run in one launch per chunk instead of one per 8 columns (1.0 s of a
    4,107-token prompt), and they share the down projection's quantized, re-laid input.
  - The short-row kernel (K up to 640, one tree per warp) also takes K up to 512 in Q4_K, Q5_K, Q6_K and Q8_0: the
    experts' down projections, the shared expert's and the mixers' up rows.
- `torch_bench_kernels` times Qwen4's rank-256 mixer up projections as the engine runs them.

### Fixed

- A prompt with many distinct n-grams waited for its PLE rows. The read pool searched its buffers from the first one
  for every read, so a prefill chunk's batch of 4,096 reads tried 8.4 million taken buffers: a 4,107-token prose
  prompt's rows (about 50,000 distinct) took 1.2 s, and Qwen4's PLE layer, its second, waited for them. They take 0.3 s
  on Qwen4 and 0.4 s on Qwen3.8-Flash-Next IQ3_S now, which reads that prompt in 14.1 s (0.5.0: 14.8 s).

## [0.6.0] - 2026-12-04

### Added

- Qwen4-35B-A3B ([model files](docs/model-files.md#qwen4-35b-a3b)): the same `qwen4exp` architecture as
  Qwen3.8-Flash-Next at 40 layers and hidden size 2,048, from unsloth's GGUF files, with all 10,240 experts resident.
  `scripts/install.sh --quant Qwen4-UD-Q6_K_XL` installs the UD-Q6_K_XL file (52.2 GB) and needs no draft build: the
  file's own multi-token-prediction block is the draft layer, and the launcher passes shard 1 as `--draft`. UD-Q8_K_XL
  runs too. On the Jetson AGX Orin 64 GB on 2026-12-04, UD-Q6_K_XL decoded 51.5 tok/s on code review, 51.3 on prose and
  109.4 on repetition (medians of three 4,107-token prompts, 262,144-token context) and read the prompt in 6.6-8.0 s
  ([performance](docs/performance.md#qwen4-35b-a3b)).
- What the engine needed for it: the merged matrices (`attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`) read as
  views of their halves, attention with 8 query heads per KV head, a Q8_0 n-gram table, the `qwen4` tokenizer name,
  and Q4_K, Q5_K, Q6_K and Q8_0 experts in prefill chunks. A merged mixer's Q8_0 inject rows share the down
  projection's launch.
- The server renders chat templates that mark assistant text with `{% generation %}` (Qwen4's), and sends a
  request's `reasoning_effort` as the nearest effort the model's template takes (Qwen4's has low, high and xhigh). The
  Qwen4 file's calibration is a draft vocabulary from its own outputs on the held-out prompts; a model file whose
  experts all stay resident ships no placement.
- `tests/model/make_reference.py` writes a parity reference from the second implementation's server, and
  `tests/model/float_reference.py` computes Qwen4 in float32 from the file's exact weights
  ([development](docs/development.md#model-parity)).

### Fixed

- A shared expert stored as BF16 was skipped: its gate and up projections went to the quantized kernels, which launched
  nothing for BF16. The quantized launches now refuse a format they do not take instead of doing nothing. The Qwen3.8
  files store those projections quantized, so they were not affected.

## [0.5.1] - 2026-11-20

### Fixed

- `scripts/install.sh` from a clone in another folder than the last install stopped at CMake ("does not match the
  source"). It now starts its build folder again when that folder was configured from another source folder.

## [0.5.0] - 2026-11-20

### Added

- Saved prompts, opt-in with `--prefix-memory-gib N` ([Sessions](docs/server.md#sessions)). Conversations that share a
  system prompt and tools continue from a saved prefix, and a conversation resumes its last turn after a client's
  title request. On the Jetson AGX Orin 64 GB on 2026-11-19 (IQ3_S), a new conversation sharing 2,073 tokens showed
  its first output in 2.28 s instead of 8.73 s, and one sharing 10,000 tokens in 2.07 s instead of 38.35 s. A 2 GiB
  reservation keeps about 1,040 fewer experts in memory, and generation on fresh prompts was 0.44-0.86 tokens/s
  slower. Saving to disk needs an explicit directory on a local file system; the engine refuses one that cannot hold
  its files.
- Version 3 of the C API: checkpoint positions, the storage tier a request restored from, and a call that clears saved
  prompts. Callers built for versions 1 and 2 keep working, with their previous meaning of `speculative`.

### Changed

- Speculative greedy requests also check up to 7 tokens copied from earlier input. Only tokens the model itself
  picks are kept, so the output is unchanged. Repetitive text on 2026-11-19: 50.90 -> 70.17 tokens/s on IQ3_S and
  47.56 -> 69.54 on UD-IQ3_XXS.
- Faster exact prompt processing: wide 8-bit rows stream through the prompt products, and short verification windows
  reuse the mixer weights. A 4,096-token code-review prompt: 288 -> 304 tokens/s on IQ3_S and 288 -> 350 on
  UD-IQ3_XXS.

### Known regressions

- Both files keep fewer experts in memory than 0.4.0, and some pauses between output groups are longer (UD-IQ3_XXS
  repetition: the median longest pause went from 126 to 163 ms).

### Verified

- On both files, the 36 benchmark answers (9,216 generated tokens) are identical to 0.4.0, fixed-seed sampling gives
  the same tokens, and model parity passes (mean KL 0.00143 on IQ3_S, 0.00249 on UD-IQ3_XXS). Saved prompts restored
  from memory, from the KV cache and from disk give byte-identical output to a fresh run at 300 to 70,000 tokens.

## [0.4.0] - 2026-11-16

### Added

- The UD-IQ3_XXS model file (docs/model-files.md): four shards, read as one; its calibration folder; its parity
  reference; `scripts/install.sh --quant UD-IQ3_XXS`.
- `HF_ENDPOINT`, when set, replaces `https://huggingface.co` for the installer's shard downloads (a mirror).
- The installer's smoke test prints the model file it ran, and `smoke.log` starts with it.

### Changed

- Model parity has new references and thresholds (docs/development.md, "Model parity"). Each file's short-prompt
  reference puts the experts of 2 layers on the reference's CPU instead of 4, and the threshold is twice the largest of
  three spreads of the reference against itself: 2 vs 4 CPU layers, prompt batches of 512 vs 8, flash attention on vs
  off. IQ3_S: 0.0041 -> 0.00328 (Torch 0.00143); UD-IQ3_XXS: 0.00312 -> 0.00596 (Torch 0.00249). Long prompts get
  their own thresholds: 0.00292 and 0.00542 (Torch 0.00193 and 0.00345). The rule was set after Torch's numbers
  against the old references were known. The reason: the reference's CPU experts round their inputs per 256 values,
  its GPU kernels and Torch per 32, and the old spread mostly measured that difference. `--fast-prefill` passes on the
  IQ3_S file (0.00179) and fails the top-1 rule at one token on the UD-IQ3_XXS file.

### Fixed

- The installer remembers the model file it installed last (`PREFIX/share/torch/quant`) and uses it without
  `--quant`. Before, a plain rerun after `--quant UD-IQ3_XXS` started an 83.6 GB IQ3_S download. The models step
  also writes the server launcher, so the launcher names that file.
- The installer checks the disk once for all missing shards, less what their `.part` files hold, before the first
  download. Before, each shard was checked alone, so a disk with room for the first shards ran out partway.
- A `.part` that is already complete (a run stopped while verifying it) is verified without a new request.
- When a later shard of a split model fails to open, the shard files already opened are closed.
- A model whose F32 matrix holds values BF16 cannot store now gets an error that says to use a supported model file
  (docs/model-files.md).

## [0.3.1] - 2026-11-15

### Fixed

- When its memory estimates at start were exact (little page cache to free while loading), the engine placed
  experts down to its 6 GiB free-memory floor and could end just below it, skipping the 1.5 GiB margin the top-up
  keeps. The placement at start now keeps the margin too.

## [0.3.0] - 2026-11-15

### Added

- Tool calls in `torch_server` (docs/server.md, Tool calls): OpenAI `tools`, `tool_choice` `auto` and `none`,
  `parallel_tool_calls`, and assistant `tool_calls` and `tool` messages in the history. The model's calls come back as
  `tool_calls`, streamed whole (one chunk per call), with arguments typed by each parameter's schema. The server runs
  no tool, and text that is not a call comes back as text. A tool result that holds the text of a control token is
  encoded as plain text. `/v1/models` reports `context_length`. Measured on the Jetson AGX Orin 64 GB on 2026-11-14:
  15 tool requests with thinking off and on gave 15 parsed calls, all of their schema's types, none as text; the
  follow-up turn kept turn 1's prompt (`cached_tokens` 484 of 608); requests without tools give 0.2.0's ids (9 of 9
  benchmark bodies). `tool_choice` `required` or a named function is refused: it would need constrained decoding.
- `reasoning: {"enabled", "effort"}` in a request, as some agent clients send it: another spelling of
  `reasoning_effort` (`enabled: false` turns thinking off); `reasoning_effort` wins when both are given.

### Changed

- A prompt chunk reads its PLE rows on another thread while the GPU runs layer 0, instead of before its first kernel
  is queued. The rows and the output are the same. Through one `torch_server` process on the Jetson AGX Orin 64 GB on
  2026-11-14, with the nine benchmark requests in order, the mean time to the first token went from 14.47 to 14.29 s
  for code review, 15.47 to 15.19 s for prose and 15.43 to 15.11 s for repetition. The ids were unchanged and the decode
  speed was the same.
- A request without `max_tokens` may generate what the context has left, instead of at most 4,096 tokens, as agent
  clients that send none expect (thinking counts against it). `torch_server --max-tokens-default N` still caps it.

## [0.2.0] - 2026-11-14

### Changed

- Faster code review (M8). Measured on the Jetson AGX Orin 64 GB on 2026-11-14 with nine 4,096-token chat requests
  (three code review, three prose, three repetitive text, 256 greedy tokens each) sent in that order to one
  `torch_server` process, F16 KV for 262,144 tokens allocated up front: the code review median went from 32.6 to
  35.0 tok/s with the three new defaults below (31.9 for v0.1.0's own build in the same session), and to 36.0-37.3
  tok/s with the prefill chunk's buffer lent as well. The generated ids are unchanged on all nine requests.
  docs/performance.md, M8, has every measurement.
- New defaults, measured together in one process with 15,500 experts pinned (one ABBA pair): code review decode time
  -7.9%, prose -1.5%, repetition -9.6%.
  - When a window's misses fill the 80-slot staging, the misses held so far are swapped in at that point instead of
    being dropped (CPU copies inside the window; off with KV lending; `torch run --no-swap-when-full` or
    `TORCH_SWAP_WHEN_FULL=0`).
  - 128 swaps a window instead of 32 (`torch run --swap`, `torch_server --swaps`); none during the prompt.
  - The draft head has 81,920 rows instead of 40,960 (`calibration/ed59f920/draft-vocab.txt`).
- Between a prompt's end and the next prefill, the prefill chunk's idle device buffer (1.47 GiB at 4,096 columns)
  holds ~760 more experts: the ones the prompt routed most that are not resident. One server process, two ABBA pairs:
  code review decode time -4.1%, prose -1.6%, repetition -1.4%, time to the first token +0.43 s. `torch run
  --no-lend-chunk` or `TORCH_LEND_CHUNK=0` turns it off.
- Time to the first token through the server: code review 19.7 -> 17.1 s, prose and repetition 19.6 -> 18.7 s. Each
  distinct PLE row is read once per prompt, the draft's K/V-only pass over a prompt chunk runs 8 positions as columns,
  three prefill GEMM changes, and the chunk buffer's reads overlap the draft's last pass.
- Time to the first token on the default (exact) path, through the server in the benchmark's order on 2026-11-14:
  code review 17.3 -> 14.5 s, prose and repetition 18.8 -> 15.5 s, with the same answers and decode speed. In prefill
  the shared expert's gate and up run on the tensor cores, the routed experts' SwiGLU, Q8 and activation re-layouts read
  and write whole rows, the K = 640 down projections run each output's tree in one warp, the resident experts run while
  the SSD reads the rest of the layer's experts, and a product's few rows past its last 64-row tile no longer take a
  tile. Each output is bitwise what it was. `--fast-prefill` gains as much: code review 12.9 -> 10.6 s.
- Window kernels: IQ3_XXS gate and up with the grid's signs applied, short BF16 matrices reading their activations
  directly, and 192-unit dense rows on a whole warp at 3-4 columns: code review's GPU compute -0.5 ms a window at 2
  columns and -1.15 ms at 3.
- Mixers and dense products in verify windows: a mixer's up projection and collapse run as one launch, and the dense
  products at 3-6 columns stage their columns once per resident block. Code review's GPU time per window -0.4 ms at
  width 2 and -1.4 ms at width 4, its most common width; the generated ids are unchanged.
- Experts in lent memory (`--lend-kv` and the chunk buffer) are read through the hedged reads, so a read that stalls in
  the SSD is issued again after 50 ms instead of holding the lend for the driver's 30 s timeout.

### Added

- `--fast-prefill` (torch run and torch_server; `TORCH_FAST_PREFILL=1`; the C API's `fast_prefill`, ABI 2, with ABI 1
  callers' shorter struct still accepted): the prompt's BF16 products on the tensor cores with the activations rounded
  to BF16. Time to the first token on the nine 4,096-token benchmark prompts 16.9 -> 13.0 s (code review) and 18.4 ->
  14.4 s (prose, repetition); not bitwise the default path, so greedy answers can differ (7 of the 9 benchmark answers
  did), deterministic and independent of the chunk size, model parity mean KL 0.00158 (gate 0.0041). Off by default.
- `torch run --resident-total N`: the ranked placement and the top-up after loading stop at N experts in total, to
  compare runs at equal bytes. torch run's generation line also prints the misses' read time and the swaps made when
  the staging filled; `bench/run_workloads.py` records both.
- `TORCH_DECODE_STAGES=1` prints the GPU milliseconds per window by stage and window width.
- `torch run --carry-policy` (the window policy keeps what it learned across `--then` requests) and
  `--spec-policy adaptive-tight` (drafting stops once a draft would not be verified). Both measured slower on code
  review in one process (+8.4% and +11.6% decode time: a carried policy locks at one draft a window), so neither is a
  default.

## [0.1.0] - 2026-11-14

### Added

- `scripts/install.sh` (M7, docs/install.md): checks the Orin, builds into a prefix, makes the server's environment,
  downloads (resumable) or verifies the model shards against `scripts/models.sha256`, builds the draft layer locally
  with its BF16 input checked, and runs a smoke test; needs the model licenses accepted, never uses sudo.
- `calibration/ed59f920/`: the placement (route counts) and draft-head vocabulary for the pinned model files, made from
  the held-out calibration prompts; `torch_server` uses them by default, and the installer installs them.
- `torch_server` (M7, `server/torch_server`, docs/server.md): `POST /v1/chat/completions` streamed or not,
  `GET /v1/models`, `GET /health` over the C API; the model's own template in a sandbox; thinking as
  `reasoning_content`; stop strings across windows; sessions with `cached_tokens`; cancel when the client goes, also
  during the prompt; one engine thread and a queue. CI tests it against a stub of the C API on x86-64 and arm64.
- Milestone M7, first release:
  - The generation loop is a library class, `runtime::Generator` (`src/runtime/generator.h`): the prompt in prefill
    chunks or windows, one-token and speculative greedy decoding, sessions, cancel, and stops on max tokens, stop ids
    or a caller callback. `torch run` is a command line over it, with the same output; `--stop-ids` stops after any
    of the given ids.
  - Sampled decoding (`torch run --temperature ... --seed S`): the sampling kernels draw each token at its position
    with the request's seed, one token at a time or speculatively with the exact accept step (`accept_drafts`), so
    the same seed gives the same tokens either way. The 243 unused padding ids are never drawn; penalties count only
    the request's generated tokens. A request's last speculative window always gets the draft layer's K/V pass, and a
    request cancelled mid-prompt records only what was fed.
  - The C API (`include/torch_engine.h`, `libtorch_engine.so`): open, generate (token ids, a `stable` length, greedy
    or sampled parameters, token and progress callbacks), cancel from any thread, reset, error, stats, close. Status
    codes, no exceptions across the boundary, a struct size in every struct and `torch_engine_abi_version()`. Sessions
    rewind to the end of the previous prompt's stable part or start again (`cached_tokens`); a cancel stops before the
    next window or prefill chunk. The engine is built once, position-independent, for the command line and the
    library, and the library exports only `torch_engine_*`.
  - `torch inspect --export-tokenizer DIR` (M7): `tokenizer.json` and `chat_template.jinja` from shard 1's header,
    equal as parsed JSON to the base model's tokenizer; CI checks it on the real header (job `tokenizer-export`).
- Milestone M6, long context:
  - The model's sparse indexer above 2,048 tokens of context, to 262,144 (`src/kernels/indexer/`): pooled keys, scores
    in a fixed order checked bit for bit against a CPU reference, the top 512 blocks with ties to the lower index, and
    attention over each column's cell list. Up to 2,051 tokens the result is bitwise the dense kernel's.
  - `--context` up to 262,144, the KV cache, pooled keys and scratch allocated and zeroed at start; the budget prints
    the KV cache and indexer keys on their own line.
  - The draft layer attends to the last 16,384 positions from a K/V ring, and `--draft` prompts go in windows like
    any other.
  - `--lend-kv` (`--lend-from P` for tests): the KV cache's unused tail holds more experts until the sequence reaches
    it; output unchanged.
  - Sessions and cancel: `torch run --then` feeds a second request only its new tokens when it extends the sequence;
    `Model::cancel()` stops a request between windows (Ctrl-C, `--cancel-after` for tests); a reset lends the KV
    tail again.
  - Chunked prefill (`Model::prefill`, `torch run --prefill N`, chunks of 1 to 4,096 tokens), every column bitwise
    windows of 8. Dense quantized products on the int8 tensor cores (`kernels/gemm`); BF16 x F32 on the FP32 cores in
    the window order; routed experts grouped by expert, with each layer's non-resident experts read ahead into two
    pinned pools of 64. The chunk's DeltaNet recurrence runs in one launch, and its attention and indexer run in
    batches of 128 columns. `TORCH_PREFILL_STAGES=1` prints GPU time per stage. The race's 4,096-token review prompt
    takes 17.7 s (231 tok/s, 2026-11-13).
  - Sessions over prefill: the state after each chunk is kept (0.11 GiB); an extending request rewinds to it
    (`Model::rewind()`, `Model::prefill_end()`) and prefills the tokens generated since with its new ones, bitwise a
    fresh prefill. `--cancel-prompt-after N` for tests.
  - The run summary's `prompt:` line: the prompt's routed hits, misses and experts read for prefill chunks.
  - `bench/needle.py` (needle in a haystack of synthetic prose), `bench/sparse_attention.cu` (attention cost per
    window, dense against sparse), `tests/model/parity.py` for long prompts (`@FILE` ids, `--window`, `--placement`,
    `--gaps` for the selection's near-ties), `TORCH_DUMP_FROM`.
- Milestone M4, verify windows and speculative decoding:
  - `Model::verify(tokens)` runs 1 to 8 tokens as one window, one CUDA graph per width, and `accept(n)` keeps the
    first n. Every kernel takes the window's columns, and each column is bitwise the one-column result.
  - Window sequence state: attention writes the window's K/V rows and then attends per column in the one-token
    order. DeltaNet walks the window in registers from one state buffer into the other and replays the kept columns
    with the same kernel when a window is cut. The convolution history and the PLE ring are committed after the
    accept decision.
  - Routed experts across the window: one gate launch per layer numbers the window's unique experts. Gate and up run
    once per unique expert over its columns, down once per unique expert (Q2_0 per route), and misses are read once,
    in 128 KiB chunks in parallel.
  - The draft layer:
    - `tools/make_draft.py` builds it from the original checkpoint's MTP tensors with HTTP range reads, as an all-Q8_0
      file or (`--experts iq4`) with IQ4_XS/IQ4_NL routed experts, using this project's quantizers.
    - `model::Draft` runs it on the trunk's stream: a K/V-only pass at prompt and kept positions, then the full block
      and a 40,960-row head subset, as CUDA graphs.
  - `torch run --spec D` generates speculatively (greedy), with `--spec-policy` choosing the window width from
    learned acceptance and measured cost. `--check-draft-kv` checks the draft layer's K/V invariant, and
    `--draft-depth`/`--acceptance-report` measure acceptance per depth.
  - Exact speculative sampling kernels (`sample_columns`, `accept_drafts`) with a distribution test.
  - `--swap N` / `--swap-prompt N`: after each window, missed experts take the slots of the least recently routed
    resident ones. The GPU stamps recency and a GPU copy kernel moves the bytes.
  - Benchmarks: `bench/run_workloads.py --spec-args`, which also records the speculative summary and MemAvailable;
    `bench/draft_acceptance.py`; the kernel harness at 1 to 8 columns.
- Milestone M3, fast decode of one token at a time:
  - Each token runs as one CUDA graph. After each router a gate kernel writes the layer's expert pointer table on
    the GPU from a device map of resident experts; misses go through a mailbox in mapped memory to the expert store's
    I/O thread, so the host never synchronizes inside a token (`src/runtime/expert_gate.h`). Greedy argmax on the GPU.
  - Ranked expert placement from recorded route counts (`--route-counts`, `--placement`, `src/core/placement.h`),
    then topped up after loading from a fresh MemAvailable reading down to the floor plus 1.5 GiB.
  - Hedged reads for expert misses and PLE rows (`src/runtime/hedged_reads.h`): a read still pending after 50 ms is
    issued again, because the development SSD occasionally leaves one uncompleted for 30 s.
  - Kernels: BF16 short rows four per warp with the inject rows in the down projection's launch; one quantized GEMV
    for dense rows and experts alike; grouped launches for matrices that share an input, each input quantized once
    and written as Q8 by the kernel that produces it; split-K decode attention; the residual update fused into the
    next norm; the DeltaNet gates and q/k norm fused into their neighbors; the router ranked by counting.
  - Benchmarks: the three workloads as committed token ids and their driver (`bench/workloads/`,
    `bench/run_workloads.py`), the per-kernel harness (`bench/kernels.cu`) and its gates (`bench/kernel_gates.py`),
    and microbenchmarks for the miss round trip and graph launch costs.
  - `tools/check_orin.sh`: the checks a milestone passes on the Orin before it merges.
  - `torch run --tokens @FILE`; `--quiet` prints the generated ids; `--profile` reports the slowest PLE read.
- Milestone M2, a correct forward pass:
  - The model on the GPU, one token at a time: kernels for every layer operation (`src/kernels/`), each with a
    parity test against a scalar CPU reference; the forward pass (`src/model/model.cpp`).
  - The memory budget, planned from MemAvailable with a 6 GiB floor and printed at start (`src/core/budget.h`).
  - Weights and resident experts in one mapped pinned arena filled by `O_DIRECT` reads of at most 128 KiB; misses
    read synchronously into staging slots behind one pointer table, so output does not depend on residency
    (`src/runtime/`).
  - `torch run` (`--resident`, `--logits`, `--json`, `--profile`); `TORCH_DUMP` and `TORCH_DUMP_DIR` stage dumps.
  - Model parity against a committed reference (`tests/model/`), gated on greedy top-1 agreement and mean KL.
  - Microbenchmarks for GPU reads by memory type and SSD reads by queue depth (`bench/`).
- Milestone M1, foundations:
  - CMake build with the options `TORCH_CUDA`, `TORCH_TESTS`, `TORCH_WERROR`, `TORCH_SANITIZE` and `TORCH_FUZZ`;
    `torch --version` prints the version and git commit.
  - GGUF reader for the model's split files (`src/gguf/`): bounds-checked header parsing, typed metadata access,
    split information, tensor reads with `pread`, and header-only files such as the first 11 MiB of shard 1.
  - CPU reference dequantization of the 13 formats in the model's two shards (`src/formats/`), with the IQ formats'
    codebooks in `src/formats/codebooks.h` under their MIT license notice; [formats.md](docs/formats.md) writes out
    every block layout.
  - `torch inspect [--tensors] [--header-only] [--json] FILE...`.
  - Unit tests, a libFuzzer target for the reader, and synthetic fixtures generated by the project's own numpy
    reference and GGUF writer, with numpy pinned.
  - CI: formatting (clang-format 19.1.7), host tests (GCC 13; Clang 18 with AddressSanitizer and
    UndefinedBehaviorSanitizer; Apple Clang), fixture reproducibility and 60 seconds of fuzzing.
- Project documentation: architecture, performance model, benchmarking and development guides.
- Contribution guide, code of conduct, security policy, issue and pull request templates.
- `docs/model-files.md`: exact names, sizes, revision and verified sha256s of the two model shards; the definition
  of the draft-layer file.
- `NOTICE` (model licenses) and
  `.github/CODEOWNERS`.

### Fixed

- Hedged reads could hang a batch that takes longer than the hedge delay: reads queued behind the others counted as
  late, and once the spare buffers were taken a hedge waited for one while nothing freed the losers' buffers. A read
  is now late only after a worker has had it for the delay, and a hedge waits for a free spare without holding up the
  batch.

### Changed

- Expert placement from the routing of generated tokens: `--route-counts` records only the tokens generated after the
  prompt, and `run_workloads.py --calibrate` generates 256 tokens per held-out prompt. Code review +4.7% (median of
  three, one session) with the memory a 262,144-token context will take; generation misses fall 40-90%.
- Milestone M5, host time per window:
  - A verify window's PLE rows are read in one batch of parallel reads, and a single-chunk read wakes one read worker
    instead of all of them: PLE time per token 1.05 to 0.32 ms.
  - A window's commit launches as one CUDA graph per (state parity, kept columns, replay case): 0.30 to 0.02 ms of host
    time per window. `TORCH_HOST_STAGES=1` prints the host time per window by stage.
  - Code review 38.2, prose 41.3 and repetition 56.0 tok/s (2026-11-09); one token at a time back to within ~1% of M3.
- Architecture after the 2026-11-03 design review: a written memory budget with a KV cache that grows with the
  sequence; per-layer CUDA graph segments with a pointer table for resident and staged experts; 1-4 columns in
  registers plus an int8 tensor-core path for 5-16 with one canonical reduction order; double-buffered DeltaNet
  state with operand replay; F16 KV cache (int8 dropped from M6); prefill, session reuse and cancel; the draft-layer
  file; tokenizer, chat template, sampling and exact speculative sampling; a numerics and determinism policy.
- Corrected the model description from the file's header: the indexer selects 2,048 cells (512 pooled blocks), the
  format list includes Q8_0 and F16, the n-gram table is IQ4_NL, RoPE is stored as M-RoPE sections, the file has no
  MTP tensors. Vision is a non-goal.
- Milestone gates separated from speed goals; benchmark reports include the slowest window and a committed result file.

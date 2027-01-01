# Muse Glimmer 1.5

Torch runs Muse Glimmer 1.5 30B (`muse-glimmer` in GGUF) from its Q8_0 and UD-Q4_K_XL files, text only: `torch run`,
the C API and the server. This page says how the engine fits a dense model with two kinds of attention block, what
was checked, and what was measured. [architecture.md](architecture.md) describes the engine around it.

## The files

- `Muse-Glimmer-1.5-30B-Q8_0.gguf`: one file of 29,612,982,336 bytes, GGUF version 3, 731 tensors (418 Q8_0, 313
  F32), 37 metadata keys, tensor data from byte 13,137,984. Weights 29.6 GB, of which the output head 1.43 GB and the
  token embedding 1.43 GB (the CPU reads one row of it per token).
- `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`: one file of 15,686,273,120 bytes, GGUF version 3, 731 tensors (418 Q4_K,
  313 F32), 35 metadata keys, tensor data from byte 13,123,680. Weights 15.7 GB, of which the output head and the
  token embedding 0.76 GB each. Every Q4_K super-block of its matrices keeps one scale and one min for all 8 of its
  sub-blocks, which the engine checks at load.

## The model

52 blocks, hidden size 6,656, vocabulary 202,048 (200,000 BPE tokens and 2,048 added ones).

- **Embedding.** The token's row, then an RMS norm without a weight (eps 1e-5).
- **Blocks.** Each block is attention then a SwiGLU FFN (19,968 wide), each between two RMS norms: a weighted norm
  before it (eps 1e-5) and one after it (eps 1e-8) before the residual add.
- **Attention.** 32 query heads and 2 KV heads of 128 dimensions. Each head's query and key get an RMS norm (eps 1e-5)
  with the file's weights: the constant 3.87 for queries (the model's query scale, folded in) and ones for keys.
  Blocks 3, 7, ..., 51 (13) attend to the whole context and have no position encoding. The other 39
  attend to their last 2,048 positions and rotate pairs (2i, 2i + 1) of all 128 dimensions by position x 500,000^(-2i
  / 128). The output is gated per element: o x sigmoid(W_gate x), with W_gate a projection of its own. Scale
  1/sqrt(128).
- **Head.** An RMS norm with a weight (eps 1e-5), the output projection, then logits = tanh(z x 0.19611613 / 20) x 20.

## How Torch runs it

One engine: Glimmer is a second architecture in `Config` (`Config::dense()`), with its own forward pass in
`src/model/model.cpp` (`dense_layers`) beside the hybrid models' layer loop, which it does not touch. Everything around
the layers is shared: slots, CUDA graphs per window width, prompt chunks, sampling, sessions and saved prefixes, copy
checks, the C API and the server. The expert store, the PLE reader and expert lending have nothing to do for a dense
file and are not built.

- **Windows.** 1 to 8 columns run as the engine's window graphs; a wider window (a copy check) runs as a prompt
  chunk. Each column's result is bitwise the one-column result (`tests/parity/window_test.cpp` for the kernels,
  `torch run --window` for the model).
- **Prompts.** Chunks of up to 4,096 tokens. A tiled product takes the whole chunk in one launch (`chunk_q4`,
  `chunk_q8`, and for the FFN's gate and up with SwiGLU `chunk_swiglu_q8`: output tiles of 128 rows by 128 columns,
  each output summed in the window kernels' order). A chunk of 128 or more columns takes its attention in one launch
  too (`chunk_attention`: blocks of 8 columns by KV head stage each 128 positions of the cache once for all 8); a
  narrower one keeps `window_attention`, which splits the keys over the SMs. Either way a chunk's result is bitwise the
  windows'.
- **Products** (`kernels/window`). At load every Q8_0 matrix, and every Q4_K matrix whose super-blocks each keep one
  scale and one min, is re-laid in place into tiles for the int8 tensor cores. The window kernels multiply a tiled
  matrix by 1 to 64 columns, each output summed in one fixed order (`window.h` states it), so no width changes a bit.
  A Q8_0 matrix takes its input in blocks of 32 values, a Q4_K one in blocks of 256, each block with one scale. The
  FFN's SwiGLU runs inside the gate and up launch (Q8_0) or inside the quantization of the down product's input (Q4_K).
  Any other matrix keeps the engine's other kernels.
- **Attention** (`window_attention`, and `chunk_attention` for a prompt chunk, both in one order): on the F16 tensor
  cores, the cache in 128-position chunks folded in ascending order within 2,048-position super-chunks, then the
  super-chunks the same way, and the gate at the end. Queries and the softmax weights are rounded to F16 and the
  exponentials use the GPU's `ex2.approx`, as a flash attention kernel computes them; `window.h` gives the order. It
  also writes its output as the Q8_0 output product's input.
- **KV cache.** Both kinds of block keep F16 K and V rows for every position, 53,248 bytes a token over the 52 blocks;
  the sliding blocks read only their last 2,048 rows. So rewinds, sessions, saved prefixes and paged KV work as for the
  other models.
- **New kernels.** `kernels/window` (the products and the attention above). `kernels/attention/attention128.cu`: the
  query and key norms, the rotation and the F16 store in one launch. `add_rms_norm` (kernels/norm): the norm after a
  block, the residual add and the next block's norm in one launch. `logit_softcap` (kernels/sampling). `gemv_q8` runs
  a window whose activations do not fit shared memory (rows of 19,968 values: the FFN's down projection in a format
  the window kernels do not take) as launches of as many columns as fit, each column still bitwise its own.

## Speculative decoding: the block drafter

The model's drafter file (`dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf`, architecture `dflash`, 2.96 GB) proposes candidates
for the 15 tokens after a window's last one in one pass; every window verifies them, so the output is the same with or
without it. Its product matrices may also be Q4_K on the target's own 4-bit grid (one scale and one min per 256 values),
which the window kernels' 4-bit tiles multiply: `tools/make_glimmer_draft.py` writes that file
(`dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf`, 1.63 GB) from the repository's BF16 drafter, and the installer builds it for
UD-Q4_K_XL. On UD-Q4_K_XL it keeps about as many drafts (1% more greedy, 2.5% fewer sampled) and drafts in 16.6 ms
instead of 26.4 (below). `torch run --draft FILE --spec D` (D up to 15) and the server's `--draft FILE` load it (one
slot). With the Q8_0 file it fits beside a context of 196,608 tokens (the server's default is 16,384) but not
262,144: `torch run` then asks for 52.42 GiB of free memory, and the Orin had 51.24 GiB (2026-12-21).

- **Context.** For every position the model keeps, the residual entering blocks 2, 14, 26, 38 and 50 (`Options::taps`,
  copied by the windows and by the last 2,048 positions of each prompt chunk) is fused into one row, whose keys and
  values the drafter's 5 layers keep for their last 2,048 positions (`src/model/block_draft.cpp`).
- **A draft.** A block of 16 rows, the window's next token and 15 mask tokens, through 5 layers: attention over that
  context and every row of the block, a SwiGLU MLP, each wrapped in a two-tap convolution along the block. The model's
  own output head scores rows 1 to 15, and a rank-256 selector joins each row's 16 best tokens into a lattice (a score
  for each token given each token of the row before). Kernels: `src/kernels/block_draft/`, checked against double
  references in tests/parity/block_draft_test.cpp.
- **A tree of drafts.** A window verifies the lattice's 31 drafts of highest path probability (its scores at
  temperature 1.4), at most D deep, each under the draft before it on its path (`BlockDraft::Lattice::tree`). Its 32
  columns go through the model as one checked prompt chunk: column c sits at the position of its depth, attends to the
  context and to the columns on its own path (`kernels::window_tree`), and its key and value rows go to cache row p + c,
  so each column's prediction is bitwise that of plain decoding of its path (a sampled one drawn at its own position).
  From the window's last token, each step keeps the child equal to its parent's prediction (none after a predicted end
  of sequence); the kept path's key and value rows, and its tapped residuals, then move to consecutive positions
  (`kv_keep_path`). With penalties a window is a chain of at most 7 drafts, since a penalty counts one window's
  columns.
- **The 4-bit drafter** (Orin, 2026-12-31, UD-Q4_K_XL, `--spec 15`, 256 tokens; the generated tokens equal those
  without drafts, greedy and sampled). Six prompts of our own: 5.49 tokens a window against 5.43 with the Q8_0 file,
  45.5 tok/s against 42.1 (a window 120.5 ms against 129.1: drafting 16.6 ms against 26.4); sampled (temperature 1,
  top-p 0.95, top-k 64) 4.71 against 4.83 tokens a window, 38.6 tok/s against 36.9. The README's race (a warmup and
  nine prompts, three runs each, alternating with 0.9.3 and the Q8_0 file): 34.2 tok/s against 32.3 over its 2,560
  tokens, every prompt faster (+2.9 to +11.5%). Its memory budget line is 1.60 GiB against 2.83. Offline, on 2,444
  positions of the quant study's text, the drafts it keeps are 1.007 times the Q8_0 file's (95% interval 0.993 to
  1.020); plain Q4_K (a scale and a min per 32 values) gave 0.998, and 3-bit first and last layers 0.988.
- **Measured** (Orin, 2026-12-21, the UD-Q4_K_XL file, `--spec 15`, 256 tokens; the generated tokens equal those
  without drafts, greedy and sampled): review-1 of the speed prompts 4.18 tokens a window, 31.9 tok/s (a window takes
  129.5 ms: verifying its 32 columns 104.2 ms, drafting 27.3 ms); six prompts of our own (two code reviews, two essays,
  two repetitive texts) 5.43 tokens a window, 41.4 tok/s against 11.1 without drafts, sampled (temperature 1, top-p
  0.95, top-k 64) 4.83 and 36.4 tok/s. The Q8_0 file on two of them, 128 tokens: 5.82 tokens a window, 26.5 tok/s
  against 5.9 without drafts. Chains of the lattice's greedy walk gave 2.87 tokens a window and 23.0 tok/s on review-1.
  The README's nine prompts, measured its way (medians): code review 34.0 tok/s, prose 28.9, repetition 37.9. Asked
  to repeat a passage, the model reasons first (100 to over 250 tokens here), so in 256 tokens only part of an answer
  is the copied passage: the three repetition answers ran at 52.8, 37.9 and 26.1 tok/s.

## Tokenizer and chat

`torch inspect --export-tokenizer` writes the `inkling2` tokenizer: the o200k split, no normalizer, and BPE that keeps
a word that is itself a vocabulary entry whole. On 3,055 texts (code, prose, CJK, emoji, random characters) its ids
and decoded text equal those of the model card's tokenizer.json.

The server renders the file's chat template with its `<|begin_of_text|>` and reads the model's messages by recipient
(`server/torch_server/chat.py`, `GlimmerOutput`): the model writes ` to=RECIPIENT<|message|>TEXT`, each message closed
by `<|eom|>` (another follows) or `<|eot|>` (the turn ends).

- Messages to `self` are `reasoning_content`; to `commentary` or `user`, `content` (consecutive ones a blank line
  apart); to a tool, a call: one `<atem:function_calls>` block, returned as `tool_calls`.
- The template heads each tool result with its function's name: the tool message's `name`, or the function of the
  call whose `id` its `tool_call_id` gives. A result with neither is refused (400).
- `reasoning_effort` low, medium, high and xhigh go to the template (its "Reasoning strength" 8, 32, 256 and 512);
  the default is xhigh, as the model card says. The model always reasons: `none` and `minimal` give low.
- Sampling defaults to the card's: temperature 1.0, top_p 0.95, top_k 64. A turn ends at `<|eot|>` or
  `<|end_of_text|>`.
- A named `tool_choice` (or `required` with one tool) writes the call's start right after the generation prompt, so
  a forced call comes without reasoning first.
- JSON answers (`response_format`): the template writes a `json_schema`'s schema into the system message, and one
  grammar covers the whole reply: messages to `self` and `commentary` and, with tools, calls are free text; the
  message to `user` is the JSON.

Not supported yet, and why:

- `tool_choice: required` with several tools: the server can force the start of a named call only; choosing among
  several needs the recipient constrained to the tools' names.
- Images: the engine reads Glimmer's text model only.

## Checked

- **Windows and chunks.** On the 93-token review prompt, `--window` 1, 5 and 8 write the same logits for every
  position, byte for byte, and prompt chunks of 9, 16 and 4,096 tokens the same last 8 rows. On a 4,222-token prompt,
  chunks of 4,096 and windows of 8 write the same last 16 rows. On the UD-Q4_K_XL file, `--window` 1 and 8 write the
  same logits and chunks of 4,096 the same last 8 rows.
- **Model parity** against a second implementation on the same file
  ([development.md](development.md#model-parity)): on the five reference prompts, Torch's greedy token is the
  reference's at 157 of 160 positions and a near-tie at the other 3, mean KL 0.00017 against a threshold of 0.00026.
  On the UD-Q4_K_XL file, 156 and 4, mean KL 0.00039 against 0.00080: twice the spread between the reference's own
  CPU and GPU paths, which differ as much as Torch differs from either. Torch on the UD-Q4_K_XL file against Torch on
  the Q8_0 file: mean KL 0.0217 over six prompts, the same greedy token at 178 of 192 positions.
- **The other models** keep their outputs: the gate hashes of Qwen4 UD-Q6_K_XL and Qwen3.8 IQ3_S are unchanged.

## Measured

Jetson AGX Orin 64 GB, 2026-12-20 and 21, one token at a time (no drafter).

| | Q8_0 | UD-Q4_K_XL |
| --- | ---: | ---: |
| Decode (the 93-token review prompt, 8 tokens) | 167.2 ms a token, 5.98 tok/s | 88.3 ms, 11.33 tok/s |
| Prompt (review-1 of the README's prompts, 3,235 tokens, one chunk) | 7.18 s, 451 tok/s | 4.41 s, 734 tok/s |
| Loading, the file not in the page cache (the tiles are laid out in it) | 10.1 s | 5.4 s |

Where a token's time goes (`TORCH_DECODE_STAGES=1`, review-1, 64 tokens at `--context 262144`, GPU time a token).
The products read each weight once a token; at the board's measured 180 GB/s their bytes take the time given after
them:

| Stage | Q8_0 ms | Bytes, at 180 GB/s | UD-Q4_K_XL ms | Bytes, at 180 GB/s |
| --- | ---: | ---: | ---: | ---: |
| FFN gate and up | 85.01 | 14.69 GB, 81.6 ms | 43.64 | 7.24 GB, 40.2 ms |
| FFN down | 44.13 | 7.34 GB, 40.8 ms | 24.34 | 3.62 GB, 20.1 ms |
| Attention products (q, k, v, gate, output) | 29.25 | 4.71 GB, 26.2 ms | 16.05 | 2.32 GB, 12.9 ms |
| Head (norm, products, softcap) | 8.04 | 1.43 GB, 7.9 ms | 4.07 | 0.70 GB, 3.9 ms |
| Norms | 4.21 | | 4.27 | |
| Attention | 2.12 | | 2.10 | |
| Copies | 0.38 | | 0.29 | |
| Total | 173.17 | 28.17 GB, 156.5 ms | 94.80 | 13.88 GB, 77.1 ms |

The UD-Q4_K_XL file's tiles take 2,144 bytes for 16 rows of 256 weights. The stage timer waits after each stage;
without it a token takes the 167.2 and 88.3 ms above.

A prompt (`TORCH_PREFILL_STAGES=1`, review-1's 3,235 tokens as one chunk, GPU time, 2026-12-21): with the Q8_0 file
7.11 s, of which 6.27 s in the products (26.0 TOPS at 50.3 GFLOP a token), 0.40 s in attention and 0.45 s in the rest;
with the UD-Q4_K_XL file 4.30 s, of which 3.42 s in the products (47.5 TOPS), 0.35 s in attention and 0.52 s in the
rest.

# Muse Glimmer 1.5

Torch runs Muse Glimmer 1.5 30B (`muse-glimmer` in GGUF) from its Q8_0 file, text only: `torch run`, the C API and
the server. This page says how the engine fits a dense model with two kinds of attention block, what was checked, and
what was measured. [architecture.md](architecture.md) describes the engine around it.

## The file

`Muse-Glimmer-1.5-30B-Q8_0.gguf`: one file of 29,612,982,336 bytes, GGUF version 3, 731 tensors (418 Q8_0, 313 F32),
37 metadata keys, tensor data from byte 13,137,984. Weights 29.6 GB, of which the output head 1.43 GB and the token
embedding 1.43 GB (the CPU reads one row of it per token).

## The model

52 blocks, hidden size 6,656, vocabulary 202,048 (200,000 BPE tokens and 2,048 added ones).

- **Embedding.** The token's row, then an RMS norm without a weight (eps 1e-5).
- **Blocks.** Each block is attention then a SwiGLU FFN (19,968 wide), each between two RMS norms: a weighted norm
  before it (eps 1e-5) and one after it (eps 1e-8) before the residual add.
- **Attention.** 32 query heads and 2 KV heads of 128 dimensions. Each head's query and key get an RMS norm (eps 1e-5)
  with the file's weights: the constant 3.87 for queries (the model's query scale, folded in) and ones for keys.
  Blocks 3, 7, ..., 51 (13) attend to the whole context and have no position encoding. The other 39
  attend to their last 2,048 positions and rotate pairs (2i, 2i + 1) of all 128 dimensions by position x 500,000^(-2i
  / 128). The output is gated per element: o x sigmoid(W_gate x), with W_gate a projection of its own. Scale 1/sqrt(128).
- **Head.** An RMS norm with a weight (eps 1e-5), the output projection, then logits = tanh(z x 0.19611613 / 20) x 20.

## How Torch runs it

One engine: Glimmer is a second architecture in `Config` (`Config::dense()`), with its own forward pass in
`src/model/model.cpp` (`dense_layers`) beside the hybrid models' layer loop, which it does not touch. Everything around
the layers is shared: slots, CUDA graphs per window width, prompt chunks, sampling, sessions and saved prefixes, copy
checks, the C API and the server. The expert store, the PLE reader and expert lending have nothing to do for a dense
file and are not built.

- **Windows.** 1 to 8 columns run as the engine's window graphs. Each column's result is bitwise the one-column result
  (tests/parity/attention128_test.cpp for the new kernels, `torch run --window` for the model).
- **Prompts.** Chunks of up to 4,096 tokens. Their products take the tensor cores (gemm_q8, bitwise the window
  products); attention runs as windows of 8 columns, so a chunk's result is bitwise the windows'.
- **KV cache.** Both kinds of block keep F16 K and V rows for every position, 53,248 bytes a token over the 52 blocks;
  the sliding blocks read only their last 2,048 rows. So rewinds, sessions, saved prefixes and paged KV work as for the
  other models.
- **New kernels.** `kernels/attention/attention128.cu`: the query and key norms, the rotation and the F16 store in one
  launch, and attention over the whole context or the window, split over 128-row chunks of the cache, with the gate
  applied as the chunks merge. Every value there has one order of operations whatever the window, stated in the file.
  `add_rms_norm` (kernels/norm): the norm after a block, the residual add and the next block's norm in one launch.
  `logit_softcap` (kernels/sampling). `gemv_q8` runs a window whose activations do not fit shared memory (rows of
  19,968 values, the FFN's down projection) as launches of as many columns as fit, each column still bitwise its own.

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
- Speculative decoding: the engine's draft layer is the Qwen models'. The file's DFlash-2 drafter is a separate model.
- Images: the engine reads Glimmer's text model only.

## Checked

- **Windows and chunks.** On the 93-token review prompt, `--window` 1, 5 and 8 write the same logits for every
  position, byte for byte, and prompt chunks of 9, 16 and 4,096 tokens the same last 8 rows. On a 4,222-token prompt,
  chunks of 4,096 and windows of 8 write the same last 16 rows.
- **Model parity** against a second implementation on the same file
  ([development.md](development.md#model-parity)): on the five reference prompts, Torch's greedy token is the
  reference's at 156 of 160 positions and a near-tie at the other 4, mean KL 0.00020 against a threshold of 0.00026.
- **The other models** keep their outputs: the gate hashes of Qwen4 UD-Q6_K_XL and Qwen3.8 IQ3_S are unchanged, and
  so are Qwen4's speculative race ids.

## Measured

Jetson AGX Orin 64 GB, 2026-12-20, the Q8_0 file, one token at a time (Glimmer has no draft layer in Torch).

The README's way (`bench/speed_table.py`'s prompts made with Glimmer's tokenizer and template: a warm-up, then the
nine prompts of 3,235 to 4,151 tokens, 256 greedy tokens each, `--context 262144 --prefill 4096`):

| Decode, review | Decode, prose | Decode, repetition | Prompt |
| ---: | ---: | ---: | ---: |
| 5.70 tok/s | 5.70 tok/s | 5.70 tok/s | 97 tok/s |

Loading takes 10.8 s: 27.57 GiB of weights, and the KV cache 53,248 bytes a token (13.0 GiB at 262,144 tokens).

Where a token's time goes (`TORCH_DECODE_STAGES=1`, review-1, 64 tokens, GPU time per token). The products read
each weight once a token; at the board's measured 180 GB/s their bytes take the time in the last column:

| Stage | ms | Share | Bytes read | At 180 GB/s |
| --- | ---: | ---: | ---: | ---: |
| FFN gate and up | 84.26 | 47.6% | 14.69 GB | 81.6 ms |
| FFN down | 47.94 | 27.1% | 7.34 GB | 40.8 ms |
| Attention products (q, k, v, gate, output) | 28.48 | 16.1% | 4.71 GB | 26.2 ms |
| Head (norm, products, softcap) | 8.61 | 4.9% | 1.43 GB | 7.9 ms |
| Norms | 4.18 | 2.4% | | |
| Attention | 3.25 | 1.8% | | |
| Copies | 0.36 | 0.2% | | |
| Total | 177.1 | | 28.17 GB | 156.5 ms |

With `--context 8192` instead of 262,144 the same token takes 177.0 ms (attention 2.98 ms): the attention grid sized
for the whole context costs 0.27 ms.

A prompt (`TORCH_PREFILL_STAGES=1`, review-1's 3,235 tokens as one chunk): 32.55 s of GPU time, 27.37 s (84%) in the
products on the tensor cores, 4.13 s (13%) in attention as windows of 8 columns, 1.05 s in the rest. The products do
50.3 GFLOP a token, so they run at 5.9 TOPS.

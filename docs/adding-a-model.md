# Adding a model

The steps that take a new GGUF model from download to a README row, in order. Each step ends with its acceptance
check: do not start the next step until the check passes. The worked example is Muse Glimmer 1.5 (30B, dense, in its
Q8_0 and UD-Q4_K_XL files), the third model family the engine runs ([glimmer.md](glimmer.md)). Its numbers here are
measured on a Jetson AGX Orin 64 GB, or read from the file.

Two rules hold at every step:

- The models already supported keep their outputs bit for bit. Before and after any change to shared code, the logits
  of a fixed prompt hash the same (step 3) and `ctest` passes.
- Numbers in the docs are measured, never estimated. A step's result goes in the docs with the change that made it.

## 1. Intake: what the file asks of the engine

```sh
python3 tools/model_report.py MODEL-00001-of-0000N.gguf --memory 51 --context 262144 --bandwidth 180
```

It reads the header only, so it runs on a partial download. Read, in order:

- **Architecture**: whether any `src/model/*.cpp` reads it yet.
- **Formats**: every format the file uses, and whether the engine dequantizes it (`src/formats/types.h`). A format
  marked **not supported** is its own task first ([formats.md](formats.md)).
- **Read per generated token**: the bytes one decoded token reads (dense weights and head, plus the active and shared
  experts of a mixture of experts). At the 180 GB/s the board streams (of its 204.8 GB/s peak) this sets the one-token
  ceiling.
- **KV and state**: bytes per position by block kind (full attention, sliding window, recurrent state).
- **Memory**: whether weights and KV fit at the context you will ship, and the longest context that fits.
- **Decode roofline**: the ceiling for windows of 1 to 16 tokens, which is what drafts can buy.
- **Prompt FLOPs**: the multiply-adds a prompt token costs, for the prompt-speed target.

Acceptance: every format is supported (or has a format task), the weights fit with the shipped context, and the
ceilings are written down as the speed targets.

Glimmer: architecture `muse-glimmer`, which the engine did not read. 731 tensors in Q8_0 and F32 only, both supported.
52 blocks: 39 with a 2,048-position sliding window and 13 with full attention (every fourth). 29.60 GB of weights. A
token reads 28.17 GB, 1.43 GB (5.1%) of it the output head: at most 6.4 tok/s one token at a time, and 102.2 tok/s
with windows of 16 that are fully accepted. Full attention keeps 13,312 bytes a position; the sliding blocks 39,936
bytes a position for their last 2,048. At a 262,144-token context, weights and KV take 30.89 GiB of the 51 GiB
budget. A prompt token costs 50.3 GFLOP in the trunk's matrices. Every tensor is stored with four dimensions, the
unused ones 1 (`torch inspect --tensors` shows the output head as 6656 x 202048 x 1 x 1), where the Qwen files store
only the dimensions they use: the first build that knew the architecture refused the file at `token_embd.weight`,
because its config reader asked for two.

## 2. Architecture spec

Write down the forward pass before writing code, from the second implementation's source and the file's keys: for
each block kind, the norms (where, which epsilon), attention (heads, KV heads, head size, rotary embedding and its
base, window, gates, score caps), the feed-forward (activation; gate, up and down), how the residual is kept, the
embedding scale, the head (tied or not, logit scale and cap) and the special tokens. Mark each operation the engine
does not have yet: each one becomes a kernel with a parity test (step 3).

The file shows what a conversion folded in. `python3 tools/model_report.py MODEL-00001-of-0000N.gguf --values` reads
every 1-D tensor of the whole file and prints each role's range, or its one value: a norm stored as 1 + weight has
values around 1, a constant is a scale folded in, and all ones do nothing.

Acceptance: every tensor role in the intake report and every architecture key has its place in the spec, or a line
that says why it is unused.

Glimmer, from its tensors and keys: one residual stream of 6,656; per block a norm before and after attention
(`attn_norm`, `post_attention_norm`) and before and after the feed-forward (`ffn_norm`, `post_ffw_norm`); attention
with 32 query heads over 2 KV heads of 128 (16 query heads per KV head), norms on queries and keys (`attn_q_norm`,
`attn_k_norm`) and a gate on the attention output (`attn_gate`); a gated feed-forward of 19,968 (`ffn_gate`,
`ffn_up`, `ffn_down`); the logits scaled by `logit_scale` and capped by `final_logit_softcapping` (20). `--values`
gives `attn_q_norm` every value 3.87 (a query scale folded in), `attn_k_norm` every value 1, the four block norms
around 1 (means 0.99 to 1.33: stored as 1 + weight) and `output_norm` from -4.812 to 5.406 (a plain weight). The
engine's attention kernels took heads of 256 only, so the 128-wide heads, the 16 query heads per KV head and the
sliding window are new kernels.

## 3. Where the code goes

| What | Where |
| --- | --- |
| The architecture's keys | `src/model/config.{h,cpp}`: `Config::read` accepts the architecture and fills the fields |
| The tensors | `src/model/weights.{h,cpp}` |
| The forward pass | `src/model/model.cpp`: windows (1 to 8 columns, one CUDA graph per window shape) and prompt chunks |
| New kernels | `src/kernels/<operation>/`, each with a parity test in `tests/parity/` |
| Tokenizer export, chat rendering | `tools/inspect.cpp`, `server/torch_server/chat.py` |

A kernel's parity test checks it against a CPU reference, and checks each column of a window bitwise against the
one-column result ([architecture.md](architecture.md#2-columns-1-to-8-each-bitwise-the-one-column-result)).
Measure the error against the size of the terms a kernel adds, not the size of its result: where terms cancel (a
residual plus a small update, attention's weighted sum of values) the result is small, and the float rounding of the
inputs alone breaks an elementwise relative bound. Glimmer's fused residual add and norm (the residual plus the normed
update, then the next block's norm) was off by 2.7e-4 elementwise against a bound of 2e-6; a float32 emulation of the
same math was off by 3.9e-4 elementwise, and by 2.5e-7 relative to (|residual| + |update|) times the norm's scale and
|weight|, which is what the test bounds now.

`torch_bench_kernels` and `bench/tune_kernels.py` read any model's tensor table, so the matrices of a new model can
be timed before its forward pass exists (step 6).

Acceptance: `ctest` passes, and each existing model's logits hash as before on the same prompt:

```sh
build/torch run MODEL-00001-of-0000N.gguf --tokens @bench/speed/review-1.tokens -n 16 --prefill 4096 \
    --context 262144 --logits logits.bin && sha256sum logits.bin
```

Before the new model's first run on the GPU, the engine reads its file without the GPU:

```sh
build/torch inspect --check MODEL-00001-of-0000N.gguf
```

It reads the config and binds every weight by name and shape as loading does, in under a second, so a layout the
loader refuses fails here and not at the start of a run on the board. Glimmer's first runs on the board each ended in
about a second with "token_embd.weight is not one this engine supports" (its four-dimension shapes, step 1).

## 4. Tokenizer and chat template

```sh
build/torch inspect --header-only --export-tokenizer tokenizer MODEL-00001-of-0000N.gguf
```

writes `tokenizer.json` and `chat_template.jinja`, which the server's `Chat` (`server/torch_server/chat.py`) renders
requests with. Check the template for what the server must map: thinking on and off, reasoning effort, tool calls,
images.

Acceptance: the export gives the base model's own token ids,

```sh
python3 tests/tools/tokenizer_export_test.py --against BASE/tokenizer.json tokenizer
```

(the vocabulary, every id's decoding, and the ids of the test's texts, its chats and the speed prompts), and a
rendered chat request (thinking on and off, with tools) equals the second implementation's rendering token for token.

Glimmer: its pre-tokenizer is `inkling2`, which the export did not take (it took the Qwen pre-tokenizers only). Its
template ignores `enable_thinking`: it takes `reasoning_effort` (`low`, `medium`, `high`, `xhigh`, the default
`xhigh`) and writes "Reasoning strength: N." (8, 32, 256 or 512) into the system part, so thinking off is a mapping
the server must choose.

## 5. The reference file and parity thresholds

Make a reference from the second implementation's server running the same file, one slot, greedy:

```sh
python3 tests/model/make_reference.py --server http://127.0.0.1:8090 --prompts tests/model/reference.json --out REF.json
python3 tests/model/parity.py compare --torch build/torch --model MODEL-00001-of-0000N.gguf --ref REF.json
```

Build the second implementation for the board's GPU only (compute capability 8.7, `CMAKE_CUDA_ARCHITECTURES=87`) and
check that its GPU library holds native code for it: `cuobjdump --list-elf LIBRARY` lists `sm_87` images. Without them
the driver compiles the PTX while the server loads, with nothing in the log. For a model whose weights take much of the
board's memory, start the server with the option that reads the file with direct I/O, or at least reads it instead of
mapping it: a mapped file is read through the page cache, and the weights' copy on the GPU leaves the cache no room.
From the first run, start it with its most verbose log and a monitor that records, every few seconds, its thread states
(`ps -L`) and kernel wait (`/proc/PID/wchan`), CPU time (`/proc/PID/stat`), resident memory (`/proc/PID/status`), bytes
read (`/proc/PID/io`) and the memory available, so a stall shows where it is.

Glimmer (29.6 GB of weights on the 64 GB board): with the file mapped, the server was still loading after 6 minutes in
two runs, its log silent after the vocabulary at 1.2 s (the loader's lines print only at the most verbose level). Its
GPU library had 172 native `sm_87` images and the driver's cache of compiled PTX gained no file, so no time went to
compiling. Reading the file instead, it loaded in about 2 minutes 20 seconds, about 60 of them with almost no progress
(72 MB read, the threads waiting on the page cache in `folio_wait_bit_common`); with direct I/O, in 45 s. Torch reads
the same file with direct I/O in 9.0 s.

Set the thresholds from the reference's own spread ([development.md](development.md#model-parity)): run it again with
different numerics (prompt batches of 8 instead of 512, flash attention off, a different offload), measure each pair
with `parity.py spread`, and use twice the largest mean KL as `--max-mean-kl`.

The reference's CUDA build compiles with fast math, so its rotary angles are approximate (about 1e-3 radians at
position 16,384, more further on), while Torch keeps accurate math: on long prompts Torch can fall outside the
thresholds with nothing wrong. To tell the two apart, build Torch with the same approximations, first in the rotary
angles only (`__powf`, `__sinf`, `__cosf`), then in every kernel (`-use_fast_math`), and compare that build: if it
passes, the gap is the reference's math. The shipped build keeps accurate math. Glimmer's 16,384-token prompt: Torch's
mean KL was 0.00190 against a threshold of 0.00106; with fast rotary angles 0.00095, with fast math everywhere 0.00105
(and 0.00033 on the short prompts), all inside.

Acceptance: `parity.py compare` passes with those thresholds, and the reference, its options and the spread table go
in [development.md](development.md#model-parity).

## 6. Baseline and profile

Write the speed prompts for the model and run them:

```sh
python3 bench/speed/make_tokens.py --tokenizer tokenizer --out speed-MODEL
python3 bench/speed_table.py --torch build/torch --model MODEL-00001-of-0000N.gguf --prompts speed-MODEL
```

Then see where the time goes, with nothing else on the GPU:

- `TORCH_DECODE_STAGES=1`: the GPU time of each stage of a window, by window width;
- `TORCH_PREFILL_STAGES=1`: the same for prompt chunks;
- `TORCH_HOST_STAGES=1` and `torch run --profile`: the host's share and the gaps between launches;
- `bench/tune_kernels.py MODEL-00001-of-0000N.gguf --save base.json`: every matrix of the file alone on the kernel
  its format takes, at window widths 1 to 64 and prompt chunks of 256 to 4,096, as GB/s or TOPS and as a share of its
  roofline ([development.md](development.md#benchmarks)).

Acceptance: the speed table, the stage tables and `base.json` are saved with the commit they measure, and the gaps to
the roofline are ranked: the largest first.

Glimmer: the speed prompts render with thinking off, which for Glimmer is reasoning effort low (it has no true
thinking-off). With its tokenizer they come to 3,235 tokens for review, 4,145 to 4,148 for prose and 4,148 to 4,151
for repetition.

The harness on Glimmer's file, with the kernels of the release it was brought up on (0.8.19): its 417 matrices, each
launched alone, take 175.4 ms a token at width 1, 78% of the roofline (161 GB/s), 167.5 ms at width 2 and 173.0 ms at
width 3, so two or three columns cost what one does, but 214.6 ms at width 4, more than the 187.4 ms of width 5.
`ffn_down` (K = 19,968) fails above 5 columns: its staged activations outgrow shared memory, so the bring-up made
`gemv_q8` split such a window into launches that fit (5 and 3 columns at 8). Wider than 8 columns, a window runs in
launches of 8 and reads the weights once per launch. Prompt chunks of 256 to 4,096 run at 118 to 120 tok/s: every matrix
with K = 6,656 or 19,968 reaches about 5.8 TOPS on `gemm_q8`, 7% of the int8 peak, where `attn_output` (K = 4,096)
reaches 19 TOPS. Ranked, the gaps are the prompt chunks, then windows wider than 8, then the 4-column window.

The whole forward pass at first light (the bring-up's first build, greedy): `torch run MODEL --tokens @PROMPT.tokens
-n 16` on a 6-token prompt took 173.7 ms a token at the default 2,048-token context (5.76 tok/s), about the matrices'
own time, and 176.7 ms at 4,096; with `--prefill 4096 --context 8192`, a 4,222-token prompt took 43.0 s (98 tok/s), and
169.4 s in windows of 8; loading took 9.0 s. The generated rows were bit for bit the same in windows of 1, 5 and 8 and
in chunks of 9, 16 and 4,096.

The speed table at 0.8.19's kernels (context 262,144, 256 tokens a prompt): 5.70 tok/s decode, the median of review,
prose and repetition, and 97 tok/s on the prompts (96 to 99). The stage tables: a one-column window takes 177.1 ms, of
it the FFN's gate and up 84.3 ms (their floor at the bandwidth ceiling: 81.6), its down 47.9 (40.8), attention's
matrices 28.5 (26.2), the head 8.6 (7.9), norms and small kernels 4.2 and attention itself 3.3; a 3,235-token prompt
chunk takes 32.6 s of GPU time, 27.4 s of it in the matrices (5.9 TOPS) and 4.1 s in attention.

## 7. The tuning loop

One change at a time:

1. **Profile**: take the stage with the largest gap between its time and its roofline (step 6).
2. **Roofline**: what the stage must read and compute, from the intake report and the harness. A stage close to its
   roofline has little left to give; look elsewhere.
3. **Candidate**: the smallest change that closes the gap, often a fused kernel replacing several launches.
4. **Bitwise tests**: a kernel change keeps its outputs bit for bit (its parity test in `ctest`), and every model's
   logits hash as before (step 3). A change that is allowed to change numbers passes model parity again (step 5).
5. **A/B against the previous release**: `bench/tune_kernels.py --baseline base.json` for the kernels, then
   `bench/speed_table.py` on both builds, same board state, each model file, run order reversed for any lower result
   ([benchmarking.md](benchmarking.md#rules)). Keep the change only if no column of any model is slower.

Acceptance: each kept change has its before and after numbers in [performance.md](performance.md).

Glimmer: step 6 ranked the prompt chunks first (the matrices at 5.9 TOPS), then windows wider than 8 and the
4-column window. One change closed the first two. Every Q8_0 matrix is re-laid at load into tiles for the int8 tensor
cores, and one kernel multiplies a tiled matrix by 1 to 64 columns, each output summed in one fixed order, so no width
changes a bit (`kernels/window`, [glimmer.md](glimmer.md#how-torch-runs-it)). On review-1, with the stage timers at a
262,144-token context, the 3,235-token prompt chunk went from 32.6 to 11.87 s of GPU time (its products from 5.9 to
14.9 TOPS) and a one-column window from 177.1 to 173.2 ms. The user then chose the UD-Q4_K_XL file (step 10), whose
Q4_K matrices take the same tiles in about half the bytes: a token takes 94.8 ms of GPU time, against the 77.1 ms its
13.88 GB take at 180 GB/s (the products at 80 to 96% of that), and the prompt chunk 5.83 s (33.8 TOPS). Then a
chunk's products in one launch for any number of columns (`chunk_q4`, `chunk_q8`) and its attention in one launch
(`chunk_attention`), each bitwise the windows': the chunk takes 4.30 s of GPU time with the UD-Q4_K_XL file (its
products at 47.5 TOPS) and 7.11 s with Q8_0 (26.0 TOPS), and the prompt 4.41 and 7.18 s, 734 and 451 tok/s.

## 8. Drafts

A draft proposes the next tokens and a window verifies them together, so the window's weights are read once for all
of them (the intake report's decode roofline). Qwen3.8's draft is the file's own multi-token-prediction block, built
into a draft file by `tools/make_draft.py`; Qwen4's is a separate draft-layer file. `torch run --draft FILE --spec D`
runs it ([development.md](development.md#verify-windows-and-speculative-decoding)). Drafts change speed, never
output.

Acceptance: the generated ids are the same with and without `--draft` and `--spec` on the parity prompts and the speed
prompts (`--window T` gives every position bit for bit as `--window 1`), and the speed table with drafts is measured.

Glimmer: its draft file is a separate block drafter (architecture `dflash`, 5 layers, 2.96 GB). From the residual
entering blocks 2, 14, 26, 38 and 50 it proposes the 15 tokens after a window's last one in one pass, scored by the
model's own output head (it has no embedding or head of its own), so its windows are wider than the 8 columns of the
engine's window graphs: each verifies a tree of the lattice's 31 likeliest drafts as one checked prompt chunk of 32
columns. On the UD-Q4_K_XL file the generated tokens are those without drafts, greedy and sampled; on review-1, 4.18
tokens a window and 31.9 tok/s against 10.8 without drafts
([glimmer.md](glimmer.md#speculative-decoding-the-block-drafter)).

## 9. Server features

Check the model against what the server offers ([server.md](server.md)): tool calls, JSON answers, thinking and
reasoning effort, sessions, images. Each feature the template supports needs its mapping and a test in
`tests/server/`.

Acceptance: `tests/server/` passes, and a feature the model cannot do is refused with a clear error and documented.

Glimmer: `reasoning_effort` low to xhigh go to the template, and since the model always reasons, `none` and `minimal`
give low. The model addresses each message to a recipient (`self`, `commentary`, `user` or a tool), which the server
sorts into `reasoning_content`, `content` and `tool_calls`; a forced call and JSON answers work through the same
messages. Two features are refused and documented: `tool_choice: required` with several tools, and images (the engine
reads the text model only) ([glimmer.md](glimmer.md#tokenizer-and-chat)).

## 10. Install choice

Add the file to `scripts/install.sh --quant` ([install.md](install.md)): its repository and revision in
[model-files.md](model-files.md), its hashes in `scripts/models.sha256`, and the smoke test's expected ids for it.

Acceptance: the CI install-script job passes, and a fresh install on the board downloads, verifies and passes the
smoke test.

Glimmer: the user chose the UD-Q4_K_XL file (15.7 GB) for speed and kept Q8_0 as the choice for quality:
`scripts/install.sh --quant Glimmer-UD-Q4_K_XL` or `--quant Glimmer-Q8_0`. Both come from
`unsloth/Muse-Glimmer-1.5-30B-GGUF` at one pinned revision, with the block drafter from that revision's `dflash/`
folder (`DRAFT_FILE`, `DRAFT_DIR`), which the launcher passes as `--draft`. The smoke prompt is a one-question chat in
the file's template with reasoning effort low; both files give the same 16 ids, the start of the model's reasoning.
The Q8_0 file and its drafter fit beside the server's default context (16,384 tokens), not beside 262,144
([install.md](install.md#what-was-tested)).

## 11. Release checks

Run the board checks with the new model's file and reference:

```sh
TORCH_MODEL=MODEL-00001-of-0000N.gguf TORCH_REF=REF.json TORCH_MAX_KL=THRESHOLD tools/check_orin.sh
```

and the repository's checks: `clang-format`, `tools/check_wording.py`, the CHANGELOG's `[Unreleased]` entry and the
docs.

Acceptance: every check passes, and the existing models pass their own release checks unchanged.

Glimmer: one committed reference per file, `reference-glimmer-q8_0.json` within 0.00026 and
`reference-glimmer-ud-q4_k_xl.json` within 0.00080; Torch gives 0.00017 and 0.00039. The UD-Q4_K_XL file's reference
runs on the GPU barely part (0.000093), while its CPU and GPU paths differ by 0.00040, as much as Torch differs from
either, so its threshold is twice that spread, set after Torch's numbers were known
([development.md](development.md#model-parity)). The release gate adds Glimmer's own checks: the installer's smoke
step for both files; on each file, windows 1 to 8 and one prompt chunk writing the same logits, and chunks of 4,096
against windows of 8 on a 4,222-token prompt; parity on the long prompts; and the server on UD-Q4_K_XL with the
drafter (chat, streaming, tool calls, JSON answers) giving the same answers as without it.

## 12. README row

Run `bench/speed_table.py` on the release build (step 6) and add the model to the README's models, with its files'
speeds in its table and the release in the note under them.

Acceptance: the row's numbers are the speed table's output for that release, and
[benchmarking.md](benchmarking.md#the-readmes-speed-table) says how they were measured.

Glimmer: `bench/speed/make_tokens.py` with its tokenizer and chat template wrote the nine prompts (3,235 to 4,151
tokens, reasoning effort low; the token files are not committed). With the block drafter (`--draft
dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf --spec 15`) on UD-Q4_K_XL: code review 34.0, prose 28.9, repetition 37.9 and
prompts 727 tok/s (medians, 2026-12-21). Asked to repeat a passage, the model reasons first, so in 256 tokens only
part of a repetition answer is the copy. Its files have no BF16 products, so the `--fast-prefill` column is empty.

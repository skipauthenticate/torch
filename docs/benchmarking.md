# Benchmarking

Speed claims in this project are measured the same way every time, so numbers from different changes and different
people can be compared. There are two sets of prompts: `bench/speed/` for the README's speed table, and
`bench/workloads/` for comparing changes.

## Workloads

Both sets have three kinds of requests and three prompts of each kind. Each request generates 256 tokens, greedy,
through the chat template with thinking off:

| Workload | Prompt | Why |
| --- | --- | --- |
| **Code review** | A synthetic Python module and "Write a detailed explanation of the code above..." | Long technical output; the benchmark used for this model |
| **Prose** | Synthetic prose and "Summarize the passage above in detail, then write a short story inspired by it." | Ordinary chat-like text, where drafts are accepted less often |
| **Repetition** | The same kind of prose and "Repeat the passage above word for word, from the beginning." | Fully predictable output: shows what copy-mode speculation can do |

Every prompt starts with a nonce, so no prompt can reuse another's state.

## The README's speed table

The nine prompts in `bench/speed/` are 4,096-token texts: 4,107 tokens with the Qwen4-35B-A3B chat template, from the
model's own tokenizer (`bench/speed/manifest.json` has their sha256s). `bench/speed_table.py` runs them the way the
README's Qwen4-35B-A3B row was measured:

```sh
python3 bench/speed_table.py --torch build/torch --model Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf \
    --draft mtp-Qwen4-35B-A3B-Q8_0.gguf
```

Their text is `bench/speed/prompts.json`, one user message each. For another model, `bench/speed/make_tokens.py`
writes the same nine requests with that model's chat template and tokenizer, rendered as the server renders a chat
request with thinking off, and `--prompts` runs them (without `--draft`, one token at a time):

```sh
build/torch inspect --header-only --export-tokenizer tokenizer MODEL-00001-of-00002.gguf
python3 bench/speed/make_tokens.py --tokenizer tokenizer --out speed-MODEL   # needs server/requirements.txt
python3 bench/speed_table.py --torch build/torch --model MODEL-00001-of-00002.gguf --prompts speed-MODEL
```

With Qwen4-35B-A3B's tokenizer it writes the files of `bench/speed/` byte for byte, and exits 1 if it does not. With
Qwen3.8-Flash-Next's, each prompt is 4,096 tokens: the length the texts were cut to. A template that writes today's
date gets 2026-12-19 instead, so a model's files are the same on any day.

It runs the nine prompts in one `torch run` process after a warm-up request (`prose-3`), twice, with `--context 262144
--prefill 4096 --quiet -n 256 --draft DRAFT --draft-variants stream:40960 --draft-vocab
calibration/85a51187-Qwen4-UD-Q6_K_XL/draft-vocab.txt --spec 5 --spec-policy adaptive-stop`. Then it prints the median
decode tok/s of each workload and the median prompt tok/s. `--fast-prefill` gives the prompt rate for the column of that
name; repetition decodes slower with it. The README's numbers come from a Jetson AGX Orin 64 GB at MAXN (`nvpmodel -q`)
on JetPack 7 (L4T R39.2.1, CUDA 13.2), with nothing else using the GPU.

Three of those settings make most of the difference. Since 0.8.16 `torch run` sets the first two by default, as the
server does: quiet runs read prompts in 4,096-token chunks, and `--spec` on a shipped model file drafts from the
shipped vocabulary. Earlier versions need them given:

- `--prefill 4096` reads the prompt in chunks. Without it the prompt goes one token at a time (about 45 tok/s instead
  of 1,000), and the long copy checks are off: repetition runs at about a third of the speed.
- `--draft-variants stream:40960 --draft-vocab VOCAB` gives the draft head the 40,960 rows of the shipped list, and the
  extra rows it lists after them. Without it every draft step reads the full 540 MB head, and code review and prose
  are about a fifth slower.
- One process with a warm-up: a fresh process per prompt is 2-5% slower.

The power mode matters too. TideBreaker34 ran `bench/speed_table.py` with Torch 0.8.16 in both modes on another
Jetson AGX Orin 64 GB, on JetPack 6 (L4T R36, CUDA 12.6), and reported the results in
[#41](https://github.com/skipauthenticate/torch/issues/41#issuecomment-7752794204). Tokens per second:

| Power mode | Code review | Prose | Repetition | Prompt |
| --- | ---: | ---: | ---: | ---: |
| MAXN | 74.1 | 70.3 | 398.9 | 1,087 |
| MODE_50W | 59.0 | 55.6 | 275.3 | 736 |

MODE_50W was about a fifth slower on code review and prose, and almost a third slower on repetition and prompts. At
MAXN that board came within 2% of the README's row on every column, so the JetPack version made no measurable
difference.


## Workload comparisons

`bench/run_workloads.py` compares changes on the prompts of `bench/workloads/`. They are written by
`bench/workloads/make_workloads.py` (synthetic Python modules for code review, synthetic passages from a fixed word pool
for prose and repetition, seeds 1-3) and committed as token ids, tokenized with the base model's tokenizer at a pinned
revision. They are 1,455-1,529 tokens long. That length dates from before sparse attention, when prompt plus generated
tokens had to stay below the 2,048 positions where dense attention was exact; they keep it so results stay comparable.
With the README's settings they decode about as fast as the README's prompts. Seeds 101-103 of the same generator are
held out for calibrating the expert placement (`bench/run_workloads.py --calibrate`); benchmark prompts are never used
for calibration.

It runs each prompt in a fresh `torch run --quiet --profile --prefill 4096` process and writes a result file, such as
`bench/results/<date>-<commit>.json`. Pass the speculative settings with `--spec-args`:

```sh
python3 bench/run_workloads.py --torch build/torch --model SHARD1 --out bench/results/DATE-COMMIT.json \
    --spec-args "--draft DRAFT --draft-variants stream:40960 --draft-vocab VOCAB --spec 5 --spec-policy adaptive-stop"
```

## What is reported

- **Decode tok/s**: generated tokens divided by decode time, as the engine reports it (prompt time excluded). The
  median of each workload's requests, and each request's own value.
- **Prompt tok/s** (`bench/speed_table.py`). `torch run` prints prompt times to 1 ms (0.1 s before 0.8.16).
- **Expert residency, hits, misses and hedged reads**, and the lowest free memory during the run
  (`bench/run_workloads.py`).
- **The generated ids' sha256**, so a speedup can be checked for identical output.

`bench/run_workloads.py` writes them with the engine commit, the JetPack release (`/etc/nv_tegra_release`),
`nvpmodel -q`, the GPU's top clock, the model and the speculative arguments.

Report each workload separately. Averages hide the difference between predictable and ordinary text.

## Check a release comparison

Run the saved comparison after the board tests. Use the report for the engine revision under test.

```sh
python3 bench/release_gates.py bench/results/2026-11-19-90136a0-qualification.json
```

The command checks both model files against v0.4.0. It checks each request, the output hashes, and the GPU operation
times. Add `--speed-targets` to also check the project's long-term goals of 200 generated tokens/s and 2,000 uncached
prompt tokens/s for each workload. Exit code 0 means all checks passed. Exit code 1 means at least one result failed.
Exit code 2 means the report is incomplete. The board test still runs the hardware and model checks.

## Rules

- Same device state for before and after: same JetPack, same power mode (`nvpmodel -q`), same clocks, nothing else
  using the GPU or a large share of memory.
- Fresh prompts (the generator adds a nonce), so prefix caching cannot help.
- One run is a screening result; confirm a gain with a repeat run before claiming it.
- Report outliers (a request much slower than the others) instead of dropping them.
- Compare each model file and workload separately against the previous release, and repeat a lower result with the
  run order reversed. The release notes list every regression that remains.

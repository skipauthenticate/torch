# Calibration for Qwen4-35B-A3B UD-Q6_K_XL

For `Qwen4-35B-A3B-UD-Q6_K_XL` at revision `85a51187` and its own multi-token-prediction block as the draft layer
([model-files.md](../../docs/model-files.md#qwen4-35b-a3b)). It changes speed only, never output. `torch_server` uses
it by default for this file (it picks the folder by the name of `--model`); `torch run` takes it with `--draft-vocab`.

There is no placement: all 10,240 experts of this file stay resident, so there is nothing to choose.

| File | Bytes | sha256 | What it is |
| --- | ---: | --- | --- |
| `draft-vocab.txt` | 237,322 | `a12c34e7be644cd7bd67d7a6df9a5c8e8d75314fd381951dc02cdf6f0815e776` | The draft head's 40,960 rows, the list before unchanged (below), then a line `+` and 442 extra rows: ids of sampled thinking text those rows lack, by frequency (below) |

The list before (sha256 `af24364ba0e16dc0dfa6227b3ead5474ab842f9f4ade0081a8aa50980fc34802`) is the 682 distinct ids
of the 2,304 tokens this file generated greedily from the nine held-out calibration prompts in `bench/workloads/`
(`review`, `prose` and `repetition`, seeds 101-103), by frequency, then the other ids in ascending order: made on the
Jetson AGX Orin on 2026-12-04 with `bench/draft_acceptance.py vocab` (256 tokens per prompt), never from the benchmark
or race prompts. Torch 0.6.0 kept its first 81,920 lines (sha256
`f3ba705a6af156f5e43cdbaa656d6db0872363c19df319185a16e878833e6081`); the first 40,960 decode faster, since this file's
draft head is Q8_0 and every row is read at each draft step. On the first race prompt of each workload, 40,960 rows
decoded 52.7 tok/s on code review, 56.3 on prose and 111.3 on repetition, against 51.6, 53.8 and 109.3 with 81,920
(one `torch run` process, `--spec 5 --spec-policy adaptive-stop`).

That list misses the words of sampled thinking text (" Hmm", " ✓", "Actually", ...). The extra rows are ids of the
39,831 tokens this file sampled in the training half of a study of the draft layer on sampled text (2026-12-18,
Jetson AGX Orin) that the 40,960 rows lack, by frequency: this file's answers through `torch_server`, thinking on, at
temperature 0.6 or 1.0 (top-k 20, top-p 0.95, at most 1,536 tokens), to 49 prompts from four public datasets:
[HumanEval](https://github.com/openai/human-eval) (MIT, 18 prompts),
[MBPP](https://github.com/google-research/google-research/tree/master/mbpp) (CC BY 4.0, 19),
[MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) (MIT, 6) and
[GSM8K](https://github.com/openai/grade-school-math) (MIT, 6); never from the study's held-out prompts, the benchmark
or race prompts.

The head scores the extra rows like the others, and a draft can be any of them, but the probability of a draft, which
decides how far a window drafts, counts the 40,960 rows (and the drafted row) only. So while one of the 40,960 rows
wins, a draft and its probability are bit for bit those of the list before.

The list keeps 0.8.19's drafts on the speed prompts unchanged. Of the 455 sampled ids the 40,960 rows lack, 13 are left
out because they would win drafts on the greedy replies of the nine prompts in `bench/speed/`: `" deterministic"`,
`" modulo"`, `" modulus"`, `"still"`, `" coherent"`, `" truncated"`, `<|im_end|>`, ``" `("``, `" computes"`,
`"-negative"`, `" predictable"`, `" avoids"` and, once those are out, `</think>`. With the other 442, no extra row wins
a draft there: checked on the Jetson AGX Orin on 2026-12-20 with the draft layer's chains from every position of the
nine replies, five drafts deep, each draft fed the one before as the engine feeds it; the nearest extra row stays 0.27
logits below the winning row. On the held-out prompts' 20,350 sampled tokens, 1.71% are outside the head (3.49% with
the list before); on the first race prompt's greedy reply, 2.73% (unchanged).

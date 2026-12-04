# Calibration for Qwen4-35B-A3B UD-Q6_K_XL

For `Qwen4-35B-A3B-UD-Q6_K_XL` at revision `85a51187` and its own multi-token-prediction block as the draft layer
([model-files.md](../../docs/model-files.md#qwen4-35b-a3b)). It changes speed only, never output. `torch_server` uses
it by default for this file (it picks the folder by the name of `--model`); `torch run` takes it with `--draft-vocab`.

There is no placement: all 10,240 experts of this file stay resident, so there is nothing to choose.

| File | Bytes | sha256 | What it is |
| --- | ---: | --- | --- |
| `draft-vocab.txt` | 234,651 | `af24364ba0e16dc0dfa6227b3ead5474ab842f9f4ade0081a8aa50980fc34802` | The draft head's 40,960 rows: the 682 distinct ids of the 2,304 tokens this file generated greedily from the nine held-out calibration prompts in `bench/workloads/` (`review`, `prose` and `repetition`, seeds 101-103), by frequency, then the other ids in ascending order |

Made on the Jetson AGX Orin on 2026-12-04 with `bench/draft_acceptance.py vocab` (256 tokens per prompt), never from
the benchmark or race prompts. Torch 0.6.0 kept the first 81,920 lines (sha256
`f3ba705a6af156f5e43cdbaa656d6db0872363c19df319185a16e878833e6081`); the first 40,960 decode faster, since this file's
draft head is Q8_0 and every row is read at each draft step. On the first race prompt of each workload, 40,960 rows
decoded 52.7 tok/s on code review, 56.3 on prose and 111.3 on repetition, against 51.6, 53.8 and 109.3 with 81,920
(one `torch run` process, `--spec 5 --spec-policy adaptive-stop`).

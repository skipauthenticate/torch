# Calibration for Qwen4-35B-A3B UD-Q6_K_XL

For `Qwen4-35B-A3B-UD-Q6_K_XL` at revision `85a51187` and its own multi-token-prediction block as the draft layer
([model-files.md](../../docs/model-files.md#qwen4-35b-a3b)). It changes speed only, never output. `torch_server` uses
it by default for this file (it picks the folder by the name of `--model`); `torch run` takes it with `--draft-vocab`.

There is no placement: all 10,240 experts of this file stay resident, so there is nothing to choose.

| File | Bytes | sha256 | What it is |
| --- | ---: | --- | --- |
| `draft-vocab.txt` | 480,411 | `f3ba705a6af156f5e43cdbaa656d6db0872363c19df319185a16e878833e6081` | The draft head's 81,920 rows: the 682 distinct ids of the 2,304 tokens this file generated greedily from the nine held-out calibration prompts in `bench/workloads/` (`review`, `prose` and `repetition`, seeds 101-103), by frequency, then the other ids in ascending order |

Made on the Jetson AGX Orin on 2026-12-04 with `bench/draft_acceptance.py vocab` (256 tokens per prompt, the first
81,920 lines kept), never from the benchmark or race prompts. On two race prompts it decoded 50.9 and 52.9 tok/s,
against 46.3 tok/s on the first of them with the full head.

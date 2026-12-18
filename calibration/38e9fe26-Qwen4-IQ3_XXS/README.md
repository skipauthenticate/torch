# Calibration for Qwen4-35B-A3B GSQ-RCO IQ3_XXS

For `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` at revision `38e9fe26` with UD-Q6_K_XL's draft file,
`mtp-Qwen4-35B-A3B-Q8_0.gguf`, as the draft layer
([model-files.md](../../docs/model-files.md#the-gsq-rco-iq3_xxs-file)). It changes speed only, never output.
`torch_server` uses it by default for this file (it picks the folder by the name of `--model`); `torch run` takes it
with `--draft-vocab`.

There is no placement: all 10,240 experts of this file stay resident, so there is nothing to choose.

| File | Bytes | sha256 | What it is |
| --- | ---: | --- | --- |
| `draft-vocab.txt` | 234,651 | `5fe06505cf88951228e1f79afd853e23b30a6e5721f91301062ae9ec0e7b1a6d` | The draft head's 40,960 rows: the 676 distinct ids of the 2,304 tokens this file generated greedily from the nine held-out calibration prompts in `bench/workloads/` (`review`, `prose` and `repetition`, seeds 101-103), by frequency, then the other ids in ascending order |

Made on the Jetson AGX Orin on 2026-12-18 with `bench/draft_acceptance.py vocab` (256 tokens per prompt), never from
the benchmark or race prompts, and cut to its first 40,960 lines as UD-Q6_K_XL's
([its README](../85a51187-Qwen4-UD-Q6_K_XL/README.md)).

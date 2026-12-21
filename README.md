<h1 align="center">Torch</h1>

<h3 align="center">A fast, exact local LLM engine for the NVIDIA Jetson.</h3>
<p align="center">Qwen4-35B-A3B, Qwen3.8-Flash-Next and Muse Glimmer 1.5 on the Jetson AGX Orin 64 GB, offline, with an OpenAI-compatible API.</p>

<p align="center">
  <a href="#speed">Speed</a> · <a href="#install"><b>Install</b></a> · <a href="#use-it">Use it</a> ·
  <a href="#hardware">Hardware</a> · <a href="#how-it-works">How it works</a> · <a href="#help">Help</a>
</p>

<p align="center">
  <a href="https://github.com/skipauthenticate/torch/releases/latest"><img src="https://img.shields.io/github/v/release/skipauthenticate/torch?label=release&color=e8590c" alt="Latest release"></a>
  <a href="https://github.com/skipauthenticate/torch/actions/workflows/ci.yml"><img src="https://github.com/skipauthenticate/torch/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT license"></a>
</p>

**Free, open source, and built for one board.** Torch runs Qwen4-35B-A3B and Qwen3.8-Flash-Next, mixture-of-experts
LLMs, and the dense Muse Glimmer 1.5 30B locally on an NVIDIA Jetson AGX Orin 64 GB with up to 262,144 tokens of
context (all of Qwen3.8-Flash-Next's window; Qwen4-35B-A3B's and Muse Glimmer's go to 1M), and Qwen4-35B-A3B reads
images too. It serves the model over an OpenAI-compatible chat API, so your apps, agents and coding tools get a private,
offline LLM at the edge. Every CUDA kernel and default is tuned for this one device, and the output is exactly what the
GGUF model file computes: speculative decoding changes the speed, never the tokens.

<p align="center">
  <img src="docs/images/demo.gif" width="760" alt="A Python answer streaming from Torch on a Jetson AGX Orin: 767 tokens at 83.5 tokens per second, 9.6 seconds from request to last token">
</p>
<p align="center"><sub>Real time: Qwen4-35B-A3B UD-Q6_K_XL on a Jetson AGX Orin 64 GB, streamed through Torch 0.8.6's OpenAI-compatible
server (greedy, thinking off). 767 tokens at 83.5 tok/s; the prompt took 0.4 s.</sub></p>

## Speed

Tokens per second on a Jetson AGX Orin 64 GB (MAXN, JetPack 7) with a 262,144-token context:

| Model | Code review | Prose | Repetition | Prompt | Prompt, `--fast-prefill` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Qwen4-35B-A3B**<br><sub>UD-Q6_K_XL</sub> | **76.8** | **73.4** | **399.9** | **1,079** | **1,106** |
| Qwen4-35B-A3B<br><sub>GSQ-RCO IQ3_XXS</sub> | 89.5 | 80.6 | 250.9 | 989 | 1,032 |
| Qwen3.8-Flash-Next<br><sub>IQ3_S</sub> | 39.1 | 35.5 | 96.2 | 344 | 391 |
| Qwen3.8-Flash-Next<br><sub>UD-IQ3_XXS</sub> | 36.6 | 33.9 | 69.5 | 350 | 365 |
| Muse Glimmer 1.5 30B<br><sub>UD-Q4_K_XL</sub> | 34.0 | 28.9 | 37.9 | 727 | – |

<sub>Generated tokens per second for three kinds of answer, then prompt tokens per second: 4,096-token prompts and
256-token greedy answers, three requests per workload. The rates are medians. Code review and prose are what most
answers look like. Repetition benefits from long copies within the prompt. In a separate server test, Torch rewrote
a 2,300-token file at 303 tok/s
([long copied passages](docs/performance.md#long-copied-passages-for-every-request), Torch 0.8.7), and four requests at
once decode 100.6 tok/s together with `--slots 4` ([several requests at once](docs/performance.md#several-requests-at-once)).
We measured Qwen4-35B-A3B with Torch 0.9.0 on the command line, two runs per request: the nine prompts in
`bench/speed/` (4,107 tokens after formatting) in one process after a warm-up, with `--prefill 4096`, the MTP draft
file, the shipped 40,960-row draft vocabulary and `--spec 5 --spec-policy adaptive-stop`; `bench/speed_table.py` runs
it. The GSQ-RCO IQ3_XXS file was measured the same way with the same build
([the GSQ-RCO file](docs/performance.md#the-gsq-rco-iq3_xxs-file)). We measured Qwen3.8-Flash-Next IQ3_S with Torch
0.8.13 through the server with its defaults, its `--fast-prefill` column and UD-IQ3_XXS with Torch 0.5.0. We measured
Muse Glimmer 1.5 30B with Torch 0.9.0 on the command line, two runs per request: the nine prompts written for its chat template and
tokenizer by `bench/speed/make_tokens.py` (3,235 to 4,151 tokens), with its block drafter (`--draft
dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf --spec 15`). It reasons before it repeats a passage, so little of its 256
repetition tokens is the copy, and its files have no BF16 products for `--fast-prefill` to round
([Muse Glimmer 1.5](docs/glimmer.md#speculative-decoding-the-block-drafter)).
[How it is measured](docs/benchmarking.md#the-readmes-speed-table) · [All measurements](docs/performance.md)</sub>

## Install

On the Orin, as your own user (no sudo needed):

```sh
git clone https://github.com/skipauthenticate/torch.git && cd torch
scripts/install.sh
```

The installer checks your system, builds Torch into `~/.local`, downloads and verifies the model files (83.6 GB) and
builds the model's draft layer on your machine. It shows the model licenses and asks you to accept them before
anything is downloaded. A run from scratch takes about 20 minutes plus the download, and you can run it again at any
time: it resumes where it stopped. Read the script first; don't pipe it from the network into a shell.

For Qwen4-35B-A3B, run `scripts/install.sh --quant Qwen4-UD-Q6_K_XL` (55.1 GB with its vision encoder and its draft
layer, nothing to build), or `--quant Qwen4-IQ3_XXS` for its smaller GSQ-RCO file (40.2 GB): faster on code review
and prose, slower on prompts and repetition. For Qwen3.8-Flash-Next's UD-IQ3_XXS file instead of the default, run
`scripts/install.sh --quant UD-IQ3_XXS`. For Muse Glimmer 1.5 30B, run `scripts/install.sh --quant Glimmer-UD-Q4_K_XL`
(18.6 GB with its block drafter), or `--quant Glimmer-Q8_0` for its Q8_0 file (32.6 GB)
([model files](docs/model-files.md), [Muse Glimmer 1.5](docs/glimmer.md)).

[Install guide](docs/install.md) · [Model files and checksums](docs/model-files.md) · [Uninstall](docs/install.md#uninstalling)

## Use it

Start the server:

```sh
~/.local/bin/torch-server --context 16384
```

Then talk to it like any OpenAI-compatible server at `http://127.0.0.1:8080/v1`:

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S",
  "messages": [{"role": "user", "content": "Write a haiku about the Orin."}],
  "stream": true
}'
```

Streaming, thinking (returned as `reasoning_content`), stop strings, seeds, multi-turn conversations that don't
read the earlier turns again, tool calls for agent clients, forced ones too (`tool_choice` `required` or a named
function), and JSON answers that follow a schema (`response_format` `json_object` or `json_schema`) are all
supported (the server runs no tool; your client does). The server listens only on your machine unless you give it
an API key.
With `--prefix-memory-gib 2` it also keeps saved prompts, so conversations that share a system prompt start faster
and a conversation resumes its last turn after a client's title request. [Server guide](docs/server.md)

With Qwen4-35B-A3B the server also reads images: send them in a user message as `image_url` parts with a base64 data
URL (PNG, JPEG, WebP, GIF or BMP), as the OpenAI chat API does. Each image is resized to at most 1,024 tokens of
32 x 32 pixels (`--vision-max-tokens`); a photo of 640 x 488 pixels gets its first answer token in about a second.
[Images](docs/server.md#images)

The server answers one request at a time by default. `--slots 4` runs four at once, each with exactly the tokens it
would get alone: with Qwen4-35B-A3B they decode about 100 tok/s together, against about 64 for one request. Slots can
differ in size (`--contexts 262144,65536,65536,65536`), and `--kv-tokens N` shares one pool of KV memory between them, so
`--slots 4 --context 262144 --kv-tokens 131072` fits in the memory of four 65,536-token slots. Qwen3.8-Flash-Next runs
several slots too. [Several requests at once](docs/server.md#several-requests-at-once)

With one slot and no `--kv-tokens`, the server lends the unused tail of Qwen3.8-Flash-Next's KV cache to its experts
(`--lend-kv`, on by default; `--no-lend-kv` turns it off): about 4,000 more experts stay in memory and the tokens are
the same. [The server](docs/server.md)

`--fast-prefill` cuts the wait for the first token of a 4,096-token prompt by about a fifth (13.5 -> 10.5 s on code
review with the IQ3_S file) by rounding the prompt's activations to BF16 on the tensor cores; answers can then differ
from the default exact path. Off by default. [Server guide](docs/server.md)

For scripts and C programs there is also `torch run` and a small C API (`include/torch_engine.h`).
[Development guide](docs/development.md)

## Hardware

| Supported hardware | Needs |
| --- | --- |
| **NVIDIA Jetson AGX Orin 64 GB** (developer kit or module) | JetPack 7 (CUDA 13), about 85 GB of free NVMe space (55 GB for Qwen4-35B-A3B, 18.6 GB for Muse Glimmer 1.5) |

That is the only device. Supporting one board is what lets every kernel, memory decision and default fit the Orin's
unified memory, small L2 cache and 16 streaming multiprocessors.

## How it works

- **The whole model, mostly in memory.** The model's experts that are used most stay resident; the rest are read from
  the NVMe in 128 KiB pieces when they are needed, and the set adapts while it runs.
- **Speculative decoding with the model's own draft layer.** It proposes up to 5 tokens (Muse Glimmer's block drafter
  15) and one pass checks them, so each pass usually yields more than one token. Checking is exact.
- **Long context.** Up to 262,144 tokens, with the models' own sparse or sliding-window attention, and prompts are read
  in chunks of 4,096 tokens on the Orin's tensor cores.
- **Images.** Qwen4-35B-A3B's vision encoder turns each image into tokens on the GPU, and the model reads them with
  the 2-D positions it was trained with. A later turn that sends the same image again reuses the work done on it.
- **Exact by design.** Weights as stored, 8-bit activations in the dot products, F16 KV cache, F32 accumulators. Output
  does not depend on which experts are resident, and it matches the reference implementation within the parity gate. The
  opt-in `--fast-prefill` gives up the bitwise match with the default path for a shorter wait for the first token.

[Architecture](docs/architecture.md) · [Performance model](docs/performance.md)

## Help

[All guides](docs) · [Report a bug](https://github.com/skipauthenticate/torch/issues/new/choose) ·
[Security](SECURITY.md) · [Contribute](CONTRIBUTING.md) · [Changelog](CHANGELOG.md)

## License

The code is [MIT](LICENSE). The model files are not part of this project and keep their own licenses, which the
installer shows and asks you to accept ([NOTICE](NOTICE)).

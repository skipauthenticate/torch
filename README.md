<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/logo-dark.png">
    <img src="docs/images/logo-light.png" alt="Torch" width="340">
  </picture>
</p>

<h3 align="center">Fast, exact LLMs on the NVIDIA Jetson AGX Orin.</h3>
<p align="center">Qwen4, Qwen3.8 and Muse Glimmer, offline, behind an OpenAI-compatible API.</p>

<p align="center">
  <a href="#models">Models</a> · <a href="#install"><b>Install</b></a> · <a href="#use-it">Use it</a> ·
  <a href="#hardware">Hardware</a> · <a href="#help">Help</a>
</p>

<p align="center">
  <a href="https://github.com/skipauthenticate/torch/releases/latest"><img src="https://img.shields.io/github/v/release/skipauthenticate/torch?label=release&color=e8590c" alt="Latest release"></a>
  <a href="https://github.com/skipauthenticate/torch/actions/workflows/ci.yml"><img src="https://github.com/skipauthenticate/torch/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT license"></a>
</p>

**Free, open source, and built for one board.** Torch runs large language models on a Jetson AGX Orin 64 GB with up
to 262,144 tokens of context, and serves them to your apps, agents and coding tools over an OpenAI-compatible API.
Every CUDA kernel is tuned for the Orin, and the output is exactly what the model file computes: speculative decoding
changes the speed, never the tokens.

## Models

<details>
<summary><b>Qwen4-35B-A3B</b> · mixture of experts, 3B active · text and images</summary>

| File | Size | Code review | Prose | Repetition | Prompt | Prompt, `--fast-prefill` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **UD-Q6_K_XL** · Unsloth | 55.1 GB | 76.8 | 73.7 | 408.9 | 1,171 | 1,203 |
| **GSQ-RCO IQ3_XXS** · ISTA-DASLab | 40.2 GB | 90.1 | 80.2 | 254.1 | 1,052 | 1,101 |

Install with `--quant Qwen4-UD-Q6_K_XL` or `--quant Qwen4-IQ3_XXS`. UD-Q6_K_XL is the closer of the two to the
original model. Sizes include the draft layer and the vision encoder.

[Model files](docs/model-files.md#qwen4-35b-a3b) · [Images](docs/server.md#images)

</details>

<details>
<summary><b>Qwen3.8-Flash-Next</b> · mixture of experts · text</summary>

| File | Size | Code review | Prose | Repetition | Prompt | Prompt, `--fast-prefill` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **GSQ-RCO IQ3_S** · ISTA-DASLab | 83.6 GB | 39.1 | 35.5 | 96.2 | 344 | 391 |
| **UD-IQ3_XXS** · Unsloth | 83.6 GB | 36.6 | 33.9 | 69.5 | 350 | 365 |

IQ3_S is the installer's default; `--quant UD-IQ3_XXS` installs the other. Both are larger than the Orin's memory: the
most-used experts stay in memory and the rest stream from the NVMe. The installer builds the draft layer on your
machine. Measured with Torch 0.8.13 through the server, except UD-IQ3_XXS and the `--fast-prefill` column (Torch
0.5.0).

[Model files](docs/model-files.md)

</details>

<details>
<summary><b>Muse Glimmer 1.5 30B</b> · dense · text</summary>

| File | Size | Code review | Prose | Repetition | Prompt | Prompt, `--fast-prefill` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **UD-Q4_K_XL** · Unsloth | 18.6 GB | 34.0 | 28.9 | 37.9 | 727 | – |
| **Q8_0** · Unsloth | 32.6 GB | – | – | – | – | – |

Install with `--quant Glimmer-UD-Q4_K_XL` or `--quant Glimmer-Q8_0`. Q8_0 is the closer of the two to the original
model; UD-Q4_K_XL reads half the bytes per token. Sizes include the block drafter, which the speeds use. The model
reasons before it repeats a passage, so less of its answer is a copy, and its files have nothing for `--fast-prefill`
to round. Q8_0 was not measured this way ([its runs](docs/glimmer.md#speculative-decoding-the-block-drafter)).

[Muse Glimmer 1.5](docs/glimmer.md) · [Model files](docs/model-files.md#muse-glimmer-15-30b)

</details>

Qwen4-35B-A3B is the fastest of the three.

<sub>Tokens per second on a Jetson AGX Orin 64 GB (MAXN, JetPack 7) with a 262,144-token context: decoding three kinds
of 256-token greedy answer, then reading 4,096-token prompts, the median of three requests each. Code review and prose
are what most answers look like; repetition gains from copying long passages of the prompt. Measured with Torch 0.9.1
on the command line unless a model says otherwise; 0.9.2 and 0.9.3 measure the same.
[How it is measured](docs/benchmarking.md#the-readmes-speed-table) · [All measurements](docs/performance.md)</sub>

## Install

On the Orin, as your own user (no sudo needed):

```sh
git clone https://github.com/skipauthenticate/torch.git && cd torch
scripts/install.sh --quant Qwen4-UD-Q6_K_XL
```

Use any `--quant` from [Models](#models); without one, the installer picks Qwen3.8-Flash-Next's IQ3_S file. It checks
your system, builds Torch into `~/.local`, shows the model licenses for you to accept, then downloads and verifies the
files. It takes about 20 minutes plus the download, and running it again resumes where it stopped. Read the script
first; don't pipe it from the network into a shell.

[Install guide](docs/install.md) · [Model files and checksums](docs/model-files.md) · [Uninstall](docs/install.md#uninstalling)

## Use it

```sh
~/.local/bin/torch-server --context 16384
```

Then talk to it like any OpenAI-compatible server at `http://127.0.0.1:8080/v1`:

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "Qwen4-35B-A3B-UD-Q6_K_XL",
  "messages": [{"role": "user", "content": "Write a haiku about the Orin."}],
  "stream": true
}'
```

- **The chat API:** streaming, thinking (`reasoning_content`, with a token limit), tool calls (forced ones too), JSON
  answers that follow a schema, stop strings, seeds, token log-probabilities, `n` choices and `logit_bias`, plus
  `/v1/completions` and an optional `/metrics`. Your client runs the tools. [Server guide](docs/server.md)
- **Images** with Qwen4-35B-A3B: `image_url` parts with base64 data URLs, as in the OpenAI API.
  [Images](docs/server.md#images)
- **Several requests at once:** `--slots 4` decodes about 100 tok/s together with Qwen4-35B-A3B, and each request gets
  exactly the tokens it would get alone. [Several requests at once](docs/server.md#several-requests-at-once)
- **Saved prompts:** `--prefix-memory-gib 2` keeps the prompts conversations share, so they start faster.
- **Faster prompts:** `--fast-prefill` reads prompts in BF16 on the tensor cores (its column under
  [Models](#models)); answers can then differ from the exact default. Off by default.
- **Scripts and C programs:** `torch run` and a small C API (`include/torch_engine.h`).
  [Development guide](docs/development.md)

The server listens only on your machine unless you give it an API key.

## Hardware

| Supported hardware | Needs |
| --- | --- |
| **NVIDIA Jetson AGX Orin 64 GB** (developer kit or module) | JetPack 7 (CUDA 13), or JetPack 6 (CUDA 12.6) community-tested; NVMe space for the model files |

That is the only device. Supporting one board lets every kernel, memory decision and default fit the Orin's unified
memory, small L2 cache and 16 streaming multiprocessors. We test on JetPack 7. On JetPack 6, CI builds Torch with its
compilers and a user measured the speed table within 2% ([#41](https://github.com/skipauthenticate/torch/issues/41)),
but we don't run it ourselves ([JetPack 6](docs/install.md#jetpack-6)).

## How it works

- **Experts from the NVMe.** The most-used experts stay in memory; the rest are read in 128 KiB pieces when they are
  needed, and the set adapts while it runs.
- **Speculative decoding.** A draft layer proposes up to 5 tokens (Muse Glimmer's block drafter 15) and one pass
  checks them, so a pass usually yields more than one token.
- **Long prompts on the tensor cores.** Prompts are read in chunks of 4,096 tokens, with the models' own sparse or
  sliding-window attention.
- **Exact by design.** Weights as stored, 8-bit activations, F16 KV cache and F32 accumulators. The output does not
  depend on which experts are resident, and it matches the reference implementation within the parity gate.

[Architecture](docs/architecture.md) · [Performance model](docs/performance.md)

## Help

[All guides](docs) · [Report a bug](https://github.com/skipauthenticate/torch/issues/new/choose) ·
[Security](SECURITY.md) · [Contribute](CONTRIBUTING.md) · [Changelog](CHANGELOG.md)

## License

The code is [MIT](LICENSE). The model files are not part of this project and keep their own licenses, which the
installer shows and asks you to accept ([NOTICE](NOTICE)).

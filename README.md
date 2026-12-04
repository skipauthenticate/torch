<h1 align="center">Torch</h1>

<h3 align="center">A fast, exact local LLM engine for the NVIDIA Jetson.</h3>
<p align="center">Qwen4-35B-A3B and Qwen3.8-Flash-Next on the Jetson AGX Orin 64 GB, offline, with an OpenAI-compatible API.</p>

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
LLMs, locally on an NVIDIA Jetson AGX Orin 64 GB with their full 262,144-token context. It serves the model over an
OpenAI-compatible chat API, so your apps, agents and coding tools get a private, offline LLM at the edge. Every CUDA
kernel and default is tuned for this one device, and the output is exactly what the GGUF model file computes:
speculative decoding changes the speed, never the tokens.

## Speed

Jetson AGX Orin 64 GB, full 262K context, 4,096-token prompts, 256-token answers.

| Model file | Output | Prompt (4K) | Prompt (4K), `--fast-prefill` |
| --- | ---: | ---: | ---: |
| Qwen4-35B-A3B UD-Q6_K_XL | 48.3 to 109.5 tokens/s | 513 to 622 tokens/s | about the same |
| Qwen3.8-Flash-Next IQ3_S (default) | 33.2 to 70.2 tokens/s | 285 to 304 tokens/s | 358 to 391 tokens/s |
| Qwen3.8-Flash-Next UD-IQ3_XXS | 33.9 to 69.5 tokens/s | 323 to 350 tokens/s | 337 to 365 tokens/s |

Qwen4-35B-A3B keeps all its experts in memory (28.3 GiB) and drafts with its own multi-token-prediction layer; its row
was measured with `torch run` on the same nine prompts rendered with its chat template
([performance](docs/performance.md#qwen4-35b-a3b)).

A 4,096-token prompt is the wait before the first answer token: 6.6-8.0 s on Qwen4-35B-A3B; on Qwen3.8-Flash-Next
11.7-14.4 s by default, and with `--fast-prefill` 10.5-11.4 s on IQ3_S and 11.2-12.2 s on UD-IQ3_XXS. With
`--prefix-memory-gib 2`, a new conversation that shares a 2,073-token system prompt and tools starts answering in 2.3 s
instead of 8.7 s.

[How it is measured](docs/benchmarking.md) · [All measurements](docs/performance.md)

### Why `--fast-prefill` is off by default

`--fast-prefill` reads the prompt faster by running its BF16 matrix products on the GPU's tensor cores. To do that it
rounds the prompt's activations to BF16 first, and that rounding has costs:

- **Answers can change.** The numbers inside the model come out slightly different. In the benchmark behind the
  table, 14 of 18 answers differed from the default's at some token, often one where two choices were nearly tied.
- **No exact match with the default path.** By default, reading a prompt in chunks gives bit for bit the same result
  as feeding it one token at a time, at the model file's own precision. With `--fast-prefill` it does not. Its
  results are still the same from run to run and at any chunk size.
- **Less tested.** Prompts of 32K tokens or more, and sampled (non-greedy) answers, have not been checked with it.

Answer speed is the same with or without the flag.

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

For Qwen4-35B-A3B, run `scripts/install.sh --quant Qwen4-UD-Q6_K_XL` (52.2 GB, no draft layer to build). For
Qwen3.8-Flash-Next's UD-IQ3_XXS file instead of the default, run `scripts/install.sh --quant UD-IQ3_XXS`
([model files](docs/model-files.md)).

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
read the earlier turns again, and tool calls for agent clients (the server runs no tool; your client does) are all
supported. The server answers one request at a time and listens only on your machine unless you give it an API key.
With `--prefix-memory-gib 2` it also keeps saved prompts, so conversations that share a system prompt start faster
and a conversation resumes its last turn after a client's title request. [Server guide](docs/server.md)

`--fast-prefill` cuts the wait for the first token of a 4,096-token prompt by about a fifth (13.5 -> 10.5 s on code
review with the IQ3_S file) by rounding the prompt's activations to BF16 on the tensor cores; answers can then differ
from the default exact path. Off by default. [Server guide](docs/server.md)

For scripts and C programs there is also `torch run` and a small C API (`include/torch_engine.h`).
[Development guide](docs/development.md)

## Hardware

| Supported hardware | Needs |
| --- | --- |
| **NVIDIA Jetson AGX Orin 64 GB** (developer kit or module) | JetPack 7 (CUDA 13), about 85 GB of free NVMe space (55 GB for Qwen4-35B-A3B) |

That is the only device. Supporting one board is what lets every kernel, memory decision and default fit the Orin's
unified memory, small L2 cache and 16 streaming multiprocessors.

## How it works

- **The whole model, mostly in memory.** The model's experts that are used most stay resident; the rest are read from
  the NVMe in 128 KiB pieces when they are needed, and the set adapts while it runs.
- **Speculative decoding with the model's own draft layer.** It proposes up to 5 tokens and one pass checks them, so
  each pass usually yields more than one token. Checking is exact.
- **Long context.** The model's sparse attention reaches 262,144 tokens, and prompts are read in chunks of 4,096
  tokens on the Orin's tensor cores.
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

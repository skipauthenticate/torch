# Installing

`scripts/install.sh` installs the engine, the server and the model files on a Jetson AGX Orin 64 GB. It never runs
`sudo`, can be run again at any time (each step keeps what is done; a download resumes) and prints every path it
writes.

```sh
git clone https://github.com/skipauthenticate/torch.git && cd torch
scripts/install.sh --check                    # the system checks only
scripts/install.sh                            # prints the model licenses and asks you to accept them
scripts/install.sh --quant UD-IQ3_XXS         # Qwen3.8-Flash-Next's other supported file (model-files.md)
scripts/install.sh --quant Qwen4-UD-Q6_K_XL   # Qwen4-35B-A3B instead (model-files.md)
scripts/install.sh --quant Qwen4-IQ3_XXS      # Qwen4-35B-A3B's smaller GSQ-RCO file (model-files.md)
scripts/install.sh --quant Glimmer-UD-Q4_K_XL # Muse Glimmer 1.5 30B (glimmer.md); Glimmer-Q8_0 for its Q8_0 file
~/.local/bin/torch-server --context 16384     # then http://127.0.0.1:8080/v1 (docs/server.md)
```

Read the script before you run it; do not pipe it from the network into a shell.

Without `--quant`, the installer uses the model file it installed last (it writes the name to
`PREFIX/share/torch/quant`), else IQ3_S. So after `--quant UD-IQ3_XXS`, a plain `scripts/install.sh` keeps that file.

## What it does

1. **Checks** JetPack 7 (`nvidia-jetpack` 7.x) or [JetPack 6](#jetpack-6), a Jetson AGX Orin (tegra234, sm_87),
   CUDA 13.x, or 12.6 or newer on JetPack 6 (`CUDACXX`, `nvcc` on the path or `/usr/local/cuda`), 64 GB of memory,
   cmake 3.24 or later, ninja, a C++20 compiler, Python 3.12 with `venv`, curl and sha256sum. When something is
   missing it prints the one `sudo apt-get install` line to run. On JetPack 6 it lists CMake and Python as `fetch`
   instead when the system's are too old.
2. **Licenses**: prints the model repositories' licenses and links (for a Qwen4-35B-A3B or Muse Glimmer file one
   repository, Apache-2.0) and needs `--accept-model-licenses` or a typed `yes` before anything is downloaded. This
   project's code is MIT; the model files are not part of it (NOTICE).
3. **build**: CMake Release into `PREFIX/share/torch/build` (`nice`, 4 jobs; `--jobs N`), then installs
   `PREFIX/bin/torch`, `PREFIX/lib/libtorch_engine.so` and `PREFIX/include/torch_engine.h`. On JetPack 6 the pinned
   CMake and Python the checks listed are fetched first.
4. **server**: a virtual environment in `PREFIX/share/torch/venv` with `server/requirements.txt` (`--no-deps
   --require-hashes`), the `torch_server` package in `PREFIX/share/torch/server`, the shipped calibration in
   `PREFIX/share/torch/calibration` (the placement and draft vocabulary the server uses by default,
   [calibration/](../calibration/), one folder per model file) and the launcher `PREFIX/bin/torch-server`, which
   passes the installed library, model and draft file, and for a Qwen4-35B-A3B file its vision encoder (`--vision`). The
   models step writes the launcher again, so it always names the model file installed last.
5. **models**: the shards of the model `--quant` names (IQ3_S, the default: 2 shards; UD-IQ3_XXS: 4; Qwen4-UD-Q6_K_XL:
   2, its vision encoder `mmproj-BF16.gguf`, 0.9 GB, from the repository's root, and its draft layer
   `mtp-Qwen4-35B-A3B-Q8_0.gguf`, 2.0 GB, from `MTP/` at its own revision; Qwen4-IQ3_XXS: 2, shard 2 from the
   repository's `ngram/` folder, its vision encoder `mmproj-Qwen4-35B-A3B-BF16.gguf` from the root, and the same draft
   layer file from UD-Q6_K_XL's repository; Glimmer-Q8_0 and Glimmer-UD-Q4_K_XL: the one file and the block drafter
   `dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf`, 2.96 GB, from `dflash/`) in `--models DIR` (default
   `PREFIX/share/torch/models`). A shard already there is verified in place; a missing one is
   downloaded from the repository and revision [model-files.md](model-files.md) gives for it with `curl --fail
   --location --continue-at -` into `NAME.part`, which a later run resumes. Before the first download, one check
   makes sure the disk has room for every missing shard (less what their `.part` files hold). A `.part` that is
   already complete (a run stopped while verifying it) is verified without asking the server again.
   Every file is checked against `scripts/models.sha256` (the source of the hashes in
   [model-files.md](model-files.md); CI checks they agree), once: `PREFIX/share/torch/verified/` records each
   checked file's hash, size and time, and the server never hashes the 83.6 GB again. `HF_TOKEN`, when set, goes to
   Hugging Face as a bearer token through a file descriptor; it is never printed or put on a command line.
   `HF_ENDPOINT`, when set, replaces `https://huggingface.co` for the shards (a mirror).
6. **draft**: for the Qwen4-35B-A3B and Muse Glimmer files nothing: their draft file is one the models step
   downloaded (Qwen's updated multi-token-prediction block; Muse Glimmer's block drafter), which the launcher passes
   as `--draft`. For the Qwen3.8 files it builds the draft-layer file on this machine with
   `tools/make_draft.py` (numpy pinned with hashes in `scripts/draft-requirements.txt`, its own environment in
   `PREFIX/share/torch/draft-venv`): it reads the 31 `mtp.*` tensors of `Qwen/Qwen3.8-Flash-Next` by range requests
   (5.2 GB), checks that BF16 intermediate's sha256 before quantizing, writes `PREFIX/share/torch/draft/draft-iq4.gguf`,
   checks its sha256 and deletes the intermediate. The file is never uploaded. A different final sha256 (another
   machine's floating point) is a warning, not a failure: the draft layer changes speed, never output.
7. **smoke**: 16 greedy tokens of a fixed prompt must equal the ids recorded in the script for that model. It prints
   the model file it ran, and `PREFIX/share/torch/smoke.log` starts with it. For the Qwen4-35B-A3B files a second
   prompt asks about a test image (`tests/model/images/chart.ppm.gz`) through the vision encoder, against its own ids.

`--steps build,server,models,draft,smoke` runs some of these; `--wrap CMD` runs the build and the smoke test through
CMD (a shared machine's GPU lock).

## JetPack 6

We build and test Torch on JetPack 7. JetPack 6 is community-tested: CI builds Torch on every change with JetPack 6's
compilers (GCC 11 and CUDA 12.6 on Ubuntu 22.04, without a GPU), and a user measured the README's speed table on
JetPack 6 with CUDA 12.6 within 2% of ours ([#41](https://github.com/skipauthenticate/torch/issues/41)), but we don't
run it ourselves. The installer accepts JetPack 6 with CUDA 12.6 or newer and says so in its checks.

Ubuntu 22.04 has CMake 3.22 and Python 3.10, older than the build and the server need. When the system's are too old,
the installer fetches pinned builds into `PREFIX/share/torch/tools` after the licenses are accepted, each checked
against the sha256 in the script before it is unpacked: CMake 3.31.12 from Kitware's releases and Python 3.12.16 from
python-build-standalone. The rest comes from apt: `sudo apt-get install -y ninja-build g++ curl`.

If Torch fails on JetPack 6, open an issue with your JetPack, L4T and CUDA versions and the installer's output.

## Disk space

About 92 GB at the peak for a Qwen3.8-Flash-Next file: 83.6 GB of shards, 6.7 GB while the draft layer is built
(5.2 GB of it freed after), and about 2 GB of build files. Qwen4-UD-Q6_K_XL needs 52.2 GB of shards and 0.9 GB
for its vision encoder, and no draft build. Qwen4-IQ3_XXS needs 37.3 GB of shards, 0.9 GB for its vision encoder and
2.0 GB for the draft layer: 40.2 GB. Its shard 2 is UD-Q6_K_XL's, byte for byte: with UD-Q6_K_XL installed, a hard
link in the same folder (`ln Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf
Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf`) is verified instead of downloading 21.8 GB again, and the draft
file is already there. Muse Glimmer 1.5 needs 32.6 GB with the Q8_0 file and 18.6 GB with UD-Q4_K_XL, the drafter
included. The script checks free space for all the missing shards before the first download, and before
the draft build.

## Prerequisites

What the script used on the Orin where it was tested (JetPack 7.2.1, L4T R39.2.1, Ubuntu 24.04), from `dpkg -S` on
each tool:

| Tool | Package |
| --- | --- |
| nvcc | `cuda-nvcc-13-2` 13.2.86-1 (JetPack) |
| cmake | `cmake` 3.28.3-1build7 |
| ninja | `ninja-build` 1.11.1-2 |
| g++ | `g++-13-aarch64-linux-gnu` 13.3.0-6ubuntu2~24.04.1 |
| python3 | `python3.12-minimal` 3.12.3-1ubuntu0.17, with `python3.12-venv` (`venv`, `ensurepip`) |
| curl | `curl` 8.5.0-2ubuntu10.13 |
| sha256sum, install | `coreutils` 9.4-3ubuntu6.3 |

On a board without them: `sudo apt-get install -y cmake ninja-build g++ python3-venv curl`.

## What was tested

On the shared development Orin (JetPack 7.2.1), 2026-11-13, a clean copy of the commit run with `env -i`, an empty
home and an empty prefix:

- With `--models` pointing at the existing shards (verified in place), the first run took 19 minutes: checks, the
  build (78 s), both environments, the shards' sha256, the draft layer built from nothing (its BF16 input and the final
  file both matched `scripts/models.sha256`) and the smoke test (the recorded 16 ids). A second run took 3 s up to the
  smoke test: nothing hashed or built again.
- Shard 2 downloaded for real into an empty folder (shard 1 verified in place), interrupted at 6.1 GB and run again:
  it resumed from there, finished the 28,800,138,432 bytes in about 11 minutes in all and matched its sha256.
- Both shards downloaded for real into an empty folder: 83.6 GB in 27 minutes with the hashing (1,620 s), both
  matching `scripts/models.sha256`.
- `torch-server` from the prefix answered a chat request with speculative decoding on.

`--quant Qwen4-IQ3_XXS` on the same board, 2026-12-18, into an empty prefix: `--check`, the build, the server's
environment, both shards and the draft file verified in place (links to the board's copies), the vision encoder
downloaded and verified, then the draft and smoke steps (the recorded ids, with and without the image). The
repository's headers gave the pinned sizes and sha256s of its three files, shard 2's `ngram/` path included.

`--quant Glimmer-UD-Q4_K_XL` and `--quant Glimmer-Q8_0` on the same board, 2026-12-20 and 21: the server, models and
draft steps into an empty prefix (each file verified in place, links to the board's copies; 42 s for the 18.6 GB of
the UD-Q4_K_XL choice, hashing included), then the smoke step (both files give the recorded ids). The Glimmer-Q8_0
choice's `torch-server`, with its drafter and the server's default context, answered a chat request. The
repository's headers gave the pinned sizes and sha256s of the three files.

For JetPack 6 on 2026-12-16, in NVIDIA's CUDA 12.6 Ubuntu 22.04 image on Arm without a GPU, as the `jetpack6-build`
CI job runs it: the installer fetched CMake 3.31.12 and Python 3.12.16, built the engine with GCC 11.4 and CUDA 12.6
without a warning and made the server's environment; every other target built, the parity tests included, and the 16
unit tests passed. A second run found both tools in place. Not run on a JetPack 6 board.

On a shared board the smoke test can find too little memory when another job has just released the GPU (the engine
says so in `smoke.log`); `--steps smoke` runs it again. Not verified on a newly flashed board.

## Uninstalling

Everything is under the prefix and the models folder:

```sh
rm -f ~/.local/bin/torch ~/.local/bin/torch-server ~/.local/lib/libtorch_engine.so ~/.local/include/torch_engine.h
rm -rf ~/.local/share/torch          # build, environments, server, draft layer, the default models folder, stamps
```

A `--models DIR` outside the prefix stays until you delete it.

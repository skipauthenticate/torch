# Development

How to build the engine, run its tests, and find your way around the code. To bring up a new model, follow
[adding-a-model.md](adding-a-model.md).

## Toolchain

| Tool | Version | Notes |
| --- | --- | --- |
| JetPack | 7.x (L4T R39) | On the Orin. 6.x (L4T R36) is community-tested ([install.md](install.md#jetpack-6)); earlier releases are not supported |
| CUDA | 13.x | Comes with JetPack 7 (JetPack 6: 12.6); the engine compiles for `sm_87` only |
| CMake | 3.24 or newer | |
| Ninja | any recent | Recommended generator |
| C++ compiler | GCC 11 or newer, Clang 18, or Apple Clang | C++20 |
| Python | 3.10 or newer | Server, tools and test fixtures; CI uses 3.12 |

The host-only parts (the GGUF reader, the format reference code, `torch inspect` and their tests) build on any Linux
or macOS machine. CI builds them with GCC 13 and Clang 18 on Ubuntu 24.04 and with Apple Clang on macOS 15. It also
builds everything, the GPU engine and the parity tests included, with JetPack 6's GCC 11 and CUDA 12.6 on Ubuntu 22.04
(Arm, no GPU). Windows is not supported: the reader uses POSIX `pread` and `mmap`.

## Building

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

On a machine without CUDA (a laptop, CI), the same commands build the host-only parts: the GGUF reader, the format
reference code, the memory budget, the direct-I/O reader, the PLE hash and `torch inspect`. When CMake finds a CUDA
compiler it also builds the GPU engine for `sm_87` only: the kernels, `torch run`, the parity tests and the
microbenchmarks. On the Orin, put CUDA 13 on the path first (`export PATH=/usr/local/cuda-13.2/bin:$PATH`).

Useful options:

| Option | Default | Effect |
| --- | --- | --- |
| `-DTORCH_CUDA=ON/OFF` | ON when CUDA is found | Build the GPU engine |
| `-DTORCH_TESTS=ON/OFF` | ON | Build the tests |
| `-DTORCH_WERROR=ON/OFF` | OFF | Treat compiler warnings as errors (CI turns it on) |
| `-DTORCH_SANITIZE=ON/OFF` | OFF | Build with AddressSanitizer and UndefinedBehaviorSanitizer; use with a Debug build |
| `-DTORCH_FUZZ=ON/OFF` | OFF | Build the fuzz target `gguf_fuzz`; needs LLVM Clang |
| `-DCMAKE_BUILD_TYPE=Debug` | Release | Debug build |

`build/torch --version` prints the version and the git commit the build was configured from.

## Tests

```sh
ctest --test-dir build --output-on-failure      # everything that can run on this machine
ctest --test-dir build -L unit                   # host-only unit tests (what CI runs)
ctest --test-dir build -L parity                 # GPU kernels against their CPU references (Orin only, from M2)
```

The unit tests:

| Test | What it checks |
| --- | --- |
| `dequant` | The CPU reference dequantization of all 16 formats against the numpy reference's values in `tests/fixtures/quant_blocks.bin` |
| `gguf` | The reader on `tests/fixtures/tiny.gguf`, and on truncated and corrupt headers the test builds |
| `tokenizer_export` | `torch inspect --export-tokenizer` on small headers the test builds: JSON escapes, the added tokens' flags, unused ids left out, and the files it refuses |
| `inspect_json`, `inspect_header_only`, `inspect_check` | `torch inspect` on the fixture, on a copy of it cut inside the tensor data, and `--check`, which opens the fixture as loading does and refuses it (shard 1 of 2 under another name) |

With the sanitizers:

```sh
cmake -S . -B build-asan -G Ninja -DCMAKE_BUILD_TYPE=Debug -DTORCH_SANITIZE=ON
cmake --build build-asan
ctest --test-dir build-asan -L unit --output-on-failure
```

On macOS 26 with Apple Clang 17, AddressSanitizer hangs before `main` even for an empty program (seen on
2026-11-03), so run this build on Linux. UndefinedBehaviorSanitizer alone works on macOS.

The unit tests also cover the memory budget (`budget`), direct reads and the read pool (`direct_io`, which reads a
file it writes in the build directory, because tmpfs does not support `O_DIRECT`) and the PLE n-gram hash
(`ple_rows`). The parity tests (Orin only) compare each GPU kernel with a scalar CPU reference on random data:
`gemv` (every quantized format, BF16, and experts in mapped and device memory), `norm`, `hc`, `deltanet`,
`attention`, `moe`, `ple` and `vision` (the vision encoder's kernels, and the rotary kernels' M-RoPE positions against
the model's position rule).

### Running the model

`torch run` feeds token ids through the model one at a time, then decodes greedily and prints each step's top
log-probabilities. It finds shard 2 next to shard 1 by its split name:

```sh
build/torch run Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf --tokens 48,25,3437,369,220,16,22,2942,220,17,18,30,198,32,25 -n 16
```

It prints the memory budget first (MemAvailable, every reservation, how many experts per layer are resident) and
refuses to start when less than the 6 GiB floor would be left. `--resident K` keeps exactly K experts per layer
resident (0 reads every routed expert from the SSD), `--logits FILE` writes every step's raw logits, and `--json
FILE` writes every step's top log-probabilities for the parity script. The context is limited to 2,048 tokens until
milestone M6: below that, the model's sparse attention selects every cell, so dense attention is exact.

`--tokens @FILE` reads the ids from a file (as `bench/workloads/` stores them), `--placement COUNTS` keeps the
most-routed experts of a route-count file resident (with `--resident-total N`, the placement and the top-up stop at N
experts in total, so two runs compare at equal bytes whatever memory is free) and `--route-counts COUNTS` adds the
routing of this run's generated tokens to one (the prompt's routing predicts the generation's poorly), and `--quiet
--profile` prints only the speed, the generated ids and where decode time went. Each token runs as one CUDA graph;
`TORCH_EAGER=1` launches kernel by kernel instead (the output is byte-identical), and `TORCH_DUMP_DIR=dir
TORCH_DUMP_STAGES=router,...` writes the named stages' values per position and layer.

### Verify windows and speculative decoding

- `--window T [--accept K]` feeds the prompt in windows of T tokens (1 to 8), keeping K of each. Every position's
  results must equal `--window 1`'s bit for bit, which tests windows and their rollback.
- `--draft FILE` loads the draft layer (`tools/make_draft.py OUT --experts iq4` builds it). `--draft-variants
  stream:40960 --draft-vocab VOCAB` picks one RMS per stream and a 40,960-row head subset; `bench/draft_acceptance.py
  vocab` writes VOCAB.
- `--spec D` then generates speculatively, with windows of the last token and up to D drafts (1 to 7; 1 to 15 with
  Muse Glimmer's block drafter).
  `--spec-policy fixed|adaptive|adaptive-stop|adaptive-tight` chooses how many a window verifies (default adaptive-stop).
  With `--quiet`, exact prefill and greedy selection, adaptive policies can also check a longer copy from the prompt.
  The draft limit applies to model predictions. Torch checks every copied position with the full model.
  A request that needs raw prediction scores keeps the short windows.
- `--swap N` makes up to N missed experts resident after each window, and `--swap-prompt M` caps it during the
  prompt (M4 runs `--spec 5 --swap 32 --swap-prompt 0`).
- `--check-draft-kv` decodes the history again after a speculative run and requires the draft layer's K/V to match,
  bit for bit.
- `--draft-depth D --acceptance-report FILE` measures the draft layer's acceptance per depth, one token at a time.
- The generated ids are the same with and without `--draft`, `--spec` and `--swap`; only speed changes.

To check the Qwen4 draft cache on the Jetson, run
`build/tests/batch_test draft-chunk MODEL 8192 DRAFT PROMPT.tokens`. Use the Q8_0 draft file and
at least 4,096 input tokens. The test compares the keys and values with one-position passes.
It checks both ways to normalize the hidden states and a chunk that is too short for the large pass.

### Benchmarks

`bench/run_workloads.py --torch build/torch --model MODEL --out RESULT.json --placement COUNTS` runs the three
workloads of [benchmarking.md](benchmarking.md) and writes the result file; `--calibrate COUNTS` records the route
counts from the held-out calibration prompts. `--spec-args "ARGS"` passes the speculative-decoding arguments to `torch
run` in both modes, and the result then records each request's tokens per window, drafts verified and the split of a
window's time. The M4 runs use `--placement calib-spec.txt` and ARGS `--draft DRAFT --draft-variants stream:40960
--draft-vocab VOCAB --spec 5 --spec-policy adaptive-stop --swap 32 --swap-prompt 0`; calib-spec.txt is `--calibrate
calib-spec.txt --placement calib.txt` with ARGS up to `adaptive-stop`. `build/torch_bench_kernels MODEL --json FILE`
times every kernel of a token in GB/s against the 180 GB/s ceiling, and `bench/kernel_gates.py FILE` checks that result
against the decode gates.

`bench/tune_kernels.py MODEL --save RUN.json` is the tuning harness for any model the engine can read the tensor table
of. It runs `torch_bench_kernels MODEL --matrices` at verify-window widths 1 to 16, 24, 32, 48 and 64 (`--widths`) and
on prompt chunks of 256 to 4,096 columns (`--chunks`). Every 2-D weight a token multiplies, deduplicated by format and
shape, is timed alone on the kernel its format takes: `gemv_q8` or `gemv_bf16` in windows (more than 8 columns in
launches of 8), `gemm_q8` in prompt chunks (the window kernel where `gemm_q8` cannot run). The forward pass runs some of
them otherwise (matrices that read one input in one grouped launch, a mixer's own kernels), so a case is the matrix's
own cost, not its launch in the model; for the Qwen files, `torch_bench_kernels MODEL` without `--matrices` times the
forward pass's own launches at 1 to 8 columns. Each case shows GB/s, TOPS and its share of its roofline: its bytes at
the 204.8 GB/s peak (streaming reaches about 180) or its operations at the 85 TOPS int8 tensor-core peak, whichever
takes longer. The bytes count the weights once, so a window or chunk split into launches of 8 shows what the split
costs. Each width's total is the time of one window over every matrix, with the tokens a second it gives when the
draft's tokens are all accepted. `--baseline OLD.json` adds each case's change in time per launch against a saved run,
and `--compare OLD.json NEW.json` compares two saved runs without a GPU. A matrix whose kernel refuses a width is listed
as failing. The harness only times: the bitwise checks stay in ctest.

### Model parity

`tests/model/parity.py` (standard library only) compares Torch's next-token log-probabilities with those of a second
implementation of the model on the same file. `tests/model/reference.json` holds that implementation's output for
five fixed prompts: the token ids, 32 greedy continuation tokens and the top-5 log-probabilities at every generated
position.

```sh
python3 tests/model/parity.py compare --torch build/torch --model MODEL-00001-of-00002.gguf --ref tests/model/reference.json
```

`compare` feeds each prompt followed by the reference's own continuation (teacher forcing), so one near-tie does not
end the comparison. The gate: at every generated position Torch's most likely token is the reference's greedy token,
or the reference ranks Torch's choice within `--tie` of its own; and the mean over all positions of KL(reference ||
Torch), on the reference's top-5 tokens plus the remaining mass, is at most `--max-mean-kl`. The largest log-probability
gap on tokens both top-5 lists share is printed but not gated: it falls on improbable tokens and varies as much between
two runs of the reference itself.

`spread` measures the same numbers between two runs of the reference with different numerics. Each file's committed
reference is that implementation with the experts of the first 2 of 48 layers on the CPU. That is the fewest that
leave 8 GiB free on the Orin: with every expert on the GPU, the weights alone would leave about 6.3 GiB (projected
from the server's memory breakdown at 2 layers). Three pairs
measure the reference's own spread, each against the committed run:

- the experts of 4 layers on the CPU instead of 2;
- the prompt in batches of 8 tokens instead of 512, which uses other GPU kernels;
- flash attention off instead of on.

`--max-mean-kl` is twice the largest of the three, and `--tie` stays 0.38. Measured on the Jetson AGX Orin 64 GB on
2026-11-16, IQ3_S file (`tests/model/reference.json`):

| Pair | Greedy tokens agreeing | Mean KL | Largest top-5 gap |
| --- | ---: | ---: | ---: |
| Reference, 2 vs 4 CPU layers | 155 of 160 | 0.00146 | 0.98 |
| Reference, prompt batches of 512 vs 8 | 160 of 160 | 0.00087 | 0.97 |
| Reference, flash attention on vs off | 122 of 160 | 0.00164 | 0.95 |
| Torch vs the committed reference | 160 of 160 | 0.00143 | 1.27 |
| Torch with `--fast-prefill` | 160 of 160 | 0.00179 | 1.05 |

The thresholds are the defaults: `--tie 0.38` and `--max-mean-kl 0.00328`.

The UD-IQ3_XXS file has its own reference, `tests/model/reference-ud-iq3_xxs.json`: the same five prompts computed
the same way on that file. Never compare one file's logits with the other file's reference.

| Pair | Greedy tokens agreeing | Mean KL | Largest top-5 gap |
| --- | ---: | ---: | ---: |
| Reference, 2 vs 4 CPU layers | 110 of 160 | 0.00258 | 0.88 |
| Reference, prompt batches of 512 vs 8 | 129 of 160 | 0.00094 | 0.76 |
| Reference, flash attention on vs off | 160 of 160 | 0.00298 | 1.10 |
| Torch vs the committed reference | 158 of 160 (2 near-ties) | 0.00249 | 1.16 |
| Torch with `--fast-prefill` | 157 of 160 (2 near-ties, 1 miss) | 0.00430 | 1.73 |

```sh
python3 tests/model/parity.py compare --torch build/torch --model Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf \
  --ref tests/model/reference-ud-iq3_xxs.json --max-mean-kl 0.00596
TORCH_REF=tests/model/reference-ud-iq3_xxs.json TORCH_MAX_KL=0.00596 tools/check_orin.sh   # the same in the checks
```

Its threshold is 0.00596. The file stores the hyper-connection mixers as Q8_0, so both implementations round those
mixers' inputs to 8 bits per 32 values, where the IQ3_S file's BF16 mixers take F32 inputs. Those 8-bit inputs amplify
any change in rounding upstream, so the reference also spreads more against itself: flash attention on vs off moves
it by 0.00298 on this file, against 0.00164 on the IQ3_S file.

With `--fast-prefill` (every position its own prefill chunk, so the prompt's products run on the tensor cores), the
UD-IQ3_XXS file fails the top-1 rule at one position. In "Q: What is 17 times 23?", at the 19th generated token, the
reference's greedy token is a newline (log-probability -0.52; Torch -1.09) and Torch's is the end of the turn (Torch
-0.62; the reference -1.43). The reference ranks them 0.91 apart, above the 0.38 near-tie rule. So UD-IQ3_XXS with
`--fast-prefill` fails model parity, although its mean KL (0.00430) is under the threshold. The default path passes
both conditions on both files, and so does `--fast-prefill` on the IQ3_S file.

**Qwen4-35B-A3B.** Each file has its own reference from the second implementation (commit `a274a394`), made with
`tests/model/make_reference.py` from its server with everything on the GPU (both files fit), flash attention on and the
n-gram table on the CPU: `tests/model/reference-qwen4-ud-q8_k_xl.json`, `reference-qwen4-ud-q6_k_xl.json` and
`reference-qwen4-gsq-rco-iq3_xxs.json`. Measured on the Orin on 2026-12-04 (the GSQ-RCO IQ3_XXS file on 2026-12-18):

| Pair | Greedy tokens agreeing | Mean KL | Largest top-5 gap |
| --- | ---: | ---: | ---: |
| Reference, flash attention on vs off (UD-Q8_K_XL) | 107 positions compared | 0.00259 | 1.04 |
| Reference, prompt batches of 512 vs 8 (UD-Q8_K_XL) | 130 positions compared | 0.00088 | 0.93 |
| Torch vs the reference, UD-Q8_K_XL | 154 of 160 (5 near-ties, 1 miss) | 0.00729 | 2.38 |
| Torch vs the reference, UD-Q6_K_XL | 155 of 160 (5 near-ties) | 0.00622 | 2.04 |
| Torch vs the reference, GSQ-RCO IQ3_XXS | 158 of 160 (2 near-ties) | 0.00749 | 2.19 |

Twice the larger spread is 0.00518, which all three files exceed. Two prompts carry the excess, "The capital of France is"
(0.0206 on UD-Q8_K_XL) and "Q: What is 17 times 23?" (0.0103); on the other three Torch is within the reference's own
spread (0.0012 to 0.0030). They are the prompts on which the reference moves most against itself: its greedy runs with
flash attention on and off part at the 9th and the 2nd token. Every block of Torch's forward pass equals a numpy
computation from the file's weights (the mixers, DeltaNet, attention and the experts, to 1e-7 where the inputs are F32
and to the 8-bit rounding of the activations otherwise). The runs part where a router near-tie flips: in the first
prompt at the third position, layer 22's 8th and 9th experts are 0.0055 apart, and the 8-bit activations move the
router logits by 0.026.

To tell which side is closer to the model, `tests/model/float_reference.py` computes the UD-Q8_K_XL file in float32,
without the activation rounding both engines do (`reference-qwen4-ud-q8_k_xl-float32.json`, those two prompts on the
first reference's tokens):

| Prompt | Torch vs float32 | Reference vs float32 |
| --- | ---: | ---: |
| "The capital of France is" | 0.0173 (29 of 32 top-1) | 0.0326 (29 of 32) |
| "Q: What is 17 times 23?" | 0.0209 (32 of 32) | 0.0229 (31 of 32) |

So on this model the reference is no closer to the exact computation than Torch is, and its spread understates its own
error. For Qwen4 the gate is the float32 computation: Torch's mean KL against it no larger than the reference's, and
its top-1 agreement with it no lower. The other three prompts still need their float32 run (about 8 s a token on the
Orin's CPU), and so does UD-Q6_K_XL, whose Q6_K experts float_reference.py does not read yet.

How far each smaller file is from UD-Q8_K_XL: Torch on it against UD-Q8_K_XL's reference, whose tokens it is fed
(2026-12-18). UD-Q6_K_XL: 153 of 160 top-1 (5 near-ties), mean KL 0.0126. GSQ-RCO IQ3_XXS: 148 of 160 (4
near-ties), mean KL 0.0547, from 0.0121 on the code prompt to 0.0845 on photosynthesis.

**Long prompts.** The three prompts of 4,046, 4,028 and 32,700 tokens use a reference with the experts of 4 layers on
the CPU: with 2, its 33,000-token context would leave about 7.1 GiB. Torch reads each prompt in prefill chunks of 4,096
and then generates 32 greedy tokens; `spread` compares the two runs up to the first token where they differ. The pairs
are the same three, with two limits:

- prompt batches of 8 for the first two prompts only: at the first prompt's 28.3 tokens/s, the third would take over
  19 minutes, the board's limit for one job;
- flash attention on vs off with both runs in batches of 128: off in batches of 512 needs a compute buffer 1.1 GiB
  larger, which does not fit.

| File | 4 vs 8 CPU layers | Batches of 512 vs 8 | Flash attention | Threshold | Torch |
| --- | ---: | ---: | ---: | ---: | ---: |
| IQ3_S | 0.00086 | 0.00127 | 0.00146 | 0.00292 | 0.00193 over 73 positions, 1 near-tie |
| UD-IQ3_XXS | 0.00098 | 0.00271 | 0.00199 | 0.00542 | 0.00345 over 80 positions, 3 near-ties |

**Why these references and thresholds changed (2026-11-16).** Until then the committed references put the experts of
4 layers on the CPU, and the spread came from more CPU layers (4 vs 8, 8 vs 32, 32 vs 40), with thresholds 0.0041
(IQ3_S) and 0.00312 (UD-IQ3_XXS). An op-by-op comparison on 2026-11-15 showed that the reference's CPU experts compute
a different function: they round their inputs to 8 bits per 256 values, where its GPU kernels and Torch round per 32.
On layer 0, that rounding alone accounts for the whole difference between the two implementations on both files
(the first prompt, 36 positions). Each of Torch's operations checked in layers 0 to 2 matched a numpy computation of
its own definition to within 1e-7 (relative). So the old spread mostly measured
the reference's CPU path, which the committed reference used in its first 4 layers. The new rule moves the reference as
close to all-GPU as memory allows and adds two spreads that stay on the GPU. **The rule was set after Torch's numbers
against the old references were known**: short prompts 0.00196 (IQ3_S) and 0.00272 (UD-IQ3_XXS), long prompts 0.00192
and 0.00345, both above the thresholds the old rule gives long prompts (0.00172 and 0.00196).

**Muse Glimmer 1.5.** `tests/model/reference-glimmer-q8_0.json` holds the five prompts, each after
`<|begin_of_text|>`, from the second implementation (commit `cd2112da`) on the Q8_0 file: `make_reference.py` against
its server with every layer on the GPU, flash attention on, a context of 66,560 and the file read with direct I/O
(`-lm dio`). Its server is built with fast math. Measured on the Orin on 2026-12-20 (Torch's row on 2026-12-21):

| Pair | Greedy tokens agreeing | Mean KL | Largest top-5 gap |
| --- | ---: | ---: | ---: |
| Reference, prompt batches of 512 vs 8 | 140 positions compared | 0.00013 | 0.19 |
| Reference, flash attention on vs off | 160 positions compared | 0.00013 | 0.71 |
| Torch vs the reference | 157 of 160 (3 near-ties) | 0.00017 | 0.79 |

```sh
python3 tests/model/parity.py compare --torch build/torch --model Muse-Glimmer-1.5-30B-Q8_0.gguf \
  --ref tests/model/reference-glimmer-q8_0.json --max-mean-kl 0.00026
```

Its threshold is 0.00026.

Long prompts are checked the same way, outside the repository: a 4,222-token prompt (Torch's model source and a
question) beside the five, and a 16,226-token one, Torch reading each prompt in chunks of 4,096 (`--prefill 4096`).
There two greedy runs of the reference part early, so its spreads are scored on reference A's own continuation
(`make_reference.py --forced`), at every position: flash attention off gives 0.00085 over the six prompts (0.00407 on
the 4,222-token one) and 0.00053 over the long one, prompt batches of 8 give 0.00087 and 0.00125. The thresholds are
twice the larger: 0.00174 and 0.00250. Torch gives 0.00046 and 0.00046 (2026-12-21). This rule was set after Torch's
numbers with exact attention were known (0.00073 and 0.00190); its attention now rounds as a flash attention kernel
does ([architecture.md](architecture.md)).

`tests/model/reference-glimmer-ud-q4_k_xl.json` holds the same five prompts from the same server and options on the
UD-Q4_K_XL file. There the reference's GPU runs barely part (teacher-forced: flash attention off 0.000085, prompt
batches of 8 0.000093), and Torch is further off: 0.00039, its greedy token the reference's at 156 of 160 positions
and a near-tie at the other 4. Torch takes a Q4_K product's input in blocks of 256 values, as the reference's CPU
path does, and its GPU path in blocks of 32; yet the reference's two paths differ from each other as much as Torch
differs from either. Measured on 2026-12-21, the CPU path with every layer on the CPU (`--device none -ngl 0`),
teacher-forced on the GPU run's tokens:

| Pair | Five prompts (160 positions) | 4,222-token prompt (32 positions) |
| --- | ---: | ---: |
| Reference, CPU vs GPU | 0.00040 | 0.00198 |
| Torch vs the reference's GPU path | 0.00039 | 0.00131 |
| Torch vs the reference's CPU path | 0.00049 | 0.00203 |

So this file's thresholds are twice the reference's CPU-vs-GPU spread: 0.00080 on the five and 0.00133 on the six
prompts (0.00066 over their 192 positions), against the GPU reference. They were set after Torch's numbers were known;
Torch gives 0.00039 and 0.00054. For scale, Torch on this file against Torch on the Q8_0 file: mean KL 0.0217 over the
six prompts, the same greedy token at 178 of 192 positions. The 16,226-token prompt is checked on the Q8_0 file only:
the CPU path takes more than 15 minutes for it, so it has no spread here.

```sh
python3 tests/model/parity.py compare --torch build/torch --model Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
  --ref tests/model/reference-glimmer-ud-q4_k_xl.json --max-mean-kl 0.0008
```

### Model parity with images

`tests/model/reference-qwen4-ud-q6_k_xl-images.json` holds three prompts with images, from
`tests/model/prompts-images.json`: one picture, another, and both in one message. The pictures are
`tests/model/images/*.ppm.gz`, drawn by `tests/model/make_images.py` with sides that are multiples of 32, so neither
implementation resizes them. The reference is the second implementation's server with its vision encoder
(`--mmproj mmproj-BF16.gguf`, the options of the Qwen4 references above), through `make_reference.py`, which sends an
entry's pictures as multimodal data:

```sh
python3 tests/model/parity.py compare --torch build/torch --model Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf \
  --vision mmproj-BF16.gguf --ref tests/model/reference-qwen4-ud-q6_k_xl-images.json --max-mean-kl 0.05
```

`parity.py` prefills each prompt with its images and feeds the reference's continuation one token at a time
(`torch run --window-last`). The reference is less stable on images than on text: moving only its vision encoder to
the CPU, or turning flash attention off, changes its greedy answer to the first prompt at the first token. Measured on
the Orin on 2026-12-05 (KL as parity.py computes it, against the committed reference):

| Run | Sign | Chart | Both | All |
| --- | ---: | ---: | ---: | ---: |
| Reference, vision encoder on the CPU | 0.029 | 0.010 | 0.089 | 0.024 over 40 positions |
| Reference, flash attention off | 0.007 | 0.005 | 0.106 | 0.023 over 40 positions |
| Torch | 0.021 | 0.020 | 0.046 | 0.029 over 96 positions |
| Torch with the reference's image rows (`TORCH_VISION_ROWS`) | 0.014 | 0.009 | 0.053 | 0.025 |

The gate is twice the larger spread: 0.05. Torch's greedy tokens agree with the reference's at 94 of the 96
positions; the other two are near-ties. The spread rows stop at the first token where the two runs part, so they
count fewer positions.

Two more checks separate the encoder from the language model:

- `TORCH_VISION_ROWS=FILE[,FILE...]` makes the encoder take each image's rows from a file (tokens x 2,048 F32), for
  example another implementation's, so the language model is compared on the same inputs (last row of the table).
- `tests/model/vision_reference.py` computes the encoder in numpy from the file's weights and compares
  `torch vision --out`'s rows with it; `--emulate` rounds what Torch rounds (BF16 products, F16 attention), and
  `TORCH_VISION_DUMP=DIR` writes the residual stream after each block for a block-by-block comparison. On the three
  pictures Torch's rows are 0.4 to 0.8% of their RMS from float32 at the median, the second implementation's 1.0 to
  1.4%. Each block of Torch's matches the numpy block on Torch's own input to 0.3% on every patch. A few tokens are
  ill-conditioned: on a test photo (any picture; `tools/prepare_image.py` writes the PPM) one token's row lands 0.2 or
  4.5 times its RMS from float32 depending on 0.1% perturbations of the products' inputs, in Torch, in the numpy
  emulation and in the reference alike. It takes about 4 s on a Mac (numpy with Accelerate) and 7 minutes on the
  Orin's CPU.

### Residency independence

The output must not depend on which experts are resident. Run the same tokens with different residency and compare
the logits byte for byte:

```sh
build/torch run MODEL-00001-of-00002.gguf --tokens ... -n 16 --logits logits-max.bin   # as many as fit
build/torch run MODEL-00001-of-00002.gguf --tokens ... -n 16 --resident 256 --logits logits-256.bin
build/torch run MODEL-00001-of-00002.gguf --tokens ... -n 16 --resident 0 --logits logits-0.bin
cmp logits-max.bin logits-256.bin && cmp logits-max.bin logits-0.bin
```

### On the shared Orin

The development board is shared with other work, a server among it. Each kind of job takes its own `flock`:

- A build takes the build lock (one at a time, `nice -n 10`, `-j 4`, only the targets it needs) and holds the quiet
  lock shared. A single-file compile (one compiler process, no `-j`) takes a lock of its own instead, so a kernel
  iteration never waits behind full builds; at most one runs beside the one full build.
- A timed run holds the quiet lock alone, so no build runs beside it, and each engine process holds the board's GPU
  lock. While it waits for the quiet lock it holds the build locks, so new builds queue behind it instead of keeping the
  quiet lock busy, and once it has the locks it checks again that the server is idle before stopping it. A long run that
  times nothing, such as training, keeps every build out the same way for its whole length.
- A kernel microbenchmark on synthetic weights (`torch_bench_kernels`, `bench/tune_kernels.py`: they read only the GGUF
  header) needs no model, so it runs beside the server without stopping it: once the server is listening (its model
  loaded) and has had no connection and an idle GPU for 20 s, and no stop of the server is running. A stop that finds
  such runs queued lets them go first: it keeps new builds from starting until no run is left or 10 minutes pass, and
  only then waits for the server to go idle, still keeping builds out until it holds the quiet lock; runs queued after
  that wait for it. A run holds the quiet lock, stays under about 6 GiB and 300 s, never takes the GPU lock the server
  holds, and is killed the moment a request arrives; then it runs again.

Copy the tree to the board with `rsync -rlpD --checksum` rather than `-a`: `-a` keeps the source machine's
modification times, and the build on the board can then skip files that changed.

`tools/check_orin.sh` runs everything a milestone must pass on the board, from the development machine:
`TORCH_ORIN=user@host TORCH_MODEL=/path/on/board/MODEL-00001-of-00002.gguf TORCH_GPU_LOCK=/path/to/lock
tools/check_orin.sh` copies the tree, builds it, and under the lock runs the unit, kernel parity and model parity
tests, the graph-versus-eager and residency checks, and the kernel harness against its gates. `TORCH_DRAFT` adds the
prefix checkpoint checks, and `TORCH_MODEL_UD` the UD-IQ3_XXS file's checks (see the script's header).

### Fuzzing

The reader parses untrusted files, so it has a libFuzzer target. It needs LLVM Clang and its runtime libraries (on
Ubuntu 24.04, the `clang-18` and `libclang-rt-18-dev` packages):

```sh
CC=clang-18 CXX=clang++-18 cmake -S . -B build-fuzz -G Ninja -DCMAKE_BUILD_TYPE=Debug -DTORCH_FUZZ=ON -DTORCH_SANITIZE=ON
cmake --build build-fuzz --target gguf_fuzz
mkdir -p build-fuzz/corpus && cp tests/fixtures/tiny.gguf build-fuzz/corpus/
build-fuzz/tests/gguf_fuzz -max_total_time=60 build-fuzz/corpus
```

CI runs it for 60 seconds on every pull request. A crash, a sanitizer report or an exception other than
`torch::Error` fails the run.

### Test fixtures

The files in `tests/fixtures/` are small and synthetic, never model data. `make_fixtures.py` writes them with the
project's numpy reference of the formats (`reference.py`, written from [formats.md](formats.md)) and its GGUF writer
(`gguf_writer.py`). `requirements.txt` pins numpy, the only dependency, so each run writes the same bytes. CI
regenerates them and fails if a byte differs from the committed files, and runs `tests/tools/make_draft_test.py`,
which checks the draft-layer builder's Q8_0 blocks and writer on synthetic tensors. After changing the script:

```sh
python3 -m venv .venv
.venv/bin/pip install -r tests/fixtures/requirements.txt
.venv/bin/python tests/fixtures/make_fixtures.py
```

### Prefix checkpoint checks

`tests/model/checkpoints.py` compares five full output vectors and four generated ids with a fresh run. It also
checks every active draft key and value against a separate one-row draft pass. Supply a comma-separated token file.
Use an empty results directory for each model or change of options. The `damaged` tier saves a second checkpoint at
half the length, overwrites the full-length checkpoint's parked file just before the restore reads it (the
engine's test-only `TORCH_TEST_DAMAGE_PREFIX_AT`), and requires the restore to come from the shorter checkpoint on
disk with the same bytes as a fresh run. For example, with `MODEL`, `DRAFT`, `TOKENS` and `RELEASE` set to local
paths, run the following on the board.

```sh
for tier in fresh arena memory disk damaged; do
  exe=build/torch
  if [ "$tier" = fresh ]; then exe="$RELEASE"; fi
  python3 tests/model/checkpoints.py "$exe" "$MODEL" "$TOKENS" 2073 "$tier" results -- \
    --context 262144 --prefill 4096 --draft "$DRAFT"
done
```

Use positions 300, 2,073, 4,113, 16,500 and 70,000. Repeat with `--fast-prefill` to compare each mode with its
own reference. The 70,000-token memory test reserves 3 GiB so the complete parked state fits.

`tools/check_orin.sh` runs these five tiers in both prompt modes when `TORCH_DRAFT` names the draft file, at the
lengths in `TORCH_CHECKPOINT_LENGTHS` (default 2,073), with the build's own fresh run as the reference. With
`TORCH_MODEL_UD` it also runs them, and the model parity check against `tests/model/reference-ud-iq3_xxs.json`, on
the UD-IQ3_XXS file. All five lengths on both files take longer than one 19-minute lock: run them in several.

## Formatting

C++ is formatted with clang-format 19.1.7 and the repository's `.clang-format`; CI checks every file. Install it in
the same virtual environment:

```sh
.venv/bin/pip install clang-format==19.1.7
git ls-files '*.h' '*.cpp' | xargs .venv/bin/clang-format -i
```

## Inspecting a model file

`torch inspect` prints a GGUF file's split, metadata and bytes per format; `--tensors` adds every tensor's format,
shape, size and file offset, and `--json` prints the same as one JSON object per file. With `--header-only` it reads
a file that stops after its tensor table, so the first 11 MiB of shard 1 shows the whole model without downloading
51 GiB:

```sh
curl -L -r 0-11534335 -o shard1-head.gguf \
  'https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/resolve/ed59f92082b1e93c0e96d60a8b11aab089b52f09/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf'
build/torch inspect --header-only shard1-head.gguf
```

`--check` reads the model's config and binds every weight by name and shape as loading does, without the GPU, so a file
the loader refuses fails in under a second (0.02 s on the Orin) instead of at the start of a run (a build without CUDA
reads the config only):

```sh
build/torch inspect --check MODEL-00001-of-0000N.gguf
```

`--export-tokenizer DIR` writes the tokenizer and chat template from the same file ([model-files.md](model-files.md),
"The tokenizer"); `tests/tools/tokenizer_export_test.py DIR` checks them (`pip install --no-deps --require-hashes -r
server/requirements.txt`). For another model, `tests/tools/tokenizer_export_test.py --against BASE/tokenizer.json DIR`
compares the export with the base model's own tokenizer: the vocabulary, every id's decoding, and the ids of the test's
texts and chats (rendered with DIR's template) and of the speed prompts.

The format table it prints matches [model-files.md](model-files.md) (checked on 2026-11-03):

```
  formats
    format    tensors              bytes       GiB
    IQ4_NL         86     18,445,824,000    17.179
    IQ3_XXS        34     10,918,297,600    10.168
    IQ2_S          40     10,747,904,000    10.010
    IQ3_S          20      7,208,960,000     6.714
    Q2_0            9      2,123,366,400     1.978
    Q6_K          129      1,877,836,800     1.749
    BF16          484      1,527,889,920     1.423
    IQ4_XS         45      1,398,906,880     1.303
    Q5_K           35        346,931,200     0.323
    Q4_K           47        198,696,960     0.185
    F32           292         10,063,360     0.009
    Q8_0            1          1,740,800     0.002
    F16             1             81,920     0.000
    total       1,223     54,806,499,840    51.043
```

`tools/model_report.py SHARD1` (Python 3 alone) reads the same header and works out what the model asks of the
engine: its architecture keys and tokenizer, its tensors by role, the formats the engine does and does not dequantize
(from `src/formats/types.h`), the bytes a generated token reads, the KV bytes a token adds in full, sliding and
recurrent blocks, whether weights and KV fit in `--memory` GiB at `--context` tokens, the decode roofline for windows
of 1 to 16 tokens at `--bandwidth` GB/s and the prompt FLOPs a token. It reads the other shards when they are beside
shard 1 and says which are not. `--values` also reads every 1-D tensor of the whole file (the norm weights, mostly) and
prints each role's range, or its one value: whether a norm is stored as a weight or as 1 + weight, or is a constant
scale. It lists the control and user-defined tokens with their ids (the reserved ones left out), and `--template FILE`
writes the chat template, for a tokenizer the export does not take yet. For the supported files it gives the figures of
[performance.md](performance.md#qwen4-35b-a3b) (2026-12-19):

| File | Weights but the n-gram table | Read per token: dense and head, routed experts | KV a token |
| --- | ---: | ---: | ---: |
| Qwen3.8-Flash-Next IQ3_S | 51.04 GiB | 5.12 GB: 4.14, 0.98 | 24,576 + 768 indexer bytes |
| Qwen4 UD-Q6_K_XL | 28.35 GiB | 3.36 GB: 2.53, 0.83 | 20,480 + 640 |
| Qwen4 GSQ-RCO IQ3_XXS | 14.46 GiB | 2.27 GB: 1.89, 0.38 | 20,480 + 640 |

`tests/tools/model_report_test.py` checks it on a made-up header.

## Where things are

See [architecture.md](architecture.md#source-layout) for the source layout. What exists so far:

| Path | Contents |
| --- | --- |
| `src/core/` | `torch::Error`, CUDA error checks, the memory budget |
| `src/formats/types.h` | GGUF type ids and block sizes; the 16 formats the engine dequantizes |
| `src/formats/dequant.h` | Every block layout, and the CPU reference dequantization (`dequant8`, `dequant_row`) |
| `src/formats/codebooks.h` | The IQ formats' codebooks, with their MIT license notice (see `NOTICE`) |
| `src/gguf/` | The GGUF reader |
| `src/kernels/` | CUDA kernels, one folder per operation: `gemv`, `norm`, `hc`, `deltanet`, `attention`, `moe`, `ple`, `vision` (the vision encoder's) |
| `src/model/` | The model's configuration (`config`), its weights in engine memory (`weights`), the forward pass (`model`), the vision encoder (`vision`) |
| `src/runtime/` | Direct reads and the read pool, the expert store (residency and the miss path), the PLE row reader, the generation loop (`generator.h`) |
| `src/api/`, `include/torch_engine.h` | The C API: `libtorch_engine.so` exports only the `torch_engine_*` functions; `tests/api/torch_engine_test.c` runs it on the model (sessions, seeds, cancel from another thread, the token mask) |
| `tools/` | The `torch` command: `torch inspect`, `torch run`, `torch vision` (an image through the vision encoder alone), `torch --version`; `tools/check_wording.py`; `tools/make_draft.py` (the draft-layer file); `tools/prepare_image.py` (a picture as the PPM `torch run --image` reads, resized as the server resizes it) |
| `bench/` | Microbenchmarks: GPU memory bandwidth by memory type, SSD reads by queue depth; `draft_acceptance.py` (the draft layer's acceptance per depth on the workloads, M4) |
| `tests/` | Unit tests, kernel parity tests, model parity, the fuzz target, the fixtures and the script that writes them |

When adding code:

- A new **quantization format** goes in `src/formats/` (block layout, CPU reference) with a byte-exact fixture test.
- A new **kernel** goes in `src/kernels/<operation>/` with a parity test in `tests/parity/` and a microbenchmark in
  `bench/kernels/` that reports achieved GB/s.
- A **decode change** is measured with `bench/workloads/` on all three workloads.

## Profiling

Nsight Systems does not run reliably on every JetPack 7 build. The engine has its own timers: set
`TORCH_PROFILE=1` to print a per-stage time table for each verify-window width.

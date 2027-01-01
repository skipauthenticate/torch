# Model files

The engine reads a quantized model, stored as several shard files, and the draft layer. Two quantized models are
supported: the IQ3_S file (the default) and the UD-IQ3_XXS file. Sizes are exact byte counts; "verified" means the
value was read from the Hugging Face repository's LFS metadata or from the file's GGUF header (the IQ3_S file on
2026-11-03, the UD-IQ3_XXS file on 2026-11-14).

## The quantized model

Repository [ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF),
revision `ed59f920` (`ed59f92082b1e93c0e96d60a8b11aab089b52f09`), folder `IQ3_S/`. Repository license: Apache-2.0
(card metadata). Base model `Qwen/Qwen3.8-Flash-Next`: license "other" on its card.

| File | Bytes | sha256 (verified) |
| --- | ---: | --- |
| `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf` | 54,817,524,224 | `4c1eb2ceb4915e1192f4f386021897bde56a97f40a0bb78bb86465e0f7d2aca3` |
| `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf` | 28,800,138,432 | `316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113` |

Shard 2 is the PLE n-gram table and is byte-identical in the repository's `IQ2_XS/` and `Q2_0/` folders (same
sha256). Together 83.6 GB (77.9 GiB) on disk.

What the headers say (verified):

| | Shard 1 | Shard 2 |
| --- | --- | --- |
| GGUF version | 3 | 3 |
| `split.no` / `split.count` / `split.tensors.count` | 0 / 2 / 1,224 | 1 / 2 / 1,224 |
| Tensors | 1,223 | 1 (`per_layer_token_embd.weight`, IQ4_NL, [160, 320,001,536]) |
| Header size | 11,024,355 bytes | 173 bytes |
| Metadata keys | 67 | 3 |
| Formats | IQ4_NL 17.18 GiB, IQ3_XXS 10.17, IQ2_S 10.01, IQ3_S 6.71, Q2_0 1.98, Q6_K 1.75, BF16 1.42, IQ4_XS 1.30, Q5_K 0.32, Q4_K 0.19, F32 0.009, Q8_0 (1 tensor), F16 (1 tensor); 51.04 GiB | IQ4_NL 26.82 GiB |

`torch inspect --header-only` reads a file that stops before its tensor data, so the first 11 MiB of shard 1
(for example, fetched with an HTTP range request) shows the full tensor table without downloading the file.

## The UD-IQ3_XXS model

Repository [unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF), revision
`f5d175de` (`f5d175de2cf7f720d45d6064019a81fcf056e986`), folder `UD-IQ3_XXS/`. Repository license: "other" (card
metadata), as the base model's.

| File | Bytes | sha256 (verified) |
| --- | ---: | --- |
| `Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf` | 10,946,618 | `9d5644b371ffac921427c8021cc7242dab8e3ba37d7b48d1e79fe3770fbf9915` |
| `Qwen3.8-Flash-Next-UD-IQ3_XXS-00002-of-00004.gguf` | 49,946,027,488 | `aacaff3bdb9032c2c3be428167930809735f65d3cfb204eba07d85e421e7ddf4` |
| `Qwen3.8-Flash-Next-UD-IQ3_XXS-00003-of-00004.gguf` | 4,869,325,888 | `ef8f14e790ab471b363f146d5e8664eefbaf03e5776f317a1fb96a2bc7707b07` |
| `Qwen3.8-Flash-Next-UD-IQ3_XXS-00004-of-00004.gguf` | 28,800,138,432 | `5de8b5dbf89409acc39468decafd4a4a95b13c29d88a14b0356107897829ec36` |

Together 83.6 GB (77.9 GiB) on disk. Shard 4 is the n-gram table, the IQ3_S file's shard 2 with two header bytes
changed: `split.no` 1 -> 3 (byte 44) and `split.count` 2 -> 4 (byte 69). Hashing the IQ3_S shard 2 with those two
bytes set gives shard 4's sha256 (checked on the Orin on 2026-11-15).

What the headers say (verified):

| | Shard 1 | Shard 2 | Shard 3 | Shard 4 |
| --- | --- | --- | --- | --- |
| `split.no` / `split.count` / `split.tensors.count` | 0 / 4 / 1,224 | 1 / 4 / 1,224 | 2 / 4 / 1,224 | 3 / 4 / 1,224 |
| Tensors | 0: metadata only (67 keys, the whole file) | 1,210: every tensor but the table and part of the experts of layers 43-47 | 13: block 43's routed up, blocks 44-47's routed experts | 1 (`per_layer_token_embd.weight`) |
| Formats (GiB) | | IQ4_NL 18.02, IQ2_S 12.26, IQ3_XXS 11.36, Q6_K 3.10, Q8_0 0.78, Q2_0 0.66, F32 0.29, BF16 0.04; 46.52 | IQ4_NL 1.76, IQ3_XXS 1.20, IQ4_XS 0.83, IQ2_S 0.75; 4.53 | IQ4_NL 26.82 |

The tensor names and shapes are the IQ3_S file's, and so are 58 of the 67 metadata keys: the architecture, every
model hyperparameter, the tokenizer, the chat template and the sampling defaults. The other nine name the file's
origin, its imatrix and its split. The routed experts take the same bytes, 2,046,400 per expert on average and 46.84
GiB in all, in a different mix (gate and up IQ2_S in 26 layers, IQ3_XXS in 21, IQ4_XS in 1; down IQ4_NL in 45,
Q2_0 in 3). The other tensors differ in format:

| Tensors | IQ3_S file | UD-IQ3_XXS file |
| --- | --- | --- |
| Hyper-connection mixers (down, up), head mixer, PLE key and value | BF16 | Q8_0 |
| Routers, the shared expert's gate, mixer inject rows, DeltaNet alpha and beta | BF16 | F32 holding BF16 values |
| Attention, DeltaNet, shared experts | Q6_K, Q5_K, Q4_K, IQ4_XS, IQ4_NL | Q6_K, Q8_0 |
| Token embeddings | IQ4_XS | Q6_K |

The engine narrows the 264 F32 matrices to BF16 at load and checks that every value is a BF16 value (all 75,816,960
are), so it computes what the file holds. A Q8_0 matrix takes its input quantized to 8 bits per 32 values, as every
quantized matrix does ([architecture.md](architecture.md), numerics).

## Qwen4-35B-A3B

Repository [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), revision `85a51187`
(`85a51187d937d87d799be9a10fa30732ee31432c`), folder `UD-Q8_K_XL/`, the highest-precision file that fits next to the
operating system in 64 GB. `general.license` in the header: apache-2.0.

| File | Bytes | sha256 (verified) |
| --- | ---: | --- |
| `Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf` | 40,530,169,952 | `fd55f4db710a8b485d1cbc9fdf251e3e66291c23b97c7215cd97f327687fa9c7` |
| `Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf` | 21,760,487,616 | `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` |

Together 62.3 GB (58.0 GiB) on disk, checked on the Orin on 2026-12-04. Shard 2 is the n-gram table
(`per_layer_token_embd.weight`, Q8_0, [128, 160,003,584]); unsloth's other quants up to UD-Q4_K_XL carry it as IQ4_NL.

The faster choice is `UD-Q6_K_XL/` at the same revision: Q6_K routed experts and Q8_0 for the other matrices (28.3 GiB
of weights, 3.36 GB read per token against UD-Q8_K_XL's 5.08). Its shard 2 is the same Q8_0 table, byte for byte (the
repository lists one sha256 for both), so a link to UD-Q8_K_XL's shard 2 under the UD-Q6_K_XL name serves both.

| File | Bytes | sha256 (verified) |
| --- | ---: | --- |
| `Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf` | 30,450,999,392 | `078773c03d4bbedf5461189204de507bb064c3b6e4cfab6b5b3a24a6d53e7b8d` |
| `Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf` | 21,760,487,616 | `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` |

Qwen released an updated multi-token-prediction layer on 2026-12-07, and the same repository holds it as a file of its
own: folder `MTP/` at revision `400b9113` (`400b9113d44de8dfb8541a690aebbeaf8f597d3b`). Its layer has the types of
UD-Q6_K_XL's `blk.40` (17 Q8_0 matrices, the two BF16 indexer projections, 11 F32 vectors) and the file also carries a
token embedding and an output head, which the engine does not read: the draft head takes its rows from the model's
output matrix. The installer downloads it and the launcher passes it as `--draft` (0.8.5). At that revision unsloth
also rewrote shard 1 with the new layer; its `MTP/graft_mtp.py` makes that file from `85a51187`'s by replacing only the
bytes of `blk.40`, so the trunk is the same and the pinned shard 1 stays.

| File | Bytes | sha256 (verified) |
| --- | ---: | --- |
| `mtp-Qwen4-35B-A3B-Q8_0.gguf` | 2,006,805,984 | `09ee7bbed8eb6e8108c4d5eadbfb34f24e899a74ebae65a6675e7b0d660d7cf6` |

The architecture is the same `qwen4exp` as Qwen3.8-Flash-Next's, smaller: 40 layers (every fourth full attention),
hidden size 2,048, 16 query heads and 2 KV heads of 256, DeltaNet with 16 key and 32 value heads, 8 of 256 experts of
width 512 plus a shared expert, hyper-connection rank 256, and PLE rows of 128 values (16 heads x 128 = 2,048). What
the engine handles differently from the Qwen3.8 files:

- **The draft layer is in the file.** `block_count` is 41: `blk.40` is the multi-token-prediction block
  (`qwen4exp.nextn_predict_layers` = 1), with the `blk.40.nextn.*` tensors this project's draft file defines. Shard 1
  works as `--draft` too; the installer passes the updated layer's file above instead. Its routed experts are BF16 in this file; the engine quantizes them to Q8_0 at load (the
  draft only proposes tokens the model verifies, so this changes the acceptance rate, never the output).
- **Merged matrices.** The converter writes three pairs of matrices that read the same input as one tensor, the rows of
  the first then the rows of the second: `attn_qkv_gate` (DeltaNet qkv and gate), `ssm_beta_alpha` and each mixer's
  `hc_*_down_inject` (down and inject rows). The engine views each as its two halves, so nothing is copied.
- **Formats.** Q8_0 33.06 GiB (routed experts, mixer down and inject rows, DeltaNet beta and alpha, output head and
  token embeddings), BF16 4.59 GiB (attention, DeltaNet, shared experts, mixer up projections, indexer, PLE layer and
  the draft layer's experts), F32 and F16 0.09 GiB. All 10,240 routed experts (32.0 GiB) stay resident.

### The vision encoder

Images go through the model's vision encoder, a file of its own in the same repository and revision (the repository's
root, next to the quant folders):

| File | Bytes | sha256 (verified) |
| --- | ---: | --- |
| `mmproj-BF16.gguf` | 902,822,144 | `db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e` |

`clip.projector_type` `qwen3vl_merger`: 27 blocks of width 1,152 (16 heads of 72, MLP width 4,304, GELU tanh,
LayerNorm), 16-pixel patches whose two temporal kernels are F32, a 48 x 48 table of learned positions (F32) and the
2 x 2 merger to the language model's 2,048 (GELU erf). Its matrices are BF16 (861 MiB), the norms and biases F32; no
deepstack layers. The same file serves both quants. The F16 and F32 files beside it hold the same weights rounded or
widened; the engine reads the BF16 one ([architecture.md](architecture.md), "Images").

### The GSQ-RCO IQ3_XXS file

The smallest choice: repository
[ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF), revision
`38e9fe26` (`38e9fe264223145a2c0b52e77d569da0a1161e9f`), files at the repository's root. Repository license:
Apache-2.0 (card metadata), as the base model's. Its quantization search (GSQ-RCO) picks a format for each layer's
routed experts, one for gate and up and one for down, for 3.25 bits per weight over the model without its
embeddings; the repository's `tensor-allocation/` folder lists every tensor's format.

| File | Bytes | sha256 (verified) |
| --- | ---: | --- |
| `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` | 15,537,914,144 | `6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033` |
| `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf` | 21,760,487,616 | `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` |
| `mmproj-Qwen4-35B-A3B-BF16.gguf` | 902,822,048 | `93d26db1c905ea7fe0635cd85ff7622c477b94dc5d6fbe3f9926a14ad123d69a` |

Shard 2 is the repository's `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` under the shard's name: the n-gram table of
UD-Q6_K_XL's shard 2, byte for byte, so a hard link to that file serves both. The vision encoder holds the same 334
tensors as `mmproj-BF16.gguf` above, byte for byte; only two metadata keys differ (`general.quantized_by` and
`general.repo_url` are not in it). Shard 1 (14.46 GiB of tensors) differs from UD-Q6_K_XL's in its formats:

- **Routed experts**, 11.28 GiB, all resident: gate and up IQ3_S in 18 layers, IQ2_S in 9, IQ2_XXS in 5, IQ2_XS in 4,
  IQ3_XXS in 3 and IQ1_M in 1; down IQ3_S in 30 layers, IQ2_S and IQ3_XXS in 4 each, IQ2_XS and IQ2_XXS in 1 each.
- **The other matrices**: attention and DeltaNet projections Q4_K, Q5_K, IQ4_XS or Q6_K, the output head Q6_K; the
  shared experts and the mixers' down and inject rows Q8_0, as in UD-Q6_K_XL; the token embedding BF16.
- **The draft layer** (`blk.40`, 0.49 GB): Qwen's updated multi-token-prediction block of 2026-12-07, its 17
  matrices Q4_K. The installer passes UD-Q6_K_XL's draft file instead (`mtp-Qwen4-35B-A3B-Q8_0.gguf`, above): on the
  README's prompts it decoded code review 1.6% faster and read prompts 3.3% faster, prose 0.7% slower, with the same
  tokens ([performance.md](performance.md#the-gsq-rco-iq3_xxs-file)).

Read per generated token before speculation: 2.27 GB (1.89 GB of dense matrices and output head, 0.38 GB of routed
experts) against UD-Q6_K_XL's 3.36 (2.53 and 0.83), counted as in
[performance.md](performance.md#qwen4-35b-a3b). The price is quality: on the parity prompts its mean KL from
UD-Q8_K_XL is 0.0547, against UD-Q6_K_XL's 0.0126 ([development.md](development.md#model-parity)).

## Muse Glimmer 1.5 30B

Repository [unsloth/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF), revision
`3fd47b68` (`3fd47b689ebdc2e160b537717cae869a85e1811a`), the model files at the repository's root and the block
drafter in `dflash/`. Repository license: Apache-2.0 (card metadata), as the base model's
(`meta-models/Muse-Glimmer-1.5-30B`). Two choices, one file each: Q8_0, and UD-Q4_K_XL at about half the bytes read
per token. The Q8_0 file uses the repository's Q8_0 drafter; for UD-Q4_K_XL the installer builds a 4-bit drafter
from the repository's BF16 one (`tools/make_glimmer_draft.py`) and deletes the BF16 file after. [glimmer.md](glimmer.md) gives what their headers hold and how the engine runs
them.

| File | Bytes | sha256 (verified) |
| --- | ---: | --- |
| `Muse-Glimmer-1.5-30B-Q8_0.gguf` | 29,612,982,336 | `3ecb6a111c87cd1ebf51898b2f5472d2d4faeb639ca9dfa058d34fac19a3e77f` |
| `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` | 15,686,273,120 | `638bff03d01a73b9a6efb869f8044e629f42664e947d1fc41956cdc192d584fa` |
| `dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf` | 2,959,526,912 | `39f9f578c3a57b6280387c65c9f7092ec25d9c72239a3656506bd666c2d2e164` |
| `dflash-Muse-Glimmer-1.5-30B-BF16.gguf` | 5,558,099,616 | `0ef1a45525ce9ef643c0b6a5d8d9f42e9abfed4992e3bb46387d73ee2c41e180` |
| `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf` (built) | 1,625,343,616 | `9108ee834dda5e23938138d0114efda170f1e85ca5affc965ac1abca525db456` |

Each sha256 is the repository's LFS id at that revision and the sha256 of the file downloaded to the Orin
(2026-12-19, 2026-12-20 and 2026-12-31), except the built drafter's: the file `tools/make_glimmer_draft.py` wrote on the
Orin with `scripts/draft-requirements.txt`'s numpy (2026-12-31). The repository's vision encoder is not used: the engine reads the text model only.

## The tokenizer

`torch inspect --header-only --export-tokenizer DIR shard1` writes `DIR/tokenizer.json` (Hugging Face `tokenizers`
format) and `DIR/chat_template.jinja` from shard 1's header, so the first 11 MiB of it are enough and no other copy of
the tokenizer is downloaded. On the pinned revision the export is the base model's `tokenizer.json` as parsed JSON,
field for field (checked on 2026-11-13; the bytes differ only in layout): `Qwen/Qwen3.8-Flash-Next` at
`de4b8e4d43b917e7706784d8bb445c9af86a3540`, sha256 `0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3`.

| Ids | GGUF token type | Export |
| --- | --- | --- |
| 0-248,043 | normal | the BPE vocabulary, with the 247,587 merges |
| 248,044-248,076 | control (27) or user-defined (6) | the 33 added tokens |
| 248,077-248,319 | unused (`[PAD248077]` ...) | left out: padding of the embedding and output rows to 248,320 = 970 x 256 |

The GGUF does not carry everything `tokenizer.json` holds. These follow from the pre-tokenizer's name, and the export
refuses any tokenizer other than `gpt2` with `qwen35`: the NFC normalizer; the split regular expression and byte-level
encoding; the byte-level decoder and post-processor; the BPE options (no dropout, unknown token or byte fallback); and
each added token's flags. `special` is true for the control tokens except `<|fim_prefix|>`, `<|fim_middle|>`,
`<|fim_suffix|>`, `<|fim_pad|>`, `<|repo_name|>` and `<|file_sep|>`, and false for the user-defined ones (`<think>`,
`</think>`, `<tool_call>`, `</tool_call>`, `<tool_response>`, `</tool_response>`), as in the base file.

The unused ids decode to an empty string and are never valid output: sampling must mask them. CI's
`tokenizer-export` job fetches the header by range request (cached by revision, checked by sha256
`d9565390beaba837e3146374b72356372a0a08e00f0a306a1054d87453e02dab` for its first 11,534,336 bytes), exports it, and
runs `tests/tools/tokenizer_export_test.py`: the benchmark prompts' committed ids, the ids of the texts and
conversations in `tests/fixtures/tokenizer_goldens.json` (made from the base file), and every id decoding.

## The draft layer

The quantized model has no multi-token-prediction tensors. The engine's draft layer is a separate GGUF that this
project defines (architecture decision 12):

| Property | Value |
| --- | --- |
| File name | `draft-iq4.gguf` (what `tools/make_draft.py OUT --experts iq4` writes) |
| Tensor names | `blk.48.*` for the MTP block (attention, indexer, hyper-connections, router, routed and shared experts) and `blk.48.nextn.{eh_proj, enorm, hnorm, hc_head_norm, hc_head_down, hc_head_up}`, following the main file's naming |
| Formats | routed gate and up IQ4_XS, routed down IQ4_NL; attention, shared experts and `eh_proj` Q8_0; router, hyper-connection mixers and indexer BF16; norms F32 |
| Size | 1,480,786,592 bytes (1.38 GiB) |
| Built by | `tools/make_draft.py` from the 31 `mtp.*` tensors of `Qwen/Qwen3.8-Flash-Next` at revision `de4b8e4d43b917e7706784d8bb445c9af86a3540`, with this project's writer and quantizers (M4) |
| sha256 | `20a21ef3b118cc2e277938f7da64935368f483a19a36fcd93bc8f57c8ea8d164` (built on 2026-11-05; built again from nothing on 2026-11-13: the same) |
| BF16 intermediate | `draft-bf16.gguf`, 5,217,019,552 bytes, sha256 `a0b010a22c3835604700fbac39c41e0d33ddb325dd51768a32ac0bfbcb387a3b`: the bytes read from the base checkpoint, checked before quantizing |
| Published | not yet; only once the base model's license has been checked for redistribution of derived weights |

## Disk space

About 85 GB of free NVMe space for a Qwen3.8-Flash-Next file: the two shards (83.6 GB) and the draft layer (1.48 GB).
Building that draft layer also needs 5.2 GB for its BF16 intermediate, which make_draft.py keeps to resume and to
quantize from. Qwen4-35B-A3B UD-Q6_K_XL needs 52.2 GB and UD-Q8_K_XL 62.3 GB: their draft layer is in shard 1. The
GSQ-RCO IQ3_XXS file needs 37.3 GB, 21.8 GB of it UD-Q6_K_XL's shard 2. The installer adds each Qwen4 file's vision
encoder (0.9 GB) and the draft file (2.0 GB). Muse Glimmer 1.5 needs 32.6 GB with the Q8_0 file and 17.3 GB with
UD-Q4_K_XL, the drafter included (2.96 GB and 1.63 GB; the 4-bit one is built from a 5.56 GB download).

## Verifying

`scripts/models.sha256` holds these hashes for the installer, which checks every file once at install
([install.md](install.md)); CI checks that this page shows the same ones.

```sh
sha256sum Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-0000*-of-00002.gguf   # compare with the table above
torch inspect Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-0000*-of-00002.gguf  # prints the split, formats and tensor table
```

The engine checks `split.tensors.count`, the architecture (`qwen4exp`) and every tensor's type, shape and bounds at
load, and refuses a file that does not match.

#!/usr/bin/env python3
"""Checks tools/model_report.py on the header of a made-up model split in two files: two recurrent blocks, a sliding
and a full attention block, a draft block, routed experts (one layer's down projection in Q4_0, a format the engine
does not dequantize) and an n-gram table in shard 2. The expected numbers are worked out by hand below.

usage: python3 tests/tools/model_report_test.py
"""

import argparse
import struct
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tests" / "fixtures")]
import gguf_writer as G  # noqa: E402
import model_report as M  # noqa: E402

Q4_0, Q8_0, F16, F32, BF16 = 2, 8, 1, 0, 30
SIZE = {Q4_0: 18 / 32, Q8_0: 34 / 32, F16: 2, F32: 4}  # bytes a value


def tensor(name: str, shape: list, ttype: int) -> tuple:
    n = 1
    for d in shape:
        n *= d
    return name, shape + [1] * (4 - len(shape)), ttype, int(n * SIZE[ttype])  # four dimensions, as some writers pad


def write(folder: Path) -> Path:
    meta = [
        ("general.architecture", G.STRING, "toy"),
        ("toy.block_count", G.U32, 5),
        ("toy.nextn_predict_layers", G.U32, 1),
        ("toy.context_length", G.U32, 4096),
        ("toy.embedding_length", G.U32, 64),
        ("toy.attention.head_count", G.U32, 4),
        ("toy.attention.head_count_kv", G.U32, 2),
        ("toy.attention.key_length", G.U32, 16),
        ("toy.attention.value_length", G.U32, 16),
        ("toy.attention.sliding_window", G.U32, 8),
        ("toy.attention.sliding_window_pattern", G.ARRAY, (G.BOOL, [True, True, True, False, False])),
        ("toy.expert_count", G.U32, 4),
        ("toy.expert_used_count", G.U32, 2),
        ("toy.ssm.inner_size", G.U32, 32),
        ("toy.ssm.state_size", G.U32, 16),
        ("toy.ssm.conv_kernel", G.U32, 4),
        ("toy.ple.head_offsets", G.ARRAY, (G.U32, [0, 500])),
        ("toy.ple.layers", G.ARRAY, (G.U32, [1])),
        ("tokenizer.ggml.tokens", G.ARRAY, (G.STRING, [f"t{i}" for i in range(126)] + ["<|end|>", "<|reserved_0|>"])),
        ("tokenizer.ggml.token_type", G.ARRAY, (G.I32, [1] * 126 + [3, 3])),
        ("tokenizer.chat_template", G.STRING, "{{ bos_token }}{{ messages[0].content }}"),
        ("tokenizer.ggml.eos_token_id", G.U32, 1),
        ("split.count", G.U16, 2),
    ]
    infos = [tensor("token_embd.weight", [64, 128], Q8_0), tensor("output.weight", [64, 128], Q8_0),
             tensor("output_norm.weight", [64], F32)]
    for b in range(4):
        if b < 2:  # recurrent: the tensors' ssm_ prefix says so, whatever the pattern
            infos += [tensor(f"blk.{b}.ssm_conv1d.weight", [4, 96], F32),
                      tensor(f"blk.{b}.ssm_out.weight", [32, 64], Q8_0)]
        else:
            infos += [tensor(f"blk.{b}.attn_q.weight", [64, 64], Q8_0), tensor(f"blk.{b}.attn_k.weight", [64, 32], F16)]
        infos += [tensor(f"blk.{b}.ffn_up_exps.weight", [64, 32, 4], Q8_0),
                  tensor(f"blk.{b}.ffn_down_exps.weight", [32, 64, 4], Q4_0 if b == 0 else Q8_0)]
    infos.append(tensor("blk.4.attn_q.weight", [64, 64], Q8_0))
    shard1 = folder / "toy-00001-of-00002.gguf"
    shard1.write_bytes(G.layout(meta, infos)[0])  # the header alone, as a partly downloaded file has
    shard2 = [("split.no", G.U16, 1), ("split.count", G.U16, 2)]
    (folder / "toy-00002-of-00002.gguf").write_bytes(
        G.layout(shard2, [tensor("per_layer_token_embd.weight", [16, 1000], F16)])[0])
    return shard1


def main() -> None:
    assert M.runs([0, 1, 2, 4, 5, 7]) == "0-2, 4-5, 7"
    table, dequantized = M.engine_formats()
    assert table[Q8_0] == ("Q8_0", 32, 34) and "Q8_0" in dequantized and table[Q4_0][0] not in dequantized
    assert M.engine_reads("qwen4exp") and not M.engine_reads("toy")

    with tempfile.TemporaryDirectory() as tmp:
        shard1 = write(Path(tmp))
        meta, tensors, missing = M.read_model(shard1)
        assert missing == [] and meta["toy.ple.layers"] == [1]
        assert meta["toy.attention.sliding_window_pattern"][3] is False
        assert len(tensors) == 3 + 4 * 4 + 1 + 1 and ("output_norm.weight", F32, [64]) in tensors
        a = M.analyze(meta, tensors, table, context=100)
        assert a["kinds"] == {0: "recurrent", 1: "recurrent", 2: "sliding", 3: "full", 4: "draft"}
        # dense: output_norm 256, blocks 0-1 conv 1,536 + ssm_out 2,176, blocks 2-3 attn_q 4,352 + attn_k 4,096
        assert a["groups"]["dense"] == 256 + 2 * (1536 + 2176) + 2 * (4352 + 4096) == 24576
        # experts: up 8,704 in every block, down 4,608 (Q4_0) in block 0 and 8,704 in blocks 1-3; 2 of 4 a token
        assert a["groups"]["experts"] == 4 * 8704 + 4608 + 3 * 8704 == 65536
        assert a["per_token"] == {"dense": 24576, "experts": 32768, "head": 8704, "embedding row": 68,
                                  "n-gram rows": 32000 / 1000 * 2}
        assert a["decode"] == 24576 + 32768 + 8704 and a["groups"]["draft"] == 4352
        # K and V: 2 heads x (16 + 16) values x 2 bytes = 128 bytes a token in each attention block
        assert a["kv"] == {"full": 128, "indexer keys": 0, "sliding": 128}
        assert a["fixed"] == {"sliding": 128 * 8, "recurrent": 2 * 2 * 32 * 16 * 4 + 2 * 3 * 96 * 4, "draft": 128 * 100}
        assert a["cache"] == 128 * 100 + 1024 + 10496 + 12800
        assert a["resident"] == 24576 + 65536 + 8704 + 8704 + 4352
        # a window of w tokens reads the union of their experts: 1 - (1 - 2/4)^w of them
        assert a["window_bytes"][1] == 24576 + 8704 + 65536 / 2
        assert a["window_bytes"][2] == 24576 + 8704 + 65536 * 3 / 4
        # matrices: blocks 0-1 4 x 96 + 32 x 64, blocks 2-3 64 x 64 + 64 x 32, experts 2 x 2,048 x 4 a block, 2 of 4
        assert a["flops"] == {"matrices": 2 * (2 * 2432 + 2 * 6144 + 4 * 16384 / 2), "head": 2 * 64 * 128}
        # attention at position p: 2 x 4 heads x (16 + 16) x p in the full block, x min(p, 8) in the sliding one
        assert M.analyze(meta, tensors, table, context=100)["attention_flops"][100] == sum(
            256 * (p + min(p, 8)) for p in range(1, 101)) / 100
        args = argparse.Namespace(memory=1, context=100, bandwidth=180, values=False, template=Path(tmp) / "t.jinja")
        text = M.report(shard1, args)
        for line in ("| Q4_0 | 1 | 4.5 KiB | **not supported** |", "**the engine does not read it yet**",
                     "| **Per token** | **0.00 GB** | |", "2 recurrent (0-1); 1 sliding (2); 1 full (3); 1 draft (4)",
                     "- token types: 126 normal, 2 control",
                     "- control and user-defined tokens, the reserved ones left out: 126 `<|end|>`"):
            assert line in text, line
        assert args.template.read_text() == "{{ bos_token }}{{ messages[0].content }}"
        args.template = None
        (Path(tmp) / "toy-00002-of-00002.gguf").unlink()  # shard 1 alone still gives a report, without the n-gram table
        assert M.read_model(shard1)[2] == [2] and "(shards [2] not found" in M.report(shard1, args)
        # a draft file borrows its target's token tables: no embedding row, no head
        drafter = [t for t in tensors if not t[0].startswith(("token_embd", "output.", "blk.4."))]
        assert M.analyze(meta, drafter, table, context=100)["per_token"]["embedding row"] == 0

        # --values: each role's 1-D tensors read from the data, F32, F16 and BF16
        norms = [("output_norm.weight", [3], F32, struct.pack("<3f", -4.5, 0.5, 5.25))]
        for b in range(2):
            norms += [(f"blk.{b}.attn_q_norm.weight", [2], F32, struct.pack("<2f", 3.87, 3.87)),
                      (f"blk.{b}.attn_k_norm.weight", [2], F16, struct.pack("<2e", 1, 1)),
                      (f"blk.{b}.layer_scale.weight", [2], BF16, struct.pack("<2H", *[0x3F00 + b * 0x80] * 2)),
                      (f"blk.{b}.attn_q.weight", [32, 2], Q8_0, bytes(68))]
        full = Path(tmp) / "values.gguf"
        G.write(full, [("general.architecture", G.STRING, "toy"), ("toy.block_count", G.U32, 2)],
                [(n, shape, t, list(raw)) for n, shape, t, raw in norms])
        lines = M.values(M.read_model(full, offsets=True)[1])
        assert lines == ["- `output_norm.weight` (3, F32): -4.5 to 5.25, mean 0.4167",
                         "- `attn_q_norm.weight` (2 x 2, F32): every value 3.87",
                         "- `attn_k_norm.weight` (2 x 2, F16): every value 1",
                         "- `layer_scale.weight` (2 x 2, BF16): one value a tensor, 0.5 to 1"], lines
        at = dict((t[0], t[3][1]) for t in M.read_model(full, offsets=True)[1])["blk.1.attn_k_norm.weight"]
        full.write_bytes(full.read_bytes()[:at + 2])  # a partly downloaded file
        try:
            M.values(M.read_model(full, offsets=True)[1])
            raise AssertionError("read past the end")
        except SystemExit as e:
            assert "--values needs the whole file" in str(e)
    print("model_report_test: ok")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Checks tools/make_glimmer_draft.py on synthetic tensors (numpy only): its Q4_K blocks carry one scale and one min
for all 8 sub-blocks, decode (tests/fixtures/reference.py) within half a step of the values, and the whole file keeps
the metadata and the tensors it does not quantize.

usage: python3 tests/tools/make_glimmer_draft_test.py
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tests" / "fixtures")]
import gguf_writer as G  # noqa: E402
import make_glimmer_draft as M  # noqa: E402
import reference as R  # noqa: E402


def test_blocks() -> None:
    rng = np.random.default_rng(3)
    x = rng.standard_normal((8, 512), dtype=np.float32) * np.float32(0.02)
    x[1] += np.float32(0.05)  # all positive: a negative stored min
    x[2] = 0
    raw = np.frombuffer(M.q4_k_uniform(x), np.uint8).reshape(-1, 144)
    assert (raw[:, 4:16] == 0xFF).all()  # every sub-scale and min 63
    y = R.dequantize(raw.reshape(-1).tobytes(), R.Q4_K).reshape(-1, 256)
    for block, xs, ys in zip(raw, x.reshape(-1, 256), y):
        ds = np.float32(block[:2].view("<f2")[0]) * 63
        assert (np.abs(ys - xs) <= ds / 2 * (1 + 1e-3) + 1e-9).all(), np.abs(ys - xs).max() / ds
    assert (y[4:6] == 0).all()


def test_file() -> None:
    rng = np.random.default_rng(4)
    w = rng.standard_normal((16, 256), dtype=np.float32)
    sel = rng.standard_normal((4, 32), dtype=np.float32)
    norm = rng.standard_normal(256, dtype=np.float32)
    meta = [("general.architecture", G.STRING, "dflash"), ("general.file_type", G.U32, 7),
            ("dflash.target_layers", G.ARRAY, (G.I32, [2, 14]))]
    tensors = [("fc.weight", [256, 16], R.BF16, R.quantize(w, R.BF16)),
               ("selector_successor.weight", [32, 4], R.BF16, R.quantize(sel, R.BF16)),
               ("output_norm.weight", [256], R.F32, norm.view(np.uint8))]
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "bf16.gguf", Path(tmp) / "q4.gguf"
        G.write(src, meta, tensors)
        subprocess.run([sys.executable, str(ROOT / "tools" / "make_glimmer_draft.py"), str(src), str(dst)], check=True,
                       capture_output=True)
        got_meta, got, base = M.read(dst)
        assert [k for k, _, _ in got_meta] == ["general.architecture", "dflash.target_layers"]
        assert [(n, s, t) for n, s, t, _ in got] == [("fc.weight", [256, 16], M.Q4_K),
                                                    ("selector_successor.weight", [32, 4], M.Q8_0),
                                                    ("output_norm.weight", [256], M.F32)]
        data = dst.read_bytes()
        wb = R.dequantize(R.quantize(w, R.BF16), R.BF16)  # the values the tool saw
        at = [base + off for _, _, _, off in got]
        assert data[at[0]:at[0] + 16 * 144] == M.q4_k_uniform(wb)
        assert data[at[1]:at[1] + 4 * 34] == M.q8_0(R.dequantize(R.quantize(sel, R.BF16), R.BF16))
        assert np.array_equal(np.frombuffer(data[at[2]:at[2] + 1024], np.float32), norm)


if __name__ == "__main__":
    test_blocks()
    test_file()
    print("make_glimmer_draft_test: ok")

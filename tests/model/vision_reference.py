#!/usr/bin/env python3
"""The vision encoder in numpy from an mmproj file's exact weights, as the reference for Torch's (`torch vision`):
Hugging Face's Qwen4MoeVisionModel and its merger, in float32 with float64 norms and softmax, on an RGB image whose
sides are multiples of 32 (the processor's rescale and normalization, no resize).

  vision_reference.py --torch BUILD/torch --mmproj MMPROJ.gguf --image IMAGE.ppm [--rows ROWS.f32] [--save REF.f32]

Without --rows it runs `torch vision MMPROJ IMAGE --out` itself. Prints, over the image's token rows, the largest
difference relative to the row's RMS and the mean relative error, and the cosine similarity of the worst row. Torch
rounds the products' inputs to BF16 and the attention's to F16, as Hugging Face's BF16 inference does, so the rows
differ by about a percent of their RMS. Needs numpy; about 20 s for a 512 x 512 image on the Orin's CPU.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile

import numpy as np

DIM, HEADS, HEAD, FF, LAYERS, MERGE, EPS, BASE = 1152, 16, 72, 4304, 27, 2, 1e-6, 10000.0


def decode(raw, fmt):
    if fmt == "F32":
        return np.frombuffer(raw, np.float32).copy()
    if fmt == "BF16":
        return (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
    raise SystemExit(f"vision_reference.py does not read {fmt}")


def read_ppm(path):
    data = open(path, "rb").read()
    fields, at = [], 2
    while len(fields) < 3:
        while data[at:at + 1].isspace() or data[at:at + 1] == b"#":
            at = data.index(b"\n", at) + 1 if data[at:at + 1] == b"#" else at + 1
        end = at
        while data[end:end + 1].isdigit():
            end += 1
        fields.append(int(data[at:end]))
        at = end
    w, h, maxval = fields
    assert data[:2] == b"P6" and maxval == 255, "a binary PPM with maxval 255"
    return np.frombuffer(data[at + 1:at + 1 + w * h * 3], np.uint8).reshape(h, w, 3)


def bf16(x):
    """x rounded to BF16 (to nearest, ties to even), as F32."""
    u = np.ascontiguousarray(x, np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000).view(np.float32)


def f16(x):
    return x.astype(np.float16).astype(np.float32)


def layer_norm(x, w, b):
    x64 = x.astype(np.float64)
    mean = x64.mean(-1, keepdims=True)
    var = ((x64 - mean) ** 2).mean(-1, keepdims=True)
    return ((x64 - mean) / np.sqrt(var + EPS)).astype(np.float32) * w + b


def gelu_tanh(x):
    return 0.5 * x * (1 + np.tanh(np.float32(math.sqrt(2 / math.pi)) * (x + np.float32(0.044715) * x * x * x)))


def gelu_erf(x):
    erf = np.vectorize(math.erf, otypes=[np.float64])
    return (0.5 * x.astype(np.float64) * (1 + erf(x.astype(np.float64) / math.sqrt(2)))).astype(np.float32)


class Encoder:
    def __init__(self, torch_bin, mmproj, emulate=False, dump=None):
        self.dump = dump  # a folder for the residual stream after the embedding and each block (vision-L.f32)
        # emulate: round what Torch rounds (the products' inputs to BF16, the attention's to F16)
        self.r = bf16 if emulate else (lambda x: x)
        self.h = f16 if emulate else (lambda x: x)
        info = json.loads(subprocess.run([torch_bin, "inspect", "--tensors", "--json", mmproj], capture_output=True,
                                         text=True, check=True).stdout)
        self.t = {t["name"]: t for t in info["tensors"]}
        self.f = open(mmproj, "rb")

    def w(self, name):
        t = self.t[name]
        self.f.seek(t["file_offset"])
        return decode(self.f.read(t["bytes"]), t["format"]).reshape(list(reversed(t["shape"])))

    def __call__(self, rgb):
        h, w, _ = rgb.shape
        rows, cols = h // 16, w // 16
        x = (rgb.astype(np.float32) * np.float32(1 / 255) - np.float32(0.5)) / np.float32(0.5)
        grid = x.reshape(rows, 16, cols, 16, 3).transpose(0, 2, 4, 1, 3).reshape(rows, cols, 768)
        merge = lambda a: a.reshape(rows // 2, 2, cols // 2, 2, *a.shape[2:]).transpose(0, 2, 1, 3, *range(4, a.ndim + 2)).reshape(rows * cols, *a.shape[2:])  # noqa: E501,E731
        patches = merge(grid)
        r_ids = merge(np.broadcast_to(np.arange(rows)[:, None], (rows, cols)))
        c_ids = merge(np.broadcast_to(np.arange(cols)[None, :], (rows, cols)))
        kernel = (self.w("v.patch_embd.weight") + self.w("v.patch_embd.weight.1")).reshape(DIM, 768)
        hidden = patches @ kernel.T + self.w("v.patch_embd.bias")
        # the learned positions: a side x side table resampled bilinearly with aligned corners
        table = self.w("v.position_embd.weight")
        side = int(round(math.sqrt(table.shape[0])))

        def taps(index, size):
            src = np.float32(index) * np.float32(side - 1) / np.float32(max(size - 1, 1))
            f = np.floor(src)
            t = np.clip(np.stack([f, f + 1], -1).astype(np.int64), 0, side - 1)
            wts = np.clip(1 - np.abs(src[..., None] - f[..., None] - np.array([0, 1], np.float32)), 0, None)
            return t, wts.astype(np.float32)

        ht, hw = taps(r_ids.astype(np.float32), rows)
        wt, ww = taps(c_ids.astype(np.float32), cols)
        pos = np.zeros_like(hidden)
        for i in range(2):
            for j in range(2):
                pos += table[ht[:, i] * side + wt[:, j]] * (hw[:, i] * ww[:, j])[:, None]
        hidden = hidden + pos
        if self.dump:
            hidden.astype(np.float32).tofile(os.path.join(self.dump, "vision-0.f32"))
        # the 2-D rotary embedding: pairs (d, d + 36), angle row x f(d) for d < 18, col x f(d - 18) after
        inv = (1.0 / (np.float32(BASE) ** (np.arange(0, 36, 2, dtype=np.float32) / np.float32(36)))).astype(np.float32)
        freqs = np.concatenate([r_ids[:, None] * inv, c_ids[:, None] * inv], -1).astype(np.float32)
        cos, sin = np.cos(freqs)[:, None, :], np.sin(freqs)[:, None, :]

        def rotate(v):  # [patches, heads, 72]
            a, b = v[..., :36], v[..., 36:]
            return np.concatenate([a * cos - b * sin, b * cos + a * sin], -1)

        n = rows * cols
        for layer in range(LAYERS):
            p = f"v.blk.{layer}."
            x = layer_norm(hidden, self.w(p + "ln1.weight"), self.w(p + "ln1.bias"))
            qkv = (self.r(x) @ self.w(p + "attn_qkv.weight").T + self.w(p + "attn_qkv.bias")).reshape(n, 3, HEADS, HEAD)
            q, k, v = self.h(rotate(qkv[:, 0])), self.h(rotate(qkv[:, 1])), self.h(qkv[:, 2])
            out = np.empty((n, HEADS, HEAD), np.float32)
            for hd in range(HEADS):
                s = (q[:, hd].astype(np.float64) @ k[:, hd].T.astype(np.float64)) / math.sqrt(HEAD)
                s = np.exp(s - s.max(-1, keepdims=True))
                out[:, hd] = ((self.h(s.astype(np.float32)).astype(np.float64) @ v[:, hd].astype(np.float64)) /
                              s.sum(-1, keepdims=True)).astype(np.float32)
            hidden = hidden + self.r(out.reshape(n, DIM)) @ self.w(p + "attn_out.weight").T + self.w(p + "attn_out.bias")
            x = layer_norm(hidden, self.w(p + "ln2.weight"), self.w(p + "ln2.bias"))
            up = gelu_tanh(self.r(x) @ self.w(p + "ffn_up.weight").T + self.w(p + "ffn_up.bias"))
            hidden = hidden + self.r(up) @ self.w(p + "ffn_down.weight").T + self.w(p + "ffn_down.bias")
            if self.dump:
                hidden.astype(np.float32).tofile(os.path.join(self.dump, f"vision-{layer + 1}.f32"))
        x = layer_norm(hidden, self.w("v.post_ln.weight"), self.w("v.post_ln.bias")).reshape(n // 4, 4 * DIM)
        x = gelu_erf(self.r(x) @ self.w("mm.0.weight").T + self.w("mm.0.bias"))
        return self.r(x) @ self.w("mm.2.weight").T + self.w("mm.2.bias")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--torch", required=True)
    ap.add_argument("--mmproj", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--rows", help="Torch's rows (torch vision --out); default: run it")
    ap.add_argument("--save", help="write the reference rows here (F32)")
    ap.add_argument("--dump", help="a folder for the residual stream after the embedding and each block")
    ap.add_argument("--emulate", action="store_true", help="round what Torch rounds: BF16 product inputs, F16 attention")
    a = ap.parse_args()
    rgb = read_ppm(a.image)
    rows_path = a.rows
    if rows_path is None:
        rows_path = os.path.join(tempfile.mkdtemp(), "rows.f32")
        subprocess.run([a.torch, "vision", a.mmproj, a.image, "--out", rows_path], check=True)
    ref = Encoder(a.torch, a.mmproj, a.emulate, a.dump)(rgb)
    if a.save:
        ref.astype(np.float32).tofile(a.save)
    ours = np.fromfile(rows_path, np.float32).reshape(ref.shape)
    rms = np.sqrt((ref.astype(np.float64) ** 2).mean(-1))
    err = np.abs(ours - ref).max(-1) / rms
    mean_rel = np.sqrt(((ours - ref).astype(np.float64) ** 2).mean(-1)) / rms
    worst = int(err.argmax())
    cos = float(ours[worst] @ ref[worst] / (np.linalg.norm(ours[worst]) * np.linalg.norm(ref[worst])))
    print(f"{ref.shape[0]} tokens: largest |difference| / row RMS {err.max():.4f} (token {worst}, cosine {cos:.6f}); "
          f"mean RMS difference / row RMS {mean_rel.mean():.4f}")
    sys.exit(0 if mean_rel.mean() < 0.05 and cos > 0.995 else 1)


if __name__ == "__main__":
    main()

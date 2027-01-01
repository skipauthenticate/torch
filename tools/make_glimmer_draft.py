#!/usr/bin/env python3
"""Writes Muse Glimmer 1.5's block drafter with 4-bit product matrices, from its BF16 GGUF (docs/glimmer.md).

The product matrices (fc, the selector's hidden projection, and each layer's q, k, v, output, gate, up, down and two
convolution projections) become Q4_K with one scale and one min for all 8 sub-blocks of every super-block: the grid of
the target's UD-Q4_K_XL file, which the window kernels' 4-bit tiles multiply (kernels/window/window.h). Per 256 values
of a row, w = ds * q + m with q in 0 .. 15: ds and m are fitted by least squares over a search of scales, then stored
as d = F16(ds / 63) and dmin = F16(-m / 63) under sub-scales and mins of 63, and the codes rounded once more against
the stored values. The selector's predecessor and successor rows stay Q8_0 (the drafter reads single rows of them),
and every other tensor is copied as it is. The metadata is copied as it is, less general.file_type.

usage: python3 tools/make_glimmer_draft.py BF16.gguf OUT.gguf   (needs numpy)
"""

import os
import struct
import sys
from pathlib import Path

import numpy as np

F32, Q8_0, Q4_K, BF16 = 0, 8, 12, 30
ALIGN = 32
KEEP_Q8_0 = ("selector_predecessor.weight", "selector_successor.weight")
SCALAR = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}  # value type -> bytes


class Reader:
    def __init__(self, path: Path):
        self.f = open(path, "rb")

    def take(self, n: int) -> bytes:
        data = self.f.read(n)
        if len(data) < n:
            raise SystemExit("the file ends inside its header")
        return data

    def u(self, fmt: str):
        return struct.unpack("<" + fmt, self.take(struct.calcsize("<" + fmt)))[0]

    def value(self, vtype: int) -> bytes:
        """A value's bytes, as stored."""
        if vtype == 8:
            n = self.u("Q")
            return struct.pack("<Q", n) + self.take(n)
        if vtype == 9:
            element, n = self.u("I"), self.u("Q")
            return struct.pack("<IQ", element, n) + b"".join(self.value(element) for _ in range(n))
        return self.take(SCALAR[vtype])

    def string(self) -> str:
        return self.take(self.u("Q")).decode()


def read(path: Path):
    r = Reader(path)
    if r.take(4) != b"GGUF" or r.u("I") != 3:
        raise SystemExit(f"{path}: not a GGUF file of version 3")
    n_tensors, n_keys = r.u("Q"), r.u("Q")
    meta = []
    for _ in range(n_keys):
        key = r.string()
        vtype = r.u("I")
        meta.append((key, vtype, r.value(vtype)))
    tensors = []
    for _ in range(n_tensors):
        name = r.string()
        shape = [r.u("Q") for _ in range(r.u("I"))]
        tensors.append((name, shape, r.u("I"), r.u("Q")))
    align = next((struct.unpack("<I", v)[0] for k, t, v in meta if k == "general.alignment"), ALIGN)
    base = -(-r.f.tell() // align) * align
    return meta, tensors, base


def nbytes(n: int, ttype: int) -> int:
    return {F32: 4 * n, BF16: 2 * n, Q8_0: n // 32 * 34, Q4_K: n // 256 * 144}[ttype]


def fit(b: np.ndarray, steps: int = 24):
    """Per row of b (256 values): ds, m of w ~ ds * q + m, q in 0 .. 15, least squares over a search of scales."""
    lo, hi = b.min(1, keepdims=True), b.max(1, keepdims=True)
    rng = np.maximum(hi - lo, 1e-30)
    best_e = np.full(lo.shape, np.inf, np.float32)
    best_s, best_m = rng / np.float32(15), lo.copy()
    for t in np.linspace(-0.2, 0.3, steps, dtype=np.float32):  # F32 throughout, whatever numpy's promotion rules
        q = np.clip(np.round((b - lo) * ((15 + t) / rng)), 0, 15)
        sq, sq2 = q.sum(1, keepdims=True), (q * q).sum(1, keepdims=True)
        sb, sqb = b.sum(1, keepdims=True), (q * b).sum(1, keepdims=True)
        det = 256 * sq2 - sq * sq
        ok = det > 0
        s = np.maximum(np.where(ok, (256 * sqb - sq * sb) / np.where(ok, det, 1), rng / 15), 1e-30)
        m = np.where(ok, (sq2 * sb - sq * sqb) / np.where(ok, det, 1), lo)
        e = ((s * np.clip(np.round((b - m) / s), 0, 15) + m - b) ** 2).sum(1, keepdims=True)
        better = e < best_e
        best_e, best_s, best_m = np.where(better, e, best_e), np.where(better, s, best_s), np.where(better, m, best_m)
    return best_s, best_m


def q4_k_uniform(x: np.ndarray) -> bytes:
    """Q4_K blocks of x (values in row order, a multiple of 256), every sub-scale and min 63."""
    b = x.reshape(-1, 256).astype(np.float32)
    s, m = (v.astype(np.float32) for v in fit(b))
    d, dmin = (s / 63).astype(np.float16), (-m / 63).astype(np.float16)
    ds, ndm = d.astype(np.float32) * 63, -(dmin.astype(np.float32) * 63)
    q = np.clip(np.round((b - ndm) / np.where(ds > 0, ds, 1)), 0, 15).astype(np.uint8)
    scales = np.full((len(b), 12), 0xFF, np.uint8)  # all 8 packed 6-bit sub-scales and mins 63
    qc = q.reshape(-1, 4, 2, 32)
    codes = (qc[:, :, 0] | qc[:, :, 1] << 4).reshape(-1, 128)
    return np.concatenate([d.view(np.uint8), dmin.view(np.uint8), scales, codes], 1).tobytes()


def q8_0(x: np.ndarray) -> bytes:
    """Q8_0 blocks: d = F16(amax / 127), q = round(x / d) (the reciprocal's product, halves away from zero)."""
    b = x.reshape(-1, 32).astype(np.float32)
    d = np.abs(b).max(1, keepdims=True) / np.float32(127)
    v = b * np.where(d > 0, np.float32(1) / np.where(d > 0, d, 1), 0).astype(np.float32)
    q = np.clip(np.sign(v) * np.floor(np.abs(v) + np.float32(0.5)), -127, 127).astype(np.int8)
    return np.concatenate([d.astype(np.float16).view(np.uint8), q.view(np.uint8)], 1).tobytes()


def out_type(name: str, shape: list, ttype: int) -> int:
    if ttype != BF16:
        return ttype
    if name in KEEP_Q8_0:
        return Q8_0
    if len(shape) == 2 and shape[0] % 256 == 0:
        return Q4_K
    raise SystemExit(f"{name}: a BF16 tensor this tool has no format for")


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    meta, tensors, base = read(src)
    meta = [m for m in meta if m[0] != "general.file_type"]
    out = [(name, shape, out_type(name, shape, t), t, off) for name, shape, t, off in tensors]

    def pstring(s: str) -> bytes:
        return struct.pack("<Q", len(s.encode())) + s.encode()

    head = [b"GGUF", struct.pack("<IQQ", 3, len(out), len(meta))]
    head += [pstring(k) + struct.pack("<I", t) + v for k, t, v in meta]
    at = 0
    for name, shape, t, _, _ in out:
        head.append(pstring(name) + struct.pack(f"<I{len(shape)}QIQ", len(shape), *shape, t, at))
        n = nbytes(int(np.prod(shape)), t)
        at += n + -n % ALIGN
    header = b"".join(head)
    header += bytes(-len(header) % ALIGN)
    part = dst.with_name(dst.name + ".part")
    with open(src, "rb") as fi, open(part, "wb") as fo:
        fo.write(header)
        for name, shape, t, t_in, off in out:
            n = int(np.prod(shape))
            fi.seek(base + off)
            raw = fi.read(nbytes(n, t_in))
            if t == t_in:
                data = raw
            else:
                x = (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
                rows = [x[i:i + (1 << 22)] for i in range(0, n, 1 << 22)]  # pieces of whole 256-value blocks
                data = b"".join((q4_k_uniform if t == Q4_K else q8_0)(r) for r in rows)
            fo.write(data + bytes(-len(data) % ALIGN))
            print(f"{name} {'x'.join(map(str, shape))} -> {'Q4_K' if t == Q4_K else 'Q8_0' if t == Q8_0 else 'as is'}",
                  flush=True)
    os.replace(part, dst)
    print(f"wrote {dst} ({dst.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""A float32 forward pass of Qwen4-35B-A3B from its GGUF's exact weights, as a parity reference: no activation
quantization and an F32 KV cache, so it is the model the file describes, computed more precisely than either engine.
It teacher-forces an existing reference's prompts and writes parity.py's reference format (the top-5
log-probabilities of each generated position).

  float_reference.py --shard1 SHARD1 --shard2 SHARD2 --prompts tests/model/reference.json --out REF.json [--only 0,3]

It reads Qwen4-35B-A3B's shape (40 layers, hidden size 2,048) in the formats of its UD-Q8_K_XL and Q8_0 files (F32,
F16, BF16 and Q8_0), with tensor offsets from `torch inspect --tensors --json`. About 8 s a token on one core of the
Orin's CPU, so it is a check to run when the model or the kernels change, not a test. Needs numpy.

Measured on 2026-12-04 (docs/development.md): against this reference, Torch's mean KL is at most the second
implementation's.
"""
import argparse
import json
import subprocess

import numpy as np

E, HC, LR = 2048, 4, 256  # hidden size, hyper-connection streams, mixer rank
H, HKV, D, ROT = 16, 2, 256, 64  # attention: query heads, KV heads, head size, rotary dimensions
HK, HV, DS = 16, 32, 128  # DeltaNet: key heads, value heads, head size
LAYERS, EPS, BASE = 40, 1e-6, 1e7


def decode(raw, fmt):
    """The values of `raw` bytes in `fmt` as F32."""
    if fmt == "F32":
        return np.frombuffer(raw, np.float32).copy()
    if fmt == "F16":
        return np.frombuffer(raw, np.float16).astype(np.float32)
    if fmt == "BF16":
        return (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
    if fmt == "Q8_0":
        blocks = np.frombuffer(raw, np.uint8).reshape(-1, 34)
        scale = blocks[:, :2].copy().view(np.float16).astype(np.float32)
        return (scale * blocks[:, 2:].view(np.int8).astype(np.float32)).reshape(-1)
    raise SystemExit(f"float_reference.py does not read {fmt}")


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def silu(x):
    return x * sigmoid(x)


def rms(x, w=None):
    """RMS norm over the last axis, then the weight."""
    y = x / np.sqrt((x.astype(np.float64) ** 2).mean(-1, keepdims=True) + EPS).astype(np.float32)
    return y if w is None else y * w


def rope(x, pos):
    """NeoX rotation of pairs (i, i + ROT / 2) of the first ROT dimensions."""
    theta = pos * BASE ** (-2.0 * np.arange(ROT // 2) / ROT)
    c, s = np.cos(theta), np.sin(theta)
    a, b = x[..., :ROT // 2].copy(), x[..., ROT // 2:ROT].copy()
    x = x.copy()
    x[..., :ROT // 2] = a * c - b * s
    x[..., ROT // 2:ROT] = a * s + b * c
    return x


class Model:
    def __init__(self, torch_bin, shard1, shard2):
        def tensors(path):
            out = subprocess.run([torch_bin, "inspect", "--tensors", "--json", path], capture_output=True, text=True,
                                 check=True)
            return json.loads(out.stdout)

        info = tensors(shard1)
        meta = info["metadata"]
        self.t1 = {t["name"]: t for t in info["tensors"]}
        self.t2 = {t["name"]: t for t in tensors(shard2)["tensors"]}
        self.f1, self.f2 = open(shard1, "rb"), open(shard2, "rb")
        self.eos = meta["qwen4exp.ple.eos_token_id"]
        self.mult = [np.uint64(m) for m in meta["qwen4exp.ple.layer_multipliers"]]
        self.offsets, self.vocab = meta["qwen4exp.ple.head_offsets"], meta["qwen4exp.ple.head_vocab_sizes"]
        self.cache = {}

    def w(self, name):
        """A whole tensor as F32, [rows, cols]; dense tensors stay cached."""
        if name not in self.cache:
            t = self.t1[name]
            self.f1.seek(t["file_offset"])
            values = decode(self.f1.read(t["bytes"]), t["format"])
            self.cache[name] = values.reshape(list(reversed(t["shape"])))
        return self.cache[name]

    def expert(self, name, e):
        """Expert e's matrix of a [cols, rows, n_expert] tensor, read when needed."""
        t = self.t1[name]
        cols, rows, n = t["shape"]
        self.f1.seek(t["file_offset"] + e * (t["bytes"] // n))
        return decode(self.f1.read(t["bytes"] // n), t["format"]).reshape(rows, cols)

    def embedding(self, token):
        t = self.t1["token_embd.weight"]
        self.f1.seek(t["file_offset"] + token * (E // 32) * 34)
        return decode(self.f1.read(E // 32 * 34), t["format"])

    def ple_rows(self, tokens, p):
        """The 16 n-gram rows of position p, head after head: predecessors before the start or at an end of sequence
        read as the end-of-sequence token."""
        ctx, cut = [tokens[p]], False
        for back in (1, 2):
            prev = tokens[p - back] if p - back >= 0 else -1
            cut = cut or prev < 0 or prev == self.eos
            ctx.append(self.eos if cut else prev)
        t = self.t2["per_layer_token_embd.weight"]
        rows = []
        for n in (2, 3):
            mixed = np.uint64(ctx[0]) * self.mult[0]
            for j in range(1, n):
                mixed ^= np.uint64(ctx[j]) * self.mult[j]
            for g in range(8):
                h = (n - 2) * 8 + g
                row = int(mixed % np.uint64(self.vocab[h])) + self.offsets[h]
                self.f2.seek(t["file_offset"] + row * 136)
                rows.append(decode(self.f2.read(136), "Q8_0"))
        return np.concatenate(rows)

    def mix(self, res, prefix):
        """A hyper-connection mixer: the block input and the per-stream inject logits (divided by HC)."""
        xn = rms(res, self.w(prefix + "norm.weight").reshape(HC, E)).reshape(-1)
        if prefix + "down_inject.weight" in self.t1:
            both = self.w(prefix + "down_inject.weight") @ xn / HC
            lo, inject = both[:LR], both[LR:]
        else:
            lo, inject = self.w(prefix + "down.weight") @ xn / HC, None
        gate = (self.w(prefix + "up.weight") @ silu(lo)).reshape(HC, E)
        return (xn.reshape(HC, E) * sigmoid(gate)).mean(0), inject

    def run(self, tokens, first):
        """Top-5 log-probabilities of positions first .. len(tokens) - 1."""
        state = {il: np.zeros((HV, DS, DS), np.float32) for il in range(LAYERS)}
        conv_in = {il: [] for il in range(LAYERS)}
        keys, values = {il: [] for il in range(LAYERS)}, {il: [] for il in range(LAYERS)}
        ple_in, steps = [], []
        for p, token in enumerate(tokens):
            res = np.repeat(self.embedding(token)[None, :], HC, 0)
            for il in range(LAYERS):
                b = f"blk.{il}."
                if il == 1:
                    res = self.ple(res, self.ple_rows(tokens, p), ple_in, b)
                x, inject = self.mix(res, b + "hc_attn_")
                y = self.deltanet(x, il, p, state, conv_in) if (il + 1) % 4 else self.attention(x, il, p, keys, values)
                res = res + y[None, :] * (2 * sigmoid(inject))[:, None]
                x, inject = self.mix(res, b + "hc_ffn_")
                res = res + self.moe(x, b)[None, :] * (2 * sigmoid(inject))[:, None]
            if p >= first:
                x, _ = self.mix(res, "output_hc_")
                logits = (self.w("output.weight") @ x).astype(np.float64)
                logp = logits - logits.max()
                logp -= np.log(np.exp(logp).sum())
                top = np.argsort(-logp)[:5]
                steps.append({"id": int(top[0]), "top": [[int(i), float(logp[i])] for i in top]})
                print(f"  position {p}: {top[0]} {logp[top[0]]:.4f}", flush=True)
        return steps

    def ple(self, res, rows, history, b):
        key = (self.w(b + "ple_key.weight") @ rows).reshape(HC, E)
        key = rms(key, self.w(b + "ple_norm_key.weight").reshape(HC, E))
        query = rms(res, self.w(b + "ple_norm_query.weight").reshape(HC, E))
        score = (key * query).sum(-1) / np.sqrt(E)
        gate = sigmoid(np.sign(score) * np.sqrt(np.maximum(np.abs(score), 1e-6)))
        gated = (self.w(b + "ple_value.weight") @ rows)[None, :] * gate[:, None]
        history.append(rms(gated, self.w(b + "ple_norm_conv.weight").reshape(HC, E)).reshape(-1))
        taps, p = self.w(b + "ple_conv1d.weight").reshape(HC * E, 4), len(history) - 1
        conv = sum(taps[:, k] * history[p - (3 - k) * 3] for k in range(4) if p - (3 - k) * 3 >= 0)
        return res + gated + silu(conv).reshape(HC, E)

    def deltanet(self, x, il, p, state, conv_in):
        b = f"blk.{il}."
        both = self.w(b + "attn_qkv_gate.weight") @ x
        qkv, z = both[:8192], both[8192:]
        ba = self.w(b + "ssm_beta_alpha.weight") @ x
        beta, alpha = sigmoid(ba[:HV]), ba[HV:]
        conv_in[il].append(qkv)
        taps = self.w(b + "ssm_conv1d.weight")  # [channels, 4], tap 0 the oldest
        c = silu(sum(taps[:, j] * conv_in[il][p - 3 + j] for j in range(4) if p - 3 + j >= 0))
        q, k, v = c[:2048].reshape(HK, DS), c[2048:4096].reshape(HK, DS), c[4096:].reshape(HV, DS)
        q = q / np.sqrt((q * q).sum(-1, keepdims=True) + EPS)
        k = k / np.sqrt((k * k).sum(-1, keepdims=True) + EPS)
        g = np.log1p(np.exp(alpha + self.w(b + "ssm_dt.bias"))) * self.w(b + "ssm_a")
        s, out = state[il], np.zeros((HV, DS), np.float32)
        for h in range(HV):  # value head h reads key head h % HK
            kh = h % HK
            s[h] *= np.exp(g[h])
            s[h] += np.outer(k[kh], (v[h] - s[h].T @ k[kh]) * beta[h])
            out[h] = (s[h].T @ q[kh]) / np.sqrt(DS)
        out = rms(out, self.w(b + "ssm_norm.weight")) * sigmoid(z.reshape(HV, DS))
        return self.w(b + "ssm_out.weight") @ out.reshape(-1)

    def attention(self, x, il, p, keys, values):
        b = f"blk.{il}."
        qg = (self.w(b + "attn_q.weight") @ x).reshape(H, 2 * D)  # [q | gate] per head
        q = rope(rms(qg[:, :D], self.w(b + "attn_q_norm.weight")), p)
        k = rope(rms((self.w(b + "attn_k.weight") @ x).reshape(HKV, D), self.w(b + "attn_k_norm.weight")), p)
        keys[il].append(k)
        values[il].append((self.w(b + "attn_v.weight") @ x).reshape(HKV, D))
        ks, vs = np.stack(keys[il]), np.stack(values[il])  # [p + 1, HKV, D]
        out = np.zeros((H, D), np.float32)
        for h in range(H):
            kv = h // (H // HKV)
            score = ks[:, kv] @ q[h] / np.sqrt(D)
            weight = np.exp(score - score.max())
            out[h] = (weight / weight.sum()) @ vs[:, kv] * sigmoid(qg[h, D:])
        return self.w(b + "attn_output.weight") @ out.reshape(-1)

    def moe(self, x, b):
        logits = self.w(b + "ffn_gate_inp.weight") @ x
        prob = np.exp(logits - logits.max())
        prob /= prob.sum()
        top = np.argsort(-prob)[:8]
        y = np.zeros(E, np.float32)
        for weight, e in zip(prob[top] / prob[top].sum(), top):
            h = silu(self.expert(b + "ffn_gate_exps.weight", e) @ x) * (self.expert(b + "ffn_up_exps.weight", e) @ x)
            y += weight * (self.expert(b + "ffn_down_exps.weight", e) @ h)
        h = silu(self.w(b + "ffn_gate_shexp.weight") @ x) * (self.w(b + "ffn_up_shexp.weight") @ x)
        return y + (self.w(b + "ffn_down_shexp.weight") @ h) * sigmoid(self.w(b + "ffn_gate_inp_shexp.weight") @ x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard1", required=True)
    ap.add_argument("--shard2", required=True)
    ap.add_argument("--torch", default="build/torch", help="the binary whose `inspect` lists the tensors")
    ap.add_argument("--prompts", required=True, help="a reference file whose prompts and continuations to force")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", help="comma-separated prompt indexes (default: all)")
    a = ap.parse_args()
    model = Model(a.torch, a.shard1, a.shard2)
    ref, result = json.load(open(a.prompts)), []
    for i in [int(i) for i in a.only.split(",")] if a.only else range(len(ref)):
        case = ref[i]
        print(f"prompt {i}: {case['prompt'][:40]!r}", flush=True)
        forced = case["tokens"] + [s["id"] for s in case["steps"][:-1]]
        steps = model.run(forced, len(case["tokens"]) - 1)
        result.append({"prompt": case["prompt"], "tokens": case["tokens"], "steps": steps, "text": ""})
        with open(a.out, "w") as f:
            json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()

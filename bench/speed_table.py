#!/usr/bin/env python3
"""Measures the README's speed table (docs/benchmarking.md#the-readmes-speed-table).

  speed_table.py --torch BUILD/torch --model SHARD1 [--draft DRAFT.gguf [--draft-vocab VOCAB]] [--runs 2]
                 [--fast-prefill] [--prompts DIR]
      Runs the nine prompts of bench/speed/ in one `torch run` process after a warm-up request (prose-3), 256 greedy
      tokens each, with the README's settings: --context 262144 --prefill 4096, the draft file with a 40,960-row draft
      head from VOCAB (default: the shipped list for Qwen4-35B-A3B UD-Q6_K_XL) and --spec 5 --spec-policy
      adaptive-stop. Does that --runs times, then prints the median decode tok/s of each workload and the median
      prompt tok/s over all runs (torch run 0.8.15 and earlier print prompt times to 0.1 s, steps of about 2.5% for
      a 4,107-token prompt). With --fast-prefill the prompts are read with BF16 activations: the README's
      --fast-prefill column.
      Without --draft it decodes one token at a time. --prompts takes the same nine prompts written for another model
      by bench/speed/make_tokens.py (bench/speed/ holds Qwen4-35B-A3B's).

Standard library only.
"""
import argparse
import hashlib
import os
import shlex
import statistics
import subprocess
import sys
from pathlib import Path

from run_workloads import board, decode_tok_s, number  # the workload runs' parsing

ROOT = Path(__file__).resolve().parents[1]
VOCAB = ROOT / "calibration" / "85a51187-Qwen4-UD-Q6_K_XL" / "draft-vocab.txt"
WORKLOADS = ["review", "prose", "repetition"]
NAMES = [f"{w}-{i}" for w in WORKLOADS for i in (1, 2, 3)]


def requests(out):
    """(prompt tokens, prompt seconds, decode tok/s, sha256 of the ids) of each request; each request's numbers
    follow its generated ids."""
    found = []
    for block in out.split("generated tokens:")[1:]:
        ids = block.split("\n", 1)[0].strip()
        found.append((number(r"prompt (\d+) tokens, generated", block, int), number(r"prompt in ([0-9.]+) s", block),
                      decode_tok_s(block), hashlib.sha256(ids.encode()).hexdigest()))
    return found


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--torch", default="torch")
    p.add_argument("--model", required=True)
    p.add_argument("--draft")
    p.add_argument("--draft-vocab", default=str(VOCAB))
    p.add_argument("--runs", type=int, default=2)
    p.add_argument("--fast-prefill", action="store_true")
    p.add_argument("--prompts", type=Path, default=ROOT / "bench" / "speed")
    a = p.parse_args()
    cmd = [a.torch, "run", a.model, "--context", "262144", "--prefill", "4096", "--quiet", "-n", "256"]
    if a.draft:
        cmd += ["--draft", a.draft, "--draft-variants", "stream:40960", "--draft-vocab", a.draft_vocab,
                "--spec", "5", "--spec-policy", "adaptive-stop"]
    cmd += ["--tokens", f"@{a.prompts / 'prose-3.tokens'}"]
    for name in NAMES:
        cmd += ["--then", f"@{a.prompts / f'{name}.tokens'}"]
    if a.fast_prefill:
        cmd.append("--fast-prefill")
    b = board()
    print(f"{b['power_mode']}; {b['jetpack']}\n{shlex.join(cmd)}", flush=True)
    rates, prompt_rates, ids = {w: [] for w in WORKLOADS}, [], {}
    for run in range(1, a.runs + 1):
        proc = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "TORCH_FAST_PREFILL": "0"})
        if proc.returncode != 0:
            sys.exit(f"torch run failed ({proc.returncode}):\n{proc.stdout[-2000:]}{proc.stderr[-2000:]}")
        found = requests(proc.stdout)
        if len(found) != len(NAMES) + 1:
            sys.exit(f"expected {len(NAMES) + 1} requests, found {len(found)}")
        for name, (tokens, seconds, tok_s, sha) in zip(NAMES, found[1:]):  # found[0] is the warm-up
            print(f"run {run} {name}: {tok_s} tok/s, prompt {tokens} tokens in {seconds} s", flush=True)
            rates[name.split("-")[0]].append(tok_s)
            prompt_rates.append(tokens / seconds)
            ids.setdefault(name, set()).add(sha)
    medians = " | ".join(f"{w} {statistics.median(rates[w]):.1f}" for w in WORKLOADS)
    runs = f"{a.runs} run{'s' * (a.runs > 1)}"
    print(f"{medians} | prompt {statistics.median(prompt_rates):,.0f} tok/s (medians of {runs})")
    if any(len(s) > 1 for s in ids.values()):
        sys.exit("the runs generated different ids")


if __name__ == "__main__":
    main()

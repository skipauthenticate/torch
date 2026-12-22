#!/usr/bin/env python3
"""Kernel tuning harness: every matrix of a model, timed over verify-window widths and prompt chunk sizes.

    python3 bench/tune_kernels.py MODEL-00001-of-0000N.gguf [--bench build/torch_bench_kernels]
        [--widths 1-16,24,32,48,64] [--chunks 256,512,1024,2048,4096] [--save NEW.json] [--baseline OLD.json]
        [--ceiling GB/S, default 204.8] [--peak-tops TOPS, default 85]
    python3 bench/tune_kernels.py --compare OLD.json NEW.json

Each width runs `torch_bench_kernels MODEL --matrices --columns W` and each chunk `--matrices --prefill N`
(bench/kernels.cu): every 2-D weight the model multiplies, deduplicated by format and shape, each alone on the kernel
its format takes (the forward pass groups some of them into one launch), in GB/s and TOPS and as a share of its roofline
(its bytes at the board's 204.8 GB/s peak, where streaming reaches about 180, or its FLOPs at the int8 tensor-core peak,
whichever takes longer). A matrix whose kernel refuses a width or chunk is listed as failing. --save writes every run's
JSON in one file; with --baseline (or --compare) each case also shows its change in time per launch against the same
case of the same run there. It times the GPU: run it where nothing else uses the GPU. Correctness is not its job: the
bitwise checks are in ctest.
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def numbers(text):
    """'1-4,8,16' -> [1, 2, 3, 4, 8, 16]."""
    out = []
    for part in filter(None, text.split(",")):
        first, _, last = part.partition("-")
        out += range(int(first), int(last or first) + 1)
    return out


def measure(a):
    runs = {}
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "run.json"
        for flag, values in (("columns", numbers(a.widths)), ("prefill", numbers(a.chunks))):
            for n in values:
                cmd = [str(a.bench), str(a.model), "--matrices", f"--{flag}", str(n), "--json", str(out),
                       "--ceiling", str(a.ceiling), "--peak-tops", str(a.peak_tops)]
                print(" ".join(cmd), file=sys.stderr, flush=True)
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
                runs[f"{flag} {n}"] = json.loads(out.read_text())
    return {"model": Path(a.model).name, "runs": runs}


def key(case):
    return case["kernel"], case["case"], case["format"], case["shape"]


def report(new, old=None):
    """Prints each run's total and cases, with the change against `old` (a saved run of the same model) if given."""
    old_runs = old["runs"] if old else {}
    for name, run in new["runs"].items():
        cases, base = run["cases"], {key(c): c for c in old_runs.get(name, {}).get("cases", [])}
        ms = sum(c["count_per_token"] * c["us"] for c in cases) / 1000
        roof = sum(c["count_per_token"] * c["us"] * c["percent_of_roofline"] for c in cases) / 1e5
        per = (f"a chunk ({run['prefill'] * 1000 / ms:,.0f} tok/s)" if run["prefill"] else
               f"a window ({run['columns'] * 1000 / ms:,.1f} tok/s at full acceptance)")
        line = f"{name}: {ms:.3f} ms {per}, {100 * roof / ms:.0f}% of the roofline"
        if name in old_runs:
            was = sum(c["count_per_token"] * c["us"] for c in old_runs[name]["cases"]) / 1000
            line += f"; baseline {was:.3f} ms, {100 * (ms / was - 1):+.1f}%"
        print(line)
        for c in cases:
            b = base.pop(key(c), None)
            change = f" {100 * (c['us'] / b['us'] - 1):+6.1f}%" if b else (" new" if name in old_runs else "")
            print(f"  {c['kernel']:<10} {c['case'][:30]:<30} {c['format']:<7} {c['shape']:>12} "
                  f"x{c['count_per_token']:<6}{c['us']:10.2f} us {c['gbs']:7.1f} GB/s {c['tops']:6.2f} TOPS "
                  f"{c['percent_of_roofline']:4.0f}%{change}")
        for k in base:
            print(f"  only in the baseline: {' '.join(k)}")
        for f in run.get("failed", []):
            print(f"  fails: {f}")
    for name in old_runs.keys() - new["runs"].keys():
        print(f"{name}: only in the baseline")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("model", nargs="?", type=Path, help="the model's first shard")
    p.add_argument("--bench", type=Path, default=ROOT / "build" / "torch_bench_kernels")
    p.add_argument("--widths", default="1-16,24,32,48,64", help="verify-window widths, e.g. 1-8,16; empty for none")
    p.add_argument("--chunks", default="256,512,1024,2048,4096", help="prompt chunk sizes; empty for none")
    p.add_argument("--ceiling", type=float, default=204.8, help="memory bandwidth, GB/s (the peak)")
    p.add_argument("--peak-tops", type=float, default=85.0, help="int8 tensor-core peak, TOPS")
    p.add_argument("--save", type=Path, help="write the runs here")
    p.add_argument("--baseline", type=Path, help="a saved run to compare with")
    p.add_argument("--compare", nargs=2, type=Path, metavar=("OLD", "NEW"), help="compare two saved runs, no GPU")
    a = p.parse_args()
    if a.compare:
        old, new = (json.loads(f.read_text()) for f in a.compare)
    elif a.model:
        old = json.loads(a.baseline.read_text()) if a.baseline else None
        new = measure(a)
        if a.save:
            a.save.write_text(json.dumps(new, indent=1) + "\n")
    else:
        p.error("give a model or --compare OLD NEW")
    if old and old["model"] != new["model"]:
        print(f"note: the baseline is {old['model']}, this run {new['model']}")
    report(new, old)


if __name__ == "__main__":
    main()

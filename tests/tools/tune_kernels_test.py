"""Checks bench/tune_kernels.py without a GPU: a stand-in for torch_bench_kernels writes the JSON the real one writes,
slower when TUNE_TEST_SCALE says so, and the harness must save every run and report the change against the baseline.
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench"))
from tune_kernels import numbers  # noqa: E402

BENCH = """#!{python}
import json, os, sys
a = sys.argv
n = int(a[a.index("--columns") + 1]) if "--columns" in a else int(a[a.index("--prefill") + 1])
us = n * float(os.environ.get("TUNE_TEST_SCALE", "1"))
case = {{"kernel": "gemv_q8", "case": "attn_q", "format": "Q8_0", "shape": "4096x6656", "bytes": 1.8e6 * us,
         "weight_bytes": 0, "flops": 0, "us": us, "gbs": 1.8e6 / 1e3, "tops": 0.0, "percent_of_ceiling": 50.0,
         "percent_of_roofline": 50.0, "count_per_token": 2, "ms_per_token": 2 * us / 1000}}
failed = ["ffn_down Q8_0 6656x19968: too much shared memory"] if n == 2 else []
run = {{"columns": n if "--columns" in a else 1, "prefill": 0 if "--columns" in a else n, "cases": [case],
       "failed": failed, "totals": {{}}}}
json.dump(run, open(a[a.index("--json") + 1], "w"))
"""


def main():
    assert numbers("1-4,8,16") == [1, 2, 3, 4, 8, 16] and numbers("") == []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        bench = tmp / "bench"
        bench.write_text(BENCH.format(python=sys.executable))
        bench.chmod(0o755)
        model = tmp / "Toy-00001-of-00001.gguf"
        run = [sys.executable, str(ROOT / "bench" / "tune_kernels.py"), str(model), "--bench", str(bench),
               "--widths", "1-2", "--chunks", "64"]
        first = subprocess.run(run + ["--save", str(tmp / "base.json")], check=True, capture_output=True, text=True)
        saved = json.loads((tmp / "base.json").read_text())
        assert saved["model"] == model.name and list(saved["runs"]) == ["columns 1", "columns 2", "prefill 64"]
        assert first.stdout.splitlines()[0] == (
            "columns 1: 0.002 ms a window (500,000.0 tok/s at full acceptance), 50% of the roofline"), first.stdout
        assert "  fails: ffn_down Q8_0 6656x19968: too much shared memory" in first.stdout.splitlines(), first.stdout

        env = dict(os.environ, TUNE_TEST_SCALE="1.25")
        again = subprocess.run(run + ["--baseline", str(tmp / "base.json"), "--save", str(tmp / "new.json")],
                               check=True, capture_output=True, text=True, env=env).stdout.splitlines()
        assert again[0] == ("columns 1: 0.003 ms a window (400,000.0 tok/s at full acceptance), 50% of the roofline; "
                            "baseline 0.002 ms, +25.0%"), again
        assert again[1].endswith("+25.0%") and again[5] == (
            "prefill 64: 0.160 ms a chunk (400,000 tok/s), 50% of the roofline; baseline 0.128 ms, +25.0%"), again

        compare = [sys.executable, str(ROOT / "bench" / "tune_kernels.py"), "--compare"]
        same = subprocess.run(compare + [str(tmp / "new.json")] * 2, check=True, capture_output=True, text=True)
        assert "+0.0%" in same.stdout and "only in the baseline" not in same.stdout, same.stdout
    print("tune_kernels_test: ok")


if __name__ == "__main__":
    main()

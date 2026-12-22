#!/usr/bin/env python3
"""Writes the README's nine speed prompts (prompts.json: one user message each) as token ids for a model: each prompt
rendered as the server renders a chat request with thinking off, with the model's own chat template and tokenizer
(torch_server.chat), so bench/speed_table.py --prompts OUT runs them on that model.

  make_tokens.py --tokenizer DIR --out OUT
      DIR: tokenizer.json and chat_template.jinja from `torch inspect --header-only --export-tokenizer DIR SHARD1`.
      Writes OUT/<workload>-<n>.tokens (comma-separated ids) and OUT/manifest.json (the sha256 of the tokenizer, the
      template and each file). When DIR is the tokenizer of this folder's files (Qwen4-35B-A3B, by its sha256), it
      also checks that the files it wrote are this folder's, byte for byte, and exits 1 if they are not. A template
      that writes today's date (strftime_now) gets DATE instead, so the files are the same on any day.

Needs the server's packages (tokenizers, jinja2: server/requirements.txt).
"""
import argparse
import datetime
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "server"))
from torch_server.chat import Chat  # noqa: E402

DATE = datetime.date(2026, 12, 19)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    chat, shipped = Chat(a.tokenizer), json.loads((HERE / "manifest.json").read_text())
    chat.template.globals["strftime_now"] = DATE.strftime
    a.out.mkdir(parents=True, exist_ok=True)
    manifest = {"tokenizer": f"from `torch inspect --export-tokenizer` ({a.tokenizer.name})",
                "tokenizer_sha256": sha256(a.tokenizer / "tokenizer.json"),
                "chat_template_sha256": sha256(a.tokenizer / "chat_template.jinja"),
                "date": DATE.isoformat(), "warmup": shipped["warmup"], "prompts": []}
    for name, text in json.loads((HERE / "prompts.json").read_text()).items():
        ids, _ = chat.prompt([{"role": "user", "content": text}], False, None)  # http.py's thinking off
        out = a.out / f"{name}.tokens"
        out.write_text(",".join(map(str, ids)))
        manifest["prompts"].append({"file": out.name, "workload": name.split("-")[0], "tokens": len(ids),
                                    "sha256": sha256(out)})
        print(f"{out}: {len(ids):,} tokens")
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    if all(manifest[k] == shipped[k] for k in ("tokenizer_sha256", "chat_template_sha256")):
        files = {q["file"]: q for q in shipped["prompts"]}
        differ = [p["file"] for p in manifest["prompts"] if p != files.get(p["file"])]
        if differ:
            sys.exit(f"the tokenizer is this folder's, but {', '.join(differ)} differ from its files")
        print(f"the same files as {HERE} (its tokenizer and template)")


if __name__ == "__main__":
    main()

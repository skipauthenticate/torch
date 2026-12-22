#!/usr/bin/env python3
"""Checks bench/speed/make_tokens.py with the tokenizer `torch inspect --export-tokenizer` writes from the
Qwen3.8-Flash-Next header: the nine prompts are the release benchmark's 4,096-token requests, so each renders to
exactly 4,096 ids with that model's template; each file decodes to its prompt's text, and the manifest has the files'
sha256s.

usage: python3 tests/tools/speed_tokens_test.py TOKENIZER_DIR   (needs server/requirements.txt)
"""
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "server"))
from torch_server.chat import Chat  # noqa: E402


def main():
    tokenizer = Path(sys.argv[1])
    prompts = json.loads((ROOT / "bench" / "speed" / "prompts.json").read_text())
    chat = Chat(tokenizer)
    with tempfile.TemporaryDirectory() as out:
        subprocess.run([sys.executable, str(ROOT / "bench" / "speed" / "make_tokens.py"), "--tokenizer", str(tokenizer),
                        "--out", out], check=True, stdout=subprocess.DEVNULL)
        manifest = json.loads((Path(out) / "manifest.json").read_text())
        assert [p["file"] for p in manifest["prompts"]] == [f"{name}.tokens" for name in prompts]
        for entry, (name, text) in zip(manifest["prompts"], prompts.items()):
            raw = (Path(out) / entry["file"]).read_bytes()
            ids = [int(i) for i in raw.split(b",")]
            assert entry["tokens"] == len(ids) == 4096, (name, len(ids))
            assert entry["sha256"] == hashlib.sha256(raw).hexdigest() and entry["workload"] == name.split("-")[0]
            assert text in chat.decode(ids), name

        # a template that writes today's date gets make_tokens.py's fixed one
        dated = Path(out) / "dated"
        dated.mkdir()
        (dated / "tokenizer.json").write_bytes((tokenizer / "tokenizer.json").read_bytes())
        (dated / "chat_template.jinja").write_text("{{ strftime_now('%Y-%m-%d') }}\n" +
                                                   (tokenizer / "chat_template.jinja").read_text())
        subprocess.run([sys.executable, str(ROOT / "bench" / "speed" / "make_tokens.py"), "--tokenizer", str(dated),
                        "--out", str(dated)], check=True, stdout=subprocess.DEVNULL)
        ids = [int(i) for i in (dated / "review-1.tokens").read_text().split(",")]
        assert chat.decode(ids).startswith(json.loads((dated / "manifest.json").read_text())["date"])
    print("speed_tokens_test: ok")


if __name__ == "__main__":
    main()

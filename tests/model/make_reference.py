#!/usr/bin/env python3
"""Writes a model-parity reference (parity.py's format) from the second implementation's HTTP server (its /tokenize
and /completion endpoints, with n_probs): the prompts of an existing reference, each tokenized by the server, its
greedy continuation and the top-5 log-probabilities at every step.

  make_reference.py --server http://127.0.0.1:8090 --prompts tests/model/reference.json --out REF.json [--steps 32]

The server must run the same model file Torch is compared on, with one slot and greedy decoding (temperature 0);
docs/development.md lists the options each committed reference was made with. Standard library only.
"""
import argparse
import json
import urllib.request


def post(server, path, body):
    req = urllib.request.Request(server + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--prompts", required=True, help="a reference file whose prompts to use")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=32)
    a = ap.parse_args()
    out = []
    for entry in json.load(open(a.prompts)):
        tokens = post(a.server, "/tokenize", {"content": entry["prompt"], "add_special": False})["tokens"]
        r = post(a.server, "/completion", {"prompt": tokens, "n_predict": a.steps, "temperature": 0.0, "top_k": 1,
                                           "n_probs": 5, "cache_prompt": False, "ignore_eos": True,
                                           "post_sampling_probs": False})
        steps = [{"id": p["id"], "top": [[t["id"], t["logprob"]] for t in p["top_logprobs"]]}
                 for p in r["completion_probabilities"]]
        if len(steps) != a.steps:
            raise SystemExit(f"the server generated {len(steps)} tokens for {entry['prompt'][:40]!r}, not {a.steps}")
        for s in steps:  # greedy: the chosen token is the most likely one
            if s["id"] != s["top"][0][0]:
                raise SystemExit("the server did not decode greedily; start it with --temp 0")
        out.append({"prompt": entry["prompt"], "tokens": tokens, "steps": steps, "text": r["content"]})
        print(f"{len(tokens):4d} prompt tokens: {r['content'][:70]!r}")
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()

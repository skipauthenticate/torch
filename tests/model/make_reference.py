#!/usr/bin/env python3
"""Writes a model-parity reference (parity.py's format) from the second implementation's HTTP server (its /tokenize
and /completion endpoints, with n_probs): the prompts of an existing reference, each tokenized by the server, its
greedy continuation and the top-5 log-probabilities at every step. The server's end-of-generation tokens are banned
(ignore_eos), so where the model would end, the continuation takes the next most likely token.

  make_reference.py --server http://127.0.0.1:8090 --prompts tests/model/reference.json --out REF.json [--steps 32]
  make_reference.py --server ... --prompts REF.json --out FORCED.json --forced

--forced scores the server on REF.json's own tokens and continuation (teacher forcing, as parity.py feeds Torch):
step j is the server's top-5 after the prompt and the continuation's first j tokens, one new token a request, so
`parity.py spread --a REF.json --b FORCED.json` compares every position. Text prompts only.

The server must run the same model file Torch is compared on, with one slot and greedy decoding (temperature 0);
docs/development.md lists the options each committed reference was made with. An entry with "images" (PPM files,
gzip-compressed or not, next to the prompts file) has one <|vision_start|><|image_pad|><|vision_end|> per image in
its prompt: the server (started with the vision encoder, --mmproj) gets the pictures as multimodal data, and the
entry's tokens hold one image token per image, as parity.py feeds them. Standard library only.
"""
import argparse
import base64
import gzip
import json
import os
import urllib.request

IMAGE = "<|vision_start|><|image_pad|><|vision_end|>"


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
    ap.add_argument("--forced", action="store_true", help="score each step on the prompts file's own continuation")
    a = ap.parse_args()
    out = []
    if a.forced:
        for entry in json.load(open(a.prompts)):
            if entry.get("images"):
                raise SystemExit("--forced takes text prompts only")
            ids = [s["id"] for s in entry["steps"]]
            steps = []
            for j in range(len(ids)):  # the first request reads the whole prompt afresh, as the greedy run did
                r = post(a.server, "/completion", {"prompt": entry["tokens"] + ids[:j], "n_predict": 1,
                                                   "temperature": 0.0, "top_k": 1, "n_probs": 5, "cache_prompt": j > 0,
                                                   "ignore_eos": True, "post_sampling_probs": False})
                top = r["completion_probabilities"][0]["top_logprobs"]
                steps.append({"id": ids[j], "top": [[t["id"], t["logprob"]] for t in top]})
            out.append(entry | {"steps": steps})
            print(f"{len(entry['tokens']):5d} prompt tokens: {len(steps)} forced steps", flush=True)
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)
        return
    with urllib.request.urlopen(a.server + "/props", timeout=60) as resp:
        props = json.loads(resp.read())
    eos = set(post(a.server, "/tokenize", {"content": props["eos_token"], "add_special": False,
                                           "parse_special": True})["tokens"])
    for entry in json.load(open(a.prompts)):
        tokenize = lambda text: post(a.server, "/tokenize", {"content": text, "add_special": False,  # noqa: E731
                                                             "parse_special": True})["tokens"]
        images = entry.get("images", [])
        if images:
            parts = entry["prompt"].split(IMAGE)
            if len(parts) != len(images) + 1:
                raise SystemExit(f"{entry['prompt'][:40]!r} needs one {IMAGE} per image")
            tokens = tokenize(parts[0])
            for part in parts[1:]:
                tokens += tokenize(IMAGE) + tokenize(part)
            data = []
            for path in images:
                path = os.path.join(os.path.dirname(os.path.abspath(a.prompts)), path)
                with (gzip.open if path.endswith(".gz") else open)(path, "rb") as f:
                    data.append(base64.b64encode(f.read()).decode())
            # the server's media marker is random unless its environment pins one; /props reports it
            marker = props.get("media_marker", "<__media__>")
            prompt = {"prompt_string": entry["prompt"].replace(IMAGE, marker), "multimodal_data": data}
        else:
            tokens = prompt = tokenize(entry["prompt"])
        r = post(a.server, "/completion", {"prompt": prompt, "n_predict": a.steps, "temperature": 0.0, "top_k": 1,
                                           "n_probs": 5, "cache_prompt": False, "ignore_eos": True,
                                           "post_sampling_probs": False})
        steps = [{"id": p["id"], "top": [[t["id"], t["logprob"]] for t in p["top_logprobs"]]}
                 for p in r["completion_probabilities"]]
        # ignore_eos bans every end-of-generation token, not only /props' eos_token: the response's settings list
        # each with a bias of -inf (null in JSON)
        biases = r.get("generation_settings", {}).get("logit_bias", [])
        banned = eos | {b["token"] for b in biases if b["bias"] in (None, float("-inf"))}
        if len(steps) != a.steps:
            raise SystemExit(f"the server generated {len(steps)} tokens for {entry['prompt'][:40]!r}, not {a.steps}")
        # greedy: no token the server may choose is more likely than its choice (a near-tie within 0.01 may be
        # listed either way)
        for i, (s, p) in enumerate(zip(steps, r["completion_probabilities"])):
            if any(t not in banned and lp - p["logprob"] > 0.01 for t, lp in s["top"]):
                raise SystemExit(f"the server did not decode greedily (step {i}: {s['id']} at {p['logprob']:.4f}, top "
                                 f"{s['top'][:2]}); start it with --temp 0")
        out.append({"prompt": entry["prompt"], "tokens": tokens, "steps": steps, "text": r["content"]} |
                   ({"images": images} if images else {}))
        print(f"{len(tokens):4d} prompt tokens ({r.get('timings', {}).get('prompt_n')} with the images): "
              f"{r['content'][:70]!r}")
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()

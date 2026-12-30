"""torch_server's gates on the real model (M7 P4; the Orin, by hand): a client of a running server.

  board_gates.py URL race OUT.json BODIES...       greedy ids of race request bodies, speculative and one-token (the
                                                   second from the session), to compare with `torch run --quiet`
  board_gates.py URL sampled BODIES...             seeded sampled requests: speculative ids == one-token ids
  board_gates.py URL openai                        the official client, streamed and not (needs `openai`)
  board_gates.py URL session                       turn 2's cached_tokens == turn 1's stable_tokens
  board_gates.py URL disconnect BODY BODY2         close a stream mid-answer (BODY), and a request mid-prompt (BODY2)
  board_gates.py URL speed BODY                    one speculative greedy request: decode tok/s
  board_gates.py URL together N [images]           requests one at a time, then N at a time (a server with
                                                   --slots N): the same ids, greedy and seeded (with images: one
                                                   more request holds a picture; the server needs --vision)
  board_gates.py URL agents N                      an agent's subagents: N streamed requests at once with one long
                                                   system prompt and tools, on a fresh server, then with new tasks:
                                                   each one's time to its first token and reused tokens, and tok/s
  board_gates.py TOKENIZER agents-dry N [DIR]      the agents gate's requests through the server's own checks and
                                                   chat template, without a server: their prompt tokens (with DIR,
                                                   each one's ids and its stable length and checkpoints, as files)
  board_gates.py URL tools                         tool prompts, thinking off and on: calls parse and match their
                                                   schemas, streamed equals not, the follow-up keeps the prefix
  board_gates.py URL json [on]                     JSON answers (response_format) for a dozen schemas, greedy and
                                                   seeded, thinking off (on: low effort, six of them); five seeded ones
                                                   streamed and, off, through the official client's parse() too (on:
                                                   one streamed), all equal; every answer parses and validates; with
                                                   tools, greedy and seeded, nine prompts: the five that need a tool
                                                   get its call, the four that do not the JSON; thinking off, exactly
                                                   the calls of the same request without response_format, or none
                                                   (needs `openai`)
  board_gates.py URL json-tools [on]               only the tools part of json
  board_gates.py compare OUT.json LOGS...          the server's ids against `torch run --quiet` logs
"""
import http.client
import json
import socket
import sys
import time
from pathlib import Path
from urllib.parse import urlparse


def post(url, body, timeout=1200):
    u = urlparse(url)
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=timeout)
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    raw = r.read()
    c.close()
    if body.get("stream"):
        return [json.loads(x[6:]) for x in raw.decode().split("\n") if x.startswith("data: {")]
    data = json.loads(raw)
    if r.status != 200:
        raise SystemExit(f"HTTP {r.status}: {data}")
    return data


def body_of(path, **extra):
    b = json.loads(Path(path).read_text())
    b.pop("stream", None), b.pop("stream_options", None)
    return b | extra


def race(url, out, bodies):
    results = {}
    for p in bodies:
        for mode in ("spec", "one"):
            r = post(url, body_of(p, torch={"token_ids": True, "speculative": mode == "spec"}))
            t = r["torch"]
            results[f"{Path(p).stem}-{mode}"] = {"ids": t["token_ids"], "finish": r["choices"][0]["finish_reason"],
                                                 "torch": t}
            print(f"{Path(p).stem} {mode}: {len(t['token_ids'])} ids, {r['choices'][0]['finish_reason']}, prompt "
                  f"{t['prompt_seconds']:.1f} s (cached {t['cached_tokens']}), {t['decode_tokens_per_second']} tok/s, "
                  f"{t['tokens_per_window']} per window", flush=True)
    Path(out).write_text(json.dumps(results))


def compare(out, logs):
    results, bad = json.loads(Path(out).read_text()), 0
    for log in logs:
        name = Path(log).stem.removeprefix("run-")
        line = next(x for x in Path(log).read_text().splitlines() if x.startswith("generated tokens:"))
        want = [int(t) for t in line.split(":", 1)[1].split(",")]
        for mode in ("spec", "one"):
            got = results[f"{name}-{mode}"]["ids"]
            ok = got == want
            bad += not ok
            print(f"{name} {mode}: server {len(got)} ids, torch run {len(want)}: {'equal' if ok else 'DIFFER'}")
    sys.exit(1 if bad else 0)


def sampled(url, bodies):
    bad = 0
    for p in bodies:
        for seed in (1, 2):
            ids = {}
            for spec in (True, False):
                r = post(url, body_of(p, temperature=1.0, seed=seed, max_tokens=128,
                                      torch={"token_ids": True, "speculative": spec}))
                ids[spec] = r["torch"]["token_ids"]
            ok = ids[True] == ids[False]
            bad += not ok
            print(f"{Path(p).stem} seed {seed}: {len(ids[True])} ids speculative, {len(ids[False])} one-token: "
                  f"{'equal' if ok else 'DIFFER'}", flush=True)
    sys.exit(1 if bad else 0)


QUESTIONS = ["Write a Python function that checks whether a string is a palindrome, with a docstring.",
             "Explain in three short paragraphs how a refrigerator works.",
             "List ten capital cities of Europe with one fact about each.",
             "Write a haiku about the sea, then explain its imagery.",
             "What are the differences between TCP and UDP? Answer with a table.",
             "Write a story of about 150 words about a lost key."]


AGENT_TOOLS = [("read_file", "Read a file of the repository and return its text.", ("path",)),
         ("write_file", "Replace the text of a file of the repository.", ("path", "text")),
         ("list_directory", "List the files and directories under a path.", ("path",)),
         ("search", "Search the repository's files for a regular expression and return the matching lines.",
          ("pattern", "path")),
         ("run_command", "Run a shell command in the repository and return its output.", ("command",)),
         ("git_diff", "Show the uncommitted changes of a path.", ("path",)),
         ("git_log", "Show the recent commits that touched a path.", ("path",)),
         ("build", "Build a CMake target and return the compiler's messages.", ("target",)),
         ("run_tests", "Run the tests whose names match a pattern and return their results.", ("pattern",)),
         ("web_search", "Search the web and return the first results' titles and addresses.", ("query",))]
AGENT_TASKS = ["Summarize design decision 7 in three sentences.",
         "Which kernels does the document name for prefill? List them with one line each.",
         "Explain how a verify window keeps each column bitwise equal to one-token decoding.",
         "What does the memory budget reserve, and why?",
         "Describe what happens when a routed expert is not resident.",
         "How does a prompt's image become tokens?",
         "What are the non-goals, and why might each be one?",
         "Explain the session snapshot and when it is used."]


def stream(url, body):
    """A streamed request: the seconds to its first token and to its end, its tokens, its prompt and reused tokens."""
    u = urlparse(url)
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=1200)
    start = time.monotonic()
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    first, usage, torch = None, {}, {}
    while line := r.readline():
        if not line.startswith(b"data: {"):
            continue
        chunk = json.loads(line[6:])
        for choice in chunk.get("choices", []):
            delta = choice.get("delta", {})
            if first is None and (delta.get("content") or delta.get("reasoning_content")):
                first = time.monotonic() - start
        usage, torch = chunk.get("usage", usage), chunk.get("torch", torch)
    c.close()
    return {"first": first or 0.0, "seconds": time.monotonic() - start, "tokens": usage.get("completion_tokens", 0),
            "prompt": usage.get("prompt_tokens", 0), "cached": torch.get("cached_tokens", 0)}


def agent_bodies(n):
    """The agents gate's two rounds, (label, n request bodies): one system prompt and tools, a task each."""
    docs = Path(__file__).resolve().parents[2] / "docs"
    system = ("You are a coding agent working in the Torch repository: use the tools to read and change its files. "
              "Its architecture and its server guide, for reference:\n\n" + (docs / "architecture.md").read_text() +
              "\n\n" + (docs / "server.md").read_text())
    tools = [{"type": "function", "function": {"name": name, "description": text, "parameters": {
        "type": "object", "properties": {a: {"type": "string", "description": f"The {a}."} for a in args},
        "required": list(args)}}} for name, text, args in AGENT_TOOLS]
    return [(label, [{"messages": [{"role": "system", "content": system}, {"role": "user", "content": task}],
                      "tools": tools, "max_tokens": 256, "stream": True, "stream_options": {"include_usage": True}}
                     for task in tasks])
            for label, tasks in (("cold", AGENT_TASKS[:n]), ("warm", AGENT_TASKS[n:2 * n]))]


def agents_dry(tokenizer, n, out=None):
    from types import SimpleNamespace

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "server"))
    from torch_server.chat import Chat
    from torch_server.http import Handler

    engine = SimpleNamespace(context=65536, vision_tokens=0, has_draft=True)
    handler = SimpleNamespace(server=SimpleNamespace(chat=Chat(tokenizer), engine=engine, max_tokens_default=None),
                              connection=None)
    for label, bodies in agent_bodies(n):
        for i, body in enumerate(bodies):
            (job,), _, _ = Handler._prepare(handler, json.loads(json.dumps(body)))
            print(f"agents-dry {label} {i}: {len(job.ids)} prompt tokens, stable {job.stable}, "
                  f"checkpoints {job.params['checkpoints']}")
            if out:  # for batch_test block: the ids, and the stable length then the block checkpoints
                Path(out, f"{label}-{i}.tokens").write_text(",".join(map(str, job.ids)))
                Path(out, f"{label}-{i}.meta").write_text(
                    " ".join(map(str, [job.stable] + [at for at, _ in job.params["checkpoints"]])))


def agents(url, n):
    import threading

    for label, bodies in agent_bodies(n):
        results = [None] * n

        def one(i, bodies=bodies, results=results):
            results[i] = stream(url, bodies[i])

        start = time.monotonic()
        threads = [threading.Thread(target=one, args=(i,)) for i in range(n)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        wall = time.monotonic() - start
        for i, r in enumerate(results):
            print(f"agents {label} {i}: first token {r['first']:.1f} s, reused {r['cached']} of {r['prompt']} prompt "
                  f"tokens, {r['tokens']} tokens in {r['seconds']:.1f} s", flush=True)
        tokens = sum(r["tokens"] for r in results)
        print(f"agents {label}: {n} at once, {tokens} tokens in {wall:.1f} s: {tokens / wall:.1f} tok/s together",
              flush=True)


def picture():
    """A data URL of a 256 x 192 PNG with gradients and a few shapes (needs Pillow)."""
    import base64
    import io

    from PIL import Image, ImageDraw

    img = Image.new("RGB", (256, 192))
    img.putdata([(x, y, (x + y) // 2) for y in range(192) for x in range(256)])
    draw = ImageDraw.Draw(img)
    draw.ellipse((30, 30, 110, 110), fill=(250, 250, 40))
    draw.rectangle((150, 60, 230, 160), fill=(20, 40, 200))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def together(url, n, images=False):
    from concurrent.futures import ThreadPoolExecutor

    questions = [[{"type": "text", "text": q}] for q in QUESTIONS]
    if images:
        questions.append([{"type": "image_url", "image_url": {"url": picture()}},
                          {"type": "text", "text": "What shapes and colors are in the picture?"}])
    bodies = []
    for i, q in enumerate(questions):
        base = {"messages": [{"role": "user", "content": q}], "max_tokens": 200, "reasoning_effort": "none",
                "torch": {"token_ids": True}}
        bodies += [base | {"temperature": 0}, base | {"temperature": 1.0, "seed": 100 + i}]

    def ids(body):
        return post(url, body)["torch"]["token_ids"]

    alone = [ids(b) for b in bodies]
    start = time.monotonic()
    with ThreadPoolExecutor(n) as pool:
        both = list(pool.map(ids, bodies))
    seconds = time.monotonic() - start
    same = sum(a == b for a, b in zip(alone, both))
    print(f"together: {same} of {len(bodies)} requests equal one at a time; {sum(map(len, both))} tokens in "
          f"{seconds:.1f} s, {n} at a time")
    sys.exit(0 if same == len(bodies) else 1)


def openai_client(url):
    from openai import OpenAI

    client = OpenAI(base_url=url + "/v1", api_key="unused")
    messages = [{"role": "user", "content": "Name three primary colors, comma-separated."}]
    r = client.chat.completions.create(model="any", messages=messages, temperature=0, max_tokens=64,
                                       reasoning_effort="none")
    text = r.choices[0].message.content
    print(f"openai non-stream: {text!r}, finish {r.choices[0].finish_reason}, usage {r.usage.prompt_tokens}/"
          f"{r.usage.completion_tokens}, cached {r.usage.prompt_tokens_details.cached_tokens}")
    parts, usage = [], None
    stream = client.chat.completions.create(model="any", messages=messages, temperature=0, max_tokens=64,
                                            reasoning_effort="none", stream=True,
                                            stream_options={"include_usage": True})
    for chunk in stream:
        if chunk.choices:
            parts.append(chunk.choices[0].delta.content or "")
        if chunk.usage:
            usage = chunk.usage
    print(f"openai stream: {''.join(parts)!r}, usage {usage.prompt_tokens}/{usage.completion_tokens}")
    thinking = client.chat.completions.create(model="any", messages=messages, max_tokens=256, seed=7)
    m = thinking.choices[0].message
    print(f"openai thinking on: reasoning {len(getattr(m, 'reasoning_content', '') or '')} chars, content "
          f"{(m.content or '')[:60]!r}, reasoning tokens {thinking.usage.completion_tokens_details.reasoning_tokens}")
    sys.exit(0 if "".join(parts) == text else 1)


def session(url):
    m1 = [{"role": "user", "content": "Write one sentence about the sea."}]
    r1 = post(url, {"messages": m1, "temperature": 0, "max_tokens": 64, "reasoning_effort": "none"})
    m2 = m1 + [r1["choices"][0]["message"], {"role": "user", "content": "Now one about the mountains."}]
    r2 = post(url, {"messages": m2, "temperature": 0, "max_tokens": 64, "reasoning_effort": "none"})
    s1, c2 = r1["torch"]["stable_tokens"], r2["usage"]["prompt_tokens_details"]["cached_tokens"]
    print(f"session: turn 1 prompt {r1['usage']['prompt_tokens']}, stable {s1}; turn 2 prompt "
          f"{r2['usage']['prompt_tokens']}, cached {c2}, prompt {r2['torch']['prompt_seconds']:.2f} s: "
          f"{'equal' if c2 == s1 else 'DIFFER'}")
    sys.exit(0 if c2 == s1 else 1)


def disconnect(url, body_path, prompt_body_path):
    u = urlparse(url)
    for stream, wait, path in ((True, None, body_path), (False, 2.0, prompt_body_path)):
        b = json.dumps(body_of(path, temperature=0, max_tokens=256, stream=stream)).encode()
        s = socket.create_connection((u.hostname, u.port))
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                  b"Content-Length: %d\r\n\r\n%s" % (len(b), b))
        t0, got = time.time(), b""
        if stream:  # wait for a few answer chunks, then close
            while got.count(b'"content": "') < 6:
                got += s.recv(65536)
        else:  # close during the prompt
            time.sleep(wait)
        s.close()
        print(f"{'stream' if stream else 'non-stream'}: closed at {time.strftime('%H:%M:%S')}."
              f"{int(time.time() * 1000) % 1000:03d}, {time.time() - t0:.1f} s after sending; the server log says how "
              "many tokens and ms the engine ran after it saw that", flush=True)
        time.sleep(25)  # the engine finishes the chunk or window it is in


def speed(url, body_path):
    r = post(url, body_of(body_path, temperature=0, max_tokens=256, torch={"speculative": True}))
    t = r["torch"]
    print(f"server: {r['usage']['completion_tokens']} tokens, {t['decode_tokens_per_second']} tok/s, "
          f"{t['tokens_per_window']} per window, prompt {t['prompt_seconds']:.1f} s, {t['resident_experts']} of "
          f"{t['total_experts']} resident")


TOOLS = [
    {"type": "function", "function": {
        "name": "get_weather", "description": "The weather forecast for a city.",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string", "description": "City name"},
            "days": {"type": "integer", "description": "Days ahead, 1 to 7"},
            "units": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city"]}}},
    {"type": "function", "function": {
        "name": "calculator", "description": "Evaluates an arithmetic expression exactly.",
        "parameters": {"type": "object", "properties": {
            "expression": {"type": "string"}, "precision": {"type": "integer", "description": "Decimal places"}},
            "required": ["expression"]}}},
    {"type": "function", "function": {
        "name": "search_files", "description": "Finds files whose text matches a regular expression.",
        "parameters": {"type": "object", "properties": {
            "pattern": {"type": "string"}, "paths": {"type": "array", "items": {"type": "string"}},
            "case_sensitive": {"type": "boolean"}}, "required": ["pattern"]}}},
]
TOOLS_JSON = [  # with response_format (json_gate): (prompt, the tool it needs, or None)
    ("What's the weather in Paris for the next 2 days?", "get_weather"),
    ("What will the weather be in Paris over the next 3 days, in celsius?", "get_weather"),
    ("Compare the current weather in Paris and in Tokyo.", "get_weather"),
    ("Use the calculator: what is 17.5% of 2,340, to 2 decimal places?", "calculator"),
    ("Find the files under docs/ and src/ that mention 'invoice', ignoring case.", "search_files"),
    ("Classify the sentiment: 'I love this keyboard, best purchase this year.'", None),
    ("Say hello in French, nothing else.", None),
    ("What is the capital of Japan?", None),
    ("Write a haiku about autumn leaves.", None),
]
TOOL_PROMPTS = [  # (name, prompt, calls expected)
    ("single", "What will the weather be in Paris over the next 3 days, in celsius?", 1),
    ("parallel", "Compare the current weather in Paris and in Tokyo.", 2),
    ("calculator", "Use the calculator: what is 17.5% of 2,340, to 2 decimal places?", 1),
    ("array", "Find the files under docs/ and src/ that mention 'invoice', ignoring case.", 1),
    ("no call", "Say hello in French, nothing else.", 0),
]
JSON_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "array": list, "object": dict}


def schema_ok(name, args):
    s = next((t["function"]["parameters"] for t in TOOLS if t["function"]["name"] == name), None)
    if s is None or not isinstance(args, dict):
        return False
    props = s["properties"]
    return all(k in args for k in s.get("required", [])) and all(
        k in props and isinstance(v, JSON_TYPES[props[k]["type"]]) and not (props[k]["type"] in ("integer", "number")
                                                                            and isinstance(v, bool))
        and v in props[k].get("enum", [v]) for k, v in args.items())


def streamed(chunks):
    """(content, [(name, arguments)], finish_reason) from a stream's chunks."""
    content, calls, finish = "", {}, None
    for c in chunks:
        for ch in c["choices"]:
            content += ch["delta"].get("content") or ""
            for t in ch["delta"].get("tool_calls") or []:
                slot = calls.setdefault(t["index"], ["", ""])
                slot[0] += t["function"].get("name") or ""
                slot[1] += t["function"].get("arguments") or ""
            finish = ch["finish_reason"] or finish
    return content, [tuple(calls[i]) for i in sorted(calls)], finish


def tool_gate(url):
    bad, counts = 0, {"requests": 0, "calls": 0, "schema ok": 0, "as content": 0, "in reasoning": 0}
    for thinking, seeds, limit in ((False, (1, 2), 1024), (True, (1,), 6144)):
        for seed in seeds:
            for name, prompt, want in TOOL_PROMPTS:
                messages = [{"role": "user", "content": prompt}]
                body = {"messages": messages, "tools": TOOLS, "seed": seed, "max_tokens": limit,
                        "chat_template_kwargs": {"enable_thinking": thinking}}
                r = post(url, body)
                c, t = r["choices"][0], r["torch"]
                m, calls = c["message"], c["message"].get("tool_calls") or []
                args = [json.loads(x["function"]["arguments"]) for x in calls]
                ok = [schema_ok(x["function"]["name"], a) for x, a in zip(calls, args)]
                raw = "<tool_call>" in (m.get("content") or "")
                counts["requests"] += 1
                counts["calls"] += len(calls)
                counts["schema ok"] += sum(ok)
                counts["as content"] += raw
                counts["in reasoning"] += "<tool_call>" in (m.get("reasoning_content") or "")
                bad += raw or not all(ok)
                print(f"thinking {'on ' if thinking else 'off'} seed {seed} {name:10}: {c['finish_reason']:10} "
                      f"{len(calls)} calls (want {want}) {[(x['function']['name'], a) for x, a in zip(calls, args)]} "
                      f"schema {sum(ok)}/{len(ok)}, {r['usage']['completion_tokens']} tokens "
                      f"({r['usage']['completion_tokens_details']['reasoning_tokens']} reasoning), "
                      f"prompt {r['usage']['prompt_tokens']} cached {t['cached_tokens']}, "
                      f"{t['prompt_seconds'] + t['decode_seconds']:.1f} s"
                      + (f"\n    content: {m.get('content')!r}" if raw or not calls else ""), flush=True)
                if seed == 1 and name == "parallel":
                    if not thinking:  # the same seeded request streamed: the same calls
                        s_content, s_calls, s_finish = streamed(post(url, body | {"stream": True}))
                        same = (s_content, s_calls, s_finish) == (m.get("content") or "", [
                            (x["function"]["name"], x["function"]["arguments"]) for x in calls], c["finish_reason"])
                        bad += not same
                        print(f"    streamed: {'equal' if same else 'DIFFER'} ({s_finish}, {len(s_calls)} calls)")
                    if calls:  # the follow-up turn with results keeps turn 1's stable prefix
                        follow = messages + [m] + [{"role": "tool", "tool_call_id": x["id"], "content": json.dumps(
                            {"city": a.get("city"), "temperature_c": 14 + 9 * i, "sky": ["cloudy", "clear"][i % 2]})}
                            for i, (x, a) in enumerate(zip(calls, args))]
                        if not thinking:  # the stream above was the last request: send turn 1 again first
                            post(url, body)
                        r2 = post(url, body | {"messages": follow})
                        cached = r2["usage"]["prompt_tokens_details"]["cached_tokens"]
                        bad += cached != t["stable_tokens"]
                        print(f"    follow-up: {r2['choices'][0]['finish_reason']}, cached {cached} of "
                              f"{r2['usage']['prompt_tokens']} (turn 1 stable {t['stable_tokens']}), prompt "
                              f"{r2['torch']['prompt_seconds']:.2f} s: {(r2['choices'][0]['message'].get('content') or '')[:120]!r}",
                              flush=True)
    print(json.dumps(counts))
    sys.exit(1 if bad else 0)


def json_gate(url, thinking, schemas=True):
    import datetime
    import uuid
    from typing import Literal, Optional, Union

    from openai import OpenAI
    from openai.lib._parsing._completions import type_to_response_format_param
    from pydantic import BaseModel, Field

    class Person(BaseModel):
        name: str
        age: int = Field(ge=0)
        tags: list[str]

    class Address(BaseModel):
        street: str
        city: str
        postcode: str

    class Item(BaseModel):
        sku: str
        quantity: int
        price_eur: float

    class Order(BaseModel):
        customer: str
        ship_to: Address
        items: list[Item]
        total_eur: float

    class Sentiment(BaseModel):
        label: Literal["positive", "negative", "neutral"]
        confidence: float = Field(ge=0, le=1)

    class Reply(BaseModel):  # the answer with tools, when it is not a call
        answer: str

    class Book(BaseModel):
        title: str
        subtitle: Optional[str]
        year: int
        isbn: Optional[str]

    class Quote(BaseModel):
        text: str
        author: str

    class Translation(BaseModel):
        french: str
        japanese: str
        hindi: str
        emoji: str

    class Stats(BaseModel):
        celsius: list[float]
        mean: float
        count: int

    class Settings(BaseModel):
        dark_mode: bool
        font_size: Union[int, str]
        plugins: list[str]

    class Tree(BaseModel):
        name: str
        children: list["Tree"]

    class Code(BaseModel):
        code: str = Field(pattern=r"^[A-Z]{3}-[0-9]{4}$")
        note: str = Field(min_length=3, max_length=40)
        score: float = Field(ge=0, le=1)
        count: int = Field(gt=0, lt=100)

    class Meeting(BaseModel):
        start: datetime.datetime
        id: uuid.UUID
        day: datetime.date

    class Counts(BaseModel):
        words: dict[str, int]

    cases = [
        (Person, "Give me a record for the mathematician Ada Lovelace: name, the age she died at, three tags."),
        (Order, "Make up an order of three office supplies shipped to an address in Lyon, with prices and total."),
        (Sentiment, "Classify the sentiment: 'The battery died after an hour and support never answered.'"),
        (Book, "Describe the novel Dune by Frank Herbert: title, subtitle if any, year, ISBN if you know it."),
        (Quote, 'Quote someone saying "hello" in double quotes, mention the path C:\\Users\\ada\\notes.txt, and '
                "put a line break in the text."),
        (Translation, "Translate 'Good morning, friends!' into French, Japanese and Hindi, with one fitting emoji."),
        (Stats, "Give five temperatures in Celsius, some below zero, with decimals; their mean and count."),
        (Settings, "Settings for a code editor: dark mode on, font size 14, and two plugins."),
        (Tree, "The folder tree of a small Python project with src and tests folders, at most three levels."),
        (Code, "Invent a product code (three capitals, a dash, four digits), a short note, a score and a count."),
        (Meeting, "A meeting on 14 March 2027 at 15:30 UTC with a new UUID, and its day."),
        (Counts, "Count each word of: the cat and the hat and the bat"),
        (None, "Three fruits and their colors, as a JSON object."),
    ]
    client = OpenAI(base_url=url + "/v1", api_key="unused")
    extra = {"reasoning_effort": "low"} if thinking else {"chat_template_kwargs": {"enable_thinking": False}}
    limit = 6144 if thinking else 1024
    bad, speeds = 0, []
    checked = (Person, Order, Quote, Translation, Tree)  # also streamed, and (thinking off) through parse()
    for model, prompt in cases if schemas else ():
        if thinking and model not in checked + (None,):  # the reasoning is the slow part: six schemas
            continue
        name = model.__name__ if model else "json_object"
        messages = [{"role": "user", "content": prompt}]
        fmt = type_to_response_format_param(model) if model else {"type": "json_object"}
        results = []
        for seed in (None, 1):  # greedy, then seeded
            body = {"messages": messages, "response_format": fmt, "max_tokens": limit} | extra
            body |= {"temperature": 0} if seed is None else {"seed": seed}
            r = post(url, body)
            c, t = r["choices"][0], r["torch"]
            text = c["message"]["content"]
            try:
                value = model.model_validate_json(text) if model else json.loads(text)
                ok = model is not None or isinstance(value, dict)
            except ValueError as e:
                ok, value = False, e
            if seed is not None and not thinking and model in checked:
                try:  # the client checks the answer against the model (and raises at finish_reason length)
                    parsed = model and client.chat.completions.parse(
                        model="any", messages=messages, response_format=model, max_tokens=limit, seed=seed,
                        extra_body=extra).choices[0].message
                    ok &= not model or parsed.content == text and parsed.parsed is not None
                except Exception as e:  # noqa: BLE001 - reported as a bad answer
                    ok, value = False, e
            if seed is not None and model in (checked if not thinking else (Person,)):
                s_content, _, s_finish = streamed(post(url, body | {"stream": True}))
                ok &= (s_content, s_finish) == (text, c["finish_reason"])
            ok &= c["finish_reason"] == "stop"
            bad += not ok
            speeds.append((r["usage"]["completion_tokens"], t["decode_seconds"]))
            results.append(f"{'greedy' if seed is None else 'seeded'} {'ok' if ok else 'BAD'} {c['finish_reason']} "
                           f"{r['usage']['completion_tokens']} tokens {t['decode_tokens_per_second']} tok/s")
            if not ok or seed is None:
                print(f"{name:11} {results[-1]}: {text[:150]!r}" + ("" if ok else f" ({value})"), flush=True)
    # With tools, greedy and seeded: a prompt that needs a tool gets its call, one that does not the JSON. Thinking off
    # (on: when an answer is not of its prompt's kind) the same request without response_format shows the model's own
    # answer, with any text before its calls; thinking off, the JSON request has exactly its calls, or none. The JSON,
    # also when it was generated again after text held back, is token for token the one tool_choice none gives (the
    # same prompt, no text held back); held: the tokens drawn and not returned (the stats count them).
    fmt, answers = type_to_response_format_param(Reply), 0
    for prompt, call in TOOLS_JSON:
        for knobs in ({"temperature": 0}, {"seed": 1}):
            body = {"messages": [{"role": "user", "content": prompt}], "tools": TOOLS, "max_tokens": limit}
            body |= knobs | extra
            r = post(url, body | {"response_format": fmt, "torch": {"token_ids": True}})
            c = r["choices"][0]
            calls = [(t["function"]["name"], t["function"]["arguments"]) for t in c["message"].get("tool_calls") or []]
            try:
                ok = bool(calls) and calls[0][0] == call if call else not calls and c["finish_reason"] == "stop" and \
                    bool(Reply.model_validate_json(c["message"]["content"]))
            except ValueError:
                ok = False
            own = ""
            if ok and not calls:
                n = post(url, body | {"response_format": fmt, "tool_choice": "none", "torch": {"token_ids": True}})
                ok = n["torch"]["token_ids"] == r["torch"]["token_ids"]
                drawn = [round(x["torch"]["decode_tokens_per_second"] * x["torch"]["decode_seconds"]) for x in (r, n)]
                own = (f" | held {drawn[0] - drawn[1]}, " + ("the same as tool_choice none" if ok else
                       f"NOT the same as tool_choice none: {(n['choices'][0]['message']['content'] or '')[:60]!r}"))
            if not thinking or not ok:
                r = post(url, body | {"torch": {"token_ids": True}})
                p = r["choices"][0]
                its = [(t["function"]["name"], t["function"]["arguments"])
                       for t in p["message"].get("tool_calls") or []]
                ok &= thinking or its == calls
                own += (f" | without response_format: {p['finish_reason']} {its} first ids "
                        f"{r['torch']['token_ids'][:3]} {(p['message']['content'] or '')[:80]!r}")
            bad += not ok
            answers += 1
            print(f"tools+json  {'ok' if ok else 'BAD'} {'call' if call else 'no call':7} {knobs} {c['finish_reason']} "
                  f"{calls or repr((c['message']['content'] or '')[:60])}{own}: {prompt[:50]!r}", flush=True)
    tokens, seconds = sum(n for n, _ in speeds), sum(s for _, s in speeds)
    print(f"json gate, thinking {'on' if thinking else 'off'}: {len(speeds) + answers} answers, {bad} bad; "
          f"{tokens} tokens in {seconds:.1f} s of decoding")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "compare":
        compare(a[1], a[2:])
    elif a[1] == "race":
        race(a[0], a[2], a[3:])
    else:
        {"sampled": lambda: sampled(a[0], a[2:]), "openai": lambda: openai_client(a[0]),
         "session": lambda: session(a[0]), "disconnect": lambda: disconnect(a[0], a[2], a[3]),
         "speed": lambda: speed(a[0], a[2]), "tools": lambda: tool_gate(a[0]),
         "json": lambda: json_gate(a[0], a[2:] == ["on"]),
         "json-tools": lambda: json_gate(a[0], a[2:] == ["on"], schemas=False),
         "together": lambda: together(a[0], int(a[2]), a[3:] == ["images"]),
         "agents": lambda: agents(a[0], int(a[2])), "agents-dry": lambda: agents_dry(a[0], int(a[2]), a[3] if len(a) > 3 else None)}[a[1]]()

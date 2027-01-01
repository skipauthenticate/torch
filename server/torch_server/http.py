"""The HTTP side: POST /v1/chat/completions and /v1/completions (streamed or not), GET /v1/models, GET /health.

Standard library only. HTTP threads parse and check requests; worker threads, one per engine slot, run them from one
short queue (429 when it is full), each request in a slot of its own. A worker polls its client's socket between
windows and prefill chunks (the C API's progress callback) and cancels when the client has gone, also for requests that
do not stream.
"""
import copy
import hmac
import ipaddress
import json
import logging
import queue
import re
import secrets
import select
import socket
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import engine as E
from .chat import END_THINK, NAME, ChatError, TextOutput

log = logging.getLogger("torch_server")

UNSUPPORTED = {
    "functions": "The legacy functions field is not supported; send tools.",
    "function_call": "The legacy function_call field is not supported; send tool_choice.",
    "audio": "Audio output is not supported by this server.",
    "prediction": "Predicted outputs are not supported by this server.",
}
# A request's reasoning effort in the chat template's names, closest first: the first one the template takes is used
# (Qwen3.8-Flash-Next's take low, medium and xhigh, and high as xhigh; Qwen4-35B-A3B's low, high and xhigh).
EFFORT = {"minimal": ("low",), "low": ("low",), "medium": ("medium", "high", "xhigh"), "high": ("high", "xhigh"),
          "xhigh": ("xhigh",)}


class RequestError(Exception):
    def __init__(self, status, message, param=None, code=None, kind="invalid_request_error"):
        super().__init__(message)
        self.status, self.message, self.param, self.code, self.kind = status, message, param, code, kind

    def body(self):
        return {"error": {"message": self.message, "type": self.kind, "param": self.param, "code": self.code}}


def _number(body, key, low, high, default, integer=False, low_open=False):
    v = body.get(key)
    if v is None:
        return default
    if isinstance(v, bool) or not isinstance(v, int if integer else (int, float)):
        raise RequestError(400, f"{key} must be a {'whole ' if integer else ''}number.", key)
    if v < low or v > high or (low_open and v == low):
        raise RequestError(400, f"{key} must be {'above' if low_open else 'at least'} {low} and at most {high}.", key)
    return v


def _logit_bias(bias, vocab):
    """logit_bias: {"token id": value from -100 to 100} as (id, value) pairs, the zeros left out; [] when absent."""
    if bias is None:
        return []
    message = (f"logit_bias must be an object of up to 1,024 token ids below {vocab:,} (as strings) and values from "
               "-100 to 100.")
    if not isinstance(bias, dict) or len(bias) > 1024:
        raise RequestError(400, message, "logit_bias")
    out = []
    for k, v in bias.items():
        if (not k.isascii() or not k.isdigit() or str(int(k)) != k or int(k) >= vocab or isinstance(v, bool)
                or not isinstance(v, (int, float)) or not -100 <= v <= 100):
            raise RequestError(400, message, "logit_bias")
        if v:
            out.append((int(k), float(v)))
    return sorted(out)


def _logprob(chat, token, logprob, top):
    """An entry of choices[].logprobs.content: a token's text, its log-probability and UTF-8 bytes (a special token's
    text is its name), and the most likely tokens' the same way. -9999 stands for -infinity, as JSON has none."""
    def one(t, lp):
        b = (chat.bytes[t] if 0 <= t < len(chat.bytes) else b"") or (chat.tokenizer.id_to_token(t) or "").encode()
        return {"token": b.decode("utf-8", "replace"), "logprob": lp if lp > -9999.0 else -9999.0, "bytes": list(b)}

    return one(token, logprob) | {"top_logprobs": [one(t, lp) for t, lp in top]}


MAX_IMAGES = 64  # a prompt's images (the engine's limit for a sequence)


def _text(content, role, param, images=None, vision_tokens=0):
    """A message's content as the template takes it: a string, or a list of text parts and, in a user message when
    the server has a vision encoder, image_url parts with a data URL; each picture is decoded and resized here
    (images.py), appended to `images` as (rgb, width, height), and becomes an empty image_url part for the template.
    Audio is refused."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for part in content:
            kind = part.get("type") if isinstance(part, dict) else None
            if kind == "text" and isinstance(part.get("text"), str):
                out.append({"type": "text", "text": part["text"]})
            elif kind == "image_url" and role == "user" and vision_tokens:
                from .images import ImageError, from_url  # Pillow only when an image comes

                url = part.get("image_url")
                url = url.get("url") if isinstance(url, dict) else url
                if len(images) == MAX_IMAGES:
                    raise RequestError(400, f"A conversation may hold at most {MAX_IMAGES} images.", param)
                try:
                    images.append(from_url(url, vision_tokens))
                except ImageError as e:
                    raise RequestError(400, str(e), param) from None
                out.append({"type": "image_url", "image_url": {}})  # the key and the type: templates test either
            elif kind == "image_url":
                raise RequestError(400, "Images go in user messages, and this server takes them only when it is "
                                        "started with a vision encoder (--vision)." if vision_tokens else
                                   "This server was started without a vision encoder (--vision): it takes text "
                                   "only.", param)
            else:
                raise RequestError(400, f"Only text and image content is supported; {role} content has a part that "
                                        "is neither.", param)
        return out
    raise RequestError(400, "A message's content must be a string or a list of text and image parts.", param)


def _name(x):
    return isinstance(x, str) and re.fullmatch(NAME, x) is not None


def _tools(body):
    """(name -> parameters schema, the tools as sent) for a request with function tools, else (None, None)."""
    tools = body.get("tools")
    if tools is None or tools == []:
        return None, None
    if not isinstance(tools, list):
        raise RequestError(400, "tools must be a list of function tools.", "tools")
    schemas = {}
    for i, t in enumerate(tools):
        if not isinstance(t, dict) or t.get("type") != "function":
            kind = t.get("type") if isinstance(t, dict) else None
            raise RequestError(400, f"Only function tools are supported{f', not {kind}' if kind else ''}.",
                               f"tools[{i}]")
        f = t.get("function")
        if not isinstance(f, dict) or not _name(f.get("name")):
            raise RequestError(400, "Each tool needs a function name of 1 to 256 characters without whitespace, <, > "
                                    "or =.", f"tools[{i}]")
        if f["name"] in schemas:
            raise RequestError(400, f"Two tools are named {f['name']}; give each tool its own name.", f"tools[{i}]")
        if f.get("parameters") is not None and not isinstance(f["parameters"], dict):
            raise RequestError(400, "A tool's parameters must be a JSON schema object.", f"tools[{i}]")
        schemas[f["name"]] = f.get("parameters") or {}
    return schemas, tools


def _response_format(fmt):
    """(JSON schema, strict) when response_format asks for JSON (json_object: any object), else None."""
    kind = fmt.get("type") if isinstance(fmt, dict) else None
    if fmt is None or kind == "text":
        return None
    if kind == "json_object":
        return {"type": "object"}, True
    spec = fmt.get("json_schema") if kind == "json_schema" else None
    if isinstance(spec, dict) and isinstance(spec.get("schema"), dict):
        return spec["schema"], spec.get("strict") is True
    raise RequestError(400, "response_format must be text, json_object, or json_schema with json_schema.schema a JSON "
                            "schema object.", "response_format")


def _history_calls(calls, param):
    """An assistant message's tool_calls as the template takes them: arguments as a mapping (sent as a JSON string,
    an object, or nothing), and the call's id when it has one (a template may find a result's function by it)."""
    if not isinstance(calls, list):
        raise RequestError(400, "tool_calls must be a list.", param)
    out = []
    for j, c in enumerate(calls):
        f = c.get("function") if isinstance(c, dict) else None
        if not isinstance(f, dict) or not _name(f.get("name")):
            raise RequestError(400, "Each tool call needs a function name of 1 to 256 characters without whitespace, "
                                    "<, > or =.", f"{param}[{j}]")
        args = f.get("arguments")
        if args is None or isinstance(args, str) and not args.strip():
            args = {}
        elif isinstance(args, str):
            try:
                args = json.loads(args)
            except (ValueError, RecursionError):
                args = None
        if not isinstance(args, dict) or not all(_name(k) for k in args):
            raise RequestError(400, "A tool call's function.arguments must be a JSON object (or its JSON text) whose "
                                    "keys have no whitespace, <, > or =.", f"{param}[{j}]")
        out.append({"type": "function", "function": {"name": f["name"], "arguments": args}} |
                   ({"id": c["id"]} if isinstance(c.get("id"), str) else {}))
    return out


class Job:
    """One request between its HTTP thread and the engine thread."""

    def __init__(self, conn, ids, stable, params, output, constraint=None):
        self.conn, self.ids, self.stable, self.params, self.output = conn, ids, stable, params, output
        self.constraint = constraint  # grammar.Constraint: a JSON answer
        self.events = queue.Queue()  # (job, event): one queue for a request's choices
        self.indices = [0]  # the choices this job answers: several when they are all the same (greedy n > 1)
        self.text, self.echo = False, None  # /v1/completions; its prompt's text, when the answer repeats it
        self.gone = False  # the client closed its connection (seen by a write or a poll)
        self.gone_at = None  # (time, tokens the engine had generated) when that was seen
        self.stopped = False  # another choice of the request failed or was cancelled: this one stops too
        self.generated = 0
        self.top = None  # logprobs: the top_logprobs each entry carries (None: no logprobs)
        self.raw = []  # the engine's entries of the tokens it gives on_tokens next
        self.logprobs, self.sent = [], 0  # the answer's entries (choices[].logprobs.content); those sent in deltas

    def put(self, *event):
        self.events.put((self, event))

    def choice(self, index, params, output, constraint):
        """Another choice of the same request (n > 1): the same prompt and queue, its own run."""
        c = copy.copy(self)
        c.indices, c.params, c.output, c.constraint = [index], params, output, constraint
        c.gone, c.gone_at, c.stopped, c.generated, c.raw, c.logprobs, c.sent = False, None, False, 0, [], [], 0
        return c

    def mark_gone(self):
        if not self.gone:
            self.gone, self.gone_at = True, (time.monotonic(), self.generated)

    def client_gone(self):
        """Readable with nothing to read means the peer closed; data waiting (a pipelined request) does not."""
        if self.gone:
            return True
        try:
            readable, _, _ = select.select([self.conn], [], [], 0)
            if readable and not self.conn.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT):
                self.mark_gone()
        except (BlockingIOError, InterruptedError):
            pass
        except OSError:
            self.mark_gone()
        return self.gone


class Metrics:
    """GET /metrics (--metrics): counters and gauges in Prometheus' text format. Numbers only: never a request's
    content, prompt or token ids."""

    COUNTERS = (("prompt_tokens", "Prompt tokens of the engine's runs, restored ones included"),
                ("cached_tokens", "Prompt tokens restored from a saved prefix or the slot's last prompt"),
                ("generated_tokens", "Tokens the engine generated"),
                ("prefill_seconds", "Seconds the engine spent on prompts"),
                ("decode_seconds", "Seconds the engine spent generating"))

    def __init__(self):
        self.lock = threading.Lock()
        self.requests = {}  # (endpoint, HTTP status) -> answered requests
        self.runs = {}  # status -> engine runs (a request's choices and calls each)
        self.totals = dict.fromkeys([name for name, _ in self.COUNTERS], 0)
        self.busy = 0

    def request(self, endpoint, status):
        with self.lock:
            self.requests[endpoint, status] = self.requests.get((endpoint, status), 0) + 1

    def run(self, status, stats):
        with self.lock:
            self.runs[status] = self.runs.get(status, 0) + 1
            if stats is not None:
                t = self.totals
                t["prompt_tokens"] += stats.prompt_tokens
                t["cached_tokens"] += stats.cached_tokens
                t["generated_tokens"] += stats.generated_tokens
                t["prefill_seconds"] += stats.prompt_seconds
                t["decode_seconds"] += stats.decode_seconds

    def slot(self, change):
        with self.lock:
            self.busy += change

    def text(self, slots, queued):
        with self.lock:
            lines = ["# HELP torch_requests_total Requests answered, by endpoint and HTTP status (0: the client left "
                     "before an answer).", "# TYPE torch_requests_total counter"]
            lines += [f'torch_requests_total{{endpoint="{e}",code="{c}"}} {n}'
                      for (e, c), n in sorted(self.requests.items())]
            lines += ["# HELP torch_engine_runs_total Engine runs (each choice of a request), by how they ended.",
                      "# TYPE torch_engine_runs_total counter"]
            lines += [f'torch_engine_runs_total{{status="{k}"}} {n}' for k, n in sorted(self.runs.items())]
            for name, about in self.COUNTERS:
                lines += [f"# HELP torch_{name}_total {about}.", f"# TYPE torch_{name}_total counter",
                          f"torch_{name}_total {self.totals[name]}"]
            gauges = (("slots", "Engine slots", slots), ("slots_busy", "Slots running a request", self.busy),
                      ("queue_length", "Requests waiting for a slot", queued))
            for name, about, value in gauges:
                lines += [f"# HELP torch_{name} {about}.", f"# TYPE torch_{name} gauge", f"torch_{name} {value}"]
        return "\n".join(lines) + "\n"


RUN_STATUS = {E.OK: "ok", E.CANCELLED: "cancelled"}  # Metrics.run: anything else is an error


class Worker(threading.Thread):
    """A thread that calls the engine: one request at a time from the server's queue."""

    def __init__(self, engine, jobs, index, chat, metrics=None):
        super().__init__(name=f"engine-{index}", daemon=True)
        self.engine, self.jobs, self.chat, self.metrics = engine, jobs, chat, metrics

    def run(self):
        while True:
            job = self.jobs.get()
            if job is None:
                return
            if job.stopped or job.client_gone():
                job.put("done", E.CANCELLED, None, None)
                continue
            job.put("started")
            if self.metrics:
                self.metrics.slot(1)

            def on_tokens(tokens, job=job):
                job.generated += len(tokens)
                raw, job.raw = job.raw[: len(tokens)], job.raw[len(tokens) :]
                for k, t in enumerate(tokens):
                    counted = job.output.tokens
                    delta = job.output.feed(t)
                    if k < len(raw) and raw[k][0] == t and job.output.tokens > counted:  # one entry a completion token
                        job.logprobs.append(_logprob(self.chat, *raw[k]))
                    if delta["reasoning"] or delta["content"]:
                        job.put("delta", delta, job.logprobs[job.sent :])
                        job.sent = len(job.logprobs)
                job.put("tokens", list(tokens))
                return job.output.stopped or job.gone or job.stopped

            def on_progress(fed, total, job=job):
                if job.stopped or job.client_gone():
                    return True
                if fed < total:
                    job.put("prefill", fed, total)
                return False

            try:
                status, stats, raised = self.generate(job, on_tokens, on_progress)
                message = self.engine.error() if status not in (E.OK, E.CANCELLED) else None
                if raised is not None:
                    log.error("callback failed: %r", raised)
                    status, message = E.ERROR, "The server failed while sending the answer."
            except Exception as e:  # noqa: BLE001 - the worker must survive any one request
                log.exception("generate failed")
                status, stats, message = E.ERROR, None, str(e)
            if job.gone_at is not None:  # how fast a closed connection stopped the engine
                log.info("client gone: the engine stopped %d tokens and %.0f ms after it was seen",
                         job.generated - job.gone_at[1], 1000 * (time.monotonic() - job.gone_at[0]))
            if self.metrics:
                self.metrics.slot(-1)
                self.metrics.run(RUN_STATUS.get(status, "error"), stats)
            job.put("done", status, stats, message)

    def generate(self, job, on_tokens, on_progress):
        """The engine's generate(); a forced call's start (job.force) is written as if the model had: after the prompt,
        or with thinking on after its </think>, in a second call that continues the first in place (the reasoning is
        not read in again; the same tokens as reading it). The end of a reasoning that reaches its limit (job.limit)
        is written the same way, and the rest of that window dropped (when the slot has read some of it, the engine
        reads the reasoning in again); one that ends before it, with no start to write, stays one call. A JSON answer
        (job.constraint) is the last call's, one token at a time from the tokens its grammar allows; the tokens it
        holds back (with tools, before a call) are not shown. With logprobs, the tokens the server writes are shown
        once the engine has read them, with the model's log-probabilities of them."""
        last, answer, allowed = job.params, on_tokens, None
        if job.constraint:
            last, allowed = job.params | {"speculative": False, "long_copy": False}, job.constraint.allowed

            def answer(tokens):
                shown = []
                for t in tokens:
                    if not job.constraint.consume(t):
                        raise RuntimeError(f"the engine drew token {t}, which the answer's grammar does not allow")
                    if not job.constraint.held:
                        shown.append(t)
                return on_tokens(shown) if shown else job.gone
        if job.force is None and job.limit is None:
            return self.reply(job, job.ids, last, answer, on_progress, allowed)
        force = job.force or []
        left = job.params["max_tokens"] - len(force)
        if not job.thinking:
            if left < 1:
                return self.call(job, job.ids, job.params, on_tokens, on_progress)
            return self.call(job, job.ids + force, job.params | {"max_tokens": left}, on_tokens, on_progress,
                             written=(on_tokens, force))
        thought, cut = [], False

        def reasoning(tokens):
            nonlocal cut
            if job.limit is not None and job.output.reasoning:
                room = max(0, job.limit - job.output.reasoning_tokens)
                # the token after the limit shows whether the model ends its reasoning there itself
                if len(tokens) > room and not {END_THINK, *job.params["stop_ids"]} & set(tokens[: room + 1]):
                    tokens, cut = tokens[:room], True
            thought.extend(tokens)
            return on_tokens(tokens) or cut

        first = job.params if job.force is None else job.params | {"stop_ids": job.params["stop_ids"] + [END_THINK]}
        status, stats, raised = self.call(job, job.ids, first, reasoning, on_progress)
        ended = job.force is not None and thought[-1:] == [END_THINK]
        if status != E.OK or raised or job.gone or not (cut or ended):
            return status, stats, raised  # failed, cancelled, the reasoning never ended, or no start to write
        if cut:
            force, left = job.end + force, left - len(job.end)
            stats.generated_tokens = len(thought)  # without the rest of the cut window
        left -= len(thought)
        if left < 1:
            stats.finish = E.FINISH_LENGTH  # the reasoning took max_tokens: no room for the call or the answer
            return status, stats, raised
        status, after, raised = self.reply(job, job.ids + thought + force,
                                           last | {"max_tokens": left, "continues": True}, answer, on_progress, allowed,
                                           (on_tokens, force))
        return status, _joined(stats, after, len(force)), raised

    def reply(self, job, ids, params, on_tokens, on_progress, allowed, written=None):
        """The answer's engine call. A JSON answer whose start was neither a call nor the JSON (Constraint.again) is
        generated again from its beginning, as the JSON; that call reads its prompt in again (the slot read past it)."""
        status, stats, raised = self.call(job, ids, params, on_tokens, on_progress, allowed, written)
        if status != E.OK or raised or job.gone or not (job.constraint and job.constraint.again()):
            return status, stats, raised
        status, after, raised = self.call(job, ids, params | {"continues": False}, on_tokens, on_progress, allowed)
        return status, _joined(stats, after), raised

    def call(self, job, ids, params, on_tokens, on_progress, allowed=None, written=None):
        """One engine call. written: (on_tokens, tokens) the server wrote at the end of ids, shown before the call, or
        with logprobs once the engine has read them (their entries come first)."""
        if job.top is None:
            if written:
                written[0](written[1])
            return self.engine.generate(ids, job.stable, params, on_tokens, on_progress, allowed)
        at = len(ids) - len(written[1]) if written else 0

        def on_logprobs(index, entries):
            job.raw = entries
            if written and index == at:
                written[0](written[1])

        return self.engine.generate(ids, job.stable, params | {"logprobs_from": at}, on_tokens, on_progress, allowed,
                                    on_logprobs)


def _joined(first, after, written=0):
    """One request's stats from two engine calls: the first call's prompt; reading tokens in again counts as decode
    time. written: tokens the server wrote between the calls."""
    windows = sum(s.generated_tokens / s.tokens_per_window for s in (first, after) if s.tokens_per_window > 0)
    generated = first.generated_tokens + after.generated_tokens
    after.tokens_per_window = generated / windows if windows else 0
    after.generated_tokens = generated + written
    after.decode_seconds += first.decode_seconds + after.prompt_seconds
    for k in ("prompt_tokens", "cached_tokens", "prompt_seconds", "restored_tier", "restore_seconds"):
        setattr(after, k, getattr(first, k))
    return after


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, chat, engine, model_name, api_key=None, queue_depth=4, max_tokens_default=None,
                 max_body=16 << 20, slots=1, metrics=False, allowed_hosts=()):
        super().__init__(address, Handler)
        self.chat, self.engine, self.model_name, self.api_key = chat, engine, model_name, api_key
        self.max_tokens_default, self.max_body = max_tokens_default, max_body
        self.created = int(time.time())
        host = address[0]
        self.loopback = host in ("localhost",) or ipaddress.ip_address(host).is_loopback
        self.hosts = {"localhost", "127.0.0.1", "[::1]", host if ":" not in host else f"[{host}]", *allowed_hosts}
        self.jobs = queue.Queue(maxsize=queue_depth)
        self.submitting = threading.Lock()
        self.metrics = Metrics() if metrics else None  # off: no /metrics, and nothing counted
        self.workers = [Worker(engine, self.jobs, i, chat, self.metrics) for i in range(slots)]
        for w in self.workers:
            w.start()

    def submit(self, jobs):
        """Queues a request's jobs (its choices) together, or none of them."""
        with self.submitting:
            if 0 < self.jobs.maxsize < self.jobs.qsize() + len(jobs):  # --queue 0 or less: no limit
                raise RequestError(429, "The server is busy with other requests; try again shortly.", code="busy",
                                   kind="rate_limit_error")
            for job in jobs:
                self.jobs.put_nowait(job)

    def server_close(self):
        for _ in self.workers:
            self.jobs.put(None)
        super().server_close()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 60  # seconds a client may take to send its request
    server_version = "torch_server"

    def log_message(self, fmt, *args):  # no prompt text in logs: method, path and status only
        log.info("%s %s", self.address_string(), fmt % args)

    def send_response(self, code, message=None):
        self.status = code  # the request's status, for Metrics
        super().send_response(code, message)

    # ---- plumbing

    def _json(self, status, body, extra=()):
        data = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        for k, v in extra:
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def _error(self, e):
        self._json(e.status, e.body(), [("Retry-After", "1")] if e.status == 429 else [])

    def _check(self, post):
        """Host (DNS rebinding), the API key and, for POST, the content type: before reading a body."""
        s = self.server
        if s.loopback and "*" not in s.hosts:
            host = (self.headers.get("Host") or "").strip().lower()
            name = host[: host.find("]") + 1] if host.startswith("[") else host.rsplit(":", 1)[0]
            if name not in s.hosts:
                raise RequestError(403, "The Host header names another server; use localhost or 127.0.0.1.",
                                   code="host_not_allowed", kind="permission_error")
        if s.api_key is not None:
            given = self.headers.get("Authorization") or ""
            if not hmac.compare_digest(given.encode(), f"Bearer {s.api_key}".encode()):
                raise RequestError(401, "Pass the server's API key as 'Authorization: Bearer KEY'.",
                                   code="invalid_api_key", kind="authentication_error")
        if post:
            kind = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if kind != "application/json":
                raise RequestError(415, "Send the request body as JSON with 'Content-Type: application/json'.")

    def do_GET(self):  # noqa: N802 - the http.server name
        try:
            self._check(False)
            if self.path in ("/health", "/v1/health"):
                return self._json(200, {"status": "ok", "queued": self.server.jobs.qsize()})
            if self.path == "/metrics" and self.server.metrics:
                data = self.server.metrics.text(len(self.server.workers), self.server.jobs.qsize()).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                return self.wfile.write(data)
            if self.path == "/v1/models":
                return self._json(200, {"object": "list", "data": [
                    {"id": self.server.model_name, "object": "model", "created": self.server.created,
                     "owned_by": "torch", "context_length": self.server.engine.context}]})
            raise RequestError(404, f"There is no GET {self.path}; the server has /v1/models and /health.")
        except RequestError as e:
            self._error(e)

    def do_POST(self):  # noqa: N802
        self.status = 0
        try:
            self._post()
        finally:
            if self.server.metrics:
                endpoint = {"/v1/chat/completions": "chat", "/v1/completions": "completions"}.get(self.path, "other")
                self.server.metrics.request(endpoint, self.status)

    def _post(self):
        try:
            self._check(True)
            if self.path not in ("/v1/chat/completions", "/v1/completions"):
                raise RequestError(404, f"There is no POST {self.path}; the server has /v1/chat/completions and "
                                        "/v1/completions.")
            length = self.headers.get("Content-Length")
            if length is None or not length.isdigit():
                raise RequestError(411, "Send a Content-Length header with the request body.")
            if int(length) > self.server.max_body:
                raise RequestError(413, f"The request body is over {self.server.max_body >> 20} MiB.")
            try:
                body = json.loads(self.rfile.read(int(length)))
            except (ValueError, UnicodeDecodeError, RecursionError):
                raise RequestError(400, "The request body is not valid JSON.") from None
            except TimeoutError:
                self.close_connection = True
                return
            if not isinstance(body, dict):
                raise RequestError(400, "The request body must be a JSON object.")
            prepare = self._prepare if self.path == "/v1/chat/completions" else self._prepare_text
            jobs, stream, usage = prepare(body)
            self.server.submit(jobs)
        except RequestError as e:
            self.close_connection = True
            return self._error(e)
        if stream:
            self._stream(jobs, usage)
        else:
            self._complete(jobs)

    # ---- the request

    def _prepare(self, body):
        s = self.server
        for key, message in UNSUPPORTED.items():
            if body.get(key) not in (None, [], "none"):
                raise RequestError(400, message, key)
        schemas, tools = _tools(body)
        if tools and not s.chat.tool_format:
            raise RequestError(400, "This model file's chat template has no tool format this server can parse.",
                               "tools")
        choice, forcing, name = body.get("tool_choice"), False, None
        if choice == "required" or isinstance(choice, dict):  # a call is forced: the server writes its start
            f = choice.get("function") if isinstance(choice, dict) else None
            if isinstance(choice, dict) and (choice.get("type") != "function" or not isinstance(f, dict)
                                             or f.get("name") not in (schemas or {})):
                raise RequestError(400, "A named tool_choice must be {\"type\": \"function\", \"function\": {\"name\": "
                                        "NAME}} with the name of one of the request's tools.", "tool_choice")
            if not schemas:
                raise RequestError(400, "tool_choice required needs tools.", "tool_choice")
            forcing, name = True, f["name"] if f else next(iter(schemas)) if len(schemas) == 1 else None
            if s.chat.glimmer and name is None:
                raise RequestError(400, "tool_choice required with several tools is not supported for this model: name "
                                        "the function.", "tool_choice")
        elif choice not in (None, "auto", "none"):
            raise RequestError(400, "tool_choice must be auto, none, required or a named function.", "tool_choice")
        if choice == "none":  # the tools stay in the prompt (it keeps its cached prefix); calls stay text
            schemas = None
        n = _number(body, "n", 1, 128, 1, integer=True)
        json_format = _response_format(body.get("response_format"))
        logprobs = body.get("logprobs")
        if logprobs is not None and not isinstance(logprobs, bool):
            raise RequestError(400, "logprobs must be true or false.", "logprobs")
        if body.get("top_logprobs") is not None and not logprobs:
            raise RequestError(400, "top_logprobs needs logprobs: true.", "top_logprobs")
        top = _number(body, "top_logprobs", 0, E.MAX_TOP_LOGPROBS, 0, integer=True) if logprobs else None
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise RequestError(400, "messages must be a non-empty list.", "messages")
        rendered, images = [], []
        for i, m in enumerate(messages):
            if not isinstance(m, dict) or m.get("role") not in ("system", "developer", "user", "assistant", "tool"):
                raise RequestError(400, "Each message needs a role of system, developer, user, assistant or tool.",
                                   f"messages[{i}]")
            if m["role"] == "tool" and not (rendered and (rendered[-1]["role"] == "tool"
                                                          or rendered[-1].get("tool_calls"))):
                raise RequestError(400, "Put each tool message after the assistant message that made the call.",
                                   f"messages[{i}]")
            r = {"role": m["role"], "content": _text(m.get("content"), m["role"], f"messages[{i}].content", images,
                                                     s.engine.vision_tokens)}
            if m["role"] == "assistant" and isinstance(m.get("reasoning_content"), str):
                r["reasoning_content"] = m["reasoning_content"]
            if m["role"] == "assistant" and m.get("tool_calls"):
                r["tool_calls"] = _history_calls(m["tool_calls"], f"messages[{i}].tool_calls")
            if m["role"] == "tool":  # Glimmer's template names a result's function: given, or by the call's id
                r |= {k: m[k] for k in ("tool_call_id", "name") if isinstance(m.get(k), str)}
            rendered.append(r)

        # thinking: chat_template_kwargs.enable_thinking, else reasoning_effort ("none" turns it off), else the same in
        # the spelling some clients send, reasoning: {"enabled": false} or {"effort": ...}, else on
        effort, thinking, param = body.get("reasoning_effort"), True, "reasoning_effort"
        reasoning = body.get("reasoning")
        if effort is None and reasoning is not None:
            if not isinstance(reasoning, dict) or not isinstance(reasoning.get("enabled", True), bool):
                raise RequestError(400, "reasoning must be an object with enabled (true or false), effort and "
                                        "max_tokens.", "reasoning")
            effort, param = "none" if reasoning.get("enabled") is False else reasoning.get("effort"), "reasoning.effort"
        if effort is not None and effort != "none" and effort not in EFFORT:
            raise RequestError(400, f"{param} must be none, minimal, low, medium, high or xhigh.", param)
        if effort == "none":
            thinking, effort = False, None
        kwargs = body.get("chat_template_kwargs") or {}
        if isinstance(kwargs, dict) and isinstance(kwargs.get("enable_thinking"), bool):
            thinking = kwargs["enable_thinking"]
        template_effort = s.chat.effort(EFFORT[effort]) if thinking and effort else None
        limit = None
        if isinstance(reasoning, dict) and reasoning.get("max_tokens") is not None:
            param = "reasoning.max_tokens"
            if s.chat.glimmer:
                raise RequestError(400, f"{param} is not supported for this model.", param)
            limit = _number({param: reasoning["max_tokens"]}, param, 1, 1 << 30, None, integer=True)
        try:
            ids, stable = s.chat.prompt(rendered, thinking, template_effort, tools,
                                        body.get("response_format") if json_format else None)
            # each image's one placeholder becomes its tokens (32 x 32 pixels each)
            ids, stable, starts = s.chat.expand_images(ids, stable, [(w // 32) * (h // 32) for _, w, h in images])
        except ChatError as e:
            raise RequestError(400, str(e), "messages") from None

        params, stops, ext = self._params(body, ids, "messages", s.max_tokens_default)
        params["images"] = [(rgb, w, h, start) for (rgb, w, h), start in zip(images, starts)]
        # a shared system prompt and tools: a new conversation with the same ones restores them (saved prefixes). The
        # last system block only: each saved block holds its own state, and one per request keeps 0.8.6's memory use.
        params["checkpoints"] = [(end, 1) for end in s.chat.system_boundaries(ids, stable)[-1:]]

        stream = body.get("stream") is True
        long_copy = ext.get("long_copy", False)
        if not isinstance(long_copy, bool):
            raise RequestError(400, "torch.long_copy must be true or false.", "torch")
        params["long_copy"] = long_copy and params["speculative"] and not (stream or stops or schemas or params["sample"])
        options = body.get("stream_options") or {}
        usage = stream and isinstance(options, dict) and options.get("include_usage") is True

        def new_constraint():
            if not json_format or forcing:  # a forced call is the answer: no JSON this turn
                return None
            from .grammar import Constraint, GrammarError, MessagesConstraint  # llguidance only when asked for

            try:
                if s.chat.glimmer:
                    return MessagesConstraint(s.chat.tokenizer_file, s.chat.end_ids, *json_format,
                                              tuple(schemas or ()))
                return Constraint(s.chat.tokenizer_file, *json_format, calls=bool(schemas))
            except GrammarError as e:
                raise RequestError(400, f"response_format: {e}", "response_format") from None

        constraint = new_constraint()
        if constraint and not thinking:  # all of it one token at a time; with thinking, the reasoning has drafts
            params["speculative"] = params["long_copy"] = False

        def new_output():
            return s.chat.output(thinking, stops, schemas, body.get("parallel_tool_calls") is not False)

        output = new_output()
        if top is not None:
            params["top_logprobs"] = top
        job = Job(self.connection, ids, stable, params, output, constraint)
        job.top = top
        # Muse Glimmer's forced call is its first message (Chat.call_start): no reasoning first
        job.ext, job.thinking, job.created = ext, thinking and not (forcing and s.chat.glimmer), int(time.time())
        job.force = (s.chat.call_start(name, thinking) if forcing
                     else s.chat.encode(s.chat.content_gap) if constraint and thinking and not s.chat.glimmer else None)
        job.limit = limit if thinking else None  # tokens of reasoning, after which the server writes job.end
        job.end = s.chat.encode("\n") + [END_THINK]  # as the model ends its reasoning
        job.id = "chatcmpl-" + uuid.uuid4().hex
        return [job] if n == 1 else self._choices(job, n, new_output, new_constraint), stream, usage

    def _prepare_text(self, body):
        """POST /v1/completions: a prompt (a string or token ids) as it is, no chat template."""
        s = self.server
        for key in ("suffix", "best_of"):
            if body.get(key) not in (None, "", 1):
                raise RequestError(400, f"{key} is not supported by this server.", key)
        prompt = body.get("prompt")
        if isinstance(prompt, list) and len(prompt) == 1 and isinstance(prompt[0], (str, list)):
            prompt = prompt[0]  # one prompt, in a list
        if isinstance(prompt, str) and prompt:
            ids = s.chat.encode(prompt)
        elif (isinstance(prompt, list) and prompt
              and all(isinstance(t, int) and not isinstance(t, bool) and 0 <= t < len(s.chat.bytes) for t in prompt)):
            ids = list(prompt)
        else:
            raise RequestError(400, f"prompt must be a non-empty string or list of token ids below "
                                    f"{len(s.chat.bytes):,}; one prompt per request.", "prompt")
        if not ids:
            raise RequestError(400, "The prompt has no tokens.", "prompt")
        n = _number(body, "n", 1, 128, 1, integer=True)
        logprobs = body.get("logprobs")
        if logprobs is not None:
            logprobs = _number(body, "logprobs", 0, E.MAX_TOP_LOGPROBS, None, integer=True)
        echo = body.get("echo", False)
        if not isinstance(echo, bool):
            raise RequestError(400, "echo must be true or false.", "echo")
        if echo and logprobs is not None:
            raise RequestError(400, "echo with logprobs is not supported (the prompt's log-probabilities).", "echo")
        params, stops, ext = self._params(body, ids, "prompt", 16)
        params["checkpoints"], params["long_copy"] = [], False
        if logprobs is not None:
            params["top_logprobs"] = logprobs
        stream = body.get("stream") is True
        options = body.get("stream_options") or {}
        usage = stream and isinstance(options, dict) and options.get("include_usage") is True

        def new_output():
            return TextOutput(s.chat, stops)

        # the stable prompt: all but the last token, which goes in as a window (a later prompt that starts with this
        # one resumes there)
        job = Job(self.connection, ids, len(ids) - 1, params, new_output())
        job.top, job.text, job.echo = logprobs, True, (s.chat.decode(ids) if echo else None)
        job.ext, job.thinking, job.created = ext, False, int(time.time())
        job.force = job.limit = None
        job.id = "cmpl-" + uuid.uuid4().hex
        return [job] if n == 1 else self._choices(job, n, new_output, lambda: None), stream, usage

    @staticmethod
    def _legacy_logprobs(job, entries, offset):
        """A completion choice's logprobs: tokens, token_logprobs, top_logprobs and text_offset (each token's start in
        the choice's text, from offset), or None without logprobs."""
        if job.top is None:
            return None
        out = {"tokens": [], "token_logprobs": [], "top_logprobs": [], "text_offset": []}
        for e in entries:
            out["tokens"].append(e["token"])
            out["token_logprobs"].append(e["logprob"])
            out["top_logprobs"].append({t["token"]: t["logprob"] for t in e["top_logprobs"]})
            out["text_offset"].append(offset)
            offset += len(e["token"])
        return out

    def _params(self, body, ids, param, default_max):
        """The engine parameters both endpoints share, checked before any GPU work: max_tokens (default_max or what
        the context has left), sampling, seed, logit_bias and speculation; with the stop strings and the torch
        extensions. param: the prompt's field, for errors."""
        s = self.server
        room = s.engine.context - len(ids)
        if room < 1:
            raise RequestError(400, f"The prompt of {len(ids):,} tokens exceeds the available context size of "
                                    f"{s.engine.context:,} tokens.", param, "context_length_exceeded")
        asked = body.get("max_completion_tokens", body.get("max_tokens"))
        if asked is not None:
            asked = _number({"max_tokens": asked}, "max_tokens", 1, 1 << 30, None, integer=True)
            if asked > room:
                raise RequestError(400, f"The prompt ({len(ids):,} tokens) with max_tokens ({asked:,}) exceeds the "
                                        f"available context size of {s.engine.context:,} tokens.", "max_tokens",
                                   "context_length_exceeded")
        max_tokens = asked if asked is not None else min(room, default_max or room)

        # sampling
        defaults = s.chat.defaults  # the model card's sampling
        temperature = _number(body, "temperature", 0.0, 2.0, defaults["temperature"])
        params = {
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": _number(body, "top_p", 0.0, 1.0, defaults["top_p"], low_open=True),
            "top_k": _number(body, "top_k", 0, 1 << 20, defaults["top_k"], integer=True),
            "min_p": _number(body, "min_p", 0.0, 1.0, 0.0),
            "presence_penalty": _number(body, "presence_penalty", -2.0, 2.0, 0.0),
            "frequency_penalty": _number(body, "frequency_penalty", -2.0, 2.0, 0.0),
            "repetition_penalty": _number(body, "repetition_penalty", 0.0, 10.0, 1.0, low_open=True),
            "stop_ids": list(s.chat.end_ids),
        }
        penalties = (params["presence_penalty"] != 0 or params["frequency_penalty"] != 0
                     or params["repetition_penalty"] != 1)
        params["sample"] = temperature > 0 or penalties  # temperature 0 without penalties: the greedy argmax
        seed = body.get("seed")
        if seed is not None:
            if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 1 << 64:
                raise RequestError(400, "seed must be a whole number from 0 to 2^64 - 1.", "seed")
        elif params["sample"]:
            seed = secrets.randbits(64)  # a new seed per request, returned in the answer
        params["seed"] = seed
        ext = body.get("torch") or {}
        if not isinstance(ext, dict):
            raise RequestError(400, "torch must be an object of this server's extensions.", "torch")
        bias = _logit_bias(body.get("logit_bias"), len(s.chat.bytes))
        params["speculative"] = s.engine.has_draft and ext.get("speculative", True) is not False and not bias
        if bias:  # one token a window
            params["logit_bias"] = bias
        stop = body.get("stop")
        stops = [stop] if isinstance(stop, str) else (stop or [])
        if not isinstance(stops, list) or len(stops) > 16 or not all(isinstance(x, str) and x for x in stops):
            raise RequestError(400, "stop must be a string or a list of up to 16 non-empty strings.", "stop")
        return params, stops, ext

    def _choices(self, job, n, new_output, new_constraint):
        """The jobs of n choices. Greedy ones are all the same: one job answers them all. Sampled choice i is the
        request with seed + i (mod 2^64), a job each, in parallel in the free slots; they wait in the queue together,
        so n is at most its size."""
        if not job.params["sample"]:
            job.indices = list(range(n))
            return [job]
        if 0 < self.server.jobs.maxsize < n:
            raise RequestError(400, f"A sampled request has at most {self.server.jobs.maxsize} choices (the server's "
                                    "--queue).", "n")
        seed = job.params["seed"]
        return [job] + [job.choice(i, job.params | {"seed": (seed + i) % (1 << 64)}, new_output(), new_constraint())
                        for i in range(1, n)]

    def _answer_parts(self, job, stats, finish):
        out = job.output
        usage = {"prompt_tokens": len(job.ids), "completion_tokens": out.tokens,
                 "total_tokens": len(job.ids) + out.tokens,
                 "prompt_tokens_details": {"cached_tokens": stats.cached_tokens},
                 "completion_tokens_details": {"reasoning_tokens": out.reasoning_tokens}}
        decode = stats.decode_seconds
        torch = {"cached_tokens": stats.cached_tokens, "stable_tokens": job.stable, "speculative": job.params["speculative"],
                 "restored": (None, "arena", "memory", "disk")[stats.restored_tier],
                 "restore_seconds": round(stats.restore_seconds, 6), "parked_bytes": stats.parked_bytes,
                 "checkpoints_memory": stats.checkpoints_memory, "checkpoints_disk": stats.checkpoints_disk,
                 "seed": job.params["seed"] if job.params["sample"] else None,
                 "prompt_seconds": round(stats.prompt_seconds, 4), "decode_seconds": round(decode, 4),
                 "prompt_tokens_per_second": round((len(job.ids) - stats.cached_tokens) / stats.prompt_seconds, 2)
                 if stats.prompt_seconds > 0 else None,
                 "decode_tokens_per_second": round(stats.generated_tokens / decode, 2) if decode > 0 else None,
                 "tokens_per_window": round(stats.tokens_per_window, 3),
                 "resident_experts": stats.resident_experts, "total_experts": stats.total_experts,
                 "expert_hits": stats.expert_hits, "expert_misses": stats.expert_misses}  # over the process
        if job.ext.get("token_ids"):
            torch["token_ids"] = job.tokens[: out.tokens]
        # the same numbers under the names proxies and dashboards already read
        timings = {"cache_n": stats.cached_tokens, "prompt_n": len(job.ids) - stats.cached_tokens,
                   "prompt_ms": round(stats.prompt_seconds * 1000, 1),
                   "prompt_per_second": torch["prompt_tokens_per_second"],
                   "predicted_n": out.tokens, "predicted_ms": round(decode * 1000, 1),
                   "predicted_per_second": torch["decode_tokens_per_second"]}
        return usage, {"torch": torch, "timings": timings}

    @staticmethod
    def _logprobs(job, entries):
        """choices[].logprobs: the entries of the completion tokens, reasoning tokens included, or None without
        logprobs."""
        return None if job.top is None else {"content": list(entries), "refusal": None}

    def _finish_reason(self, job, stats):
        if job.output.calls:
            return "tool_calls"
        if job.output.stopped or stats.finish == E.FINISH_STOP:
            return "stop"
        return "length"

    @staticmethod
    def _usage(usages):
        """usage of a request's choices: (job, its usage) each; the prompt once, every choice's tokens."""
        (job, first), more = usages[0], usages[1:]
        if not more and len(job.indices) == 1:
            return first
        tokens = sum(u["completion_tokens"] * len(j.indices) for j, u in usages)
        reasoning = sum(u["completion_tokens_details"]["reasoning_tokens"] * len(j.indices) for j, u in usages)
        return first | {"completion_tokens": tokens, "total_tokens": first["prompt_tokens"] + tokens,
                        "completion_tokens_details": {"reasoning_tokens": reasoning}}

    def _events(self, jobs):
        """(job, event) of the request's jobs until all are done; gathers each job's token ids."""
        for job in jobs:
            job.tokens = []
        left = len(jobs)
        while left:
            job, ev = jobs[0].events.get()
            if ev[0] == "tokens":
                job.tokens.extend(ev[1])
            elif ev[0] == "done":
                left -= 1
            yield job, ev

    def _failed(self, status, message):
        if status == E.BUSY:
            return RequestError(503, "The engine is busy; try again.", code="busy", kind="server_error")
        return RequestError(500, message or f"The engine failed (status {status}).", kind="server_error")

    def _complete(self, jobs):
        done = {}
        for job, ev in self._events(jobs):
            if ev[0] != "done":
                continue
            _, status, stats, message = ev
            if status == E.CANCELLED or job.gone or status != E.OK:
                for j in jobs:  # the other choices stop at their next window
                    j.stopped = True
                if status == E.CANCELLED or job.gone:
                    self.close_connection = True
                    return
                return self._error(self._failed(status, message))
            done[job] = stats
        choices, usages, extra = [], [], None
        for job in jobs:
            stats = done[job]
            job.output.finish()
            usage, parts = self._answer_parts(job, stats, None)
            usages.append((job, usage))
            if extra is None:
                extra = parts
            if job.text:
                echo = job.echo or ""
                choices += [{"text": echo + job.output.text["content"], "index": i,
                             "logprobs": self._legacy_logprobs(job, job.logprobs, len(echo)),
                             "finish_reason": self._finish_reason(job, stats)} for i in job.indices]
                continue
            msg = {"role": "assistant", "content": job.output.text["content"]}
            if job.thinking or job.output.text["reasoning"]:
                msg["reasoning_content"] = job.output.text["reasoning"].strip()
            if job.output.calls:
                msg["content"], msg["tool_calls"] = msg["content"] or None, job.output.calls
            choices += [{"index": i, "message": msg, "finish_reason": self._finish_reason(job, stats),
                         "logprobs": self._logprobs(job, job.logprobs)} for i in job.indices]
        if len(jobs) > 1:  # each sampled choice's seed
            extra["torch"]["seeds"] = [j.params["seed"] for j in jobs]
        kind = "text_completion" if jobs[0].text else "chat.completion"
        self._json(200, {"id": jobs[0].id, "object": kind, "created": jobs[0].created,
                         "model": self.server.model_name, "choices": sorted(choices, key=lambda c: c["index"]),
                         "usage": self._usage(usages)} | extra)

    def _stream(self, jobs, include_usage):
        first = jobs[0]
        offsets = {}  # completions: each job's text sent so far, for text_offset

        def text_choices(job, delta, finish, logprobs):
            text, at = delta.get("content", ""), offsets.get(job, 0)
            offsets[job] = at + len(text)
            return [{"text": text, "index": i, "logprobs": self._legacy_logprobs(job, logprobs, at),
                     "finish_reason": finish} for i in job.indices]

        def chunk(job, delta, finish=None, usage=None, extra=None, logprobs=()):
            if job.text:
                body = {"id": first.id, "object": "text_completion", "created": first.created,
                        "model": self.server.model_name,
                        "choices": [] if delta is None else text_choices(job, delta, finish, logprobs)}
            else:
                body = {"id": first.id, "object": "chat.completion.chunk", "created": first.created,
                        "model": self.server.model_name,
                        "choices": [] if delta is None else [{"index": i, "delta": delta, "finish_reason": finish,
                                                              "logprobs": self._logprobs(job, logprobs)}
                                                             for i in job.indices]}
            if usage is not None:
                body["usage"] = usage
            if extra is not None:
                body |= extra
            return b"data: " + json.dumps(body, ensure_ascii=False).encode() + b"\n\n"

        def send(data):
            if first.gone:
                return
            try:
                self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
                self.wfile.flush()
            except OSError:
                for j in jobs:
                    j.mark_gone()  # the engine threads stop at the next window or chunk

        self.close_connection = True
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.end_headers()
        except OSError:
            for j in jobs:
                j.mark_gone()
        for job in jobs:
            if not job.text:
                send(chunk(job, {"role": "assistant", "content": ""}))
            elif job.echo:
                send(chunk(job, {"content": job.echo}))
        quiet, usages = time.monotonic(), []
        for job, ev in self._events(jobs):
            if ev[0] == "prefill" and job is first:
                send(b": prefill %d/%d\n\n" % (ev[1], ev[2]))  # keeps client and proxy read timeouts from firing
            elif ev[0] == "tokens" and job.output.tail is not None and time.monotonic() - quiet > 5:
                send(b": tool call %d tokens\n\n" % len(job.output.tail))  # tool calls are sent whole, at the end
                quiet = time.monotonic()
            elif ev[0] == "delta":
                d = {k if k == "content" else "reasoning_content": v for k, v in ev[1].items() if v}
                send(chunk(job, d, logprobs=ev[2]))
            elif ev[0] == "done":
                _, status, stats, message = ev
                if status == E.CANCELLED or job.gone or status != E.OK:
                    if status not in (E.CANCELLED, E.OK) and not job.gone:
                        e = self._failed(status, message)
                        send(b"data: " + json.dumps(e.body()).encode() + b"\n\n")
                    for j in jobs:
                        j.stopped = True
                    break
                tail = job.output.finish()
                d = {k if k == "content" else "reasoning_content": v for k, v in tail.items() if v}
                if d or job.sent < len(job.logprobs):  # the entries not sent yet: tokens without text of their own
                    send(chunk(job, d, logprobs=job.logprobs[job.sent :]))
                for i, call in enumerate(job.output.calls or []):
                    send(chunk(job, {"tool_calls": [{"index": i} | call]}))
                usage, extra = self._answer_parts(job, stats, None)
                usages.append((job, usage))
                send(chunk(job, {}, self._finish_reason(job, stats), extra=extra))
                if len(usages) == len(jobs):
                    if include_usage:
                        send(chunk(job, None, usage=self._usage(usages)))
                    send(b"data: [DONE]\n\n")
        send(b"")  # the last chunk of the chunked body

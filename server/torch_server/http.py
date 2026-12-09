"""The HTTP side: POST /v1/chat/completions (streamed or not), GET /v1/models, GET /health.

Standard library only. HTTP threads parse and check requests; worker threads, one per engine slot, run them from one
short queue (429 when it is full), each request in a slot of its own. A worker polls its client's socket between
windows and prefill chunks (the C API's progress callback) and cancels when the client has gone, also for requests that
do not stream.
"""
import hmac
import http.client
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
from .chat import END_IDS, NAME, ChatError, Output

log = logging.getLogger("torch_server")

AUDIO_POSTS = {"/v1/audio/transcriptions": ("audio/wav", "audio/x-wav", "audio/wave", "multipart/form-data"),
               "/v1/audio/speech": ("application/json",)}

DEFAULTS = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}  # the model file's recommended sampling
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


def _history_calls(calls, param):
    """An assistant message's tool_calls as the template takes them: arguments as a mapping (sent as a JSON string,
    an object, or nothing)."""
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
        out.append({"type": "function", "function": {"name": f["name"], "arguments": args}})
    return out


class Job:
    """One request between its HTTP thread and the engine thread."""

    def __init__(self, conn, ids, stable, params, output):
        self.conn, self.ids, self.stable, self.params, self.output = conn, ids, stable, params, output
        self.events = queue.Queue()
        self.gone = False  # the client closed its connection (seen by a write or a poll)
        self.gone_at = None  # (time, tokens the engine had generated) when that was seen
        self.generated = 0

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


class Worker(threading.Thread):
    """A thread that calls the engine: one request at a time from the server's queue."""

    def __init__(self, engine, jobs, index):
        super().__init__(name=f"engine-{index}", daemon=True)
        self.engine, self.jobs = engine, jobs

    def run(self):
        while True:
            job = self.jobs.get()
            if job is None:
                return
            if job.client_gone():
                job.events.put(("done", E.CANCELLED, None, None))
                continue
            job.events.put(("started",))

            def on_tokens(tokens, job=job):
                job.generated += len(tokens)
                for t in tokens:
                    delta = job.output.feed(t)
                    if delta["reasoning"] or delta["content"]:
                        job.events.put(("delta", delta))
                job.events.put(("tokens", list(tokens)))
                return job.output.stopped or job.gone

            def on_progress(fed, total, job=job):
                if job.client_gone():
                    return True
                if fed < total:
                    job.events.put(("prefill", fed, total))
                return False

            try:
                status, stats, raised = self.engine.generate(job.ids, job.stable, job.params, on_tokens, on_progress)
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
            job.events.put(("done", status, stats, message))


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, chat, engine, model_name, api_key=None, queue_depth=4, max_tokens_default=None,
                 max_body=16 << 20, slots=1, voice_port=None):
        super().__init__(address, Handler)
        self.chat, self.engine, self.model_name, self.api_key = chat, engine, model_name, api_key
        self.max_tokens_default, self.max_body = max_tokens_default, max_body
        self.voice_port = voice_port
        self.audio_slots = threading.BoundedSemaphore(4)
        self.created = int(time.time())
        host = address[0]
        self.loopback = host in ("localhost",) or ipaddress.ip_address(host).is_loopback
        self.hosts = {"localhost", "127.0.0.1", "[::1]", host if ":" not in host else f"[{host}]"}
        self.jobs = queue.Queue(maxsize=queue_depth)
        self.workers = [Worker(engine, self.jobs, i) for i in range(slots)]
        for w in self.workers:
            w.start()

    def submit(self, job):
        try:
            self.jobs.put_nowait(job)
        except queue.Full:
            raise RequestError(429, "The server is busy with other requests; try again shortly.", code="busy",
                               kind="rate_limit_error") from None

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
        if s.loopback:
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
            allowed = AUDIO_POSTS.get(self.path, ("application/json",)) if s.voice_port else ("application/json",)
            kind = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if kind not in allowed:
                raise RequestError(415, f"Send the request with Content-Type {' or '.join(allowed)}.")
            # Browsers can send a multipart form across origins without a preflight request.
            if self.path in AUDIO_POSTS and self.headers.get("Origin") not in (
                    None, f"http://{self.headers.get('Host')}", f"https://{self.headers.get('Host')}"):
                raise RequestError(403, "Send audio from the same origin as the server.", code="origin_not_allowed")

    def do_GET(self):  # noqa: N802 - the http.server name
        try:
            self._check(False)
            if self.path in ("/health", "/v1/health"):
                return self._json(200, {"status": "ok", "queued": self.server.jobs.qsize()})
            if self.server.voice_port and self.path == "/v1/audio/health":
                return self._audio("/health", None)
            if self.path == "/v1/models":
                return self._json(200, {"object": "list", "data": [
                    {"id": self.server.model_name, "object": "model", "created": self.server.created,
                     "owned_by": "torch", "context_length": self.server.engine.context}]})
            raise RequestError(404, f"There is no GET {self.path}; the server has /v1/models and /health.")
        except RequestError as e:
            self._error(e)

    def do_POST(self):  # noqa: N802
        try:
            self._check(True)
            audio = self.server.voice_port and self.path in AUDIO_POSTS
            if not audio and self.path != "/v1/chat/completions":
                raise RequestError(404, f"There is no POST {self.path}; the server has /v1/chat/completions.")
            length = self.headers.get("Content-Length")
            if (not length or not length.isascii() or not length.isdigit() or self.headers.get("Transfer-Encoding")
                    or len(self.headers.get_all("Content-Length")) != 1):
                raise RequestError(411, "Send a Content-Length header with the request body.")
            if len(length) > 20 or int(length) > self.server.max_body:
                raise RequestError(413, f"The request body is over {self.server.max_body >> 20} MiB.")
            if audio:
                return self._audio(self.path, int(length))
            try:
                body = json.loads(self.rfile.read(int(length)))
            except (ValueError, UnicodeDecodeError, RecursionError):
                raise RequestError(400, "The request body is not valid JSON.") from None
            except TimeoutError:
                self.close_connection = True
                return
            if not isinstance(body, dict):
                raise RequestError(400, "The request body must be a JSON object.")
            job, stream, usage = self._prepare(body)
            self.server.submit(job)
        except RequestError as e:
            self.close_connection = True
            return self._error(e)
        if stream:
            self._stream(job, usage)
        else:
            self._complete(job)

    # ---- the request

    def _audio(self, path, length):
        """Relay only the speech API to a service on this machine. Keep it out of the text engine's queue."""
        if not self.server.audio_slots.acquire(blocking=False):
            raise RequestError(429, "The speech service is busy. Try again shortly.", code="busy",
                               kind="rate_limit_error")
        upstream = http.client.HTTPConnection("127.0.0.1", self.server.voice_port, timeout=self.timeout)
        started = False
        try:
            body, headers = None, {}
            if length is not None:
                try:
                    body = self.rfile.read(length)
                except TimeoutError:
                    raise RequestError(408, "The audio upload timed out.") from None
                if len(body) != length:
                    raise RequestError(400, "The audio request body is incomplete.")
                headers["Content-Type"] = self.headers["Content-Type"]
            upstream.request(self.command, path, body, headers)
            # Inference can take longer than the user wants to wait. Close our side of the request if the
            # client leaves while the speech service is preparing its first byte.
            ready, _, _ = select.select([upstream.sock, self.connection], [], [], self.timeout)
            if not ready:
                raise TimeoutError
            if self.connection in ready and not self.connection.recv(1, socket.MSG_PEEK):
                self.close_connection = True
                return
            with upstream.getresponse() as response:
                media = response.headers.get_content_type()
                if media not in ("application/json", "audio/wav", "audio/x-wav", "audio/wave", "audio/pcm", "text/plain"):
                    media = "application/octet-stream"
                self.send_response(response.status)
                self.send_header("Content-Type", media)
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                if response.length is None:
                    self.send_header("Connection", "close")
                    self.close_connection = True
                else:
                    self.send_header("Content-Length", str(response.length))
                if response.status == 429:
                    self.send_header("Retry-After", "1")
                started = True
                self.end_headers()
                while chunk := response.read1(64 << 10):
                    self.wfile.write(chunk)
                if response.length:
                    self.close_connection = True  # the service ended before the stated length
        except (OSError, http.client.HTTPException) as e:
            self.close_connection = True
            if not started:
                if isinstance(e, TimeoutError):
                    raise RequestError(504, "The speech request timed out.", kind="server_error") from None
                raise RequestError(502, "Cannot reach the local speech service.", kind="server_error") from None
        finally:
            upstream.close()
            self.server.audio_slots.release()

    def _prepare(self, body):
        s = self.server
        for key, message in UNSUPPORTED.items():
            if body.get(key) not in (None, [], "none"):
                raise RequestError(400, message, key)
        schemas, tools = _tools(body)
        if tools and not s.chat.tool_format:
            raise RequestError(400, "This model file's chat template has no tool format this server can parse.",
                               "tools")
        choice = body.get("tool_choice")
        if choice not in (None, "auto", "none"):
            raise RequestError(400, "tool_choice must be auto or none: this server cannot force a call (required or a "
                                    "named function).", "tool_choice")
        if choice == "none":  # the tools stay in the prompt (it keeps its cached prefix); calls stay text
            schemas = None
        if _number(body, "n", 1, 128, 1, integer=True) != 1:
            raise RequestError(400, "Only n = 1 is supported.", "n")
        fmt = body.get("response_format")
        if fmt not in (None, {"type": "text"}):
            raise RequestError(400, "Only text responses are supported (response_format type text).",
                               "response_format")
        if body.get("logprobs") or body.get("top_logprobs"):
            raise RequestError(400, "Log probabilities are not supported.", "logprobs")
        if body.get("logit_bias"):
            raise RequestError(400, "logit_bias is not supported.", "logit_bias")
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
            rendered.append(r)

        # thinking: chat_template_kwargs.enable_thinking, else reasoning_effort ("none" turns it off), else the same in
        # the spelling some clients send, reasoning: {"enabled": false} or {"effort": ...}, else on
        effort, thinking, param = body.get("reasoning_effort"), True, "reasoning_effort"
        reasoning = body.get("reasoning")
        if effort is None and reasoning is not None:
            if not isinstance(reasoning, dict) or not isinstance(reasoning.get("enabled", True), bool):
                raise RequestError(400, "reasoning must be an object with enabled (true or false) and effort.",
                                   "reasoning")
            effort, param = "none" if reasoning.get("enabled") is False else reasoning.get("effort"), "reasoning.effort"
        if effort is not None and effort != "none" and effort not in EFFORT:
            raise RequestError(400, f"{param} must be none, minimal, low, medium, high or xhigh.", param)
        if effort == "none":
            thinking, effort = False, None
        kwargs = body.get("chat_template_kwargs") or {}
        if isinstance(kwargs, dict) and isinstance(kwargs.get("enable_thinking"), bool):
            thinking = kwargs["enable_thinking"]
        template_effort = s.chat.effort(EFFORT[effort]) if thinking and effort else None
        try:
            ids, stable = s.chat.prompt(rendered, thinking, template_effort, tools)
            # each image's one placeholder becomes its tokens (32 x 32 pixels each)
            ids, stable, starts = s.chat.expand_images(ids, stable, [(w // 32) * (h // 32) for _, w, h in images])
        except ChatError as e:
            raise RequestError(400, str(e), "messages") from None

        # limits before any GPU work
        room = s.engine.context - len(ids)
        if room < 1:
            raise RequestError(400, f"The prompt is {len(ids):,} tokens; the server's context holds {s.engine.context:,}.",
                               "messages", "context_length_exceeded")
        asked = body.get("max_completion_tokens", body.get("max_tokens"))
        if asked is not None:
            asked = _number({"max_tokens": asked}, "max_tokens", 1, 1 << 30, None, integer=True)
            if asked > room:
                raise RequestError(400, f"The prompt ({len(ids):,} tokens) and max_tokens ({asked:,}) are more than the "
                                        f"server's context of {s.engine.context:,} tokens.", "max_tokens",
                                   "context_length_exceeded")
        max_tokens = asked if asked is not None else min(room, s.max_tokens_default or room)

        # sampling
        temperature = _number(body, "temperature", 0.0, 2.0, DEFAULTS["temperature"])
        params = {
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": _number(body, "top_p", 0.0, 1.0, DEFAULTS["top_p"], low_open=True),
            "top_k": _number(body, "top_k", 0, 1 << 20, DEFAULTS["top_k"], integer=True),
            "min_p": _number(body, "min_p", 0.0, 1.0, 0.0),
            "presence_penalty": _number(body, "presence_penalty", -2.0, 2.0, 0.0),
            "frequency_penalty": _number(body, "frequency_penalty", -2.0, 2.0, 0.0),
            "repetition_penalty": _number(body, "repetition_penalty", 0.0, 10.0, 1.0, low_open=True),
            "stop_ids": list(END_IDS),
            "images": [(rgb, w, h, start) for (rgb, w, h), start in zip(images, starts)],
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
        # a shared system prompt and tools: a new conversation with the same ones restores them (saved prefixes). The
        # last system block only: each saved block holds its own state, and one per request keeps 0.8.6's memory use.
        params["checkpoints"] = [(end, 1) for end in s.chat.system_boundaries(ids, stable)[-1:]]
        params["speculative"] = s.engine.has_draft and ext.get("speculative", True) is not False
        stop = body.get("stop")
        stops = [stop] if isinstance(stop, str) else (stop or [])
        if not isinstance(stops, list) or len(stops) > 16 or not all(isinstance(x, str) and x for x in stops):
            raise RequestError(400, "stop must be a string or a list of up to 16 non-empty strings.", "stop")

        stream = body.get("stream") is True
        long_copy = ext.get("long_copy", False)
        if not isinstance(long_copy, bool):
            raise RequestError(400, "torch.long_copy must be true or false.", "torch")
        params["long_copy"] = long_copy and params["speculative"] and not (stream or stops or schemas or params["sample"])
        options = body.get("stream_options") or {}
        usage = stream and isinstance(options, dict) and options.get("include_usage") is True
        output = Output(s.chat, thinking, stops, schemas, body.get("parallel_tool_calls") is not False)
        job = Job(self.connection, ids, stable, params, output)
        job.ext, job.thinking, job.created = ext, thinking, int(time.time())
        job.id = "chatcmpl-" + uuid.uuid4().hex
        return job, stream, usage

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
        return usage, torch

    def _finish_reason(self, job, stats):
        if job.output.calls:
            return "tool_calls"
        if job.output.stopped or stats.finish == E.FINISH_STOP:
            return "stop"
        return "length"

    def _events(self, job):
        """The job's events until done; gathers the token ids."""
        job.tokens = []
        while True:
            ev = job.events.get()
            if ev[0] == "tokens":
                job.tokens.extend(ev[1])
            yield ev
            if ev[0] == "done":
                return

    def _failed(self, status, message):
        if status == E.BUSY:
            return RequestError(503, "The engine is busy; try again.", code="busy", kind="server_error")
        return RequestError(500, message or f"The engine failed (status {status}).", kind="server_error")

    def _complete(self, job):
        for ev in self._events(job):
            if ev[0] != "done":
                continue
            _, status, stats, message = ev
            if status == E.CANCELLED or job.gone:
                self.close_connection = True
                return
            if status != E.OK:
                return self._error(self._failed(status, message))
            job.output.finish()
            usage, torch = self._answer_parts(job, stats, None)
            msg = {"role": "assistant", "content": job.output.text["content"]}
            if job.thinking or job.output.text["reasoning"]:
                msg["reasoning_content"] = job.output.text["reasoning"].strip()
            if job.output.calls:
                msg["content"], msg["tool_calls"] = msg["content"] or None, job.output.calls
            self._json(200, {"id": job.id, "object": "chat.completion", "created": job.created,
                             "model": self.server.model_name,
                             "choices": [{"index": 0, "message": msg, "finish_reason": self._finish_reason(job, stats),
                                          "logprobs": None}],
                             "usage": usage, "torch": torch})

    def _stream(self, job, include_usage):
        def chunk(delta, finish=None, usage=None, torch=None):
            body = {"id": job.id, "object": "chat.completion.chunk", "created": job.created,
                    "model": self.server.model_name,
                    "choices": [] if delta is None else [{"index": 0, "delta": delta, "finish_reason": finish,
                                                          "logprobs": None}]}
            if usage is not None:
                body["usage"] = usage
            if torch is not None:
                body["torch"] = torch
            return b"data: " + json.dumps(body, ensure_ascii=False).encode() + b"\n\n"

        def send(data):
            if job.gone:
                return
            try:
                self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
                self.wfile.flush()
            except OSError:
                job.mark_gone()  # the engine thread stops at the next window or chunk

        self.close_connection = True
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.end_headers()
        except OSError:
            job.mark_gone()
        send(chunk({"role": "assistant", "content": ""}))
        quiet = time.monotonic()
        for ev in self._events(job):
            if ev[0] == "prefill":
                send(b": prefill %d/%d\n\n" % (ev[1], ev[2]))  # keeps client and proxy read timeouts from firing
            elif ev[0] == "tokens" and job.output.tail is not None and time.monotonic() - quiet > 5:
                send(b": tool call %d tokens\n\n" % len(job.output.tail))  # tool calls are sent whole, at the end
                quiet = time.monotonic()
            elif ev[0] == "delta":
                d = {k if k == "content" else "reasoning_content": v for k, v in ev[1].items() if v}
                send(chunk(d))
            elif ev[0] == "done":
                _, status, stats, message = ev
                if status == E.CANCELLED or job.gone:
                    break
                if status != E.OK:
                    e = self._failed(status, message)
                    send(b"data: " + json.dumps(e.body()).encode() + b"\n\n")
                    break
                tail = job.output.finish()
                d = {k if k == "content" else "reasoning_content": v for k, v in tail.items() if v}
                if d:
                    send(chunk(d))
                for i, call in enumerate(job.output.calls or []):
                    send(chunk({"tool_calls": [{"index": i} | call]}))
                usage, torch = self._answer_parts(job, stats, None)
                send(chunk({}, self._finish_reason(job, stats), torch=torch))
                if include_usage:
                    send(chunk(None, usage=usage))
                send(b"data: [DONE]\n\n")
        send(b"")  # the last chunk of the chunked body

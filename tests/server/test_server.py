"""torch_server against tests/server/stub_engine.c (the C API without a model) and the real exported tokenizer.

    TORCH_ENGINE_LIBRARY=build/tests/libtorch_engine_stub.so TORCH_TOKENIZER_DIR=DIR \
        python -m unittest discover -s tests/server -v

DIR comes from `torch inspect --header-only --export-tokenizer DIR` on the first 11 MiB of shard 1 (CI job server).
"""
import base64
import ctypes
import http.client
import io
import json
import os
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "server"))
from torch_server import engine as E  # noqa: E402
from torch_server.chat import END_THINK, TEXT_TAGS, Chat, Output, common_prefix  # noqa: E402
from torch_server.http import EFFORT, Server  # noqa: E402

LIBRARY = os.environ.get("TORCH_ENGINE_LIBRARY", "")
TOKENIZER = os.environ.get("TORCH_TOKENIZER_DIR", "")
IM_END = 248046
USER = [{"role": "user", "content": "What is the capital of France?"}]


def setUpModule():
    if not (Path(LIBRARY).is_file() and (Path(TOKENIZER) / "tokenizer.json").is_file()):
        message = "set TORCH_ENGINE_LIBRARY (the stub) and TORCH_TOKENIZER_DIR (an exported tokenizer)"
        if os.environ.get("CI"):
            raise RuntimeError(message)  # in CI a skip would pass silently
        raise unittest.SkipTest(message)
    global CHAT, STUB, ANSWER
    CHAT = Chat(TOKENIZER)
    STUB = ctypes.CDLL(LIBRARY)
    ANSWER = Path(tempfile.mkdtemp()) / "answer.txt"


def answer(*parts):
    """The stub's next answer: text parts are encoded, ints are ids; <|im_end|> last."""
    ids = []
    for p in parts:
        ids += CHAT.encode(p) if isinstance(p, str) else [p]
    ANSWER.write_text(",".join(map(str, ids + [IM_END])))
    return ids + [IM_END]


def generation_prompt(thinking):
    """The ids the template adds after a conversation for the model's turn (Qwen4-35B-A3B's <think>,
    Qwen3.8-Flash-Next's <think> and a newline), with thinking on or off."""
    def render(add):
        return CHAT.render([{"role": "user", "content": "x"}], thinking, None, add)
    return CHAT.encode(render(True)[len(render(False)):])


def last_ids():
    out = (ctypes.c_int32 * 300000)()
    return list(out[: STUB.torch_stub_last_ids(out, 300000)])


def last_params():
    p = E.Params()
    STUB.torch_stub_last_params(ctypes.byref(p))
    return p


def last_images():
    """The stub's last request's images: (width, height, start, pixel hash) each."""
    out = (ctypes.c_int32 * 256)()
    n = STUB.torch_stub_last_images(out, 256)
    return [tuple(out[4 * i:4 * i + 4]) for i in range(n)]


def png(width, height, color=(200, 30, 30)):
    """A data URL of a one-color PNG."""
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def look(url, text="What is in the picture?"):
    return {"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": text}]}


class Running:
    def __init__(self, delay_ms=0, window=4, queue=4, api_key=None, context=4096, prefill=64, max_tokens=1000,
                 prefix_memory_bytes=0, vision=None, vision_max_tokens=0, slots=1, contexts=None,
                 kv_tokens=0, chat=None, metrics=False, **options):
        os.environ["TORCH_STUB_DELAY_MS"], os.environ["TORCH_STUB_WINDOW"] = str(delay_ms), str(window)
        self.engine = E.Engine(LIBRARY, ANSWER, draft="draft", context=context, prefill_columns=prefill,
                               prefix_memory_bytes=prefix_memory_bytes, vision=vision,
                               vision_max_tokens=vision_max_tokens, slots=slots, contexts=contexts,
                               kv_tokens=kv_tokens)
        self.server = Server(("127.0.0.1", 0), chat or CHAT, self.engine, "test-model", api_key, queue, max_tokens,
                             slots=self.engine.slots, metrics=metrics, **options)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        for w in self.server.workers:
            w.join(5)
        self.engine.close()

    def request(self, method, path, body=None, headers=None, raw=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        h = {"Content-Type": "application/json"} | (headers or {})
        data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
        c.request(method, path, data, h)
        r = c.getresponse()
        text = r.read().decode()
        c.close()
        return r.status, text

    def chat(self, body, **kw):
        status, text = self.request("POST", "/v1/chat/completions", {"messages": USER} | body, **kw)
        return status, json.loads(text) if text.startswith("{") else text


def events(text):
    """SSE data lines as JSON (and the [DONE] marker), comments apart."""
    data = [line[6:] for line in text.split("\n") if line.startswith("data: ")]
    comments = [line for line in text.split("\n") if line.startswith(":")]
    return [d if d == "[DONE]" else json.loads(d) for d in data], comments


class Options(unittest.TestCase):
    def test_fast_prefill(self):
        # the server's flag reaches the library (ABI 2); an ABI 1 caller's shorter struct is accepted and runs exact
        engine = E.Engine(LIBRARY, ANSWER, context=4096, prefill_columns=512, fast_prefill=True)
        self.assertEqual(STUB.torch_stub_last_fast_prefill(), 1)
        engine.close()
        o = E.Options(E.Options.fast_prefill.offset, str(ANSWER).encode(), None, None, 0, None, 4096, 512, 0, 0, 1)
        handle, error = ctypes.c_void_p(), ctypes.create_string_buffer(256)
        self.assertEqual(STUB.torch_engine_open(ctypes.byref(o), ctypes.byref(handle), error, len(error)), E.OK)
        self.assertEqual(STUB.torch_stub_last_fast_prefill(), 0)
        STUB.torch_engine_close(handle)
        o.struct_size = E.Options.fast_prefill.offset - 4
        self.assertNotEqual(STUB.torch_engine_open(ctypes.byref(o), ctypes.byref(handle), error, len(error)), E.OK)

    def test_allowed_hosts(self):
        for allowed, host, status in [("box.example", "Box.example:80", 200), ("box.example", "localhost", 200),
                                      ("box.example", "evil.example", 403), ("box.example", "*", 403),
                                      ("*", "evil.example", 200)]:
            with self.subTest(allowed=allowed, host=host):
                s = Running(allowed_hosts=[allowed])
                self.addCleanup(s.close)
                self.assertEqual(s.request("GET", "/health", headers={"Host": host})[0], status)

    def test_max_body(self):
        s = Running(max_body=1 << 20)
        self.addCleanup(s.close)
        status, text = s.request("POST", "/v1/chat/completions", raw=b"",
                                 headers={"Content-Length": str((1 << 20) + 1)})
        self.assertEqual((status, json.loads(text)["error"]["message"]), (413, "The request body is over 1 MiB."))
        self.assertEqual(s.chat({"user": "x" * ((1 << 20) - 200)})[0], 200)


class Images(unittest.TestCase):
    def setUp(self):
        from torch_server.images import smart_resize

        self.smart_resize = smart_resize
        answer("A red square.")

    def test_refused_without_a_vision_encoder(self):
        server = Running()
        self.addCleanup(server.close)
        status, r = server.chat({"messages": [look(png(64, 64))]})
        self.assertEqual(status, 400)
        self.assertIn("without a vision encoder", r["error"]["message"])

    def test_an_image_becomes_its_tokens(self):
        server = Running(vision="mmproj", vision_max_tokens=256)
        self.addCleanup(server.close)
        message = {"role": "user", "content": [{"type": "text", "text": "Look: "},
                                               {"type": "image_url", "image_url": {"url": png(300, 200)}},
                                               {"type": "text", "text": "What is it?"}]}
        status, r = server.chat({"messages": [message], "reasoning_effort": "none"})
        self.assertEqual(status, 200, r)
        self.assertEqual(r["choices"][0]["message"]["content"], "A red square.")
        [(w, h, start, _)] = last_images()
        self.assertEqual((h, w), self.smart_resize(200, 300, 256 * 1024))  # scaled up to the 65,536-pixel floor
        n = (w // 32) * (h // 32)
        ids = last_ids()
        self.assertEqual(ids[start:start + n], [CHAT.image_token] * n)
        self.assertNotIn(CHAT.image_token, ids[:start] + ids[start + n:])
        self.assertGreaterEqual(STUB.torch_stub_last_stable(), start + n)
        self.assertEqual(r["usage"]["prompt_tokens"], len(ids))

    def test_large_images_are_scaled_to_the_limit(self):
        server = Running(vision="mmproj", vision_max_tokens=64)
        self.addCleanup(server.close)
        status, r = server.chat({"messages": [look(png(2000, 1000))]})
        self.assertEqual(status, 200, r)
        [(w, h, _, _)] = last_images()
        self.assertLessEqual((w // 32) * (h // 32), 64)
        self.assertEqual((h, w), (160, 352))  # the 2:1 ratio kept, within 64 tokens

    def test_bad_images(self):
        server = Running(vision="mmproj", vision_max_tokens=256)
        self.addCleanup(server.close)
        cases = [
            ([look("https://example.com/cat.png")], "does not fetch"),
            ([look("data:image/png;base64,@@@")], "not valid base64"),
            ([look("data:image/png;base64," + base64.b64encode(b"not a picture").decode())], "PNG, JPEG"),
            ([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": png(64, 64)}},
                                           {"type": "text", "text": "Is <|image_pad|> here?"}]}], "placeholders"),
            ([{"role": "user", "content": "Hi"}, {"role": "assistant", "content": [
                {"type": "image_url", "image_url": {"url": png(64, 64)}}]}], "user messages"),
            ([look(png(64, 64))] * 65, "at most 64 images"),
            ([look(png(9000, 8000))], "megapixels"),
        ]
        for messages, message in cases:
            status, r = server.chat({"messages": messages})
            self.assertEqual(status, 400, message)
            self.assertIn(message, r["error"]["message"])

    def test_sessions_tell_images_apart(self):
        server = Running(vision="mmproj", vision_max_tokens=256)
        self.addCleanup(server.close)
        red, blue = png(320, 256), png(320, 256, (30, 30, 200))

        def send(messages):
            status, r = server.chat({"messages": messages, "reasoning_effort": "none"})
            self.assertEqual(status, 200, r)
            return r["torch"]

        first = [look(red)]
        stable = send(first)["stable_tokens"]
        [(_, _, start, red_hash)] = last_images()
        more = [{"role": "assistant", "content": "A red square."}, {"role": "user", "content": "Is it bright?"}]
        self.assertEqual(send(first + more)["cached_tokens"], stable)  # the same picture: its turn is reused
        self.assertEqual(send([look(blue)] + more)["cached_tokens"], 0)  # another one: nothing past it is
        [(_, _, blue_start, blue_hash)] = last_images()
        self.assertEqual(blue_start, start)
        self.assertNotEqual(blue_hash, red_hash)


class Templates(unittest.TestCase):
    def test_generation_blocks(self):
        # Qwen4's template marks assistant text with {% generation %} for training masks: it renders as its body.
        folder = Path(tempfile.mkdtemp())
        (folder / "tokenizer.json").write_bytes((Path(TOKENIZER) / "tokenizer.json").read_bytes())
        (folder / "chat_template.jinja").write_text(  # newlines as expressions: {%- trims literal ones
            "{%- for m in messages -%}{{ '<|im_start|>' + m.role + '\\n' }}{%- if m.role == 'assistant' -%}"
            "{%- generation -%}{{ m.content + '<|im_end|>' }}{%- endgeneration -%}{%- else -%}"
            "{{ m.content + '<|im_end|>' }}{%- endif -%}{{ '\\n' }}{%- endfor -%}"
            "{%- if add_generation_prompt -%}{{ '<|im_start|>assistant\\n' }}{%- endif -%}")
        chat = Chat(folder)
        messages = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]
        self.assertEqual(chat.render(messages, False, None, True),
                         "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nHello<|im_end|>\n"
                         "<|im_start|>assistant\n")

    def test_efforts_in_the_template_names(self):
        # A template with Qwen4's levels (low, high, xhigh): medium takes the next one up, high stays high.
        folder = Path(tempfile.mkdtemp())
        (folder / "tokenizer.json").write_bytes((Path(TOKENIZER) / "tokenizer.json").read_bytes())
        (folder / "chat_template.jinja").write_text(
            "{%- if reasoning_effort is defined and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}"
            "{{- raise_exception('Unexpected reasoning effort') -}}{%- endif -%}{{ messages[0].content }}")
        chat = Chat(folder)
        self.assertEqual(chat.efforts, {"low", "high", "xhigh"})
        self.assertEqual(chat.effort(EFFORT["medium"]), "high")
        self.assertEqual(chat.effort(EFFORT["high"]), "high")
        self.assertEqual(chat.effort(EFFORT["minimal"]), "low")
        # The exported template's own levels; Qwen3.8-Flash-Next's reads high as xhigh, so its prompts are unchanged.
        if "medium" in CHAT.efforts:
            self.assertEqual(CHAT.prompt(USER, True, CHAT.effort(EFFORT["high"])), CHAT.prompt(USER, True, "xhigh"))


class Prefixes(unittest.TestCase):
    def test_system_blocks(self):
        # a template may render the tools and the system message as blocks of their own: each one's end is marked
        s, e = CHAT.system_start, CHAT.system_end
        ids = s + [5] + e + s + [6, 7] + e + [9, 9]
        first, second = len(s) + 1 + len(e), 2 * len(s) + 3 + 2 * len(e)
        self.assertEqual(CHAT.system_boundaries(ids, len(ids)), [first, second])
        self.assertEqual(CHAT.system_boundaries(ids, second - 1), [first])  # the second's delimiter is not stable
        self.assertEqual(CHAT.system_boundary(ids, len(ids)), first)
        self.assertEqual(CHAT.system_boundaries([9] + ids, len(ids) + 1), [])

    def test_interleaved_system_and_turn(self):
        server = Running(prefix_memory_bytes=2**30)
        self.addCleanup(server.close)
        answer("OK")
        system = {"role": "system", "content": "Give short answers."}
        a = [system, {"role": "user", "content": "Explain attention."}]
        b = [system, {"role": "user", "content": "Explain experts."}]
        ids, stable = CHAT.prompt(a, False, None)
        blocks = CHAT.system_boundaries(ids, stable)  # the last: the end of the system message
        block = blocks[-1]
        self.assertGreater(block, 0)
        self.assertEqual(CHAT.system_boundaries(ids, block - 1), blocks[:-1])

        def send(messages):
            status, response = server.chat({"messages": messages, "reasoning_effort": "none"})
            self.assertEqual(status, 200)
            return response["torch"]

        first = send(a)
        other = send(b)
        self.assertEqual(other["cached_tokens"], block)
        self.assertIn(other["restored"], ("arena", "memory"))
        title = [{"role": "user", "content": "Write a title."}]
        send(title)
        reply = {"role": "assistant", "content": "OK"}
        resumed = send(a + [reply, {"role": "user", "content": "Give an example."}])
        self.assertEqual(resumed["cached_tokens"], first["stable_tokens"])
        self.assertEqual(resumed["restored"], "memory")
        send(title)
        edited = send(a + [reply, {"role": "user", "content": "Give two examples."}])
        self.assertEqual(edited["cached_tokens"], first["stable_tokens"])
        self.assertEqual(CHAT.system_boundaries(*CHAT.prompt(title, False, None)), blocks[:-1])  # the template's own
        self.assertEqual(server.engine.forget(), E.OK)
        self.assertEqual(send(b)["cached_tokens"], 0)

    def test_older_struct_sizes(self):
        engine = E.Engine(LIBRARY, ANSWER, context=4096, prefill_columns=512)
        self.addCleanup(engine.close)
        lib = engine._lib
        old_size = E.Stats.restored_tier.offset
        raw = (ctypes.c_ubyte * (old_size + 16))(*([0xa5] * (old_size + 16)))
        old = ctypes.cast(raw, ctypes.POINTER(E.Stats))
        old.contents.struct_size = old_size
        prompt = (ctypes.c_int32 * 3)(1, 2, 3)
        params = E.Params(E.Params.checkpoints.offset, 1)
        answer("OK")
        self.assertEqual(lib.torch_engine_generate(engine._handle, prompt, 3, 2, ctypes.byref(params),
                         E.ON_TOKENS(lambda *_: 0), E.ON_PROGRESS(lambda *_: 0), None, old), E.OK)
        self.assertEqual(bytes(raw)[old_size:], b"\xa5" * 16)
        self.assertEqual(old.contents.struct_size, old_size)
        options = E.Options(E.Options.prefix_memory_bytes.offset, str(ANSWER).encode(), None, None, 0, None,
                            4096, 512, 0, 0, 1)
        handle, error = ctypes.c_void_p(), ctypes.create_string_buffer(256)
        self.assertEqual(lib.torch_engine_open(ctypes.byref(options), ctypes.byref(handle), error, len(error)), E.OK)
        lib.torch_engine_close(handle)
        # ABI 6 (0.8.9) ends at slot_contexts, 128 bytes; ABI 7's kv_tokens makes the struct longer
        self.assertEqual(E.Options.kv_tokens.offset, 128)
        self.assertNotEqual(ctypes.sizeof(E.Options), 128)
        options = E.Options(E.Options.kv_tokens.offset, str(ANSWER).encode(), None, None, 0, None, 4096, 512, 0, 0, 1)
        self.assertEqual(lib.torch_engine_open(ctypes.byref(options), ctypes.byref(handle), error, len(error)), E.OK)
        lib.torch_engine_close(handle)


class Basic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = Running()

    @classmethod
    def tearDownClass(cls):
        cls.s.close()

    def test_health_and_models(self):
        self.assertEqual(self.s.request("GET", "/health")[0], 200)
        status, text = self.s.request("GET", "/v1/models")
        self.assertEqual((status, json.loads(text)["data"][0]["id"]), (200, "test-model"))

    def test_answer_and_usage(self):
        ids = answer("Hello, world! 你好 👍🏽 and café.")
        status, r = self.s.chat({"reasoning_effort": "none"})
        self.assertEqual(status, 200, r)
        m = r["choices"][0]
        self.assertEqual(m["message"]["content"], "Hello, world! 你好 👍🏽 and café.")
        self.assertEqual(m["finish_reason"], "stop")
        prompt, stable = CHAT.prompt(USER, False, None)
        self.assertEqual(last_ids(), prompt)
        self.assertEqual(STUB.torch_stub_last_stable(), stable)
        self.assertEqual(r["usage"]["prompt_tokens"], len(prompt))
        self.assertEqual(r["usage"]["completion_tokens"], len(ids))
        self.assertNotIn("reasoning_content", m["message"])
        t, torch = r["timings"], r["torch"]
        self.assertEqual((t["cache_n"], t["cache_n"] + t["prompt_n"], t["predicted_n"]),
                         (torch["cached_tokens"], len(prompt), len(ids)))
        self.assertEqual((t["prompt_per_second"], t["predicted_per_second"]),
                         (torch["prompt_tokens_per_second"], torch["decode_tokens_per_second"]))
        self.assertAlmostEqual(t["prompt_ms"], torch["prompt_seconds"] * 1000, delta=0.1)
        self.assertAlmostEqual(t["predicted_ms"], torch["decode_seconds"] * 1000, delta=0.1)

    def test_race_shape_render(self):
        # reasoning_effort "none" is thinking off: the prompt ends with the empty think block
        answer("ok")
        self.s.chat({"reasoning_effort": "none", "temperature": 0})
        tail = generation_prompt(False)
        self.assertEqual(last_ids()[-len(tail):], tail)
        self.assertIn(END_THINK, tail)  # the empty think block
        self.assertEqual(last_params().sample, 0)

    def test_stream_equals_complete(self):
        answer("Streaming ", "text with ", "emoji 🎉🎉 and 中文 characters.")
        _, whole = self.s.chat({"reasoning_effort": "none", "seed": 3})
        status, text = self.s.chat({"reasoning_effort": "none", "seed": 3, "stream": True,
                                    "stream_options": {"include_usage": True}})
        self.assertEqual(status, 200)
        evs, _ = events(text)
        self.assertEqual(evs[0]["choices"][0]["delta"], {"role": "assistant", "content": ""})
        self.assertEqual(evs[-1], "[DONE]")
        self.assertEqual(evs[-2]["choices"], [])
        self.assertEqual(evs[-2]["usage"], whole["usage"])
        self.assertEqual(evs[-3]["choices"][0]["finish_reason"], "stop")
        self.assertEqual((evs[-3]["timings"].keys(), evs[-3]["timings"]["predicted_n"]),
                         (whole["timings"].keys(), whole["timings"]["predicted_n"]))
        text = "".join(e["choices"][0]["delta"].get("content", "") for e in evs[1:-2] if e["choices"])
        self.assertEqual(text, whole["choices"][0]["message"]["content"])

    def test_thinking(self):
        reasoning = CHAT.encode("Let me think about it.\n")
        answer(*reasoning, END_THINK, "\n\nThe answer is Paris.")
        status, r = self.s.chat({})  # thinking on by default
        self.assertEqual(status, 200, r)
        m = r["choices"][0]["message"]
        self.assertEqual((m["reasoning_content"], m["content"]), ("Let me think about it.", "The answer is Paris."))
        self.assertEqual(r["usage"]["completion_tokens_details"]["reasoning_tokens"], len(reasoning) + 1)
        tail = generation_prompt(True)  # the model writes the rest
        self.assertEqual((last_ids()[-len(tail):], END_THINK in tail), (tail, False))

    def test_reasoning_object(self):
        # reasoning {enabled, effort}: another spelling of reasoning_effort, which wins when both are given
        for body, like in [({"reasoning": {"enabled": False}}, {"reasoning_effort": "none"}),
                           ({"reasoning": {"enabled": True, "effort": "none"}}, {"reasoning_effort": "none"}),
                           ({"reasoning": {"effort": "low", "max_tokens": 100}}, {"reasoning_effort": "low"}),
                           ({"reasoning": {"enabled": True}}, {}),
                           ({"reasoning": {"enabled": False}, "reasoning_effort": "medium"},
                            {"reasoning_effort": "medium"})]:
            answer("ok")
            self.assertEqual(self.s.chat(like)[0], 200)
            want = last_ids()
            self.assertEqual(self.s.chat(body)[0], 200)
            self.assertEqual(last_ids(), want, body)
        for body, param in [({"reasoning": {"enabled": "no"}}, "reasoning"), ({"reasoning": "low"}, "reasoning"),
                            ({"reasoning": {"effort": "huge"}}, "reasoning.effort"),
                            ({"reasoning": {"max_tokens": 0}}, "reasoning.max_tokens"),
                            ({"reasoning": {"max_tokens": "8k"}, "reasoning_effort": "low"}, "reasoning.max_tokens")]:
            status, r = self.s.chat(body)
            self.assertEqual((status, r["error"]["param"]), (400, param), body)

    def test_reasoning_limit(self):
        # reached: the server drops the rest of that window, writes the end, and a second engine call goes on; the cut
        # is at the limit whatever the windows' widths
        thought, end = CHAT.encode("One two three four five six seven eight")[:6], CHAT.encode("\n") + [END_THINK]
        ids = answer(*thought, *end, "Paris.")
        for stream in (False, True):
            before = STUB.torch_stub_requests()
            status, r = self.s.chat({"reasoning": {"max_tokens": 6}, "max_tokens": 200, "stream": stream,
                                     "stream_options": {"include_usage": True}, "torch": {"speculative": stream}})
            self.assertEqual((status, STUB.torch_stub_requests() - before), (200, 2), r)
            self.assertEqual(last_ids()[-len(thought + end):], thought + end)
            self.assertEqual(last_params().max_tokens, 200 - len(thought + end))
            if stream:
                evs, _ = events(r)
                deltas = [e["choices"][0] for e in evs[:-1] if e["choices"]]
                message = {k: "".join(d["delta"].get(k, "") for d in deltas) for k in ("content", "reasoning_content")}
                finish, usage, torch = deltas[-1]["finish_reason"], evs[-2]["usage"], evs[-3]["torch"]
            else:
                message, finish, usage = r["choices"][0]["message"], r["choices"][0]["finish_reason"], r["usage"]
                torch = r["torch"]
            self.assertEqual((message["content"], finish), ("Paris.", "stop"))
            self.assertEqual(message["reasoning_content"].strip(), CHAT.decode(thought))
            self.assertEqual((usage["completion_tokens"], usage["completion_tokens_details"]["reasoning_tokens"]),
                             (len(ids), len(thought + end)))
            # the speed counts the tokens of the answer, not those dropped at the cut
            self.assertEqual(round(torch["decode_tokens_per_second"] * torch["decode_seconds"]), len(ids))
        # no room left for an answer: as when the reasoning takes max_tokens
        _, r = self.s.chat({"reasoning": {"max_tokens": 6}, "max_tokens": len(thought + end)})
        self.assertEqual((r["choices"][0]["finish_reason"], r["choices"][0]["message"]["content"],
                          r["usage"]["completion_tokens"]), ("length", "", len(thought)))

    def test_reasoning_limit_continues_the_slot(self):
        # the second call after a cut passes continues too, and the prompt chunks still end where the next turn starts
        answer(*CHAT.encode("One two three four five six seven eight nine ten"), END_THINK, "Paris.")
        _, r = self.s.chat({"reasoning": {"max_tokens": 4}})
        self.assertEqual((last_params().continues, STUB.torch_stub_last_stable()), (1, r["torch"]["stable_tokens"]))

    def test_reasoning_limit_not_reached(self):
        reasoning = CHAT.encode("Let me think about it.\n")
        answer(*reasoning, END_THINK, "\n\nThe answer is Paris, the capital of France since long ago.")
        plain = self.s.chat({"seed": 1})[1]["choices"][0]
        for body in ({"reasoning": {"max_tokens": len(reasoning) + 1}},  # a longer answer does not count
                     {"reasoning": {"max_tokens": len(reasoning)}},  # </think> right after the limit: the model's own
                     {"reasoning": {"max_tokens": len(reasoning)}, "torch": {"speculative": False}},  # in the next window
                     {"reasoning": {"max_tokens": 1}, "chat_template_kwargs": {"enable_thinking": False}}):
            before = STUB.torch_stub_requests()
            _, r = self.s.chat({"seed": 1} | body)
            self.assertEqual(STUB.torch_stub_requests() - before, 1, body)
            if "chat_template_kwargs" not in body:
                self.assertEqual(r["choices"][0], plain)
        answer(*reasoning)  # the model ends its turn inside the reasoning: nothing is written after it
        for limit in (len(reasoning), len(reasoning) + 1):
            before = STUB.torch_stub_requests()
            _, r = self.s.chat({"reasoning": {"max_tokens": limit}})
            self.assertEqual((STUB.torch_stub_requests() - before, r["choices"][0]["message"]["content"]), (1, ""))

    def test_stop_string_across_windows(self):
        ids = answer("one two three STOP_HERE four five six")
        status, r = self.s.chat({"reasoning_effort": "none", "stop": ["STOP_HERE", "never"]})
        self.assertEqual(status, 200, r)
        self.assertEqual(r["choices"][0]["message"]["content"], "one two three ")
        self.assertEqual(r["choices"][0]["finish_reason"], "stop")
        upto = next(i for i in range(len(ids)) if "STOP_HERE" in CHAT.decode(ids[: i + 1])) + 1
        self.assertEqual(r["usage"]["completion_tokens"], upto)
        self.assertTrue(STUB.torch_stub_last_stopped())
        self.assertLess(STUB.torch_stub_last_generated(), len(ids))

    def test_length(self):
        answer("a b c d e f g h i j k l m n o p")
        _, r = self.s.chat({"reasoning_effort": "none", "max_tokens": 3, "temperature": 0})
        self.assertEqual((r["choices"][0]["finish_reason"], r["usage"]["completion_tokens"]), ("length", 3))

    def test_sampling_parameters(self):
        answer("x")
        _, r = self.s.chat({"reasoning_effort": "none"})
        p = last_params()
        self.assertEqual((p.sample, p.top_k, round(p.top_p, 2), p.temperature), (1, 20, 0.95, 1.0))
        self.assertTrue(p.has_seed and r["torch"]["seed"] == p.seed)  # a new seed, returned
        _, r = self.s.chat({"reasoning_effort": "none", "seed": 42, "temperature": 0.7, "top_k": 5, "min_p": 0.1,
                            "presence_penalty": 1.5, "frequency_penalty": 0.5, "repetition_penalty": 1.1})
        p = last_params()
        self.assertEqual((p.seed, p.top_k, round(p.min_p, 2), round(p.repetition_penalty, 2)), (42, 5, 0.1, 1.1))
        self.assertEqual(r["torch"]["seed"], 42)
        self.s.chat({"reasoning_effort": "none", "temperature": 0, "presence_penalty": 1.0})
        self.assertEqual((last_params().sample, last_params().temperature), (1, 0.0))  # greedy with penalties
        self.assertEqual(list(last_params().stop_ids[:2]), [248044, 248046])

    def test_speculative_switch(self):
        answer("x")
        self.s.chat({"reasoning_effort": "none"})
        self.assertEqual(last_params().speculative, 1)
        _, r = self.s.chat({"reasoning_effort": "none", "torch": {"speculative": False, "token_ids": True}})
        self.assertEqual(last_params().speculative, 0)
        self.assertEqual(r["torch"]["token_ids"], CHAT.encode("x") + [IM_END])

    def test_long_copy_for_buffered_greedy_text(self):
        answer("x")
        use = {"torch": {"long_copy": True}}
        tool = {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object", "properties": {}}}}
        for fields, expected in [({}, 1), (use, 2), (use | {"stream": True}, 1), (use | {"stop": ["END"]}, 1),
                                 (use | {"temperature": 0.7}, 1), (use | {"tools": [tool]}, 1),
                                 ({"torch": {"long_copy": True, "speculative": False}}, 0)]:
            with self.subTest(fields=fields):
                status, _ = self.s.chat({"reasoning_effort": "none", "temperature": 0} | fields)
                self.assertEqual(status, 200)
                self.assertEqual(last_params().speculative, expected)
        status, response = self.s.chat({"torch": {"long_copy": "false"}})
        self.assertEqual(status, 400)
        self.assertEqual(response["error"]["param"], "torch")

    def test_session(self):
        answer("Paris.")
        _, r1 = self.s.chat({"reasoning_effort": "none"})
        history = USER + [{"role": "assistant", "content": "Paris."}, {"role": "user", "content": "And Germany?"}]
        _, r2 = self.s.chat({"reasoning_effort": "none", "messages": history})
        self.assertEqual(r2["usage"]["prompt_tokens_details"]["cached_tokens"], r1["torch"]["stable_tokens"])
        self.assertGreater(r1["torch"]["stable_tokens"], 0)

    def test_message_shapes(self):
        answer("ok")
        parts = [{"role": "developer", "content": "Be brief."},
                 {"role": "user", "content": [{"type": "text", "text": "Hi"}, {"type": "text", "text": "there"}]},
                 {"role": "assistant", "content": None}, {"role": "user", "content": "Again"}]
        status, r = self.s.chat({"messages": parts, "max_completion_tokens": 2, "user": "u", "store": False,
                                 "metadata": {}, "logit_bias": {}, "model": "anything"})
        self.assertEqual(status, 200, r)
        self.assertEqual(r["model"], "test-model")

    def test_refused(self):
        for body, param in [({"tools": [{"type": "function"}]}, "tools[0]"), ({"n": 129}, "n"),
                            ({"n": 5, "temperature": 1}, "n"),  # sampled: at most the queue's 4
                            ({"response_format": {"type": "xml"}}, "response_format"),
                            ({"logprobs": 1}, "logprobs"), ({"top_logprobs": 2}, "top_logprobs"),
                            ({"temperature": 3}, "temperature"),
                            ({"top_p": 0}, "top_p"), ({"seed": -1}, "seed"), ({"stop": [""]}, "stop"),
                            ({"reasoning_effort": "huge"}, "reasoning_effort"),
                            ({"max_tokens": 5000}, "max_tokens"),
                            ({"messages": [{"role": "user", "content": [{"type": "image_url"}]}]}, "messages[0].content"),
                            ({"messages": [{"role": "tool", "content": "x"}]}, "messages[0]")]:
            status, r = self.s.chat(body)
            self.assertEqual((status, r["error"]["param"]), (400, param), body)
        for body in ({"max_tokens": 5000}, {"messages": [{"role": "user", "content": "word " * 5000}]}):
            status, r = self.s.chat(body)
            self.assertEqual((status, r["error"]["code"]), (400, "context_length_exceeded"))
            self.assertIn("exceeds the available context size", r["error"]["message"])  # what agent clients look for
        self.assertEqual(self.s.request("POST", "/v1/chat/completions", {"messages": USER},
                                        {"Content-Type": "text/plain"})[0], 415)
        self.assertEqual(self.s.request("POST", "/v1/chat/completions", {"messages": USER},
                                        {"Host": "evil.example:80"})[0], 403)
        self.assertEqual(self.s.request("POST", "/v1/embeddings", {"input": "x"})[0], 404)
        self.assertEqual(self.s.request("POST", "/v1/chat/completions", raw=b"{not json")[0], 400)

    def test_detokenizer_equals_library(self):
        goldens = json.loads((ROOT / "tests" / "fixtures" / "tokenizer_goldens.json").read_text(encoding="utf-8"))
        added = CHAT.tokenizer.get_added_tokens_decoder()
        control = {i for i, t in added.items() if t.special and t.content not in TEXT_TAGS}  # format tags stay text
        for g in goldens["texts"]:
            out = Output(CHAT, False, [])
            text = "".join(out.feed(t)["content"] for t in g["ids"]) + out.finish()["content"]
            want = CHAT.tokenizer.decode([t for t in g["ids"] if t not in control], skip_special_tokens=False)
            want = want.lstrip("\n")
            if any(t in (248068, 248069) for t in g["ids"]):  # think ids switch channels; compare the rest
                continue
            self.assertEqual(text, want, g["text"][:40])


class LogitBias(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = Running()

    @classmethod
    def tearDownClass(cls):
        cls.s.close()

    def bias(self):
        ids, values = (ctypes.c_int32 * 2048)(), (ctypes.c_float * 2048)()
        n = STUB.torch_stub_last_bias(ids, values, 2048)
        return [(ids[i], values[i]) for i in range(n)]

    def test_absent_or_empty_changes_nothing(self):
        answer("x")
        for body in ({}, {"logit_bias": None}, {"logit_bias": {}}, {"logit_bias": {"5": 0}}):
            status, r = self.s.chat({"reasoning_effort": "none"} | body)
            self.assertEqual(status, 200, r)
            self.assertEqual((last_params().n_logit_bias, last_params().speculative), (0, 1), body)
            self.assertTrue(r["torch"]["speculative"])

    def test_bias_reaches_the_engine(self):
        answer("x")
        status, r = self.s.chat({"reasoning_effort": "none", "logit_bias": {"100": 5.5, "7": -100, "3": 0}})
        self.assertEqual(status, 200, r)
        self.assertEqual(self.bias(), [(7, -100.0), (100, 5.5)])
        self.assertEqual(last_params().speculative, 0)  # one token a window
        self.assertFalse(r["torch"]["speculative"])
        self.s.chat({"reasoning_effort": "none", "logit_bias": {str(i): 1 for i in range(1024)}})
        self.assertEqual(len(self.bias()), 1024)

    def test_refused(self):
        vocab = len(CHAT.bytes)
        for bias in ([1], "x", {"-1": 1}, {"01": 1}, {"x": 1}, {"5": 101}, {"5": -100.5}, {"5": True}, {"5": "1"},
                     {str(vocab): 1}, {str(i): 1 for i in range(1025)}):
            status, r = self.s.chat({"logit_bias": bias})
            self.assertEqual((status, r["error"]["param"]), (400, "logit_bias"), bias)


class Metrics(unittest.TestCase):
    def test_off_by_default(self):
        s = Running()
        try:
            self.assertEqual(s.request("GET", "/metrics")[0], 404)
        finally:
            s.close()

    def test_counters_and_gauges(self):
        s = Running(slots=2, metrics=True)
        try:
            ids = answer("A secret answer.")
            self.assertEqual(s.chat({"reasoning_effort": "none", "temperature": 0})[0], 200)
            self.assertEqual(s.chat({"temperature": 9})[0], 400)
            self.assertEqual(s.request("POST", "/v1/completions", {"prompt": "A secret prompt", "temperature": 0,
                                                                   "max_tokens": 100})[0], 200)
            status, text = s.request("GET", "/metrics")
            self.assertEqual(status, 200)
            values = {line.rsplit(" ", 1)[0]: float(line.rsplit(" ", 1)[1]) for line in text.splitlines()
                      if line and not line.startswith("#")}
            prompt = len(CHAT.prompt(USER, False, None)[0]) + len(CHAT.encode("A secret prompt"))
            self.assertEqual(values, values | {
                'torch_requests_total{endpoint="chat",code="200"}': 1,
                'torch_requests_total{endpoint="chat",code="400"}': 1,
                'torch_requests_total{endpoint="completions",code="200"}': 1,
                'torch_engine_runs_total{status="ok"}': 2, "torch_prompt_tokens_total": prompt,
                "torch_generated_tokens_total": 2 * len(ids), "torch_slots": 2, "torch_slots_busy": 0,
                "torch_queue_length": 0})
            self.assertGreater(values["torch_decode_seconds_total"], 0)
            self.assertNotIn("secret", text)  # numbers only
        finally:
            s.close()


class Choices(unittest.TestCase):
    """n > 1: choice i is the request alone, with seed + i when sampled."""

    def test_greedy_choices_are_one_run(self):
        s = Running()
        try:
            ids = answer("Same every time.")
            before = STUB.torch_stub_requests()
            status, r = s.chat({"reasoning_effort": "none", "temperature": 0, "n": 3})
            self.assertEqual(status, 200, r)
            self.assertEqual(STUB.torch_stub_requests() - before, 1)
            self.assertEqual([c["index"] for c in r["choices"]], [0, 1, 2])
            self.assertEqual({c["message"]["content"] for c in r["choices"]}, {"Same every time."})
            self.assertEqual(r["usage"]["completion_tokens"], 3 * len(ids))
            self.assertEqual(r["usage"]["total_tokens"], r["usage"]["prompt_tokens"] + 3 * len(ids))
            _, one = s.chat({"reasoning_effort": "none", "temperature": 0})
            self.assertEqual(r["choices"][0], one["choices"][0])
        finally:
            s.close()

    def test_sampled_choices_take_seed_plus_i(self):
        s = Running()
        try:
            ids = answer("Sampled.")
            before = STUB.torch_stub_requests()
            status, r = s.chat({"reasoning_effort": "none", "seed": (1 << 64) - 2, "n": 3})
            self.assertEqual(status, 200, r)
            self.assertEqual(STUB.torch_stub_requests() - before, 3)
            self.assertEqual(r["torch"]["seeds"], [(1 << 64) - 2, (1 << 64) - 1, 0])  # mod 2^64
            self.assertEqual(last_params().seed, 0)  # one slot: the choices in order
            self.assertEqual([c["index"] for c in r["choices"]], [0, 1, 2])
            self.assertEqual(r["usage"]["completion_tokens"], 3 * len(ids))
            _, r = s.chat({"reasoning_effort": "none", "n": 2})  # no seed: a new one, choice 1 the next
            self.assertEqual(r["torch"]["seeds"][1], (r["torch"]["seeds"][0] + 1) % (1 << 64))
        finally:
            s.close()

    def test_stream_choices(self):
        s = Running()
        try:
            ids = answer("Streamed ", "choices.")
            for body in ({"temperature": 0}, {"seed": 9}):
                status, text = s.chat({"reasoning_effort": "none", "n": 2, "stream": True,
                                       "stream_options": {"include_usage": True}} | body)
                self.assertEqual(status, 200)
                evs, _ = events(text)
                self.assertEqual((evs[-1], evs.count("[DONE]")), ("[DONE]", 1))
                self.assertEqual(evs[-2]["usage"]["completion_tokens"], 2 * len(ids))
                for i in (0, 1):
                    mine = [c for e in evs[:-2] for c in e["choices"] if c["index"] == i]
                    self.assertEqual("".join(c["delta"].get("content", "") for c in mine), "Streamed choices.")
                    self.assertEqual([c["finish_reason"] for c in mine if c["finish_reason"]], ["stop"])
        finally:
            s.close()

    def test_sampled_choices_use_free_slots(self):
        s = Running(delay_ms=60, slots=2)
        try:
            answer(*["word "] * 30)
            started = time.monotonic()
            self.assertEqual(s.chat({"reasoning_effort": "none", "seed": 1})[0], 200)
            alone = time.monotonic() - started
            started = time.monotonic()
            status, r = s.chat({"reasoning_effort": "none", "seed": 1, "n": 2})
            self.assertEqual((status, len(r["choices"])), (200, 2))
            self.assertLess(time.monotonic() - started, 1.5 * alone)
        finally:
            s.close()


class Limits(unittest.TestCase):
    def test_api_key(self):
        s = Running(api_key="k1")
        try:
            answer("x")
            self.assertEqual(s.chat({"reasoning_effort": "none"})[0], 401)
            self.assertEqual(s.chat({"reasoning_effort": "none"}, headers={"Authorization": "Bearer k1"})[0], 200)
        finally:
            s.close()

    def test_max_tokens_default(self):
        # without max_tokens: what the context has left, or --max-tokens-default when it is smaller
        for default, want in ((None, lambda n: 4096 - n), (100, lambda n: 100)):
            s = Running(max_tokens=default)
            try:
                answer("x")
                _, r = s.chat({"reasoning_effort": "none"})
                self.assertEqual(last_params().max_tokens, want(r["usage"]["prompt_tokens"]))
            finally:
                s.close()

    def test_queue_full(self):
        s = Running(delay_ms=40, queue=1)
        try:
            answer(*["word "] * 40)
            results = []
            threads = [threading.Thread(target=lambda: results.append(s.chat({"reasoning_effort": "none"})[0]))
                       for _ in range(4)]
            for t in threads:
                t.start()
                time.sleep(0.05)
            for t in threads:
                t.join()
            self.assertIn(429, results)
            self.assertIn(200, results)
        finally:
            s.close()

    def test_slots_run_requests_at_once(self):
        # two slots: two requests at once take about one's time, not two
        s = Running(delay_ms=60, slots=2)
        try:
            answer(*["word "] * 30)
            started = time.monotonic()
            self.assertEqual(s.chat({"reasoning_effort": "none"})[0], 200)
            alone = time.monotonic() - started
            results = []
            threads = [threading.Thread(target=lambda: results.append(s.chat({"reasoning_effort": "none"})[0]))
                       for _ in range(2)]
            started = time.monotonic()
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual(results, [200, 200])
            self.assertLess(time.monotonic() - started, 1.5 * alone)
        finally:
            s.close()

    def test_slot_contexts(self):
        # one context per slot (ABI 6): the slots are as many, and a request may hold the largest
        s = Running(contexts=[4096, 2048, 2048])
        try:
            self.assertEqual((s.engine.slots, s.engine.context), (3, 4096))
            self.assertEqual(s.chat({"reasoning_effort": "none"})[0], 200)
        finally:
            s.close()
        # paged KV: the pool's size reaches the engine with the options of ABI 7
        s = Running(contexts=[4096, 4096], kv_tokens=4096)
        try:
            self.assertEqual(s.chat({"reasoning_effort": "none"})[0], 200)
        finally:
            s.close()


class Disconnects(unittest.TestCase):
    def setUp(self):
        self.s = Running(delay_ms=30, window=2, prefill=16)

    def tearDown(self):
        self.s.close()

    def _post(self, body):
        data = json.dumps(body).encode()
        sock = socket.create_connection(("127.0.0.1", self.s.port))
        sock.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                     b"Content-Length: %d\r\n\r\n%s" % (len(data), data))
        return sock

    def _wait_done(self, before):
        """Until the request reached the engine and the engine is idle again."""
        for _ in range(500):
            if STUB.torch_stub_requests() > before and not STUB.torch_stub_running():
                return
            time.sleep(0.01)
        self.fail("the request did not finish")

    def test_stream_disconnect_stops_within_a_window(self):
        ids = answer(*["token "] * 200)
        before = STUB.torch_stub_requests()
        sock = self._post({"messages": USER, "reasoning_effort": "none", "stream": True})
        got = b""
        while got.count(b"data: ") < 4:
            got += sock.recv(65536)
        sock.close()
        self._wait_done(before)
        self.assertTrue(STUB.torch_stub_last_cancelled() or STUB.torch_stub_last_stopped())
        self.assertLess(STUB.torch_stub_last_generated(), len(ids) // 4)

    def test_prefill_disconnect_without_streaming(self):
        long = [{"role": "user", "content": "word " * 600}]
        answer("x")
        before = STUB.torch_stub_requests()
        sock = self._post({"messages": long, "reasoning_effort": "none"})
        time.sleep(0.1)
        sock.close()
        self._wait_done(before)
        self.assertTrue(STUB.torch_stub_last_cancelled())
        self.assertEqual(STUB.torch_stub_last_generated(), 0)

    def test_prefill_keepalive_comments(self):
        long = [{"role": "user", "content": "word " * 300}]
        answer("x")
        status, text = self.s.request("POST", "/v1/chat/completions",
                                      {"messages": long, "reasoning_effort": "none", "stream": True})
        evs, comments = events(text)
        self.assertEqual(status, 200)
        self.assertTrue(comments and comments[0].startswith(": prefill "), comments[:2])
        self.assertEqual(evs[-1], "[DONE]")


if __name__ == "__main__":
    unittest.main()

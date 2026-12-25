"""JSON answers in torch_server (response_format): requests, the engine's mask (the stub draws only what it allows) and
answer shapes, against the stub engine and the real exported tokenizer (run as test_server.py says)."""
import ctypes
import json
import unittest

import test_server as T
from test_server import IM_END, Running, answer, events, last_ids, last_params
from torch_server.chat import END_THINK, THINK, TOOL_CALL
from torch_server.grammar import Constraint

PERSON = {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer", "minimum": 0},
                                           "tags": {"type": "array", "items": {"type": "string"}}},
          "required": ["name", "age", "tags"], "additionalProperties": False}
COLOR = {"type": "object", "properties": {"color": {"enum": ["red", "green"]}}, "required": ["color"],
         "additionalProperties": False}
OFF = {"reasoning_effort": "none"}


def setUpModule():
    T.setUpModule()


def schema(s, strict=True):
    return {"response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": s, "strict": strict}}}


class Answers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = Running()

    @classmethod
    def tearDownClass(cls):
        cls.s.close()

    def chat(self, body):
        status, r = self.s.chat(OFF | body)
        self.assertEqual(status, 200, r)
        return r["choices"][0], r

    def test_an_answer_that_follows_the_schema_passes_whole(self):
        text = '{"name": "Zoë \\"Z\\" Smith", "age": 7, "tags": ["café", "你好 👍", "a\\nb"]}'
        ids = answer(text)
        c, r = self.chat(schema(PERSON) | {"temperature": 0})
        self.assertEqual((c["message"]["content"], c["finish_reason"]), (text, "stop"))
        self.assertEqual(T.STUB.torch_stub_last_refused(), 0)  # every token, the end one too, was allowed
        self.assertEqual(r["usage"]["completion_tokens"], len(ids))
        p = last_params()
        self.assertTrue(p.allowed)
        self.assertEqual((p.speculative, p.sample, r["torch"]["speculative"], r["torch"]["tokens_per_window"]),
                         (0, 0, False, 1.0))

    def test_the_mask_steers_a_wrong_answer(self):
        answer('{"color": "blue"}')
        c, _ = self.chat(schema(COLOR))
        self.assertGreater(T.STUB.torch_stub_last_refused(), 0)
        self.assertIn(json.loads(c["message"]["content"])["color"], ("red", "green"))
        self.assertEqual(c["finish_reason"], "stop")
        self.assertEqual(last_params().sample, 1)  # sampled as asked

    def test_any_object(self):
        answer("Sure! {}")
        c, _ = self.chat({"response_format": {"type": "json_object"}, "max_tokens": 40})
        self.assertTrue(c["message"]["content"].startswith("{"))  # never the prose before it
        answer('{"a": [1, 2.5e3, true, null], "b": {}}')
        c, _ = self.chat({"response_format": {"type": "json_object"}})
        self.assertEqual(json.loads(c["message"]["content"]), {"a": [1, 2500.0, True, None], "b": {}})
        self.assertEqual(T.STUB.torch_stub_last_refused(), 0)

    def test_tags_are_never_drawn_inside_json(self):
        # <think> inside a string: Qwen3.8's tokenizer has it as text, which the grammar would take; the server never
        # allows the ids it reads as tags, so the lowest allowed id comes instead
        answer('{"a": "', THINK, 'x"}')
        c, _ = self.chat({"response_format": {"type": "json_object"}})
        self.assertEqual((c["message"]["content"], T.STUB.torch_stub_last_refused()), ('{"a": "!x"}', 1))

    def test_stream_equals_complete(self):
        answer('{"name": "Ada", "age": 36, "tags": ["math"]}')
        c, whole = self.chat(schema(PERSON) | {"seed": 4})
        status, text = self.s.chat(OFF | schema(PERSON) | {"seed": 4, "stream": True,
                                                            "stream_options": {"include_usage": True}})
        evs, _ = events(text)
        self.assertEqual("".join(e["choices"][0]["delta"].get("content", "") for e in evs[1:-2] if e["choices"]),
                         c["message"]["content"])
        self.assertEqual((evs[-3]["choices"][0]["finish_reason"], evs[-2]["usage"]), ("stop", whole["usage"]))

    def test_max_tokens_cuts_the_json(self):
        answer('{"name": "Ada", "age": 36, "tags": ["math"]}')
        c, r = self.chat(schema(PERSON) | {"max_tokens": 3})
        self.assertEqual((c["finish_reason"], r["usage"]["completion_tokens"]), ("length", 3))

    def test_strict_and_lenient_schemas(self):
        secret = {"type": "object", "properties": {"p": {"type": "string", "format": "password"}}, "required": ["p"]}
        answer('{"p": "hunter2"}')
        c, _ = self.chat(schema(secret, strict=False))  # an unknown format is ignored
        self.assertEqual(c["message"]["content"], '{"p": "hunter2"}')
        status, r = self.s.chat(OFF | schema(secret))  # strict: refused, with the grammar's reason
        self.assertEqual((status, r["error"]["param"]), (400, "response_format"))
        self.assertIn("password", r["error"]["message"])

    def test_a_grammar_that_fails_is_an_error(self):
        answer('{"a": 1}')  # {"$ref": "#"} compiles but allows no token: an error, never JSON cut short
        with self.assertLogs("torch_server", "ERROR") as logs:
            status, r = self.s.chat(OFF | schema({"$ref": "#"}))
        self.assertEqual((status, r["error"]["type"]), (500, "server_error"))
        self.assertNotIn("$ref", "".join(logs.output))  # the schema stays out of the log

    def test_text_and_refused_shapes(self):
        answer("plain")
        for fmt in (None, {"type": "text"}):
            c, _ = self.chat({"response_format": fmt})
            self.assertEqual(c["message"]["content"], "plain")
            self.assertFalse(last_params().allowed)
        for body in ({"response_format": {"type": "json_schema"}}, {"response_format": {"type": "xml"}},
                     {"response_format": "json"}, schema({"type": "integer", "minimum": 5, "maximum": 3})):
            status, r = self.s.chat(OFF | body)
            self.assertEqual((status, r["error"]["param"]), (400, "response_format"), body)

    def test_thinking_comes_first(self):
        # the reasoning with drafts up to </think>, then the template's gap and the JSON one token at a time
        gap = T.CHAT.content_gap
        ids = answer("Red is warmer.", END_THINK, *([gap] if gap else []), '{"color": "red"}')
        for stream in (False, True):
            status, r = self.s.chat(schema(COLOR) | {"stream": stream, "seed": 3, "max_tokens": 100,
                                                     "stream_options": {"include_usage": True}})
            self.assertEqual(status, 200, r)
            if stream:
                evs, _ = events(r)
                text = {k: "".join(e["choices"][0]["delta"].get(k, "") for e in evs if isinstance(e, dict) and e.get("choices"))
                        for k in ("content", "reasoning_content")}
                usage, finish = evs[-2]["usage"], evs[-3]["choices"][0]["finish_reason"]
            else:
                c = r["choices"][0]
                text, usage, finish = c["message"], r["usage"], c["finish_reason"]
            self.assertEqual((text["reasoning_content"], text["content"], finish),
                             ("Red is warmer.", '{"color": "red"}', "stop"))
            self.assertEqual((usage["completion_tokens"], T.STUB.torch_stub_last_refused()), (len(ids), 0))
        p = last_params()  # the JSON's call
        self.assertTrue(p.allowed)
        self.assertEqual(p.speculative, 0)
        start = len(T.CHAT.encode("Red is warmer.")) + 1 + len(T.CHAT.encode(gap))
        self.assertEqual(last_ids()[-start:], ids[:start])  # the reasoning read in again, with the gap
        status, r = self.s.chat(schema(COLOR) | {"max_tokens": 3})  # no room after the reasoning
        self.assertEqual((r["choices"][0]["finish_reason"], r["choices"][0]["message"]["content"]), ("length", ""))
        answer("Red is warmer.")  # the turn ends inside the reasoning: no JSON either
        status, r = self.s.chat(schema(COLOR))
        c = r["choices"][0]
        self.assertEqual((c["finish_reason"], c["message"]["reasoning_content"], c["message"]["content"]),
                         ("stop", "Red is warmer.", ""))

    def test_thinking_limit(self):
        # the limit's end, then the template's gap (none in some templates) and the JSON, still held to its grammar
        end, thought = T.CHAT.encode("\n") + [END_THINK], T.CHAT.encode("Red is warmer than green.")[:4]
        self.addCleanup(setattr, T.CHAT, "content_gap", T.CHAT.content_gap)
        for gap in (T.CHAT.content_gap, ""):
            T.CHAT.content_gap = gap
            written = end + T.CHAT.encode(gap)
            for limit, before in ((4, thought + written), (100, thought + [END_THINK] + T.CHAT.encode(gap))):
                answer(*before, '{"color": "red"}')
                status, r = self.s.chat(schema(COLOR) | {"reasoning": {"max_tokens": limit}})
                self.assertEqual((status, r["choices"][0]["message"]["content"]), (200, '{"color": "red"}'), r)
                self.assertEqual(last_ids()[-len(before):], before)
                self.assertTrue(last_params().allowed)

    def test_with_tools_a_call_or_the_json(self):
        tool = {"type": "function", "function": {"name": "get_weather", "parameters": {
            "type": "object", "properties": {"city": {"type": "string"}}}}}
        call = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"
        brace, sure = T.CHAT.encode("{")[0], T.CHAT.encode("Sure")[0]
        for unmasked in (TOOL_CALL, brace, sure):  # the model's own token decides: a call, the JSON, or held back
            g = Constraint(T.CHAT.tokenizer_file, COLOR, True, calls=True)
            words = g.bytes // 4
            bits = (ctypes.c_uint32 * words)()
            self.assertFalse(g.allowed(bits, words, unmasked))
            ones = sum(bin(w).count("1") for w in bits)
            self.assertEqual(bits[unmasked // 32] >> unmasked % 32 & 1, 1)
            self.assertEqual((ones == 1, g.calls), (unmasked != brace, unmasked != brace), unmasked)
        g = Constraint(T.CHAT.tokenizer_file, COLOR, True, calls=True)
        for _ in range(64):  # a preface of 64 tokens, then no call: stop, and the answer becomes the JSON
            self.assertFalse(g.allowed(bits, words, sure))
            g.consume(sure)
        self.assertTrue(g.allowed(bits, words, sure))
        self.assertEqual((g.again(), g.calls, g.again()), (True, False, False))
        body = schema(COLOR) | {"tools": [tool]}
        answer(call)  # a call, unconstrained after its first token
        c, _ = self.chat(body)
        self.assertEqual((c["finish_reason"], c["message"]["tool_calls"][0]["function"]["arguments"],
                          T.STUB.torch_stub_last_refused()), ("tool_calls", '{"city": "Paris"}', 0))
        answer('{"color": "red"}')  # or the JSON
        c, _ = self.chat(body)
        self.assertEqual((c["finish_reason"], c["message"]["content"], c["message"].get("tool_calls")),
                         ("stop", '{"color": "red"}', None))
        for preface in ("Let me check the weather.\n\n", "\n\n"):  # a call after a preface: calls, without it
            for stream in (False, True):
                ids = answer(preface + call)
                status, r = self.s.chat(OFF | body | {"stream": stream, "torch": {"token_ids": True}})
                if stream:
                    evs, _ = events(r)
                    deltas = [e["choices"][0] for e in evs if isinstance(e, dict) and e.get("choices")]
                    self.assertEqual(("".join(d["delta"].get("content") or "" for d in deltas),
                                      deltas[-1]["finish_reason"]), ("", "tool_calls"))
                else:
                    c = r["choices"][0]
                    self.assertEqual((c["finish_reason"], c["message"]["content"], r["torch"]["token_ids"],
                                      T.STUB.torch_stub_last_refused()),
                                     ("tool_calls", None, ids[ids.index(TOOL_CALL):], 0))
        answer("Red, I think.")  # text and the end, no call: the JSON, from the answer's beginning
        c, r = self.chat(body | {"torch": {"token_ids": True}})
        self.assertIn(json.loads(c["message"]["content"])["color"], ("red", "green"))
        self.assertEqual(T.CHAT.decode(r["torch"]["token_ids"]), c["message"]["content"])
        answer("word " * 70 + call)  # a call after more than 64 tokens: the JSON
        c, _ = self.chat(body)
        self.assertIn(json.loads(c["message"]["content"])["color"], ("red", "green"))
        gap = [T.CHAT.content_gap] if T.CHAT.content_gap else []
        for rest, finish in (("Sure.\n\n" + call, "tool_calls"), ("Red.", "stop")):  # the same after the reasoning
            answer("Hmm.", END_THINK, *gap, rest)
            status, r = self.s.chat(body | {"max_tokens": 200})
            c = r["choices"][0]
            self.assertEqual((status, c["finish_reason"], c["message"]["reasoning_content"]), (200, finish, "Hmm."))
            if finish == "stop":
                self.assertIn(json.loads(c["message"]["content"])["color"], ("red", "green"))
            else:
                self.assertEqual((c["message"]["content"], c["message"]["tool_calls"][0]["function"]["name"]),
                                 (None, "get_weather"))
        answer('{"x": 1}', call)  # a call after the JSON began is not allowed either
        c, _ = self.chat({"response_format": {"type": "json_object"}, "tools": [tool]})
        self.assertEqual((c["finish_reason"], json.loads(c["message"]["content"])["x"]), ("stop", 1))
        answer('{"x": 1}')  # tools that stay text (tool_choice none): only the JSON
        c, _ = self.chat({"response_format": {"type": "json_object"}, "tools": [tool], "tool_choice": "none"})
        self.assertEqual(c["message"]["content"], '{"x": 1}')


if __name__ == "__main__":
    unittest.main()

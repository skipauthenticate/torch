"""Log-probabilities in torch_server (logprobs, top_logprobs): the entries' shape, which tokens they cover (reasoning,
forced calls, JSON answers), streams and refusals, against the stub engine (stub_logprob()'s values) and the real
exported tokenizer (run as test_server.py says)."""
import unittest

import test_server as T
from test_server import Running, answer, events, last_ids, last_params
from test_tools import TOOLS
from torch_server.chat import END_THINK

OFF = {"reasoning_effort": "none"}
COLOR = {"type": "json_schema", "json_schema": {"name": "x", "strict": True, "schema": {
    "type": "object", "properties": {"color": {"enum": ["red", "green"]}}, "required": ["color"],
    "additionalProperties": False}}}


def setUpModule():
    T.setUpModule()


def stub_logprob(index, token):  # tests/server/stub_engine.c
    return -0.125 * ((index + token) % 8)


def token_bytes(t):
    return list(T.CHAT.bytes[t] or T.CHAT.tokenizer.id_to_token(t).encode())


def expected(ids, start, top):
    """The entries of ids at sequence indices start, start + 1, ...: the stub's values."""
    out = []
    for k, t in enumerate(ids):
        lp = stub_logprob(start + k, t)
        out.append({"token": bytes(token_bytes(t)).decode("utf-8", "replace"), "logprob": lp, "bytes": token_bytes(t),
                    "top_logprobs": [{"token": bytes(token_bytes(t + j)).decode("utf-8", "replace"),
                                      "logprob": lp - j, "bytes": token_bytes(t + j)} for j in range(top)]})
    return out


def streamed(text):
    evs, _ = events(text)
    return [x for e in evs if isinstance(e, dict) and e.get("choices") and e["choices"][0]["logprobs"]
            for x in e["choices"][0]["logprobs"]["content"]], evs


class Logprobs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = Running()

    @classmethod
    def tearDownClass(cls):
        cls.s.close()

    def test_answer_and_stream(self):
        ids = answer("Hello, world! 你好 👍🏽 and café.")
        status, r = self.s.chat(OFF | {"logprobs": True, "top_logprobs": 3})
        self.assertEqual(status, 200, r)
        prompt = last_ids()
        self.assertEqual(r["choices"][0]["logprobs"], {"content": expected(ids, len(prompt), 3), "refusal": None})
        p = last_params()
        self.assertEqual((bool(p.on_logprobs), p.top_logprobs, p.logprobs_from), (True, 3, 0))
        status, text = self.s.chat(OFF | {"logprobs": True, "top_logprobs": 3, "stream": True})
        got, evs = streamed(text)
        self.assertEqual(got, expected(ids, len(prompt), 3))
        # each chunk carries the entries of the tokens since the last one: never more entries than text
        self.assertTrue(all(e["choices"][0]["logprobs"] is not None for e in evs[1:-1] if isinstance(e, dict)
                            and e.get("choices") and e["choices"][0]["delta"].get("content")))

    def test_off_by_default(self):
        answer("ok")
        _, r = self.s.chat(OFF)
        self.assertIsNone(r["choices"][0]["logprobs"])
        self.assertFalse(last_params().on_logprobs)
        _, r = self.s.chat(OFF | {"logprobs": False})
        self.assertIsNone(r["choices"][0]["logprobs"])
        _, r = self.s.chat(OFF | {"logprobs": True})  # no top_logprobs: none of them
        self.assertEqual(r["choices"][0]["logprobs"]["content"][0]["top_logprobs"], [])

    def test_reasoning_tokens_count(self):
        reasoning = T.CHAT.encode("Let me think.\n")
        ids = answer(*reasoning, END_THINK, "\n\nParis.")
        _, r = self.s.chat({"logprobs": True})
        content = r["choices"][0]["logprobs"]["content"]
        self.assertEqual(len(content), r["usage"]["completion_tokens"])
        self.assertEqual(content, expected(ids, len(last_ids()), 0))

    def test_forced_call_after_reasoning(self):
        reasoning = T.CHAT.encode("The user wants the weather.\n")
        start = T.CHAT.call_start("get_weather", True)
        rest = T.CHAT.encode("<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>")
        ids = answer(*reasoning, END_THINK, *start, *rest)
        named = {"type": "function", "function": {"name": "get_weather"}}
        for stream in (False, True):
            status, r = self.s.chat({"tools": TOOLS, "tool_choice": named, "logprobs": True, "top_logprobs": 2,
                                     "stream": stream})
            self.assertEqual(status, 200, r)
            second = last_ids()  # the prompt, the reasoning and </think>, the call's start
            p = last_params()
            self.assertEqual((p.continues, p.logprobs_from), (1, len(second) - len(start)))
            got = streamed(r)[0] if stream else r["choices"][0]["logprobs"]["content"]
            # every index is the same in both calls: the start's entries are the model's, read in the second call
            self.assertEqual(got, expected(ids, len(second) - len(start) - len(reasoning) - 1, 2))

    def test_forced_call_without_reasoning(self):
        start = T.CHAT.call_start("get_weather", False)
        ids = answer(*start, "<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>")
        named = {"type": "function", "function": {"name": "get_weather"}}
        _, r = self.s.chat(OFF | {"tools": TOOLS, "tool_choice": named, "logprobs": True})
        self.assertEqual(last_params().logprobs_from, len(last_ids()) - len(start))
        self.assertEqual(r["choices"][0]["logprobs"]["content"], expected(ids, len(last_ids()) - len(start), 0))
        self.assertEqual(r["choices"][0]["finish_reason"], "tool_calls")

    def test_json_answer(self):
        ids = answer('{"color": "red"}')
        _, r = self.s.chat(OFF | {"response_format": COLOR, "logprobs": True, "top_logprobs": 1})
        self.assertEqual(r["choices"][0]["message"]["content"], '{"color": "red"}')
        self.assertTrue(last_params().allowed)
        self.assertEqual(r["choices"][0]["logprobs"]["content"], expected(ids, len(last_ids()), 1))

    def test_refused(self):
        for body in ({"logprobs": 1}, {"logprobs": "yes"}, {"top_logprobs": 2}, {"logprobs": False, "top_logprobs": 2},
                     {"logprobs": True, "top_logprobs": 21}, {"logprobs": True, "top_logprobs": -1},
                     {"logprobs": True, "top_logprobs": 1.5}):
            status, r = self.s.chat(OFF | body)
            self.assertEqual(status, 400, body)
            self.assertIn(r["error"]["param"], ("logprobs", "top_logprobs"), body)


if __name__ == "__main__":
    unittest.main()

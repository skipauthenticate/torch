"""torch_server with Muse Glimmer 1.5's chat template and tokenizer: its prompt, its message format (reasoning, content
and calls by recipient), and requests against the stub engine (run as test_server.py says, with
TORCH_GLIMMER_TOKENIZER_DIR from `torch inspect --header-only --export-tokenizer DIR` on the first 13 MiB of
Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf, as CI does, or 26 MB of the Q8_0 file; skipped without it)."""
import json
import os
import threading
import unittest
from pathlib import Path

import test_server as T
from torch_server.chat import Chat, parse_atem
from torch_server.http import Server

TOKENIZER = os.environ.get("TORCH_GLIMMER_TOKENIZER_DIR", "")
BOS, EOM, EOT, END = 200000, 200007, 200008, 200001
SCHEMAS = {"get_weather": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}},
           "search": {"type": "object", "properties": {"query": {"type": "string"}, "paths": {"type": "array"}}}}
TOOLS = [{"type": "function", "function": {"name": n, "description": n, "parameters": p}} for n, p in SCHEMAS.items()]


def call(name, **args):
    """A call message's text as the template writes one."""
    params = "".join(f'<atem:parameter name="{k}">{v if isinstance(v, str) else json.dumps(v)}</atem:parameter>\n'
                     for k, v in args.items())
    return f'<|start|>assistant to={name}<|message|><atem:function_calls>\n<atem:invoke name="{name}">\n{params}' \
           "</atem:invoke>\n</atem:function_calls>"


def setUpModule():
    T.setUpModule()
    if not (Path(TOKENIZER) / "tokenizer.json").is_file():
        raise unittest.SkipTest("set TORCH_GLIMMER_TOKENIZER_DIR (Muse Glimmer's exported tokenizer)")
    global CHAT
    CHAT = Chat(TOKENIZER)


def run(text, tools=SCHEMAS, stops=(), parallel=True):
    """Feeds generated text (after the generation prompt's <|start|>assistant) through the parser: (output, content
    streamed, reasoning streamed)."""
    out = CHAT.output(True, list(stops), tools, parallel)
    sent = {"content": "", "reasoning": ""}
    for t in CHAT.encode(text) + [EOT]:
        for k, v in out.feed(t).items():
            sent[k] += v
    for k, v in out.finish().items():
        sent[k] += v
    return out, sent["content"], sent["reasoning"]


def calls(out):
    return [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in out.calls or []]


class Format(unittest.TestCase):
    def test_prompt(self):
        ids, stable = CHAT.prompt([{"role": "user", "content": "Hi"}], True, None, TOOLS)
        self.assertEqual(ids[:4], [BOS] + CHAT.encode("<|start|>system<|message|>"))
        self.assertEqual(ids[-2:], CHAT.encode("<|start|>assistant"))
        text = CHAT.decode(ids)
        self.assertIn("Reasoning strength: 512.", CHAT.tokenizer.decode(ids, skip_special_tokens=False))
        self.assertIn("get_weather", text)
        end = CHAT.system_boundary(ids, stable)
        self.assertEqual(ids[end - 1], EOT)
        self.assertEqual(ids[end:end + 2], CHAT.encode("<|start|>user"))
        self.assertEqual(CHAT.end_ids, (END, EOT))
        self.assertEqual(CHAT.defaults, {"temperature": 1.0, "top_p": 0.95, "top_k": 64})
        self.assertEqual(CHAT.efforts, {"low", "medium", "high", "xhigh"})

    def test_reasoning_then_answer(self):
        out, content, reasoning = run(" to=self<|message|>The user greets me.<|eom|><|start|>assistant to=user"
                                      "<|message|>Hello! How can I help?")
        self.assertEqual((reasoning, content, out.calls), ("The user greets me.", "Hello! How can I help?", None))
        self.assertEqual(out.text["content"], content)

    def test_messages_join(self):
        out, content, _ = run(" to=commentary<|message|>Looking.<|eom|><|start|>assistant to=self<|message|>x<|eom|>"
                              "<|start|>assistant to=user<|message|>Done.", tools=None)
        self.assertEqual(content, "Looking.\n\nDone.")

    def test_call_after_commentary(self):
        out, content, reasoning = run(" to=self<|message|>Need the weather.<|eom|><|start|>assistant to=commentary"
                                      "<|message|>Checking.<|eom|>" + call("get_weather", city="Paris", days=2))
        self.assertEqual(calls(out), [("get_weather", {"city": "Paris", "days": 2})])
        self.assertEqual((content, reasoning), ("Checking.", "Need the weather."))

    def test_parallel_calls(self):
        text = call("get_weather", city="Paris", days=2)[len("<|start|>assistant"):] + "<|eom|>" + \
            call("search", query="a < b & c", paths=["x/", "y"])
        out, content, _ = run(text)
        self.assertEqual(calls(out), [("get_weather", {"city": "Paris", "days": 2}),
                                      ("search", {"query": "a < b & c", "paths": ["x/", "y"]})])
        self.assertEqual(content, "")
        out, _, _ = run(text, parallel=False)
        self.assertEqual(calls(out), [("get_weather", {"city": "Paris", "days": 2})])
        out, _, _ = run(text[: text.index("<|eom|>")] + "<|eom|><|start|>assistant to=user<|message|>More text.")
        self.assertEqual(calls(out), [("get_weather", {"city": "Paris", "days": 2})])  # text after a call ends it

    def test_not_a_call(self):
        text = " to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\nbroken"
        out, content, _ = run(text)
        self.assertIsNone(out.calls)
        self.assertEqual(content, "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\nbroken")
        out, content, _ = run(call("get_weather", city="Paris")[len("<|start|>assistant"):], tools=None)
        self.assertIsNone(out.calls)  # without tools a call message is text
        self.assertIn('<atem:parameter name="city">Paris</atem:parameter>', content)

    def test_stop_string(self):
        out, content, _ = run(" to=user<|message|>one two STOP three", stops=["STOP"])
        self.assertEqual((content, out.stopped), ("one two ", True))

    def test_history_round_trip(self):
        args = {"city": "São Paulo", "days": 3}
        history = [{"role": "user", "content": "Weather?"},
                   {"role": "assistant", "content": "", "reasoning_content": "Look it up.",
                    "tool_calls": [{"type": "function", "function": {"name": "get_weather", "arguments": args}}]},
                   {"role": "tool", "tool_call_id": "c1", "name": "get_weather", "content": "Sunny <|eot|>"}]
        text = CHAT.render(history, True, None, False, TOOLS)
        at = text.index("<|start|>assistant to=get_weather")  # (the tool definitions show the format too)
        block = text[text.index("<atem:function_calls>", at):text.index("</atem:function_calls>", at) + 22]
        self.assertEqual(parse_atem(block, SCHEMAS), ("get_weather", args))
        self.assertIn("Sunny < |eot|>", text)  # the template breaks control text in a result itself
        self.assertNotIn(EOT, CHAT.prompt(history, True, None, TOOLS)[0][-20:-4])


class Requests(unittest.TestCase):
    def setUp(self):
        os.environ["TORCH_STUB_DELAY_MS"], os.environ["TORCH_STUB_WINDOW"] = "0", "4"
        self.engine = T.E.Engine(T.LIBRARY, T.ANSWER, draft="draft", context=8192, prefill_columns=64)
        self.server = Server(("127.0.0.1", 0), CHAT, self.engine, "glimmer", None, 4, 1000, slots=self.engine.slots)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        for w in self.server.workers:
            w.join(5)
        self.engine.close()

    def chat(self, body, answer):
        T.ANSWER.write_text(",".join(map(str, CHAT.encode(answer) + [EOT])))
        running = T.Running.__new__(T.Running)
        running.port = self.port
        return running.chat(body)

    def test_answer_and_defaults(self):
        status, r = self.chat({}, " to=self<|message|>Simple.<|eom|><|start|>assistant to=user<|message|>Paris.")
        self.assertEqual(status, 200, r)
        msg = r["choices"][0]["message"]
        self.assertEqual((msg["content"], msg["reasoning_content"]), ("Paris.", "Simple."))
        p = T.last_params()
        self.assertEqual(list(p.stop_ids[:p.n_stop_ids]), [END, EOT])
        self.assertEqual((p.top_k, round(p.top_p, 6), p.temperature), (64, 0.95, 1.0))

    def test_effort(self):
        for effort, strength in (("none", 8), ("low", 8), ("medium", 32), ("high", 256), (None, 512)):
            status, r = self.chat({} if effort is None else {"reasoning_effort": effort}, " to=user<|message|>ok")
            self.assertEqual(status, 200, r)
            self.assertIn(f"Reasoning strength: {strength}.",
                          CHAT.tokenizer.decode(T.last_ids(), skip_special_tokens=False))

    def test_calls(self):
        status, r = self.chat({"tools": TOOLS}, call("get_weather", city="Paris", days=2)[len("<|start|>assistant"):])
        self.assertEqual(status, 200, r)
        self.assertEqual(r["choices"][0]["finish_reason"], "tool_calls")
        f = r["choices"][0]["message"]["tool_calls"][0]["function"]
        self.assertEqual((f["name"], json.loads(f["arguments"])), ("get_weather", {"city": "Paris", "days": 2}))
        made = r["choices"][0]["message"]  # the result names no function: the template finds it by the call's id
        follow = T.USER + [made, {"role": "tool", "tool_call_id": made["tool_calls"][0]["id"], "content": "Sunny"}]
        status, r = self.chat({"tools": TOOLS, "messages": follow}, " to=user<|message|>Sunny.")
        self.assertEqual(status, 200, r)
        self.assertIn('<|start|>tool get_weather<|message|><tool_output name="get_weather">',
                      CHAT.tokenizer.decode(T.last_ids(), skip_special_tokens=False))

    def test_forced_call(self):
        forced = call("search", query="x")[len("<|start|>assistant"):]
        status, r = self.chat({"tools": TOOLS, "tool_choice": {"type": "function", "function": {"name": "search"}}},
                              forced)
        self.assertEqual(status, 200, r)
        f = r["choices"][0]["message"]["tool_calls"][0]["function"]
        self.assertEqual((f["name"], json.loads(f["arguments"])), ("search", {"query": "x"}))
        start = CHAT.call_start("search", False)
        self.assertEqual(T.last_ids()[-len(start):], start)  # the prompt ends with the call's start, no reasoning
        status, r = self.chat({"tools": TOOLS, "tool_choice": "required"}, forced)
        self.assertEqual(status, 400)

    def test_reasoning_limit_is_refused(self):
        status, r = self.chat({"reasoning": {"max_tokens": 100}}, " to=user<|message|>ok")
        self.assertEqual((status, r["error"]["param"]), (400, "reasoning.max_tokens"))

    def test_json_answer(self):
        color = {"type": "object", "properties": {"color": {"enum": ["red", "green"]}}, "required": ["color"],
                 "additionalProperties": False}
        body = {"response_format": {"type": "json_schema",
                                    "json_schema": {"name": "x", "schema": color, "strict": True}}}
        status, r = self.chat(body, " to=self<|message|>Red.<|eom|><|start|>assistant"
                                    ' to=user<|message|>{"color": "red"}')
        self.assertEqual(status, 200, r)
        msg = r["choices"][0]["message"]
        self.assertEqual((msg["content"], msg["reasoning_content"]), ('{"color": "red"}', "Red."))
        self.assertEqual(T.STUB.torch_stub_last_refused(), 0)  # the reasoning, the JSON and its end were all allowed
        self.assertIn("must adhere to the following json schema", CHAT.tokenizer.decode(T.last_ids()))
        status, r = self.chat(body, " to=user<|message|>Blue.")  # prose where the JSON goes: the mask steers it
        self.assertEqual(status, 200, r)
        self.assertGreater(T.STUB.torch_stub_last_refused(), 0)
        self.assertIn(json.loads(r["choices"][0]["message"]["content"])["color"], ("red", "green"))
        status, r = self.chat(body | {"tools": TOOLS}, call("search", query="x")[len("<|start|>assistant"):])
        self.assertEqual((status, r["choices"][0]["finish_reason"]), (200, "tool_calls"), r)  # a call, not the JSON
        self.assertEqual(T.STUB.torch_stub_last_refused(), 0)


if __name__ == "__main__":
    unittest.main()

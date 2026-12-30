"""POST /v1/completions against the stub engine: a prompt as it is, no chat template (see test_server.py for setup)."""
import json
import unittest

import test_server as T
from test_server import Running, answer, events, last_ids, last_params


def setUpModule():
    T.setUpModule()


class Completions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = Running()

    @classmethod
    def tearDownClass(cls):
        cls.s.close()

    def complete(self, body):
        status, text = self.s.request("POST", "/v1/completions", body)
        return status, json.loads(text) if text.startswith("{") else text

    def test_string_prompt_as_it_is(self):
        ids = answer("\n\nParis, of course.")
        status, r = self.complete({"prompt": "The capital of France is", "temperature": 0})
        self.assertEqual(status, 200, r)
        prompt = T.CHAT.encode("The capital of France is")
        self.assertEqual((last_ids(), T.STUB.torch_stub_last_stable()), (prompt, len(prompt) - 1))  # no template
        self.assertEqual(last_params().max_tokens, 16)  # the default
        self.assertEqual((r["object"], r["id"][:5]), ("text_completion", "cmpl-"))
        c = r["choices"][0]
        self.assertEqual((c["text"], c["index"], c["finish_reason"], c["logprobs"]),
                         ("\n\nParis, of course.", 0, "stop", None))  # leading newlines kept
        self.assertEqual(r["usage"], r["usage"] | {"prompt_tokens": len(prompt), "completion_tokens": len(ids),
                                                    "total_tokens": len(prompt) + len(ids)})

    def test_token_ids_and_one_prompt_in_a_list(self):
        answer("ok")
        for prompt in ([1, 2, 3], [[1, 2, 3]]):
            status, r = self.complete({"prompt": prompt, "max_tokens": 50})
            self.assertEqual((status, last_ids(), last_params().max_tokens), (200, [1, 2, 3], 50), r)
        self.complete({"prompt": ["Hello"]})
        self.assertEqual(last_ids(), T.CHAT.encode("Hello"))

    def test_stop_seed_echo_and_length(self):
        answer("one two three four")
        _, r = self.complete({"prompt": "Count:", "stop": " three", "seed": 7, "max_tokens": 100})
        self.assertEqual((r["choices"][0]["text"], r["choices"][0]["finish_reason"]), ("one two", "stop"))
        self.assertEqual((last_params().seed, r["torch"]["seed"]), (7, 7))
        _, r = self.complete({"prompt": "Count:", "echo": True, "temperature": 0})
        self.assertEqual(r["choices"][0]["text"], "Count:one two three four")
        _, r = self.complete({"prompt": "Count:", "max_tokens": 2, "temperature": 0})
        self.assertEqual((r["choices"][0]["finish_reason"], r["usage"]["completion_tokens"]), ("length", 2))

    def test_legacy_logprobs(self):
        ids = answer("a b c")
        _, r = self.complete({"prompt": "x", "logprobs": 2, "temperature": 0, "max_tokens": 100})
        lp = r["choices"][0]["logprobs"]
        self.assertEqual(len(lp["tokens"]), len(ids))  # <|im_end|> too, as usage counts it
        self.assertEqual([len(t) for t in lp["top_logprobs"]], [2] * len(ids))
        self.assertTrue(all(isinstance(x, float) and x <= 0 for x in lp["token_logprobs"]))
        self.assertEqual(lp["text_offset"][:3], [0, 1, 3])  # "a", " b", " c"
        self.assertEqual(last_params().top_logprobs, 2)
        _, r = self.complete({"prompt": "x", "logprobs": 0, "temperature": 0})
        self.assertEqual(r["choices"][0]["logprobs"]["top_logprobs"][0], {})

    def test_stream_equals_complete(self):
        answer("Streaming ", "a completion 🎉 here.")
        _, whole = self.complete({"prompt": "Go:", "seed": 3, "logprobs": 1, "max_tokens": 100})
        status, text = self.s.request("POST", "/v1/completions", {"prompt": "Go:", "seed": 3, "logprobs": 1,
                                                                  "max_tokens": 100, "stream": True,
                                                                  "stream_options": {"include_usage": True}})
        self.assertEqual(status, 200)
        evs, _ = events(text)
        cached = {"prompt_tokens_details": evs[-2]["usage"]["prompt_tokens_details"]}  # the second run restores it
        self.assertEqual((evs[-1], evs[-2]["choices"], evs[-2]["usage"]), ("[DONE]", [], whole["usage"] | cached))
        chunks = [e["choices"][0] for e in evs[:-2]]
        self.assertTrue(all(e["object"] == "text_completion" for e in evs[:-1]))
        self.assertEqual("".join(c["text"] for c in chunks), whole["choices"][0]["text"])
        self.assertEqual([c["finish_reason"] for c in chunks if c["finish_reason"]], ["stop"])
        tokens = [t for c in chunks if c["logprobs"] for t in c["logprobs"]["tokens"]]
        self.assertEqual(tokens, whole["choices"][0]["logprobs"]["tokens"])
        _, text = self.s.request("POST", "/v1/completions", {"prompt": "Go:", "echo": True, "stream": True})
        evs, _ = events(text)
        self.assertEqual(evs[0]["choices"][0]["text"], "Go:")

    def test_choices(self):
        ids = answer("x y")
        _, r = self.complete({"prompt": "p", "n": 3, "seed": 5})
        self.assertEqual([c["index"] for c in r["choices"]], [0, 1, 2])
        self.assertEqual((r["torch"]["seeds"], r["usage"]["completion_tokens"]), ([5, 6, 7], 3 * len(ids)))

    def test_refused(self):
        vocab = len(T.CHAT.bytes)
        for body, param in [({}, "prompt"), ({"prompt": ""}, "prompt"), ({"prompt": []}, "prompt"),
                            ({"prompt": ["a", "b"]}, "prompt"), ({"prompt": [[1], [2]]}, "prompt"),
                            ({"prompt": [-1]}, "prompt"), ({"prompt": [vocab]}, "prompt"),
                            ({"prompt": [True]}, "prompt"), ({"prompt": "x", "suffix": "y"}, "suffix"),
                            ({"prompt": "x", "best_of": 2}, "best_of"), ({"prompt": "x", "logprobs": 21}, "logprobs"),
                            ({"prompt": "x", "logprobs": True}, "logprobs"), ({"prompt": "x", "echo": 1}, "echo"),
                            ({"prompt": "x", "echo": True, "logprobs": 1}, "echo"),
                            ({"prompt": "x", "max_tokens": 5000}, "max_tokens"),
                            ({"prompt": "x", "logit_bias": {"-1": 1}}, "logit_bias")]:
            status, r = self.complete(body)
            self.assertEqual((status, r["error"]["param"]), (400, param), body)


if __name__ == "__main__":
    unittest.main()

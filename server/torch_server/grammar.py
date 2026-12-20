"""JSON answers (response_format): before each token, the tokens that can continue the JSON a request asks for.

llguidance turns the JSON schema into a grammar and the grammar's state into a mask of the tokens allowed next, which
the engine applies before it draws each token (include/torch_engine.h, ABI 8). It is imported when the first such
request comes, and its view of the tokenizer is made then, once (2.2 s on the Orin).
"""
import ctypes
import functools
import json

import llguidance

from .chat import END_IDS, END_THINK, END_TOOL_CALL, THINK, TOOL_CALL

# Whitespace between JSON tokens, as JSON allows it but at most 64 characters at a place, so that a model that wants to
# write something the schema rules out cannot fill the answer with blank lines instead.
WHITESPACE = r"[\x20\x0A\x0D\x09]{1,64}"
# Ids the server reads as tags (chat.Output): never inside an answer's JSON, also where a tokenizer marks them as text.
TAGS = (THINK, END_THINK, TOOL_CALL, END_TOOL_CALL)
# With tools, the most tokens a model may write before its call (a sentence or two, a blank line) and still call.
PREFACE = 64


class GrammarError(ValueError):
    """A schema the grammar cannot take; the message says why (HTTP 400)."""


@functools.cache
def _tokenizer(path, end_ids):
    return llguidance.LLTokenizer(path.read_text(encoding="utf-8"), eos_token=list(end_ids))


class Constraint:
    """One answer's grammar. allowed() writes the tokens that may come next into the engine's mask, consume() follows
    the tokens drawn; the answer may end (an end id) once the JSON is complete. A strict schema (json_schema's strict)
    must use only keywords the grammar enforces; any other ignores those it does not know.

    With calls (the request's tools) the model's own tokens (the ones it would draw without the mask) decide between
    tool calls and the JSON, as they would without response_format. A first token that can start the JSON starts it.
    Any other is drawn as the model's and held back (held): when the model then starts a call within PREFACE tokens,
    the answer is calls, unconstrained from <tool_call> on and without the preface; when it ends or writes on instead,
    the request stops there, and again() makes the answer the JSON, to be generated again from its beginning."""

    def __init__(self, tokenizer_file, schema, strict, calls=False):
        grammar = llguidance.LLMatcher.grammar_from_json_schema(
            schema, defaults={"whitespace_pattern": WHITESPACE, "lenient": not strict})
        self._start(tokenizer_file, END_IDS, grammar, TAGS)
        self.calls = calls

    def _start(self, tokenizer_file, end_ids, grammar, tags):
        tokenizer = _tokenizer(tokenizer_file, tuple(end_ids))
        self.matcher = llguidance.LLMatcher(tokenizer, grammar, log_level=0)
        if self.matcher.is_error():
            raise GrammarError(self.matcher.get_error())
        self.bytes = (tokenizer.vocab_size + 31) // 32 * 4
        self.tags = tags
        self.calls, self.free, self.preface = False, False, 0  # a call may still come; one came; tokens held back

    @property
    def held(self):
        """The tokens drawn so far are not the answer's (yet): neither a call nor the JSON has started."""
        return self.calls and not self.free

    def allowed(self, bits, words, unmasked):
        """Fills the engine's mask (words 32-bit words; the model's padding ids are never allowed), given the token the
        request would draw without it; False: go on. Raises when the grammar fails, which ends the request with an error
        rather than with JSON cut short."""
        if words * 4 < self.bytes:
            raise RuntimeError(f"the model's vocabulary ({words * 32} ids) is smaller than its tokenizer's")
        at = ctypes.cast(bits, ctypes.c_void_p).value
        if self.free:
            ctypes.memset(at, 0xFF, words * 4)
            return False
        if not self.preface:
            self.matcher.unsafe_compute_mask_ptr(at, self.bytes)
            if self.matcher.is_error():  # the reason's kind only: its details quote the schema and the answer (logs)
                raise RuntimeError(
                    f"the answer's grammar failed: {self.matcher.get_error().splitlines()[0].split(':')[0]}")
            ctypes.memset(at + self.bytes, 0, words * 4 - self.bytes)
            for t in self.tags:
                bits[t // 32] &= ~(1 << t % 32)
            if not self.calls or bits[unmasked // 32] >> unmasked % 32 & 1:  # the JSON (the model may start it)
                self.calls = False
                return False
        if unmasked != TOOL_CALL and (unmasked in END_IDS or self.preface == PREFACE):
            return True  # no call came: stop here, and again() makes the answer the JSON
        ctypes.memset(at, 0, words * 4)  # the model's own token: a call's start, or one more held back
        bits[unmasked // 32] = 1 << unmasked % 32
        return False

    def consume(self, token):
        """A token the engine drew; False when the grammar does not take it (the request then ends with an error)."""
        if self.held:
            if token == TOOL_CALL:
                self.free = True
            else:
                self.preface += 1
            return True
        return self.free or self.matcher.consume_token(token)

    def again(self):
        """After the engine's call: True when the answer was still undecided (held), which makes it the JSON, to be
        generated again from its beginning (the grammar has not seen the held tokens)."""
        if not self.held:
            return False
        self.calls, self.preface = False, 0
        return True


class MessagesConstraint(Constraint):
    """Muse Glimmer's JSON answer: one grammar over its messages (chat.GlimmerOutput), so its reasoning, any commentary
    and, with tools, its calls run in it: the answer to the user must be the JSON, and wherever else the grammar leaves
    a choice the model's own tokens decide. Its structure is special tokens, which no text in a message can be."""

    def __init__(self, tokenizer_file, end_ids, schema, strict, tools=()):
        body = json.dumps(schema | {"x-guidance": {"whitespace_pattern": WHITESPACE, "lenient": not strict}})
        rules = ["start: note* (answer | calls)" if tools else "start: note* answer",
                 'note: " to=" ("self" | "commentary") <|message|> TEXT <|eom|> <|start|> "assistant"',
                 'answer: " to=user" <|message|> body <|eot|>',
                 f"body: %json {body}",
                 "TEXT: /(?s:.*)/"]
        if tools:  # calls end the turn, with commentary between them
            rules += ['calls: (call <|eom|> <|start|> "assistant" note*)* call <|eot|>',
                      'call: " to=" NAME <|message|> TEXT',
                      "NAME: " + " | ".join(json.dumps(name) for name in tools)]
        try:
            grammar = llguidance.LLMatcher.grammar_from_lark("\n".join(rules))
        except ValueError as e:
            raise GrammarError(str(e)) from None
        self._start(tokenizer_file, end_ids, grammar, ())

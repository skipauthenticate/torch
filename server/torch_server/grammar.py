"""JSON answers (response_format): before each token, the tokens that can continue the JSON a request asks for.

llguidance turns the JSON schema into a grammar and the grammar's state into a mask of the tokens allowed next, which
the engine applies before it draws each token (include/torch_engine.h, ABI 8). It is imported when the first such
request comes, and its view of the tokenizer is made then, once (2.2 s on the Orin).
"""
import ctypes
import functools

import llguidance

from .chat import END_IDS, END_THINK, END_TOOL_CALL, THINK, TOOL_CALL

# Whitespace between JSON tokens, as JSON allows it but at most 64 characters at a place, so that a model that wants to
# write something the schema rules out cannot fill the answer with blank lines instead.
WHITESPACE = r"[\x20\x0A\x0D\x09]{1,64}"
# Ids the server reads as tags (chat.Output): never inside an answer's JSON, also where a tokenizer marks them as text.
TAGS = (THINK, END_THINK, TOOL_CALL, END_TOOL_CALL)


class GrammarError(ValueError):
    """A schema the grammar cannot take; the message says why (HTTP 400)."""


@functools.cache
def _tokenizer(path):
    return llguidance.LLTokenizer(path.read_text(encoding="utf-8"), eos_token=list(END_IDS))


class Constraint:
    """One answer's grammar. allowed() writes the tokens that may come next into the engine's mask, consume() follows
    the tokens drawn; the answer may end (an end id) once the JSON is complete. A strict schema (json_schema's strict)
    must use only keywords the grammar enforces; any other ignores those it does not know. With calls (the request's
    tools) the answer may be tool calls instead, when <tool_call> is the first token the request would draw without the
    mask (the model's own choice, not a way out of the JSON); after it nothing is constrained, so the calls come as
    without response_format."""

    def __init__(self, tokenizer_file, schema, strict, calls=False):
        tokenizer = _tokenizer(tokenizer_file)
        grammar = llguidance.LLMatcher.grammar_from_json_schema(
            schema, defaults={"whitespace_pattern": WHITESPACE, "lenient": not strict})
        self.matcher = llguidance.LLMatcher(tokenizer, grammar, log_level=0)
        if self.matcher.is_error():
            raise GrammarError(self.matcher.get_error())
        self.bytes = (tokenizer.vocab_size + 31) // 32 * 4
        self.calls, self.free = calls, False  # a call may come first; one came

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
        if self.calls and unmasked == TOOL_CALL:  # the model starts a call of its own accord: the answer is calls
            ctypes.memset(at, 0, words * 4)
            bits[TOOL_CALL // 32] = 1 << TOOL_CALL % 32
            return False
        self.matcher.unsafe_compute_mask_ptr(at, self.bytes)
        if self.matcher.is_error():  # the reason's kind only: its details quote the schema and the answer (logs)
            raise RuntimeError(f"the answer's grammar failed: {self.matcher.get_error().splitlines()[0].split(':')[0]}")
        ctypes.memset(at + self.bytes, 0, words * 4 - self.bytes)
        for t in TAGS:
            bits[t // 32] &= ~(1 << t % 32)
        return False

    def consume(self, token):
        """A token the engine drew; False when the grammar does not take it (the request then ends with an error)."""
        if not self.free and self.calls:
            self.calls, self.free = False, token == TOOL_CALL
        return self.free or self.matcher.consume_token(token)

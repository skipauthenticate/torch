"""The engine's C API (include/torch_engine.h) through ctypes: one handle, generate() from up to `slots` threads at once.

Every struct carries its size. The Python wrapper requires the matching C API version. Callbacks run
on the thread that called generate(); an exception inside one is kept and stops the request (ctypes would print and
swallow it, and the generation would go on).
"""
import ctypes
from ctypes import CFUNCTYPE, POINTER, Structure, c_char_p, c_double, c_float, c_int, c_int32, c_int64, c_uint32, c_uint64
from ctypes import c_void_p

ABI_VERSION = 11
MAX_TOP_LOGPROBS = 20
OK, ERROR, INVALID, CANCELLED, BUSY = range(5)
FINISH_LENGTH, FINISH_STOP, FINISH_CANCELLED = range(3)


class Options(Structure):
    _fields_ = [("struct_size", c_uint32), ("model", c_char_p), ("draft", c_char_p), ("draft_vocab", c_char_p),
                ("draft_head_rows", c_int32), ("placement", c_char_p), ("context", c_int32),
                ("prefill_columns", c_int32), ("lend_kv", c_int32), ("swaps_per_window", c_int32),
                ("fast_prefill", c_int32), ("prefix_memory_bytes", c_uint64), ("prefix_disk_dir", c_char_p),
                ("prefix_disk_bytes", c_uint64), ("vision", c_char_p), ("vision_max_tokens", c_int32),
                ("slots", c_int64), ("slot_contexts", POINTER(c_int32)),
                ("kv_tokens", c_int64)]


class Image(Structure):
    _fields_ = [("rgb", POINTER(ctypes.c_uint8)), ("width", c_int32), ("height", c_int32), ("start", c_int32)]


ON_ALLOWED = CFUNCTYPE(c_int, c_void_p, POINTER(c_uint32), c_int32, c_int32)


class Logprob(Structure):
    _fields_ = [("token", c_int32), ("logprob", c_float)]


ON_LOGPROBS = CFUNCTYPE(None, c_void_p, c_int32, POINTER(Logprob), c_int32)


class Params(Structure):
    _fields_ = [("struct_size", c_uint32), ("max_tokens", c_int32), ("speculative", c_int32), ("sample", c_int32),
                ("temperature", c_float), ("top_k", c_int32), ("top_p", c_float), ("min_p", c_float),
                ("repetition_penalty", c_float), ("presence_penalty", c_float), ("frequency_penalty", c_float),
                ("has_seed", c_int32), ("seed", c_uint64), ("stop_ids", POINTER(c_int32)), ("n_stop_ids", c_int32),
                ("checkpoints", POINTER(c_int32)), ("n_checkpoints", c_int32),
                ("checkpoint_kinds", POINTER(ctypes.c_uint8)), ("images", POINTER(Image)), ("n_images", c_int32),
                ("allowed", ON_ALLOWED), ("continues", c_int32), ("on_logprobs", ON_LOGPROBS),
                ("top_logprobs", c_int32), ("logprobs_from", c_int32), ("logit_bias_ids", POINTER(c_int32)),
                ("logit_bias_values", POINTER(c_float)), ("n_logit_bias", c_int32)]


class Stats(Structure):
    _fields_ = [("struct_size", c_uint32), ("prompt_tokens", c_int32), ("cached_tokens", c_int32),
                ("generated_tokens", c_int32), ("finish", c_int32), ("seed", c_uint64), ("prompt_seconds", c_double),
                ("decode_seconds", c_double), ("tokens_per_window", c_double), ("resident_experts", c_int32),
                ("total_experts", c_int32), ("expert_hits", c_uint64), ("expert_misses", c_uint64),
                ("restored_tier", c_int32), ("restore_seconds", c_double), ("parked_bytes", c_uint64),
                ("checkpoints_memory", c_int32), ("checkpoints_disk", c_int32)]


ON_TOKENS = CFUNCTYPE(c_int, c_void_p, POINTER(c_int32), c_int32)
ON_PROGRESS = CFUNCTYPE(c_int, c_void_p, c_int32, c_int32)


class EngineError(Exception):
    pass


def _bytes(path):
    return None if path is None else str(path).encode()


class Engine:
    """One loaded model. open() takes tens of seconds; generate() blocks until the request ends."""

    def __init__(self, library, model, draft=None, draft_vocab=None, draft_head_rows=0, placement=None,
                 context=16384, prefill_columns=4096, lend_kv=False, swaps_per_window=0, fast_prefill=False,
                 prefix_memory_bytes=0, prefix_disk_dir=None, prefix_disk_bytes=0, vision=None, vision_max_tokens=0,
                 slots=1, contexts=None, kv_tokens=0):
        lib = ctypes.CDLL(str(library))
        lib.torch_engine_abi_version.restype = c_uint32
        if lib.torch_engine_abi_version() != ABI_VERSION:
            raise EngineError(f"{library} has C API version {lib.torch_engine_abi_version()}, this server needs "
                              f"{ABI_VERSION}: install the server and the library from the same release.")
        lib.torch_engine_open.argtypes = [POINTER(Options), POINTER(c_void_p), c_char_p, ctypes.c_size_t]
        lib.torch_engine_generate.argtypes = [c_void_p, POINTER(c_int32), c_int32, c_int32, POINTER(Params),
                                              ON_TOKENS, ON_PROGRESS, c_void_p, POINTER(Stats)]
        lib.torch_engine_cancel.argtypes = [c_void_p]
        lib.torch_engine_cancel.restype = None
        lib.torch_engine_reset.argtypes = [c_void_p]
        lib.torch_engine_forget.argtypes = [c_void_p]
        lib.torch_engine_error.argtypes = [c_void_p]
        lib.torch_engine_error.restype = c_char_p
        lib.torch_engine_close.argtypes = [c_void_p]
        lib.torch_engine_close.restype = None
        self._lib = lib
        self.has_draft = draft is not None
        # with contexts (one per slot), `context` is the largest: the most a request may hold
        self.context, self.slots = (max(contexts), len(contexts)) if contexts else (context, slots)
        self._contexts = (c_int32 * len(contexts))(*contexts) if contexts else None
        # the largest image in tokens, 0 without a vision encoder (the engine's default is 1,024)
        self.vision_tokens = (vision_max_tokens or 1024) if vision is not None else 0
        self._keep = [_bytes(path) for path in (model, draft, draft_vocab, placement, prefix_disk_dir, vision)]
        o = Options(ctypes.sizeof(Options), self._keep[0], self._keep[1], self._keep[2], draft_head_rows, self._keep[3],
                    self.context, prefill_columns, int(lend_kv), swaps_per_window, int(fast_prefill), prefix_memory_bytes, self._keep[4],
                    prefix_disk_bytes, self._keep[5], self.vision_tokens, self.slots,
                    ctypes.cast(self._contexts, POINTER(c_int32)) if contexts else None, kv_tokens)
        handle, error = c_void_p(), ctypes.create_string_buffer(1024)
        status = lib.torch_engine_open(ctypes.byref(o), ctypes.byref(handle), error, len(error))
        if status != OK or not handle.value:
            raise EngineError(error.value.decode(errors="replace") or f"torch_engine_open returned status {status}.")
        self._handle = handle

    def generate(self, ids, stable, params, on_tokens, on_progress, on_allowed=None, on_logprobs=None):
        """Runs one request in a free slot. on_tokens(list of ids) and on_progress(fed, prompt_tokens) return True to
        stop it; so does on_allowed(bits, words, unmasked), which fills the tokens allowed next, given the token the
        request would draw without them (a constrained request: one token at a time); params["logit_bias"], (token id,
        value) each, is added to the raw logits (one token at a time too). on_logprobs(index, entries) gets
        the log-probabilities of the tokens from index on, (token, logprob, [(id, logprob)] * top_logprobs) each: the
        prompt's from logprobs_from at once, then each generated token's just before on_tokens. Returns (status, Stats,
        the first exception a callback raised or None)."""
        raised = []

        def tokens(_, p, n):
            try:
                return 1 if raised or on_tokens(p[:n]) else 0
            except BaseException as e:  # noqa: BLE001 - kept and reported; never into C
                raised.append(e)
                return 1

        def progress(_, fed, total):
            try:
                return 1 if raised or on_progress(fed, total) else 0
            except BaseException as e:  # noqa: BLE001
                raised.append(e)
                return 1

        def allowed(_, bits, words, unmasked):
            try:
                return 1 if raised or on_allowed(bits, words, unmasked) else 0
            except BaseException as e:  # noqa: BLE001
                raised.append(e)
                return 1

        top = params.get("top_logprobs", 0)

        def logprobs(_, index, p, n):
            try:
                if not raised:
                    e = p[: n * (top + 1)]
                    on_logprobs(index, [(x.token, x.logprob, [(y.token, y.logprob) for y in e[k + 1 : k + top + 1]])
                                        for k, x in ((k, e[k]) for k in range(0, len(e), top + 1))])
            except BaseException as e:  # noqa: BLE001
                raised.append(e)

        stop = (c_int32 * max(1, len(params.get("stop_ids", ()))))(*params.get("stop_ids", ()))
        speculation = 2 if params.get("long_copy") else int(params.get("speculative", False))
        p = Params(ctypes.sizeof(Params), params["max_tokens"], speculation,
                   int(params.get("sample", False)), params.get("temperature", 1.0), params.get("top_k", 0),
                   params.get("top_p", 1.0), params.get("min_p", 0.0), params.get("repetition_penalty", 1.0),
                   params.get("presence_penalty", 0.0), params.get("frequency_penalty", 0.0),
                   int(params.get("seed") is not None), params.get("seed") or 0, stop, len(params.get("stop_ids", ())))
        marks = params.get("checkpoints", ())
        positions = (c_int32 * len(marks))(*(position for position, _ in marks))
        kinds = (ctypes.c_uint8 * len(marks))(*(kind for _, kind in marks))
        p.checkpoints, p.n_checkpoints, p.checkpoint_kinds = positions, len(marks), kinds
        # images: (rgb bytes, width, height, start); the buffers stay referenced until the call returns
        shown = params.get("images", ())
        pixels = [(ctypes.c_uint8 * len(rgb)).from_buffer_copy(rgb) for rgb, _, _, _ in shown]
        images = (Image * max(1, len(shown)))(*(Image(px, w, h, start) for px, (_, w, h, start) in zip(pixels, shown)))
        p.images, p.n_images = images, len(shown)
        p.allowed = ON_ALLOWED(allowed) if on_allowed else ON_ALLOWED()  # kept by p until the call returns
        p.continues = int(params.get("continues", False))  # ids extend the slot's last request: read only the new ones
        p.on_logprobs = ON_LOGPROBS(logprobs) if on_logprobs else ON_LOGPROBS()
        p.top_logprobs, p.logprobs_from = top, params.get("logprobs_from", 0)
        bias = params.get("logit_bias", ())  # (token id, value) each: one token a window
        bias_ids, bias_values = (c_int32 * len(bias))(*(t for t, _ in bias)), (c_float * len(bias))(*(v for _, v in bias))
        p.logit_bias_ids, p.logit_bias_values, p.n_logit_bias = bias_ids, bias_values, len(bias)
        s = Stats(ctypes.sizeof(Stats))
        array = (c_int32 * len(ids))(*ids)
        status = self._lib.torch_engine_generate(self._handle, array, len(ids), stable, ctypes.byref(p),
                                                 ON_TOKENS(tokens), ON_PROGRESS(progress), None, ctypes.byref(s))
        return status, s, (raised[0] if raised else None)

    def forget(self):
        return self._lib.torch_engine_forget(self._handle)

    def error(self):
        """The calling thread's last failure."""
        return (self._lib.torch_engine_error(self._handle) or b"").decode(errors="replace")

    def cancel(self):
        """From any thread: the running requests stop before their next window or chunk."""
        self._lib.torch_engine_cancel(self._handle)

    def reset(self):
        if self._lib.torch_engine_reset(self._handle) != OK:
            raise EngineError(self.error())

    def close(self):
        if self._handle:
            self._lib.torch_engine_close(self._handle)
            self._handle = None

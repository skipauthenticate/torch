"""python -m torch_server: load the model and serve the OpenAI chat API on 127.0.0.1 (docs/server.md)."""
import argparse
import contextlib
import ipaddress
import logging
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

from .chat import Chat
from .engine import Engine, EngineError
from .http import Server

# The calibration shipped for each pinned model file, by the name of its shard 1 (calibration/*/README.md), next to the
# package both in the source tree and where scripts/install.sh puts it.
CALIBRATIONS = {
    "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf": "ed59f920",
    "Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf": "f5d175de-UD-IQ3_XXS",
    "Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf": "85a51187-Qwen4-UD-Q6_K_XL",
    "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf": "38e9fe26-Qwen4-IQ3_XXS",
}


TOKENIZER_PREFIX = "torch-tokenizer-"


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


def sweep_tokenizers(root=None):
    """Removes the exported tokenizers of this user's servers that are gone without removing theirs (killed):
    torch-tokenizer-PID-* folders whose process no longer runs."""
    for d in Path(root or tempfile.gettempdir()).glob(TOKENIZER_PREFIX + "*"):
        m = re.fullmatch(re.escape(TOKENIZER_PREFIX) + r"(\d+)-.+", d.name)
        try:
            mine = d.is_dir() and not d.is_symlink() and d.stat().st_uid == os.getuid()
        except OSError:
            continue
        if m and mine and int(m[1]) != os.getpid() and not _alive(int(m[1])):
            shutil.rmtree(d, ignore_errors=True)


@contextlib.contextmanager
def exported_tokenizer(torch_bin, model, root=None):
    """A folder with the model file's tokenizer (torch inspect --export-tokenizer), for the server's lifetime: the
    chat template and JSON grammars read it after startup. It goes when the server ends, also on SIGTERM (systemd's
    stop), and a later start removes the folders of servers killed outright (sweep_tokenizers)."""
    sweep_tokenizers(root)
    tmp = tempfile.mkdtemp(prefix=f"{TOKENIZER_PREFIX}{os.getpid()}-", dir=root)

    def on_term(signum, frame):  # remove the folder, then end as SIGTERM always did
        shutil.rmtree(tmp, ignore_errors=True)
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        os.kill(os.getpid(), signal.SIGTERM)

    previous = signal.signal(signal.SIGTERM, on_term)
    try:
        r = subprocess.run([torch_bin, "inspect", "--export-tokenizer", tmp, model], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(r.stderr.strip() or r.stdout.strip())
        yield Path(tmp)
    finally:
        signal.signal(signal.SIGTERM, previous)
        shutil.rmtree(tmp, ignore_errors=True)


def calibration_for(model):
    """The shipped calibration folder for a pinned model's shard 1, or None for any other file."""
    folder = CALIBRATIONS.get(Path(model).name)
    path = Path(__file__).resolve().parents[2] / "calibration" / folder if folder else None
    return path if path and path.is_dir() else None


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m torch_server", description=__doc__)
    p.add_argument("--model", required=True, help="shard 1 of the model (MODEL-00001-of-0000N.gguf)")
    p.add_argument("--library", default=os.environ.get("TORCH_ENGINE_LIBRARY", "libtorch_engine.so"),
                   help="the engine's shared library (default: $TORCH_ENGINE_LIBRARY or libtorch_engine.so)")
    p.add_argument("--tokenizer", type=Path, help="a folder from `torch inspect --export-tokenizer` (default: export "
                                                  "it from --model at start with --torch-bin)")
    p.add_argument("--torch-bin", default="torch", help="the torch command, for the export at start")
    p.add_argument("--draft", help="the draft-layer file: speculative decoding (per request: torch.speculative)")
    p.add_argument("--draft-vocab", help="the draft head's token list (default: the shipped one; the head takes its "
                                         "rows, at most 81,920)")
    p.add_argument("--draft-head-rows", type=int, default=0)
    p.add_argument("--placement", help="a route-count file for the resident experts (default: the shipped one for "
                                       "the pinned model; 'none' for none)")
    p.add_argument("--context", type=int, default=16384, help="tokens the KV cache holds (1 to 262,144), each slot's")
    p.add_argument("--slots", type=int, default=1,
                   help="requests that run at once (1 to 8), each with --context tokens; more than one needs every "
                        "expert resident")
    p.add_argument("--contexts", help="each slot's context instead, comma-separated (for example "
                                      "262144,65536,65536,65536: one long slot, three shorter ones); sets --slots")
    p.add_argument("--kv-tokens", type=int, default=0,
                   help="paged KV: the slots' K/V rows come from one pool of this many positions (a multiple of 256), "
                        "taken as requests grow, so slots may be larger than the pool shares; an idle slot's pages go "
                        "to others when needed (0: each slot's own)")
    p.add_argument("--prefill", type=int, default=4096, help="the widest prefill chunk (1 to 4,096)")
    p.add_argument("--lend-kv", action=argparse.BooleanOptionalAction,
                   help="the KV cache's unused tail holds experts until needed (default: on for a shipped model whose "
                        "experts do not all fit, with one slot and no --kv-tokens)")
    p.add_argument("--fast-prefill", action="store_true",
                   help="prompts' BF16 products on the tensor cores, the activations rounded to BF16: a shorter time to "
                        "the first token, but a greedy answer can differ from the default's")
    p.add_argument("--prefix-memory-gib", type=float, default=0.0,
                   help="extra memory for reusable prompt boundaries in GiB (default %(default)g, zero disables the extra memory pool)")
    p.add_argument("--prefix-disk", type=Path, help="enable disk checkpoints in this private directory (mode 0700)")
    p.add_argument("--prefix-disk-gib", type=float, help="disk checkpoint limit in GiB (default 8 with --prefix-disk)")
    p.add_argument("--swaps", type=int, default=128, help="experts made resident after each generated window")
    p.add_argument("--vision", help="the model's vision encoder (its mmproj file): user messages may hold images "
                                    "(image_url parts with data URLs)")
    p.add_argument("--vision-max-tokens", type=int, default=1024,
                   help="the largest image in tokens of 32 x 32 pixels: bigger ones are scaled down to it "
                        "(default %(default)s, about a megapixel)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--api-key", default=os.environ.get("TORCH_SERVER_API_KEY"),
                   help="require 'Authorization: Bearer KEY' (default: $TORCH_SERVER_API_KEY)")
    p.add_argument("--model-name", help="the model id the API reports (default: from --model's file name)")
    p.add_argument("--queue", type=int, default=4, help="requests that may wait for the engine (more: HTTP 429)")
    p.add_argument("--allowed-hosts", nargs="+", default=[], metavar="NAME",
                   help="more names the Host header may have, without ports, for a proxy that passes its caller's on; "
                        "'*' allows any (default: localhost, 127.0.0.1 and ::1)")
    p.add_argument("--max-body-mib", type=int, default=16, help="the largest request body in MiB (default %(default)s)")
    p.add_argument("--metrics", action="store_true",
                   help="serve GET /metrics: counters and gauges in Prometheus' text format, never request content "
                        "(default: off)")
    p.add_argument("--max-tokens-default", type=int,
                   help="the most tokens a request that gives no max_tokens may generate (default: what the context "
                        "has left)")
    a = p.parse_args(argv)
    if not math.isfinite(a.prefix_memory_gib) or not 0 <= a.prefix_memory_gib < 2**32:
        p.error("--prefix-memory-gib must be a finite nonnegative size.")
    if a.prefix_disk_gib is not None and (a.prefix_disk is None or not math.isfinite(a.prefix_disk_gib)
                                          or not 0 < a.prefix_disk_gib < 2**32):
        p.error("--prefix-disk-gib needs --prefix-disk and a positive finite size.")
    disk_bytes = int((a.prefix_disk_gib or 8) * 2**30) if a.prefix_disk else 0
    if not 64 <= a.vision_max_tokens <= 16384:
        p.error("--vision-max-tokens takes 64 to 16,384.")
    if a.max_body_mib < 1:
        p.error("--max-body-mib takes 1 or more.")
    contexts = None
    if a.contexts:
        try:
            contexts = [int(x) for x in a.contexts.split(",")]
        except ValueError:
            p.error("--contexts takes token counts separated by commas.")
        if not all(1 <= c <= 262144 for c in contexts):
            p.error("--contexts takes 1 to 262,144 tokens a slot.")
        a.slots, a.context = len(contexts), max(contexts)
    if not 1 <= a.slots <= 8:
        p.error("--slots takes 1 to 8.")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    calibration = calibration_for(a.model)
    if calibration:  # the published configuration
        placement = calibration / ("calib-g-spec.txt" if a.draft else "calib-g.txt")
        if a.placement is None and placement.is_file():  # a file whose experts all stay resident ships none
            a.placement = str(placement)
        if a.draft and a.draft_vocab is None:  # the head takes the shipped list's rows, at most 81,920
            vocab = calibration / "draft-vocab.txt"
            words = vocab.read_text().split()  # ids, then "+" and the head's extra rows (src/model/draft.h)
            rows = words.index("+") if "+" in words else len(words)
            a.draft_vocab, a.draft_head_rows = str(vocab), a.draft_head_rows or min(81920, rows)
    if a.lend_kv is None:  # lending needs one slot and its own KV rows; a file whose experts all fit has no use for it
        a.lend_kv = bool(calibration and (calibration / "calib-g.txt").is_file() and a.slots == 1 and not a.kv_tokens)
    if a.placement == "none":
        a.placement = None
    loopback = a.host == "localhost" or ipaddress.ip_address(a.host).is_loopback
    if not loopback and not a.api_key:
        p.error(f"--host {a.host} is reachable from other machines: give --api-key as well (there is no TLS).")
    with contextlib.ExitStack() as stack:
        tokenizer = a.tokenizer
        if tokenizer is None:  # from the model file itself, so it cannot drift from it
            try:
                tokenizer = stack.enter_context(exported_tokenizer(a.torch_bin, a.model))
            except RuntimeError as e:
                p.error(f"exporting the tokenizer failed: {e}")
        chat = Chat(tokenizer)
        name = a.model_name or re.sub(r"-0+1-of-0+\d+\.gguf$|\.gguf$", "", Path(a.model).name)
        try:
            engine = Engine(a.library, a.model, a.draft, a.draft_vocab, a.draft_head_rows, a.placement, a.context,
                            a.prefill, a.lend_kv, a.swaps, a.fast_prefill, int(a.prefix_memory_gib * 2**30),
                            a.prefix_disk, disk_bytes, a.vision, a.vision_max_tokens, a.slots, contexts,
                            a.kv_tokens)
        except (EngineError, OSError) as e:
            sys.exit(f"torch_server: {e}")
        server = Server((a.host, a.port), chat, engine, name, a.api_key, a.queue, a.max_tokens_default, slots=a.slots,
                        metrics=a.metrics, max_body=a.max_body_mib << 20,
                        allowed_hosts=[h.lower() for h in a.allowed_hosts])
        logging.info("serving %s on http://%s:%d/v1 (%d slots of context %s%s, speculative %s, placement %s, draft "
                     "vocabulary %s, images %s)", name, a.host, server.server_address[1], a.slots,
                     a.contexts or a.context, f", K/V paged from {a.kv_tokens} positions" if a.kv_tokens else "",
                     "on" if engine.has_draft else "off", a.placement or "none",
                     f"{a.draft_vocab} ({a.draft_head_rows} rows)" if a.draft_vocab else "all",
                     f"up to {engine.vision_tokens} tokens" if engine.vision_tokens else "off")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            engine.cancel()  # the running requests stop at their next window or chunk
            server.server_close()
            for w in server.workers:
                w.join(timeout=60)
            engine.close()


if __name__ == "__main__":
    main()

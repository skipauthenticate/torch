#!/usr/bin/env python3
"""What a GGUF model asks of the engine, from the header alone (a partly downloaded file works): its architecture keys,
its tensors by role, the formats the engine does and does not dequantize, the bytes a generated token reads, the KV
bytes a token adds by block kind, whether weights and KV fit in memory at a context, the decode roofline for windows of
1 to 16 tokens, and the prompt FLOPs a token.

The formats come from the engine's own table (src/formats/types.cpp: every GGUF type id and its block size;
src/formats/types.h: the ones the engine dequantizes), the architectures it reads from the names src/model/*.cpp
compare `general.architecture` with. Sizes are GB (10^9 bytes) where they divide by GB/s, GiB for memory, as in
docs/performance.md. A token reads every matrix of the trunk once, its routed experts (expert_used_count of
expert_count), the output head, one row of the token embedding and a few rows of an n-gram table; the draft blocks
(nextn_predict_layers) are counted apart, as the indexer of sparse attention, which runs once a context passes
indexer.top_k. Kept in memory: everything but the n-gram table (`per_layer_token_embd`, read from the SSD); KV and
indexer keys F16; recurrent state F32 in two buffers, as src/model/model.cpp lays them out.

--values also reads the values of every 1-D tensor (norm weights, mostly) from the whole file, by role: whether a norm
is stored as a weight or as 1 + weight, or is one constant (a scale folded in, or ones that do nothing). --template FILE
writes the chat template there, for a tokenizer the export does not take yet.

usage: python3 tools/model_report.py SHARD1.gguf [--memory GIB] [--context TOKENS] [--bandwidth GB/S] [--values]
                                     [--template FILE]
"""

import argparse
import math
import re
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}  # value types
STRING, ARRAY = 8, 9
FLOATS = {0: "F32", 1: "F16", 30: "BF16"}  # the tensor types --values reads
TOKEN_TYPES = {1: "normal", 2: "unknown", 3: "control", 4: "user-defined", 5: "unused", 6: "byte"}
WIDTHS = range(1, 17)
GB, GIB = 1e9, 1 << 30


def engine_formats(root: Path = ROOT) -> tuple[dict, set]:
    """{type id: (name, values per block, bytes per block)} for every id GGUF assigns, and the names of the formats the
    engine dequantizes (the Type enum)."""
    table = re.findall(r'\{(\d+), \{"(\w+)", (\d+), (\d+)\}\}', (root / "src/formats/types.cpp").read_text())
    enum = re.search(r"enum class Type : uint32_t \{(.*?)\};", (root / "src/formats/types.h").read_text(), re.S)
    return {int(i): (n, int(e), int(b)) for i, n, e, b in table}, set(re.findall(r"(\w+) = \d+", enum[1]))


def engine_reads(arch: str, root: Path = ROOT) -> bool:
    return any(f'"{arch}"' in p.read_text() for p in (root / "src/model").glob("*.cpp"))


def draft_window(root: Path = ROOT) -> int:
    return int(re.search(r"kDraftWindow = (\d+)", (root / "src/model/draft.h").read_text())[1])


def read_header(path: Path, offsets: bool = False) -> tuple[dict, list]:
    """(metadata, [(name, type id, shape fastest first)]) from one file's header; offsets: each tensor also gets
    (path, the file offset of its data)."""
    with open(path, "rb") as f:

        def take(n: int) -> bytes:
            data = f.read(n)
            if len(data) < n:
                raise SystemExit(f"{path}: the header goes on past byte {f.tell()}; read more of the file")
            return data

        def unpack(fmt: str, n: int | None = None):  # one value, or a list of n
            count = 1 if n is None else n
            got = struct.unpack(f"<{count}{fmt}", take(count * struct.calcsize(fmt)))
            return got[0] if n is None else list(got)

        def string() -> str:
            return take(unpack("Q")).decode("utf-8", "replace")

        def value(vtype: int):
            if vtype == STRING:
                return string()
            if vtype == ARRAY:
                element, n = unpack("I"), unpack("Q")
                if element == STRING:
                    return [string() for _ in range(n)]
                return unpack(SCALARS[element], n)
            return unpack(SCALARS[vtype])

        if take(4) != b"GGUF" or unpack("I") < 2:
            raise SystemExit(f"{path}: not a GGUF file of version 2 or later")
        n_tensors, n_keys = unpack("Q"), unpack("Q")
        meta = {}
        for _ in range(n_keys):
            key = string()
            meta[key] = value(unpack("I"))
        tensors = []
        for _ in range(n_tensors):
            name = string()
            shape = unpack("Q", unpack("I"))
            while len(shape) > 1 and shape[-1] == 1:  # some writers pad every shape to four dimensions
                shape.pop()
            tensors.append((name, unpack("I"), shape, unpack("Q")))
        align = meta.get("general.alignment", 32)
        start = -(-f.tell() // align) * align  # the data follows the header at the alignment
    return meta, [(*t[:3], (path, start + t[3])) if offsets else t[:3] for t in tensors]


def read_model(path: Path, offsets: bool = False) -> tuple[dict, list, list]:
    """Shard 1's metadata, the tensors of every shard (MODEL-0000k-of-0000N.gguf beside it) and the shards that are
    not there: the head of shard 1 alone shows a model before it is downloaded."""
    meta, tensors = read_header(path, offsets)
    count, missing = meta.get("split.count", 1), []
    m = re.fullmatch(r"(.*-)00001-of-(\d{5})\.gguf", path.name)
    for i in range(2, count + 1):
        shard = path.with_name(f"{m[1]}{i:05d}-of-{m[2]}.gguf") if m else None
        if shard and shard.exists():
            tensors += read_header(shard, offsets)[1]
        else:
            missing.append(i)
    return meta, tensors, missing


def vector(where: tuple, ttype: int, n: int) -> tuple:
    """The n values of a 1-D F32, F16 or BF16 tensor at (path, offset)."""
    path, offset = where
    size = n * (4 if ttype == 0 else 2)
    with open(path, "rb") as f:
        f.seek(offset)
        raw = f.read(size)
    if len(raw) < size:
        raise SystemExit(f"{path} ends before byte {offset + size:,}: --values needs the whole file")
    if ttype == 30:  # BF16: the high half of an F32
        raw = b"".join(b"\0\0" + raw[i:i + 2] for i in range(0, len(raw), 2))
    return struct.unpack(f"<{n}{'e' if ttype == 1 else 'f'}", raw)


def values(tensors: list) -> list:
    """One line a role of 1-D F32, F16 or BF16 tensors (tensors with offsets): their values' range or constant."""
    by_role = defaultdict(list)
    for name, ttype, shape, where in tensors:
        if len(shape) == 1 and ttype in FLOATS:
            by_role[split_name(name)[1]].append((ttype, vector(where, ttype, shape[0])))
    out = []
    for role, found in by_role.items():
        every = [v for _, each in found for v in each]
        kind = f"{len(found)} x {len(found[0][1]):,}" if len(found) > 1 else f"{len(every):,}"
        if len(set(every)) == 1:
            says = f"every value {every[0]:.6g}"
        elif all(len(set(each)) == 1 for _, each in found):
            says = f"one value a tensor, {min(every):.6g} to {max(every):.6g}"
        else:
            says = f"{min(every):.4g} to {max(every):.4g}, mean {sum(every) / len(every):.4g}"
        formats = "/".join(sorted({FLOATS[t] for t, _ in found}))
        out.append(f"- `{role}` ({kind}, {formats}): {says}")
    return out


def split_name(name: str) -> tuple[int | None, str]:
    m = re.match(r"blk\.(\d+)\.(.+)", name)
    return (int(m[1]), m[2]) if m else (None, name)


def analyze(meta: dict, tensors: list, table: dict, context: int) -> dict:
    """Every number the report prints, from the header."""
    arch = meta["general.architecture"]

    def key(k: str, default=None):
        return meta.get(f"{arch}.{k}", default)

    def per_block(v, b: int):
        return v[b] if isinstance(v, list) else v

    n_block, n_draft = key("block_count"), key("nextn_predict_layers", 0)
    n_embd, n_head = key("embedding_length"), key("attention.head_count")
    roles = defaultdict(set)
    for name, *_ in tensors:
        b, role = split_name(name)
        if b is not None:
            roles[b].add(role)
    window, pattern = key("attention.sliding_window"), key("attention.sliding_window_pattern")
    kinds = {}
    for b in range(n_block):
        if b >= n_block - n_draft:
            kinds[b] = "draft"
        elif any(r.startswith("ssm_") for r in roles[b]):
            kinds[b] = "recurrent"
        elif window and (pattern is None or pattern[b]):  # shortcut: a pattern must be a per-block list when given
            kinds[b] = "sliding"
        else:
            kinds[b] = "full"

    tied = not any(name == "output.weight" for name, *_ in tensors)
    rows, groups, unknown = [], Counter(), set()
    for name, ttype, shape in tensors:
        if ttype not in table:
            unknown.add(ttype)
            continue
        fmt, per, block_bytes = table[ttype]
        nbytes = math.prod(shape) // per * block_bytes
        b, role = split_name(name)
        if b is not None and kinds[b] == "draft":
            group = "draft"
        elif "_exps" in role:
            group = "experts"
        elif role.startswith("indexer."):
            group = "indexer"
        elif name == "per_layer_token_embd.weight":
            group = "ngram"
        elif name == "token_embd.weight":
            group = "embedding"
        elif name == "output.weight":
            group = "head"
        else:
            group = "dense"
        rows.append((name, b, role, fmt, shape, nbytes, group))
        groups[group] += nbytes
    if unknown:
        raise SystemExit(f"type ids {sorted(unknown)} are not in src/formats/types.cpp")

    shape_of = {name: shape for name, _, _, _, shape, _, _ in rows}
    head = groups["embedding"] if tied else groups["head"]
    # a draft file can have neither table: it borrows its target's
    n_vocab = next((shape_of[t][1] for t in ("token_embd.weight", "output.weight") if t in shape_of), 0)
    expert_count, expert_used = key("expert_count", 0), key("expert_used_count", 0)
    share = expert_used / expert_count if expert_count else 0
    per_token = {
        "dense": groups["dense"],
        "experts": groups["experts"] * share,
        "head": head,
        "embedding row": groups["embedding"] / n_vocab if n_vocab else 0,
        "n-gram rows": groups["ngram"] / shape_of["per_layer_token_embd.weight"][1] * len(key("ple.head_offsets", []))
        if groups["ngram"]
        else 0,
    }
    decode = per_token["dense"] + per_token["experts"] + per_token["head"]

    # KV and state, as src/model/model.cpp lays them out: F16 K/V per position, F32 recurrent state in two buffers.
    key_len = key("attention.key_length", n_embd // n_head)
    value_len = key("attention.value_length", key_len)

    def kv_bytes(b: int) -> int:
        return per_block(key("attention.head_count_kv", n_head), b) * (key_len + value_len) * 2

    top_k, idx_len = key("attention.indexer.top_k"), key("attention.indexer.key_length")
    ratios = key("attention.compress_ratios")
    sparse = bool(top_k) and context > top_k
    of_kind = {k: [b for b in range(n_block) if kinds[b] == k] for k in ("full", "sliding", "recurrent", "draft")}
    kv = {
        "full": sum(kv_bytes(b) for b in of_kind["full"]),
        "indexer keys": sum(idx_len * 2 / ratios[b] for b in of_kind["full"]) if sparse and ratios else 0,
        "sliding": sum(kv_bytes(b) for b in of_kind["sliding"]),
    }
    state_one = sum(key("ssm.inner_size") * key("ssm.state_size") * 4 for _ in of_kind["recurrent"])
    conv = sum((key("ssm.conv_kernel") - 1) * shape_of[f"blk.{b}.ssm_conv1d.weight"][1] * 4
               for b in of_kind["recurrent"])
    fixed = {
        "sliding": kv["sliding"] * min(context, window or 0),
        "recurrent": 2 * state_one + conv,  # two state buffers and the convolution history
        "draft": sum(kv_bytes(b) for b in of_kind["draft"]) * min(context, draft_window()),  # a ring
    }
    per_position = kv["full"] + kv["indexer keys"]
    resident = sum(groups.values()) - groups["ngram"]
    cache = per_position * context + sum(fixed.values())

    # A window of w tokens reads the dense weights and the head once and the union of its tokens' experts: as if each
    # token routed independently, E * (1 - (1 - k / E)^w) experts a layer. Attention reads each position's K/V once a
    # window (sparse attention: top_k cells and the pooled keys), recurrent layers read and write their state.
    def window_bytes(w: int) -> float:
        experts = groups["experts"] * (1 - (1 - share) ** w) if expert_count else 0
        return per_token["dense"] + per_token["head"] + experts + (groups["indexer"] if sparse else 0)

    def attention_reads(c: int) -> float:
        full = sum(kv_bytes(b) * (min(c, top_k) if sparse else c) for b in of_kind["full"]) + kv["indexer keys"] * c
        return full + kv["sliding"] * min(c, window or 0) + 2 * state_one

    def attention_flops(p: int) -> float:  # one token at position p: scores and the weighted sum of values
        cells = {"full": min(p, top_k) if top_k and p > top_k else p, "sliding": min(p, window or 0)}
        out = sum(2 * n_head * (key_len + value_len) * cells[kinds[b]] for b in of_kind["full"] + of_kind["sliding"])
        if top_k and p > top_k:
            out += sum(2 * key("attention.indexer.head_count") * idx_len * p / ratios[b] for b in of_kind["full"])
        return out

    def mean_attention_flops(n: int) -> float:
        step = max(1, n // 256)
        points = range(step // 2 + 1, n + 1, step)
        return sum(attention_flops(p) for p in points) / len(points)

    matrix = sum(
        math.prod(shape) * (share if group == "experts" else 1)
        for _, _, _, _, shape, _, group in rows
        if (group in ("dense", "experts") or group == "indexer" and sparse) and sum(d > 1 for d in shape) >= 2
    )
    return {
        "arch": arch,
        "kinds": kinds,
        "rows": rows,
        "groups": groups,
        "tied": tied,
        "per_token": per_token,
        "decode": decode,
        "kv": kv,
        "fixed": fixed,
        "per_position": per_position,
        "resident": resident,
        "cache": cache,
        "sparse": sparse,
        "window_bytes": {w: window_bytes(w) for w in WIDTHS},
        "attention_reads": attention_reads(context),
        "state_reads": 2 * state_one,
        "flops": {"matrices": 2 * matrix, "head": 2 * n_embd * n_vocab},
        "attention_flops": {n: mean_attention_flops(n) for n in sorted({4096, context})},
        "expert_count": expert_count,
        "expert_used": expert_used,
    }


def gb(x: float) -> str:
    return f"{x / GB:,.2f} GB"


def gib(x: float) -> str:
    return f"{x / GIB:,.2f} GiB"


def size(x: float) -> str:
    return gib(x) if x >= 0.1 * GIB else f"{x / (1 << 20):,.1f} MiB" if x >= 1 << 20 else f"{x / 1024:,.1f} KiB"


def runs(blocks: list) -> str:
    """0, 1, 2, 4, 5 -> "0-2, 4-5"."""
    out, start = [], None
    for i, b in enumerate(blocks):
        start = b if start is None else start
        if i + 1 == len(blocks) or blocks[i + 1] != b + 1:
            out.append(f"{start}-{b}" if b > start else str(b))
            start = None
    return ", ".join(out)


def summary(v) -> str:
    if isinstance(v, str) and len(v) > 80:
        return f"<{len(v):,} characters>"
    if isinstance(v, list) and len(v) > 64:
        return f"[{len(v):,} values]"
    return str(v)


def report(path: Path, args) -> str:
    meta, tensors, missing = read_model(path, args.values)
    vectors = values(tensors) if args.values else []
    tensors = [t[:3] for t in tensors]
    table, dequantized = engine_formats()
    a = analyze(meta, tensors, table, args.context)
    arch, groups, kinds = a["arch"], a["groups"], a["kinds"]
    out = [f"# {meta.get('general.name', path.name)}", ""]
    total = sum(groups.values())
    out.append(f"`{path.name}`: {len(tensors):,} tensors, {gib(total)} ({gb(total)}) of weights in "
               f"{meta.get('split.count', 1)} file(s)"
               + (f" (shards {missing} not found: their tensors are not counted)" if missing else "")
               + f". Architecture `{arch}`: "
               + ("the engine reads it." if engine_reads(arch) else "**the engine does not read it yet** "
                  "(no src/model/*.cpp names it)."))
    out += ["", "## Architecture keys", ""]
    out += [f"- `{k}` = {summary(v)}" for k, v in meta.items() if k.startswith((f"{arch}.", "general."))]
    vocab = meta.get("tokenizer.ggml.tokens", [])
    out += ["", f"Tokenizer `{meta.get('tokenizer.ggml.model')}`, pre-tokenizer `{meta.get('tokenizer.ggml.pre')}`, "
            f"{len(meta.get('tokenizer.ggml.tokens', [])):,} tokens, {len(meta.get('tokenizer.ggml.merges', [])):,} "
            f"merges, chat template {len(meta.get('tokenizer.chat_template', '')):,} characters"]
    for k, v in meta.items():
        if k.startswith("tokenizer.") and k.endswith("_token_id"):
            out.append(f"- {k.split('.')[-1][:-9]}: {v} `{vocab[v] if 0 <= v < len(vocab) else '?'}`")
    out += [f"- {k[15:]}: {v}" for k, v in meta.items() if k.startswith("tokenizer.ggml.add_")]
    types = meta.get("tokenizer.ggml.token_type", [])
    if types:
        counts = sorted(Counter(types).items())
        out.append("- token types: " + ", ".join(f"{n:,} {TOKEN_TYPES.get(t, t)}" for t, n in counts))
        named = [i for i, t in enumerate(types) if t in (3, 4) and "reserved" not in vocab[i]]
        more = f" and {len(named) - 64:,} more" if named[64:] else ""
        out.append("- control and user-defined tokens, the reserved ones left out: "
                   + ", ".join(f"{i} `{vocab[i]}`" for i in named[:64]) + more)
    if args.template:
        args.template.write_text(meta.get("tokenizer.chat_template", ""))
        out.append(f"- chat template written to {args.template}")
    counted = Counter(kinds.values())
    out += ["", "Blocks: " + "; ".join(f"{n} {k} ({runs([b for b in sorted(kinds) if kinds[b] == k])})"
                                       for k, n in counted.items())]

    out += ["", "## Tensors by role", "", "| Role | Blocks | Formats | Shape | Bytes | Group |",
            "| --- | ---: | --- | --- | ---: | --- |"]
    by_role = defaultdict(list)
    for row in a["rows"]:
        by_role[(row[2], row[6])].append(row)
    for (role, group), rs in sorted(by_role.items(), key=lambda kv: (kv[0][1] == "draft", -sum(r[5] for r in kv[1]))):
        formats = Counter(r[3] for r in rs)
        shapes = sorted({tuple(r[4]) for r in rs})
        out.append(f"| `{role}` | {len([r for r in rs if r[1] is not None]) or ''} | "
                   + ", ".join(f"{f} x{n}" if len(formats) > 1 else f for f, n in formats.most_common())
                   + f" | {' / '.join('x'.join(map(str, s)) for s in shapes[:3])}{' ...' if len(shapes) > 3 else ''} "
                   f"| {size(sum(r[5] for r in rs))} | {group} |")

    out += ["", "## Formats", "", "| Format | Tensors | Bytes | Engine |", "| --- | ---: | ---: | --- |"]
    by_format = defaultdict(list)
    for row in a["rows"]:
        by_format[row[3]].append(row[5])
    for fmt, sizes in sorted(by_format.items(), key=lambda kv: -sum(kv[1])):
        out.append(f"| {fmt} | {len(sizes):,} | {size(sum(sizes))} | "
                   + ("dequantizes" if fmt in dequantized else "**not supported**") + " |")

    pt, decode = a["per_token"], a["decode"]
    out += ["", "## Read per generated token, before speculation", "", "| What | Bytes | Share |",
            "| --- | ---: | ---: |"]
    out.append(f"| Dense: the trunk's tensors but its routed experts and indexer | {gb(pt['dense'])} | "
               f"{pt['dense'] / decode:.1%} |")
    if a["expert_count"]:
        out.append(f"| Routed experts, {a['expert_used']} of {a['expert_count']} a layer | {gb(pt['experts'])} | "
                   f"{pt['experts'] / decode:.1%} |")
    out.append(f"| Output head{' (tied to the token embedding)' if a['tied'] else ''} | {gb(pt['head'])} | "
               f"{pt['head'] / decode:.1%} |")
    out.append(f"| **Per token** | **{gb(decode)}** | |")
    out.append(f"| One token embedding row | {pt['embedding row'] / 1e3:,.1f} KB | |")
    if pt["n-gram rows"]:
        out.append(f"| N-gram table rows (from the SSD) | {pt['n-gram rows'] / 1e3:,.1f} KB | |")
    if groups["indexer"]:
        out.append(f"| Sparse attention's indexer, past {meta[f'{arch}.attention.indexer.top_k']:,} positions "
                   f"| {gb(groups['indexer'])} | |")
    if groups["draft"]:
        out.append(f"| Draft blocks (`nextn_predict_layers`), read by drafting | {gb(groups['draft'])} | |")
    out.append(f"\nOne token at a time at {args.bandwidth:g} GB/s: {args.bandwidth * GB / decode:,.1f} tok/s at most.")

    kv, fixed = a["kv"], a["fixed"]
    out += ["", "## KV and state", "", "| Block kind | Blocks | Bytes |", "| --- | ---: | --- |"]
    window = meta.get(f"{arch}.attention.sliding_window")
    for kind, label in (("full", "a token"), ("sliding", f"a token, up to {window} positions")):
        if counted[kind]:
            out.append(f"| {kind} attention | {counted[kind]} | {kv[kind]:,} {label} (F16 K and V) |")
    if kv["indexer keys"]:
        out.append(f"| indexer keys, pooled | {counted['full']} | {kv['indexer keys']:,.0f} a token (F16) |")
    if counted["recurrent"]:
        out.append(f"| recurrent | {counted['recurrent']} | {gib(fixed['recurrent'])} a sequence "
                   "(F32 state in two buffers and the convolution history) |")
    if counted["draft"]:
        out.append(f"| draft | {counted['draft']} | {gib(fixed['draft'])} "
                   f"(a ring of the last {draft_window():,} positions) |")

    memory = args.memory * GIB
    need = a["resident"] + a["cache"]
    out += ["", f"## Memory at a context of {args.context:,} tokens", ""]
    out.append(f"- Weights kept in memory: {gib(a['resident'])}"
               + (f" (the n-gram table's {gib(groups['ngram'])} stays on the SSD)" if groups["ngram"] else ""))
    out.append(f"- KV, indexer keys and state: {gib(a['cache'])}")
    out.append(f"- Together {gib(need)} of {args.memory:g} GiB: "
               + (f"fits, {gib(memory - need)} left for the engine's workspaces" if need <= memory
                  else f"**{gib(need - memory)} too much**"))
    if a["per_position"] and a["resident"] <= memory:
        room = (memory - a["resident"] - sum(fixed.values())) / a["per_position"]
        out.append(f"- The longest context that fits weights and KV: {int(room):,} tokens (`context_length` "
                   f"{meta.get(f'{arch}.context_length', 0):,})")
    if need > memory and groups["experts"]:
        layers = len({r[1] for r in a["rows"] if r[6] == "experts"})
        each = groups["experts"] / (a["expert_count"] * layers)
        total_experts = round(groups["experts"] / each)
        keep = max(0, int((memory - need + groups["experts"]) / each))
        out.append(f"- Routed experts that stay resident: {keep:,} of {total_experts:,} ({keep / total_experts:.0%}); "
                   "the rest are read from the SSD when routed to")

    out += ["", f"## Decode roofline at {args.bandwidth:g} GB/s", "",
            "Each window reads the weights once; tokens a second if every token of the window is accepted. "
            + ("Experts: the union of the window's tokens', as if each routed independently. " if a["expert_count"]
               else "")
            + f"At {args.context:,} tokens of context a window also reads {gb(a['attention_reads'])} of K/V"
            + (f" and indexer keys, and recurrent layers read and write {gb(a['state_reads'])} of state" if
               a["state_reads"] else "") + ".", "",
            "| Tokens | Weights | ms | tok/s | ms at the context | tok/s at the context | GFLOP |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    bw = args.bandwidth * GB / 1e3
    for w, weights in a["window_bytes"].items():
        start, long = (weights + a["state_reads"]) / bw, (weights + a["attention_reads"]) / bw
        flops = w * (a["flops"]["matrices"] + a["flops"]["head"])
        out.append(f"| {w} | {gb(weights)} | {start:.1f} | {w / start * 1e3:,.1f} | {long:.1f} | {w / long * 1e3:,.1f} "
                   f"| {flops / 1e9:,.0f} |")

    f = a["flops"]
    out += ["", "## Prompt FLOPs a token", "",
            f"- Matrices of the trunk: {f['matrices'] / 1e9:,.1f} GFLOP"
            + (" (routed experts: the token's own)" if a["expert_count"] else ""),
            f"- Output head: {f['head'] / 1e9:,.1f} GFLOP (only the tokens whose scores are needed)"]
    for n, flops in a["attention_flops"].items():
        out.append(f"- Attention, the mean over a {n:,}-token prompt: {flops / 1e9:,.2f} GFLOP")
    if counted["recurrent"]:
        out.append("- Recurrent layers' state updates: not counted")
    if vectors:
        out += ["", "## Values of the 1-D tensors", ""] + vectors
    return "\n".join(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("file", type=Path, help="the model's GGUF, shard 1 of a split file")
    p.add_argument("--memory", type=float, default=51,
                   help="GiB the engine may use (default 51: the development Orin 64 GB with no engine running)")
    p.add_argument("--context", type=int, default=262144, help="tokens of context (default 262,144)")
    p.add_argument("--bandwidth", type=float, default=180, help="GB/s the GPU streams (default 180, measured)")
    p.add_argument("--values", action="store_true", help="also read every 1-D tensor's values (needs the whole file)")
    p.add_argument("--template", type=Path, help="write the chat template to this file")
    args = p.parse_args()
    print(report(args.file, args))


if __name__ == "__main__":
    sys.exit(main())

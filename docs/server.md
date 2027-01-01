# The server

`torch_server` serves the model over the OpenAI chat API, on top of the engine's C API (`include/torch_engine.h`,
`libtorch_engine.so`). It is Python 3.12 with the standard library plus `tokenizers`, `jinja2` and `markupsafe`
(architecture decision 13), Pillow for images (imported only when one comes) and llguidance for
[JSON answers](#json-answers) (imported only when one is asked for), installed with hashes from
`server/requirements.txt`:

```sh
python3.12 -m venv ~/.local/torch-server
~/.local/torch-server/bin/pip install --no-deps --require-hashes -r server/requirements.txt
PYTHONPATH=server ~/.local/torch-server/bin/python -m torch_server \
  --library build/libtorch_engine.so --torch-bin build/torch \
  --model Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf --draft draft-iq4.gguf --context 262144
```

(`scripts/install.sh` installs `torch-server`, which passes the installed paths.) It exports the tokenizer and chat
template from the model file at start (`torch inspect --export-tokenizer` into a `torch-tokenizer-PID-*` folder in the
temporary directory, removed when the server ends, on SIGTERM too, and at the next start if the server was killed;
or `--tokenizer DIR` for files exported before), loads the model and listens on `http://127.0.0.1:8080/v1`. For each supported model file it uses that file's
shipped calibration unless told otherwise (`calibration/ed59f920/` for the IQ3_S file, `calibration/f5d175de-UD-IQ3_XXS/`
for the UD-IQ3_XXS file, chosen by the name of `--model`): the placement for speculative decoding (or for one token at
a time without a draft file) and the draft head's vocabulary (81,920 rows; 40,960 for the Qwen4 file); `--placement
none` turns the placement off.
The UD-IQ3_XXS file takes the same draft file. `--swaps` (experts made resident after each window) defaults to 128 and `--prefill` to 4,096. A window whose
misses fill the expert staging swaps the ones it holds in at that point; `TORCH_SWAP_WHEN_FULL=0` in the environment
turns that off (and `--lend-kv` does). For those two files, with one slot and no `--kv-tokens`, the server also
lends the KV cache's unused tail to more experts by default (`--lend-kv`: about 4,000 more resident at 4,096 tokens,
the same tokens; `--no-lend-kv` turns it off). `python -m torch_server --help` lists every option.

**Qwen4-35B-A3B.** `--draft` names Qwen's updated draft layer, `mtp-Qwen4-35B-A3B-Q8_0.gguf` (shard 1 also works:
it carries the earlier layer, which is accepted less often), and `--vision` its vision encoder for [images](#images):

```sh
PYTHONPATH=server ~/.local/torch-server/bin/python -m torch_server \
  --library build/libtorch_engine.so --torch-bin build/torch \
  --model Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf --draft mtp-Qwen4-35B-A3B-Q8_0.gguf \
  --vision mmproj-BF16.gguf
```

Its calibration (`calibration/85a51187-Qwen4-UD-Q6_K_XL/`) is a draft vocabulary only: every expert stays resident, so
there is no placement. Its chat template names the reasoning efforts low, high (its default) and xhigh: the server
sends `minimal` and `low` as low, `medium` and `high` as high, `xhigh` as xhigh, and `none` turns thinking off. Its
tokenizer marks `<think>`, `<tool_call>` and the other tags as special; the server still writes them as text where
an answer shows what the model wrote (a malformed or cut-off call in `content`, a tag inside the reasoning), as with
Qwen3.8.

**Muse Glimmer 1.5** ([docs/glimmer.md](glimmer.md)) always reasons: its chat template has no thinking switch, so
thinking off (`reasoning_effort` `none`, `enable_thinking` false) renders its lowest effort, low ("Reasoning strength:
8"). `minimal` and `low` give low, `medium` medium, `high` high and `xhigh` xhigh; without an effort the template's
default, xhigh, applies.

`--fast-prefill` (off by default) runs the prompt's BF16 products on the Orin's tensor cores with the activations
rounded to BF16, instead of the default exact kernels. On the nine 4,096-token benchmark prompts (2026-11-14) the time
to the first token falls from 16.9 to 13.0 s on code review and from 18.4 to 14.4 s on prose and repetition. What it
trades: the prompt is then not computed bitwise as the one-token path computes it, so a greedy answer can differ from
the default's (7 of the 9 benchmark answers did, from a near-tie onwards). It stays deterministic and gives the same
result at any `--prefill` chunk size. On the IQ3_S file it stays within the model parity gate against the reference
implementation (mean KL 0.00179 against the default's 0.00143; gate 0.00328). On the UD-IQ3_XXS file it fails that
gate at one token: Torch ends the turn where the reference writes a newline (development.md, "Model parity").
Decoding is unchanged: the flag changes the time to the first token, never the speed of the answer. Prompts of 32K
tokens or more and sampled answers have not been checked with it. `TORCH_FAST_PREFILL=1` in the environment turns it
on where no option reaches (C API callers set `fast_prefill`, ABI 2).

## Endpoints

| Endpoint | |
| --- | --- |
| `POST /v1/chat/completions` | Streamed (server-sent events) or not |
| `POST /v1/completions` | A prompt as it is, without the chat template: [Completions](#completions) |
| `GET /v1/models` | The one model, by the id `--model-name` gives (default: from the file name), with `context_length` (`--context`) |
| `GET /health` | `{"status": "ok", "queued": N}` |
| `GET /metrics` | With `--metrics` only (off by default): Prometheus text, counters and gauges, never request content: [Metrics](#metrics) |

## Requests

| Field | |
| --- | --- |
| `messages` | Roles `system`, `developer` (merged into the system message by the template), `user`, `assistant` and `tool`; content a string, a list of text parts (and, in a user message, `image_url` parts: [Images](#images)), or null for an assistant. An assistant's `reasoning_content` and `tool_calls` go back into the template. |
| `tools`, `tool_choice`, `parallel_tool_calls` | Function tools; `tool_choice` `auto` (the default), `none`, `required` or a named function. See [Tool calls](#tool-calls) |
| `max_tokens`, `max_completion_tokens` | Default: what the context has left, or `--max-tokens-default` when that is given and smaller |
| `temperature` | 0 to 2, default 1.0; 0 is greedy |
| `top_p` | Above 0 to 1, default 0.95 |
| `top_k` (extension) | Default 20; 0 is off |
| `min_p` (extension) | 0 to 1, default 0 |
| `presence_penalty`, `frequency_penalty` | -2 to 2, default 0 |
| `repetition_penalty` (extension) | Above 0 to 10, default 1 |
| `seed` | 0 to 2^64 - 1. Without one, a sampled request gets a new random seed, returned as `torch.seed` |
| `stop` | A string or up to 16; matched on the answer's text, across tokens and windows |
| `stream`, `stream_options.include_usage` | |
| `n` | 1 to 128 choices, default 1. Choice i is exactly the answer the request alone gives: greedy choices are all the same (one run answers them all), and sampled choice i uses seed + i (mod 2^64), so the request with that seed and `n` 1 gives it. Sampled choices run at once in the free slots and wait in the queue together, so there are at most `--queue` of them. `usage` counts the prompt once and every choice's tokens; `torch` and `timings` are choice 0's, and `torch.seeds` lists the sampled choices' seeds. A stream sends each choice's deltas and finish under its `index`, then one `usage` and one `[DONE]` |
| `reasoning_effort` | `none` turns thinking off; `minimal` and `low` give the template's low, `medium` medium, `high` and `xhigh` its xhigh |
| `reasoning.enabled`, `reasoning.effort` | Another spelling some clients send: `enabled: false` or `effort: "none"` turns thinking off, and an effort maps as `reasoning_effort`'s does; `reasoning_effort` wins when both are given |
| `reasoning.max_tokens` | At least 1; default: no limit. The most tokens of thinking before the answer: see [Answers](#answers). Not for Muse Glimmer 1.5 (400) |
| `chat_template_kwargs.enable_thinking` | true or false; wins over `reasoning_effort` and `reasoning` |
| `torch.speculative` (extension) | false: decode one token at a time for this request (default: speculative when the server has a draft file; the tokens are the same either way). A speculative request, greedy or sampled, also checks copies of up to 7 tokens of earlier text in its windows; they are verified like drafts, so the tokens are the same |
| `torch.long_copy` (extension) | Accepted and no longer needed. Every request with speculation checks up to 256 positions at once when the answer copies an earlier passage, also when it streams, samples, calls tools or has custom stops. A request with a repetition, presence or frequency penalty uses short checks. |
| `torch.token_ids` (extension) | true: the answer's token ids in `torch.token_ids` |
| `response_format` | `text` (the default), `json_object` or `json_schema`: see [JSON answers](#json-answers) |
| `logit_bias` | Up to 1,024 token ids (as strings, below the vocabulary's size) and values from -100 to 100, added to those tokens' raw logits before each answer token is chosen (before temperature, penalties, the sampling filters and a JSON answer's grammar); -100 all but bans a token and 100 all but forces it. Log-probabilities stay the raw, unbiased model's. A request with a bias decodes one token at a time, without speculation (`torch.speculative` is then false). Entries of 0, and an empty or absent object, change nothing |
| `logprobs`, `top_logprobs` | `logprobs: true` gives each answer token's log-probability; `top_logprobs` 0 to 20 (default 0) adds that many of the most likely tokens at each place, and needs `logprobs: true`. See [Answers](#answers) |

The defaults are the model file's recommended sampling (temperature 1.0, top_k 20, top_p 0.95). Thinking is on unless
a request turns it off, as in the model's template. Penalties count only the tokens this request has generated.

Ignored: `model` (any name works; answers carry the real id), `user`, `store`, `metadata`, `service_tier`. Refused with 400 and a sentence that says why: the legacy `functions` and `function_call`, a
`tool_choice` that names none of the request's tools, `n` above 128 (or above `--queue` when sampled), `top_logprobs` outside 0 to 20 or without
`logprobs: true`, a `logit_bias` outside the limits above, audio parts, image parts without `--vision`, and a prompt plus `max_tokens` longer than the
context (`context_length_exceeded`), all before any GPU work.

## Completions

`POST /v1/completions` continues a prompt as it is: no chat template, no reasoning or tool calls, the same engine
path as chat requests.

- `prompt`: a string (encoded with the model's tokenizer; special tokens' text becomes those tokens) or a list of
  token ids; one prompt per request (a list of one is taken as it).
- `max_tokens` (default 16), `temperature`, `top_p`, `top_k`, `min_p`, the penalties, `seed`, `stop`, `n`,
  `logit_bias`, `stream`, `stream_options.include_usage` and `torch` as on `/v1/chat/completions`, with the model's
  sampling defaults.
- `logprobs`: 0 to 20 (the legacy form): `choices[].logprobs` is `{"tokens", "token_logprobs", "top_logprobs",
  "text_offset"}`, `top_logprobs` that many tokens each (as an object of text to log-probability), the values the
  same raw model's as chat's. `echo: true` puts the prompt's text before the answer's; not with `logprobs` (400).
  `suffix` and `best_of` above 1 are refused.
- The answer is `{"object": "text_completion", "choices": [{"text", "index", "logprobs", "finish_reason"}], "usage"}`
  with `torch` and `timings` as for chat; a stream sends `text_completion` chunks with the text since the last one,
  then `usage` and `[DONE]`. The answer's text keeps leading newlines, and an end token adds none.
- All but the prompt's last token are its stable part, so a later prompt that starts with this one restores it.

## Images

With `--vision` (Qwen4-35B-A3B's `mmproj-BF16.gguf`, [model-files.md](model-files.md)), a user message may hold
images, as the OpenAI chat API sends them:

```json
{"role": "user", "content": [
  {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,/9j/4AAQ..."}},
  {"type": "text", "text": "What does the sign say?"}]}
```

- The URL must be a base64 data URL of a PNG, JPEG, WebP, GIF (its first frame) or BMP picture; the server fetches
  nothing from the network. `detail` is ignored.
- Each picture is turned upright (its EXIF orientation) and resized as the model's processor resizes it: sides that
  are multiples of 32 pixels, at least 65,536 pixels and at most `--vision-max-tokens` tokens of 32 x 32 pixels
  (default 1,024, about a megapixel), the aspect ratio kept. It then takes `(width / 32) x (height / 32)` prompt
  tokens, which `usage.prompt_tokens` counts (architecture decision 15).
- Images go in user messages, at most 64 in a conversation; a message's text may not contain `<|image_pad|>`.
- A later turn that sends the same image again reuses the prompt state after it, as for text (see
  [Sessions](#sessions)); a different image ends the shared prefix where it starts.
- Measured on the Orin (2026-12-05): a 640 x 488 JPEG takes 300 tokens and the prompt of a one-question chat takes
  0.98 s from the request to the first token (decoding, resizing and encoding the image, then prefilling 339 tokens).
  The encoder alone takes 0.18 s for 300 tokens and 0.66 s for 972 ([performance.md](performance.md)).

## Answers

- `message.content` is the answer and `message.reasoning_content` the thinking, split on the token ids of `<think>`
  and `</think>`, not on text. With thinking on, the generation prompt ends with `<think>`, and the model writes the
  reasoning and `</think>`.
- `reasoning.max_tokens` limits the thinking. After that many tokens the server writes `</think>` and the model goes on
  from there (penalties then count from there). The engine has mostly read past the limit by then, so it reads the
  reasoning in again once, 8 tokens at a time: on Qwen4-35B-A3B on the Orin, 2026-12-29, 6 s for 1,000 tokens and 53 s
  for 8,192. A request whose thinking ends within the limit gives the same tokens as without one. When the thinking
  leaves no room in `max_tokens` for an answer, the request ends with `finish_reason` `length`.
- `finish_reason` is `stop` (an end token, `<|im_end|>` or `<|endoftext|>`, or a stop string), `length` or
  `tool_calls`.
- `usage`: `prompt_tokens`, `completion_tokens` (up to the token that completed a stop string),
  `prompt_tokens_details.cached_tokens` (prompt tokens the session kept), `completion_tokens_details.reasoning_tokens`.
- `torch`: `cached_tokens`, `stable_tokens` (what the next turn can keep), `speculative`, `seed`, `prompt_seconds`
  (the time to the first token), `decode_seconds`, `prompt_tokens_per_second`, `decode_tokens_per_second`,
  `tokens_per_window`, `resident_experts`, `total_experts`, and `expert_hits` and `expert_misses` (routed experts found
  resident or read from the SSD since the server started; a request's are the difference from the one before).
- `timings`: numbers from `usage` and `torch` under the names proxies and dashboards already read: `cache_n` and
  `prompt_n` (prompt tokens kept and read), `prompt_ms`, `prompt_per_second`, `predicted_n`, `predicted_ms` and
  `predicted_per_second`.
- Streams: a first chunk with `delta: {"role": "assistant", "content": ""}`, deltas of `content` and
  `reasoning_content`, a chunk with `finish_reason`, `torch` and `timings`, one with `choices: []` and `usage` when
  `include_usage` is set, then `data: [DONE]`. During the prompt the server sends a comment per prefill chunk
  (`: prefill 4096/131072`) so client and proxy read timeouts do not fire.
- `logprobs: true`: `choices[].logprobs` is `{"content": [...], "refusal": null}` (otherwise null), one entry per
  completion token in order, the same tokens `usage.completion_tokens` counts: `token` (its text; a special token's
  name), `logprob`, `bytes` (its UTF-8 bytes; a token can hold part of a character) and `top_logprobs` (that many
  entries of the most likely tokens there, the most likely first, without `top_logprobs` of their own). Reasoning
  tokens have entries too, in the same list, as servers that split `reasoning_content` from the token stream report
  them; tokens the server writes into the answer (`</think>` at `reasoning.max_tokens`, a forced call's start, the gap
  before a JSON answer after thinking) have the model's log-probabilities of them. A stream's chunks carry the entries
  of the tokens since the last chunk, in `choices[].logprobs` beside each delta; tokens without text of their own
  (tags, a call before it is complete) go with the next chunk that is sent. The values are the model's own
  distribution: the F32 log-softmax of the raw logits over the vocabulary, before `logit_bias`, temperature,
  penalties, `top_k`, `top_p`, `min_p` and a JSON answer's grammar, at each token's own place (a speculative window's verified columns),
  so a sampled token's entry is not the probability it was drawn with. -9999 stands for minus infinity. The tokens
  are the same with and without `logprobs`.
- Errors are `{"error": {"message", "type", "param", "code"}}`, also as an event once a stream has started.

## Tool calls

The server passes `tools` to the model file's chat template, which lists them in the system message and asks the model
to answer a call as XML: a `<tool_call>` block holding `<function=NAME>` and one `<parameter=KEY>` block per argument.
The server reads those blocks back into OpenAI `tool_calls` and runs nothing itself: your client decides what to
execute, and should ask before anything destructive.

Requests:

- `tools`: objects with `type` `function` and `function.name` (1 to 256 characters without whitespace, `<`, `>` or
  `=`; no two alike), optional `description` and `parameters` (a JSON schema object). They reach the template as
  sent. `strict` has no effect: calls are not constrained (only [JSON answers](#json-answers) are), and the server
  does not validate arguments against the schema. `tools: []` is no tools.
- `tool_choice`: `auto` (the default), `none`, `required`, or `{"type": "function", "function": {"name": NAME}}`
  naming one of the request's tools. With `none` the tools stay in the prompt, so it keeps its cached prefix, and no
  call is read: a call the model writes anyway comes back as text in `content`. With `required` or a name the server
  writes the start of the call itself, as if the model had: `<tool_call>` and `<function=`, then the name for a named
  function (and for `required` when the request has one tool; otherwise the model picks the name), and the model
  writes the rest. With thinking on the model reasons first: the server stops it at `</think>`, adds the call's start
  and goes on in place: the engine keeps what it read of the reasoning and reads only `</think>` and the start (C API
  ABI 9, `continues`), with the same tokens as reading it all in again (penalties then count from the call's start).
  Only the start is forced: the model could still name a function the request does not define or write a block that
  does not parse, and the answer then comes back as below. A `max_tokens` too small for the reasoning and the call's
  start ends the answer with `finish_reason` `length` and no call.
- `parallel_tool_calls: false` ends the answer at the first complete call.
- History: an assistant message's `tool_calls` with `function.arguments` as JSON text (as the API sends it), as an
  object, or empty; `role: "tool"` messages after the assistant message that made the calls, in the same order (the
  template pairs results with calls by order; `tool_call_id` is accepted and not used).

Answers:

- Content before the first call streams as usual, without the whitespace before the call. From the first
  `<tool_call>` token on the server holds the text, and at the end sends each call whole, as the API's
  `delta.tool_calls` with `index`, `id` (`call_` and 24 hex digits), `type` and `function.name` and
  `function.arguments` (a JSON object as text, `{}` without arguments), then `finish_reason: "tool_calls"`. While a
  call is held, a stream sends a comment every 5 s (`: tool call N tokens`) so read timeouts do not fire. Without
  streaming, `message.tool_calls`, with `content` null when the model wrote nothing before the calls.
- Argument types follow each parameter's schema, since the template writes strings as they are and other values as
  JSON: a value is parsed as JSON when its schema allows a type other than string and the JSON is of such a type; a
  parameter of no stated type (or one the schema does not declare) is parsed as JSON unless that gives a string;
  everything else stays the text as written. Qwen4-35B-A3B often writes `True`, `False` and `None`: where the schema
  allows a boolean or null they count as `true`, `false` and `null`.
- A value ends at the first `</parameter>` that ends the call or comes before the next parameter the tool declares,
  so a value may hold that text, or a whole call, itself.
- A call to a function the request did not define is returned as a call: the client can answer it with an error.
- Nothing is invented from text that is not a call: when a block does not parse (or none completes), the text from
  the first `<tool_call>` on comes back as `content`, as the model wrote it, with `finish_reason` `stop` (or `length`).
  A block cut off by `max_tokens` after complete calls is dropped and the complete calls are returned.
- After a call the template allows only another call: any other text ends the answer there, and is not returned.
- Stop strings match the content before the first call, never inside a call.
- A `<tool_call>` the model writes inside its reasoning stays reasoning text.

The template puts tool definitions and reasoning instructions in the system block. Conversations with identical
tokens in that block can share it. Changing a tool definition or a reasoning setting can change the prefix.
A follow-up with tool results can reuse the previous stable turn. The engine feeds the answer, the tool calls
and the results that follow the saved position.

Some agent clients require `--context 65536` or more. They read the limit from `/v1/models`. Many send no
`max_tokens`. In that case the answer, including reasoning, can use the remaining context.

Text leaves the server through a table of each token's bytes and an incremental UTF-8 decoder, so a character split
across tokens is never cut; control tokens never appear as text.

## JSON answers

`response_format` asks for an answer that is JSON, as the OpenAI API defines it:

- `{"type": "json_object"}`: any JSON object.
- `{"type": "json_schema", "json_schema": {"name": "...", "schema": {...}, "strict": true}}`: a value of that schema.

The answer's `content` is then that JSON, unless `max_tokens` cuts it (`finish_reason` `length`) or a stop string ends
it. Before each token the server works out which tokens can continue the JSON, with llguidance
(`server/torch_server/grammar.py`), and the engine draws only from those: every other token's logit becomes minus
infinity before the argmax or the sampler (the C API's `allowed` callback, ABI 8), so temperature, seeds and penalties
work as usual over the tokens that remain. The official client's `parse()` takes these answers.

- The schema: JSON Schema's `type`, `properties`, `required`, `additionalProperties`, `items`, `prefixItems`,
  `minItems`, `maxItems`, `enum`, `const`, `anyOf`, `allOf`, `oneOf` (where it equals `anyOf`), `$ref` within the
  schema (recursive too), `minLength`, `maxLength`, `pattern`, `minimum`, `maximum`, the exclusive bounds,
  `multipleOf`, and the formats `date-time`, `time`, `date`, `duration`, `email`, `hostname`, `ipv4`, `ipv6`, `uuid`
  and `uri`. With `strict: true` a schema that uses anything else is refused (400, with the reason); without it the
  rest is ignored and the answer follows what remains. Annotations (`title`, `description`, `default`) are fine.
- Object properties come in the order the schema lists them. Between JSON tokens there may be whitespace, at most 64
  characters at a place (a model that wants to write something else cannot fill the answer with blank lines), and
  none before or after the value.
- `<think>`, `<tool_call>` and their closing tags are never drawn inside the JSON.
- The JSON is generated one token at a time, without drafts or copy checks, and the mask costs some CPU time a token:
  see [Measured](#measured). The first JSON answer after the server starts takes about 2 s more on the Orin, while
  llguidance reads the tokenizer.
- With tools (`tool_choice` `auto`) the answer is either tool calls or the JSON, as the model's own tokens decide: the
  tokens it would draw without the mask (the argmax; for a sampled request the same seeded draw over every token). A
  first token that can start the JSON starts it. Any other (text, a blank line) is drawn as the model's and held back,
  not sent. If the model then starts a call (`<tool_call>`) within 64 tokens, the answer is the calls, without that
  text, and nothing more is constrained, so the calls come as without `response_format`. If it ends or writes on
  instead, the JSON is generated again from the answer's beginning: such an answer takes longer by the text held back
  (at most 64 tokens, one at a time). So a model that would have answered in text answers in JSON, and one that would
  have called a tool calls it. With `tool_choice` `none` the answer is the JSON.
- With thinking on the model reasons first, as without `response_format` (with drafts): the server stops it at
  `</think>` and the JSON follows in place, without reading the reasoning in again, as for a forced call
  (penalties then count from the JSON's start). A `max_tokens` too small for the reasoning ends the answer with
  `finish_reason` `length` and no content; a model that ends its turn without closing its reasoning gives no content
  either (`finish_reason` `stop`).
- With `tool_choice` `required` or a named function the answer is the call: `response_format` does not apply.
- Muse Glimmer: its template writes a `json_schema`'s schema into the system message, and one grammar covers the
  whole reply (`MessagesConstraint`): its messages to `self` and `commentary`, and with tools its calls, are free text,
  and its message to `user` is the JSON. It reasons as without `response_format`, one token at a time; the two
  bullets above on tags and thinking are the Qwen models'.

## Sessions

Send the whole conversation with each request. The server marks the end of the system and tools block and the end
of the stable conversation history. A checkpoint saves the model state at one of these token positions. The engine
uses the longest saved prefix that exactly matches the request's token ids. It feeds the remaining tokens.

By default, the server keeps the immediately preceding stable turn. It reserves no extra memory for checkpoints.
Set `--prefix-memory-gib 2` to reserve 2 GiB for multiple conversations. A new conversation can then reuse a system
block. After a title request, the next conversation turn can restore its saved history. The engine keeps the current
and previous turn while space permits. It gives shared blocks priority when it needs to free space.

The reservation comes out of the memory that holds experts. With `--prefix-memory-gib 2` the server held about 1,040
fewer resident experts (16,508 instead of 17,548, -5.9%), and generation on fresh prompts was 0.44 to 0.86 tokens per
second slower: code review 36.94 -> 36.50, prose 33.50 -> 32.70, repetition 51.08 -> 50.22 (medians of three
requests each, [performance](performance.md)). Leave it at 0 if conversations rarely share a prefix.

The response's `torch.cached_tokens` counts the tokens the engine skipped. `torch.restored` is null for a fresh
prompt. It is `arena` when the required rows are still in place, `memory` for rows copied back from memory, or
`disk` when the restore read a checkpoint file. `torch.restore_seconds` measures the selected restore.
`torch.parked_bytes` counts positional row bytes saved before this request would overwrite them.
`torch.checkpoints_memory` and `torch.checkpoints_disk` count retained entries by storage location.

Disk caching requires `--prefix-disk DIR`. The directory must belong to the server user and have mode 0700.
The server can create it. It must be on a file system that takes unnamed direct-I/O files, such as a local ext4 or
XFS file system: the server writes and reads one page there at start and refuses to start otherwise (tmpfs on many
kernels, overlay and network file systems do not take them). The default limit with disk enabled is 8 GiB. Set `--prefix-disk-gib N` to change it.
The files contain conversation state. They are private to the process and disappear when its file descriptors
close. A failed read or checksum makes the engine try a shorter prefix or feed the whole prompt.
See [Security](../SECURITY.md).

With KV lending (`--lend-kv`), the engine uses idle attention rows to hold experts. A checkpoint restore takes the
rows it needs back first, so checkpoints of any length work as without it. With both extra tiers off, the original
single-turn slot still supports an immediate follow-up.

## Several requests at once

`--slots N` (1 to 8) runs up to N requests at once, for clients that send several at a time (an agent's
subagents). Each request takes a slot with a KV cache of `--context` tokens of its own (`--slots 4 --context 65536`
takes about the memory of one 262,144-token slot) and gets the same tokens it gets alone; their windows share the
GPU's passes over the weights (architecture decision 16). While others decode, their drafts share each pass's
8 columns, the likeliest first, and a new prompt is read in chunks of 512 tokens that take at most about half of the
GPU's time. A request takes the slot whose last prompt it continues furthest, so a conversation's next turn finds its
earlier turns' state there; saved prefixes (`--prefix-memory-gib`, `--prefix-disk`) serve every slot. Slots also
work with Qwen3.8-Flash-Next, whose experts do not all fit: 4 slots give about 1.5 times one slot's tokens a second,
each request slower (`--kv-tokens` keeps more experts resident). While experts miss, a new prompt goes in full chunks,
so the other slots wait for its whole chunk. `--contexts 262144,65536,65536,65536` gives each slot its own size instead (and
sets `--slots`): a long request takes the long slot, shorter ones the others, and a request that gives no
`max_tokens` may generate until its slot is full. `--kv-tokens N` pages the slots' K/V rows from one pool of N
positions instead (a multiple of 256): with `--slots 4 --context 262144 --kv-tokens 131072`, any one request may use
the whole context while four together share 131,072 positions, about 2 GiB of K/V. A slot that runs no request keeps
its session until another request needs its pages; its saved prefixes are parked first. A request waits while busy
slots hold the pages for its prompt, and one that finds no free page for its next window ends there, with finish
reason `length`.

## Limits and cancelling

- `--slots` requests run at once (default 1), each on an engine thread of its own; `--queue` more may wait (default
  4). Beyond that: 429 with `Retry-After: 1`.
- The body is at most 16 MiB (`--max-body-mib`), and a client has 60 s to send its request.
- Between windows and between prefill chunks the engine thread checks the client's connection and stops when it has
  closed, streaming or not. During the prompt the check comes once per prefill chunk, so a cancel there takes effect
  at the end of the current chunk: about 19 s at the default 4,096-token chunks. A request that does not stream
  sends nothing until its answer, so prompts above about 100K tokens need streaming or a client timeout above the
  usual 10 minutes.

## Metrics

`--metrics` serves `GET /metrics` in Prometheus' text format (behind `--api-key` like the rest). Without the flag
there is no `/metrics` and nothing is counted. Numbers only, never a prompt, an answer or token ids:

| Metric | |
| --- | --- |
| `torch_requests_total{endpoint, code}` | Counter: POST requests by endpoint (`chat`, `completions`, `other`) and HTTP status; 0 when the client left before an answer |
| `torch_engine_runs_total{status}` | Counter: engine runs (each sampled choice, and each call of a request the server continues) that ended `ok`, `cancelled` or with an `error` |
| `torch_prompt_tokens_total`, `torch_cached_tokens_total` | Counters: the runs' prompt tokens, and those of them restored instead of read |
| `torch_generated_tokens_total` | Counter: tokens the engine generated |
| `torch_prefill_seconds_total`, `torch_decode_seconds_total` | Counters: the engine's prompt and generation time |
| `torch_slots`, `torch_slots_busy`, `torch_queue_length` | Gauges: slots, slots running a request, requests waiting for one |

## Security

- `/metrics` exists only with `--metrics`, and holds counts and times, no request content.
- The server listens on 127.0.0.1. Another `--host` needs `--api-key` (`Authorization: Bearer KEY`, compared in
  constant time). There is no TLS.
- Against web pages posting to a local server: requests must be `Content-Type: application/json` (a browser has to
  ask first, and the server answers no such question), the server sends no CORS headers, and on a loopback address
  the `Host` header must name localhost, 127.0.0.1 or ::1 (DNS rebinding). `--allowed-hosts NAME ...` allows more
  names, for a proxy that passes its caller's `Host` on; `'*'` allows any and so turns this check off.
- Logs hold the method, path and status, never prompt text.
- Message text is not isolated from the chat structure: `<|im_start|>` typed inside a message becomes the control
  token, as with the model's own renderer. Tool results are the exception, because nobody typed them (a fetched page,
  a file): a result that holds the text of any of the tokenizer's added tokens (`<|im_end|>`, `<tool_call>`,
  `</tool_response>`, ...) is encoded as plain text, so it cannot end its turn, open a system message or forge a call.
  Results without such text are encoded exactly as the template renders them.
- Tool definitions, arguments and results are prompt text: they are never logged, and the server executes nothing.
- Images are decoded in the request's HTTP thread with Pillow, from data URLs only (the server opens no connection
  for an image). Pictures over 64 megapixels are refused before they are decoded, so a small file cannot make the
  server allocate a huge one.

## Measured

On the Jetson AGX Orin 64 GB, 2026-11-13, at the race settings (`--context 262144 --prefill 4096`, the
`calib-g-spec.txt` placement, the draft file, `--swaps 32`), with `tests/server/board_gates.py`:

- Greedy ids through the server equal `torch run`'s on the 9 race request bodies (4,096 prompt tokens, 256 generated),
  speculative and one-token: 18 of 18.
- Seeded sampled requests (temperature 1.0, top_k 20, top_p 0.95, 128 tokens) give the same ids speculative and
  one-token: 3 prompts x 2 seeds.
- Decode speed, review prompt 1, server and `torch run` alternating in one session: 25.57 and 25.41 tok/s against
  25.61 and 25.40.
- A stream closed by its client stopped the engine 2 tokens and 72 ms later. A request closed 2 s into its 4,096-token
  prompt stopped when that prefill chunk ended (19.6 s per chunk), with no token generated.
- Turn 2 kept turn 1's stable prefix (`cached_tokens` 12 of a 19-token first prompt). The same 4,096-token request
  again answered its first token in 0.1-0.2 s instead of 19.6-19.8 s.
- The official `openai` client (3.50.0, `server/requirements-test.txt`) worked streamed and not, with thinking on and
  off.

Tool calls, on the same board on 2026-11-14 (`--context 65536 --max-tokens-default 16384`, the draft file, the default
sampling with fixed seeds), with `tests/server/board_gates.py URL tools`:

- Three tools (weather, calculator, file search), five prompts, thinking off with two seeds and on with one: 15
  requests, and each of the 15 calls the prompts asked for parsed, two parallel calls where two cities were asked
  for, all with arguments of their schema's types (an integer, a boolean, an array of strings, an enum value). None
  came back as text, and none was written inside the reasoning. The prompt that needed no tool was answered in text.
- The same seeded request streamed and not gave the same calls.
- The follow-up turn with the tool results kept turn 1's prompt: `cached_tokens` 484 of 608 (thinking off) and 522
  of 741 (on), with 1.95 and 2.43 s to the first token.
- Requests without tools: the 9 race request bodies gave the same greedy ids through this server as through 0.2.0's,
  9 of 9, with the same library in one session.
- A smoke test with an open-source agent client from another machine through an SSH tunnel, four file tools, thinking
  on: two tasks (read a file and write one value to a new file; write a three-line file and edit one line) finished in
  4 and 5 requests (29 and 39 s), each follow-up keeping the previous request's prompt (`cached_tokens` 2,068 to
  2,743), the first prompt (2,073 tokens: the client's system prompt and tools) in 8.5 s.

JSON answers, on the same board on 2026-12-18 (Torch 0.8.17 with them; one slot, `--context 262144`, the draft file),
with `tests/server/board_gates.py URL json [on]`, `torch run` and the C API:

- Twelve schemas (nested objects, arrays of objects, enums, nullable fields, a union, bounded numbers, a pattern and
  string lengths, quotes, backslashes and newlines in strings, French, Japanese, Hindi and emoji, `date-time`, `date`
  and `uuid`, a recursive tree, a map) and `json_object`, greedy and seeded: every answer parsed and matched its
  schema. Qwen4-35B-A3B UD-Q6_K_XL 26 of 26 with thinking off (also streamed and through the official client's
  `parse()`, which gave the same answers) and 26 of 26 with thinking on (low effort; one schema streamed), and
  Qwen3.8-Flash-Next IQ3_S the same, 26 of 26 and 26 of 26.
- With tools and `response_format` (measured again with the rule above, same day; `board_gates.py URL json-tools
  [on]`): nine prompts, five that need a tool (the weather in one city and in two, a calculation, a file search) and
  four that don't, greedy and seeded, on both models with thinking off and on. All 72 answers were calls for the five
  and the JSON for the four. With thinking off each request also ran without `response_format`, and its calls were
  the same, names and arguments, in all 36. Qwen4 with thinking off writes a sentence before two of the five calls
  ("I'll check the weather forecast for Paris for you."), which is held back and not returned. Each of the 32 answers
  that were the JSON came after text held back (1 to 64 tokens) and was, token for token, the answer the same request
  gives with `tool_choice` `none` (the same prompt, nothing held back).
- With tools a JSON request runs one token a window from its first token, calls included, and an answer that is not
  a call first decodes the text the model would have written (at most 64 tokens: up to 1.5 s on Qwen4, 2.6 s on
  Qwen3.8). With thinking off (the first request after the server started left out), the answers that were the JSON
  took 0.3 to 3.2 s on Qwen4 and 0.8 to 3.8 s on Qwen3.8, the calls 1.2 to 2.3 s and 1.6 to 3.6 s. The same requests
  without `response_format`, with drafts: 0.1 to 1.5 s and 0.2 to 1.3 s, the calls 0.5 to 1.0 s and 0.8 to 1.2 s.
- A mask that allows every token gave the unconstrained tokens on both models (C API, 128 tokens, greedy and seeded),
  each one the callback's unmasked token. A sampled JSON token is drawn twice, over every logit and then over the
  allowed ones: on Qwen4 24.40 ms a token with that mask against 23.91 without, seeded, and 24.02 against 24.17
  greedy (one run each).
- The JSON decodes one token at a time, 1 to 3% slower than plain answers to the same prompts one token at a time: on
  Qwen4 41.5 tok/s (24.1 ms a token) against 41.9, on Qwen3.8 25.0 (40.0 ms) against 25.6 (three prompts, JSON of 553
  to 1,400 tokens); with drafts the plain answers ran at 67 to 86 and 45 to 47 tok/s. llguidance's share of the extra
  time is a median of 29 to 35 us a token, at most 2.1 ms at an answer's first token.
- llguidance's view of the tokenizer takes about 220 MiB of the server's memory from the first JSON request on, made
  in about 2 s.
- Four slots (`--slots 4 --kv-tokens 49152`, Qwen4): a JSON answer beside three plain ones gave each request's tokens
  alone, greedy and seeded.
- Through the C API on Qwen4 (and in `tests/api/torch_engine_test.c` on Qwen3.8), a mask that allows every token gave
  the unconstrained tokens, greedy and seeded, with one mask call a token, and a mask of the even ids gave only even
  ids.
- Requests without `response_format` ran as on 0.8.17, against its build in the same session: the nine race prompts
  with drafts gave the same tokens (twice each) at the same speed (medians 73.4 and 73.4 tok/s against 72.9 and 73.3
  for code review, 69.9 and 64.0 against 69.7 and 70.0 for prose, 395 and 398 against 397 and 396 for repetition), and
  four prompts one token at a time made exactly the same CUDA runtime calls (13,040 kernel launches, 1,024 graph
  launches, 768 stream synchronizations, 1,314 asynchronous copies). Six requests through the server (rewrites,
  hints, writing, thinking) gave 0.8.16's and 0.8.17's tokens.

## Tests

`tests/server/test_server.py`, `tests/server/test_tools.py`, `tests/server/test_json.py` and
`tests/server/test_logprobs.py` run the server against
`tests/server/stub_engine.c` (the C API without a model: deterministic tokens, sessions, windows, chunks, cancel and
the JSON mask) and the real exported
tokenizer; CI runs them on x86-64 and arm64 (job `server`), once with Qwen3.8-Flash-Next's tokenizer and once with
Qwen4-35B-A3B's, `tests/server/test_glimmer.py` with Muse Glimmer's (`TORCH_GLIMMER_TOKENIZER_DIR`), each exported
from its shard 1 header at the pinned revision, with the official `openai` client from
`server/requirements-test.txt`:

```sh
cmake --build build --target torch torch_engine_stub
build/torch inspect --header-only --export-tokenizer /tmp/tok shard1-head.gguf
TORCH_ENGINE_LIBRARY=build/tests/libtorch_engine_stub.so TORCH_TOKENIZER_DIR=/tmp/tok \
  python -m unittest discover -s tests/server -v
```

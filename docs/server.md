# HTTP server — OpenAI, Anthropic, and the rest of the surface

Everything `goinfer serve` exposes: the OpenAI-compatible surface, Anthropic Messages,
multi-model serving, the Responses API, vision, embeddings, prompt-prefix KV caching, and the
admin endpoints. Moved out of the README so the front page stays short.
Back to the [README](../README.md).

## OpenAI-compatible server

[`cmd/serve`](../cmd/serve) is a pure-stdlib (`net/http`, no deps) OpenAI-compatible
server — point Open WebUI, LangChain, or the OpenAI SDKs at it:

```bash
go run ./cmd/serve --model ~/models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf
# OpenAI base URL: http://localhost:8080/v1
```

> **Default quantization is `int4`** (fastest on every backend, including Metal, which consumes it
> directly). Override with `--quant int8int8|int8|int4mix|""`: `int8int8` is more accurate. All
> quantized modes get batched CUDA prefill (fast TTFT); only native f32 falls back to the
> sequential path. `--quant -h` explains all five. A prequantized `.giw` model ignores `--quant`
> (it carries its own).
>
> **A Phi-3 or Phi-4 `.gguf` defaults to `q4k`** on the CPU, CUDA and Metal: the file's Q4_K blocks kept exact, the rest
> int8, because per-vector int8 activations break these families (`decoder/actquant_hazard.go:ActivationQuantHazard`). The CPU
> and CUDA quantize activations with per-32 scales. On Metal, `-backend auto` included, it runs resident on the q4k lane, which
> quantizes no activation; before 2026-11-08 the default
> there was int8int8 with per-32 scales, which Metal declines, so it ran on the CPU. An explicit `--quant` is kept, and WebGPU
> loads int8int8 with per-32 scales, on the CPU.
>
> **`int4` is the smallest of the usual quants on `--backend cpu`.** The loader keeps one copy of each int4 matrix, in the layout
> the CPU's kernel reads: about 0.56 bytes per element, against `int8int8`'s ~1.02. A load for another backend on an arm64 host
> can keep the original nibbles beside that layout, for a CPU fallback, and then holds about 1.1 bytes per element, more than
> `int8int8`. The memory check prices whichever the load will keep (`decoder/fitguard.go:quantBytesPerElemFor`).
>
> **On `--backend cpu` on Apple Silicon, `int4` is now the right default for speed, not the wrong
> one.** A 2026-08-22 measurement (below, kept for the record) found `int8int8` ~60% faster than
> `int4` — correct at the time, but for a reason that has since been fixed: `int4`'s LM head ran a
> slow weight-only-Q8 path while `int8int8`'s happened to already run full W8A8, so the gap was the
> head's drag, not the W4A8 matmul kernel. Both the NEON W4A8 kernel and the `int4`-mode LM head
> shipped (`docs/completed/task-w4a8-neon-bandwidth.md`) and the ranking flipped: measured on the same M1 Pro,
> goinfer commit `a11c56b` (2026-08-24), `int4` now decodes **at or above `int8int8`'s speed** (1.5B:
> 39.1-40.7 vs 37.56 tok/s; 0.5B: 81.9-83.75 vs 85.25 tok/s) — see `docs/benchmarks.md` for the full
> table. `int8int8` is still the higher-accuracy choice; on `--backend cpu` it is no longer the
> smaller one (above).

### Running in a container

The [`Dockerfile`](../Dockerfile) at the repository root builds the CPU `goinfer-serve` and `goinfer-chat` as static binaries and runs
the server as an unprivileged user. Releases after v0.27.0 publish it as `ghcr.io/townsendmerino/goinfer:<tag>`, for linux on amd64
and arm64; use that name in place of `goinfer` below and skip the build. To build it from a checkout:

```bash
# Zero extra flags starts the web UI (`CMD ["-web"]`), where you can search, pull and load models:
docker run -d --name goinfer -p 127.0.0.1:8080:8080 -e GOINFER_API_KEY=change-me -v goinfer-models:/models \
  ghcr.io/townsendmerino/goinfer

# Or build from a checkout and pass serve flags directly (replacing CMD):
docker build -t goinfer --build-arg VERSION="$(git describe --tags)" .
docker run -d --name goinfer -p 127.0.0.1:8080:8080 -e GOINFER_API_KEY=change-me -v goinfer-models:/models \
  goinfer -model hf:Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF:q4_k_m
docker exec goinfer goinfer-serve check -api-key change-me
```

- **The API key is required.** Inside the container the server listens on every interface, and it refuses that without a key.
  `-p 127.0.0.1:…` keeps the port on your machine; publish it wider only behind TLS (`-tls-cert`, or a proxy).
- **`/models` is the volume to keep.** Pulled models and the `.giw` sidecars built from them land there. A model of your own is
  mounted: `-v ~/models:/data:ro`, then `-model /data/<file>.gguf -direct-load`, since a sidecar cannot be written to a read-only
  mount. A host directory mounted at `/models` must be writable by uid 10001.
- **`docker ps` reports the health of `GET /health`, using `$GOINFER_API_KEY`.** `GET /health` is auth-gated when a key is set,
  and the `Dockerfile`'s `HEALTHCHECK` sends `Authorization: Bearer $GOINFER_API_KEY` from the container environment, so pass
  the key via `-e GOINFER_API_KEY=…` rather than `-api-key` alone. The port opens once any startup model has loaded, so a first
  run shows `starting` while it downloads.
- **`--memory` is respected:** the load check reads the container's cgroup v2 limit and refuses a model that does not fit under it.
- **`goinfer-chat`** is in the image too: `docker run --rm -it -v goinfer-models:/models --entrypoint goinfer-chat goinfer --model demo:0.5b`.
- **There is no GPU in this image.** For CUDA, use the release binary on the host.

**Where a model comes from.** `--model` takes a `.gguf` or `.giw` file, a checkpoint directory
(`config.json`, the tokenizer and safetensors weights), or a HuggingFace reference. `hf:<owner>/<repo>:<quant>`
fetches one GGUF file, or every shard of a split quant (`…-00001-of-0000N.gguf`, served under the model's name
without the shard suffix). `hf:<owner>/<repo>:safetensors` fetches the repo's whole safetensors checkpoint, which is the
form a family with no GGUF loader ships in. The plan is decided before any weight byte moves: an unsupported
`model_type` or a missing shard is refused, and a full-precision original is flagged as costing about four times its
GGUF q4. The set is assembled beside the cache directory and published by one rename once every file has checked out.
An interrupted fetch therefore never leaves a loadable-looking directory, the next run resumes it, and a complete one
resolves offline. Gated and private HuggingFace repos authenticate via `HF_TOKEN` (or `HUGGING_FACE_HUB_TOKEN`, `pull --hf-token-file <file>` / `--hf-token`, or the token saved by `huggingface-cli login`), sent only over HTTPS to `huggingface.co` and never on redirects to the download CDN; without a token, a gated repo is detected and refused before any weight file is read. With `-web`, the Models tab does the
same. A repo with no GGUF lists its checkpoint plan, Pull fetches the set, and Load loads the directory under the
repo's name. The page loads only what the pull flow published: a `.gguf` file, or a checkpoint directory whose marker
and files verify. A vision-language checkpoint started with `--model hf:…:safetensors`
has its tower found in the fetched directory, as a local one would. One loaded from the page serves text only, because
the tower is attached once, at startup, to the sole `--model`. The Models tab's "On disk" card (`GET /web/models/cache`)
lists everything the pull cache holds, pulled in this session or not, with sizes, sidecars and whether each pull
finished, and loads any complete one; `goinfer-chat cache` prints the same list.

Each load of a `.gguf` (and of a safetensors directory, by default) writes a `.giw` sidecar beside the model, named with
the format version (`<model>.<quant>.<target>.v<N>.giw`). A build that reads a newer format writes a new one and never
opens the old, which stays on disk; a load that has just written a sidecar in the pull cache logs how much the old ones
there take, when that is over 1 GiB. `goinfer-chat cache prune-sidecars` lists those older versions under the pull cache
and the space they hold; `-apply` deletes them with their companion files (`.verified`, `.lora.json`, `.wscales`, a
moved-aside `.replaced-*` copy), and those companions too where their old sidecar is already gone; `-dir <dir>` looks
under another models directory instead. It never touches this build's version or a newer one, a legacy name without a
version (an older build still reads it), a transcode in progress, or the companion files of any of them. A sidecar hard-linked to a name that stays is listed as freeing nothing.
A symlinked `-dir` or cache root is followed. A root that is not a directory, or cannot be read, is an error, not an empty
list; a directory under it that cannot be read is named, and the run exits 1 because the listing is incomplete. Hard-linked
stale names count their file once in the total. Run `-apply` while no
load is writing to that directory: it re-checks each file just before removing it, which narrows the race but does not close it.

`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`
(Anthropic — see below), `/v1/models`, and `GET /health` — which is **auth-gated like every
other route**, so a liveness probe must send the API key when one is configured (N-36). Each `/v1/models`
entry also carries goinfer-only fields: the resolved `decode_path`/`prefill_path`, and `context_window`,
the exact token limit a text request is held to (the resident KV cap on a GPU backend when that is lower than
the model's own maximum), from the same function that enforces it, repeated as `context_length` and
`max_model_len` (the names Hermes and Oh My Pi read); `max_positions`, the model's own maximum context, which no `-ctx`
goes past; and `vision`, whether the model
accepts image content parts (from the same check that refuses them otherwise);
streaming (SSE); the sampling knobs (`temperature`/`top_p`/`top_k`/`seed`/
`frequency_penalty`/`presence_penalty`/`stop`/`logprobs`/`logit_bias`); and **`response_format`**
— `{"type":"json_schema", …}` or `{"type":"json_object"}` gives schema-constrained
output the model cannot violate (the same grammar as above). The chat template is
auto-detected per model: goinfer's native renderer when it recognizes the checkpoint's template, else the checkpoint's own
Jinja template through goinfer's Jinja engine (banner `[chat: jinja]`), else raw completion. `--chat-template` (per model:
`chat-template=`) chooses instead: `native`, `jinja` (the checkpoint's own template, even where a native renderer matches;
`--thinking on`/`off` sets its `enable_thinking`), a family name, `@FILE` or `raw`. Tool calls are parsed and constrained
only on a native renderer.

**Sampling defaults.** A sampling field a request leaves out takes the model's own recommended value, when the checkpoint
carries one; a field the request sends always wins. The values come from a Hugging Face directory's
`generation_config.json`, or from a GGUF's `general.sampling.*` metadata (`temp`, `top_p`, `top_k`, `min_p`). A bare `.gguf`
reads only its own metadata, never a `generation_config.json` in its folder, which may hold other models. A `.giw` keeps what
its source carried. The fields are `temperature`, `top_p`, `top_k`, `min_p` (which has no request field, so a recommended
one always applies) and `presence_penalty`; `do_sample: false` means greedy.
**`logit_bias`** is OpenAI's: a map from token id (a decimal string) to a value in [-100,100] added to that token's logit
before sampling, so -100 bans a token in practice and +100 all but forces it. `/v1/chat/completions`, `/v1/completions` and
`/v1/responses` take it, and `/v1/messages` takes it as a goinfer extension. A key that is not a token id in the model's
vocabulary, a value outside the range, or more than 1,024 entries is a 400. A request that asks for greedy
(`temperature` 0) is left as sent. `repetition_penalty` is never applied: transformers divides logits by it, and this
sampler's penalties are OpenAI's subtractive ones. A model that carries no values keeps the server default: temperature
1.0 over the whole vocabulary, no `top_k`, `top_p` or `min_p`.

The load banner says which applies, for example `sampling: generation_config.json recommends temperature 0.7, top_p 0.8,
top_k 20, applied to the fields a request leaves out; not applied: repetition_penalty 1.05 (…)`, or `sampling: the model
recommends none; …`. With `-log-requests`, a request that took fields from the model ends its line with
`sampling_from_model=temperature,top_p,top_k`, naming them. `goinfer-chat --batch` applies the same rule, except that an
explicit flag (`--temp`, `--top-p`, …) wins over the model.

**What a `json_schema` may contain.** The grammar enforces a subset of JSON Schema, on every route that takes a schema
(`response_format`, `/v1/responses`' `text.format` and `/v1/messages`' `output_config.format`). A keyword or shape outside
the subset is a 400 that names it, never a constraint dropped in silence:

- **Values:** objects (`properties` and `required`, held to the keys they declare, up to 256 of them), arrays (`items`,
  `minItems`, `maxItems`), `string`, `number`, `integer`, `boolean`, `null`, `enum` and `const` (up to 1,024 values),
  and a string's `format` for `date`, `time`, `date-time`, `uuid`, `ipv4` and `email`.
- **Bounds:** an integer's `minimum`, `maximum`, `exclusiveMinimum` and `exclusiveMaximum` (each within ±10^18), the same
  four on a `number` (below), and a string's `minLength` and `maxLength`, counted in characters, and `pattern`: a
  regular expression in the RE2 syntax, matching anywhere in the string unless anchored with `^` and `$`. A string held
  to one of these is written as valid UTF-8 with the short escapes only (`\n`, `\"`, …, never `\u`). A `pattern` is
  refused when RE2 cannot parse it (lookaround, a backreference), when it uses `\b` or a multi-line anchor, when its
  automaton passes 1,024 states, and beside a `format`.
- **A `number`'s bounds:** a number with a bound other than `minimum: 0` alone is written as a plain decimal, with no
  exponent and at most 15 digits counting those of the larger bound's integer part, so what is under an exclusive bound
  stays under it when read as a 64-bit float: between 0 and 1 it has up to 14 decimals. Bounds that need more than those
  15 digits together are refused.
- **`allOf`:** the branches, and the assertions beside them, are merged into one schema when the request is compiled:
  objects take every branch's `properties` and `required`, a property two branches declare has to fit both, types and
  enums are intersected, and the tighter of two bounds or lengths holds. A branch may be a `$ref`, a recursive one
  included, which is how an OpenAPI document extends a base schema. Branches no value can fit are a 400 that says which
  assertions clash.
- **`not`** with a `type`, an `enum` or a `const` inside: it takes those values out of the `enum`, or those types out of
  the `type` list, of the schema it stands in or of an `allOf` around it. Out of a type, it can take `null`, the empty
  string and one of the two booleans.
- **References:** `$defs` or `definitions` with a `$ref` into the same document (`#/$defs/Name`), which is how Pydantic
  writes a nested model. A reference may be recursive (a tree, a linked list): the grammar follows it down to its nesting
  limit, 64 levels, so a reply nests no deeper than that. Only the recursion is cut there: a schema whose own nesting
  passes 64 levels is a 400, with a recursive reference in it or without.
- **Nullable and multi-typed values:** `type` given as a list, and `anyOf` or `oneOf` between alternatives that a value's
  first character tells apart: a string or `null` (Pydantic's `Optional`), a number or a string, an object or `null`, an
  array or an enum.
- **Unions of objects:** `anyOf` or `oneOf` between several objects, with a `discriminator` or without one. The keys and
  values written so far decide which alternatives the object can still be: `"kind": "circle"` leaves only the
  alternatives whose `kind` allows it, and the object may close only once one of them has every key it requires.

Still refused:

- `if`/`then`/`else`, `multipleOf`, and `additionalProperties` as anything but `false`;
- in an `allOf`: an `anyOf` or `oneOf` beside another assertion, two different `pattern`s or enforced `format`s, and a
  branch with `additionalProperties: false` beside one that declares a property it does not (no object with that property
  could fit both);
- a `not` around anything but a type or literals, and one that takes a single string or number out of a whole type;
- a `$ref` out of the document or to an anchor, and an assertion written beside a `$ref`, `anyOf` or `oneOf` instead of
  inside it;
- a union whose alternatives neither a first character nor an object's keys tell apart: two arrays with different `items`
  or two string formats (unless one takes everything the other does), or objects that give one key two different arrays;
- a `oneOf` whose alternatives are not shown to exclude each other, by type, by literal, by a required key or by array
  length. The grammar does not count matches, so the 400 says to make the alternatives exclusive or to write `anyOf`.
  An object alternative needs its `"type": "object"` for this: with `properties` alone, JSON Schema lets it match every
  value that is not an object, a sibling's number or `null` included.

**Per-field confidence (`goinfer_confidence`, opt-in).** Add `"goinfer_confidence": true` to a
`/v1/chat/completions` or `/v1/completions` request that carries `response_format: {"type": "json_schema", …}`,
and the response gains a top-level `goinfer_confidence` array, one record per reported field. Streaming sends the
array as one event, `{"id": …, "goinfer_confidence": […]}`, after the finish chunk. For example:

```json
{"path": "category", "kind": "enum", "value": "shipping", "confidence": 0.60,
 "distribution": {"billing": 0.37, "shipping": 0.60, "technical": 0.03}, "free_tokens": 1, "calibrated": false}
```

- **What the number is.** It is the model's probability over what the schema allowed, at the position that
  decided the field. It is **not** the probability that the value is right, and `calibrated` is `false`.
  - It *discriminates*: a low-confidence value is wrong more often. That was measured on a labelled set as AUROC
    0.85 / 0.73 / 0.68 for enum / boolean / integer fields on a 1.5B
    (`measurements/confidence-c0-2026-09-27.md`).
  - It was not measured for calibration. Use it to rank or to route ("ask a person below 0.7"), not as a
    probability of being right.
- **Which fields.**
  - Enum, boolean and integer fields are reported, at any depth (`items[2].status`).
  - Number and string fields are not: the labelled set could not grade them yet.
  - A field whose value the schema forced (a `const`, or an enum with one option) is not reported either, as an
    array's item or anywhere else; its value says nothing about the model.
  - The property that tells a union's objects apart (its `const` or `enum` in each alternative) is reported over the
    values still possible when it is written, and `distribution` lists those only. Once the keys before it have left
    it one value, that value is forced and the field is not reported.
  - A nullable integer (`anyOf` of an integer and `null`, or `type: ["integer", "null"]`) is reported when the reply
    holds a number, and the choice against `null` is in its first digit's probability. A nullable enum or boolean is
    not reported, as an enum that lists `null` is not, and neither is a `null`.
- **Enum and boolean** fields carry `distribution`, the mass of every legal token summed by the option it spells,
  so a literal split across tokens does not dilute it. `undecided` is the mass that did not yet pick an option.
  **Integer** fields report the lowest probability among their digits.
- **Cost.** It adds about 0.3 ms at each position that decides structure or a value, and nothing inside a free
  string.
  - It turns off grammar-fused speculative decoding for that request, which drives the grammar without the hook
    the capture needs.
  - The answer itself is unchanged: the same request without the flag returns the same content.
- **Where it is refused (400):** without `response_format` `json_schema` (the schema is what says each field's
  kind), and on routes that would drop it: tools, `/v1/jobs`, batches, `/v1/responses` and `/v1/messages`.
  *Updated 2026-10-02 (GLM-OCR O5): an image request on `/v1/chat/completions` is no longer refused. The vision chat
  route always honoured `response_format` (the grammar masks every decode step there too); it now also writes
  `goinfer_confidence` back, in both the buffered reply and the stream's trailing event. Measured on GLM-OCR in
  `docs/measurements/glm-ocr-o5-2026-10/`.*
- **In Go:** `constrain.NewMasker(…).CaptureConfidence(constrain.ConfidenceOptions{})`, then
  `masker.FieldConfidence(generatedIDs)` after the generation.

**Per-turn timings and cost (vendor extensions, experimental until v1.0).** Every generation's response carries a
`timings` object beside `usage`. That holds on `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`,
a batch's result lines and the job object. A stream carries it in its final usage-bearing event: the `include_usage`
chunk, `response.completed`, or Anthropic's `message_delta`. A standard client ignores it.

| field | from | to |
|---|---|---|
| `queue_wait_ms` | the request entering the model's queue | its turn granted |
| `ttft_ms` | the turn granted | the first token received from the model |
| `prefill_ms` | the generation started | the first token (it includes that token's sample) |
| `decode_ms` | the first token | the generation's end |

These are server-side stage boundaries, with no clock in the decode loop, and they exclude the network. A field whose two
boundaries were not both crossed is **absent, never 0**: a turn that produced no token has only `queue_wait_ms`.

Add `"goinfer": {"cost": true}` to the request body and the response also carries **`cost`**: the turn's prefill and decode
phases, each with its tokens, its wall time where the backend measures it, its totals and its per-operation counts
(`calls`, `bytes_read`, `bytes_written`, `launches`, `submits`, `syncs`, `allocs`, `alloc_bytes`, `time_ns`). A field a
backend does not count is listed in that operation's `unmeasured`, never reported as 0. `internal/cost` is the schema
(`docs/completed/task-subsystems-2026-10.md` §8, "SB11b").
- **Counted:** the CPU's program walker (operations by kind, with bytes and time), and CUDA's and Metal's resident
  `Generate` (per kernel/pipeline launches, submits/syncs and allocations, the prefill and the decode each as one span
  with its wall time).
- **Not counted yet**, answering `"cost": {}`: speculative or drafted decode, image and audio turns, the WebGPU
  resident, and MC3's shared resident. **MC3 is on by default for a dense model on CUDA** (`--max-concurrent` 4), so
  a default CUDA server answers `{}`. Start it with `--max-concurrent 1` to count.
- **What it costs:** a request that does not ask pays nothing (no counter reaches the model). One that asks decodes alone
  on the CPU (not batched with other generations), and on CUDA without the decode paths that queue a token's forward ahead
  of the host (the greedy and sampled chains, the optimistic forward), so its counts are exactly its emitted tokens'. It
  also pays the counting. On CUDA, for Qwen2.5-Coder-0.5B on an RTX 2070 SUPER, that cost was too small to measure: within
  ±0.6% of decode time, the spread of the instrument (`docs/measurements/sb11b-2026-10-31/`).

**Request ids and `/v1/messages` KV cache facts (vendor extensions, experimental until v1.0).**
- **`X-Request-Id`:** generation routes accept an `X-Request-Id` header matching `[A-Za-z0-9._-]{1,64}` (any other value is
  silently ignored, never rejected or logged), echo it on the response header, and record `rid=<id>` alongside the minted
  response id (`id=msg_…`, `id=chatcmpl-…`, `id=resp_…`) on the `-log-requests` line.
- **`kv` block:** `/v1/messages` responses (both non-streamed and streamed `message_delta`) carry a `kv` object beside
  `timings`: `{"reused": n, "slot": n, "match": n, "precision": "…"}` — the same four values the request log prints as
  `reused`, `slot`, `div` (`match` when `match < slot`), and `kv`. `match < slot` means the prompt diverged from the
  cached prefix at token `match`.

**The server refuses new work while the machine is short of memory.** At startup it prints `swap guard: armed — …`
with what it watches: kernel memory pressure (PSI on Linux), the rate of disk swap I/O (swap to zram is not counted), a Linux swap device that is nearly
full and still filling, and system disk swap growing 4 GB past its baseline. While one of those holds, every generation
route answers **503** with `{"error":"halted","reason":"swap guard tripped: …"}` (the same shape as an admin halt; the
reason is what tripped it);
requests already running are left to finish. It reopens by itself after 30 s with none of it happening. Memory that is
merely compressed, or swap left full from earlier, does not keep it shut. A load is guarded too, for a `.gguf` built
directly and for every `.giw` load, the default sidecar included: it aborts with a message naming the reason and the
model's priced memory terms; a `-stream-weights` load of a `.giw` is watched like any other. A streamed `.gguf` and a
safetensors directory loaded without a sidecar are not watched while they load, and the server prints `swap guard (load): not armed for <path>` for them. After a model loaded through
the admin endpoint or the web UI finishes loading, the serving watch takes a new baseline. `GOINFER_SWAP_GUARD` sets the
swap limit in MB or `off` (`docs/env-vars.md`); `goinfer-chat` has the load-time half only.

**`GET /health` says whether the server is taking work.** Its `status` is `ok` while the generation routes accept
requests and `halted` while they answer 503 `{"error":"halted",…}`, after an admin halt or while the swap guard is tripped.
`halted` is true in either case, `halt_reason` gives the reason the 503 gives and `halt_at` when it began;
`swap_guard_tripped` says the swap guard is one cause (an admin resume does not clear it: it reopens by itself). `/health`
itself answers 200 in every state, so a probe reads `status`, not the status code. `GET /admin/status` carries `halted`,
`halt_reason`, `halt_at` and `swap_guard_tripped` too, and `halt_trigger` is `swap guard` for a guard trip.

On the OpenAI-compatible routes, **`role: "developer"` is accepted as an alias for
`role: "system"`**. OpenAI's newer APIs send the system prompt under that role for
reasoning-class models, and agent harnesses have followed. **Several system messages are all
kept:** those before the conversation starts are joined, in order, into the system prompt
(Codex sends two), and one sent later stays where it is, as text of the user side. Until
2026-10-12 only the last one was used. `/v1/messages` carries the system prompt in its own
top-level field and has no developer role; a `system` message inside its conversation is kept
in place the same way.

> **No auth by default — on loopback only.** `--addr` defaults to loopback, and there
> that only keeps other *machines* out, not other browser *tabs* on yours: any web page
> open while `serve` is running can silently `fetch()`/`POST` to this API (the request
> is sent regardless of CORS; CORS only gates whether the page can *read* the response
> back). That's the deliberate default for the common single-user desktop case — no
> friction for `curl`/local tools — but if it's not the threat model you want, pass
> `--api-key <secret>` (or set `$GOINFER_API_KEY`): every route then requires
> `Authorization: Bearer <key>` or `x-api-key: <key>`, and the server prints a startup
> warning whenever it's running without one.
>
> **A loopback `--addr` answers only loopback names.** A page can also reach a loopback
> server by *DNS rebinding*: its own name re-resolves to `127.0.0.1`, so the browser sends
> `Host` and `Origin` both naming the page and can read the replies. `serve` therefore
> answers `localhost`, `127.0.0.1`, `[::1]` and the `--addr` host, and refuses any other
> `Host` with `421`. A reverse proxy on the same machine that forwards a public name needs
> `--allowed-hosts name1,name2`. A listener bound beyond loopback answers any `Host` and is
> protected by its key.
>
> **A non-loopback `--addr` (e.g. `0.0.0.0:8080`) requires `--api-key`** — `serve`
> refuses to start otherwise, the same hard-fail `--allow-admin` already gets. Even
> with a key, the connection is plaintext by default: the bearer token and every
> prompt/completion travel unencrypted to anyone on the network path. Pass
> `--tls-cert <cert.pem> --tls-key <key.pem>` for plain stdlib HTTPS, or put a
> TLS-terminating reverse proxy (Caddy, nginx, Traefik) in front instead — the better
> answer if you want ACME/auto-renewal. `serve` warns at startup if it's serving
> non-loopback without TLS either way.

**Multi-model.** `--model` is repeatable as `name=path` to serve a model zoo from
one process; requests route on the OpenAI `model` field, `/v1/models` lists all,
and distinct models run in parallel (per-model mutex). Resident int8 models are
expensive — prequant `.giw` maps weights zero-copy for a cheap zoo. With
`--allow-admin` (off by default — it loads attacker-named paths), `POST
/admin/models/{load,unload}` manage the registry at runtime — an unload makes the
model unroutable immediately and frees its device memory once in-flight requests
finish, returning `200` if that completes within `--unload-drain-wait` (default 5s)
and `202` otherwise. `--max-queue N` (default 8) bounds each model's queue: a full queue
returns 429 + Retry-After (no continuous batching). A batch line that finds the queue full waits for space instead.
Waiting batch lines of one model take freed places oldest first; an interactive request that finds a free place still takes
it ahead of them. No line waits past its batch's completion window, counted from the batch's creation: OpenAI's
`completion_window` where it parses as a duration (`"24h"`), otherwise 24 hours, the limit Anthropic documents for a
message batch. A line still waiting then ends expired: on `/v1/batches` it goes to the error file with code
`batch_expired` and the batch ends `"expired"`; on `/v1/messages/batches` its result is `{"type": "expired"}` and
`request_counts.expired` counts it. A line already admitted runs to its end.

**Unload an idle model: `--keep-alive`.** With `--keep-alive 10m`, a model no request has used for ten minutes is drained and
its memory freed, as an unload does. Its name stays served: `/v1/models` and `/health` still list it, with
`"dormant": true` and `resident_bytes` 0, and the next request that names it loads it again with the settings it first had.
That request waits for the load, and so do any others that arrive meanwhile; there is one load, not one each. The default,
`0`, keeps every model loaded.

- A chat request (`/v1/chat/completions`, `/v1/jobs`) may carry `"keep_alive"`, a duration string (`"5m"`) or a number of
  seconds. It sets how long the model stays after that request: `0` unloads it as soon as it is idle, a negative value keeps it
  until a later request says otherwise. It is honored when `--keep-alive` is set, and for a model loaded through
  `/admin/models/load` or the web UI; otherwise it is ignored.
- Conversations kept in memory go with the model, so the first turn after a reload prefills from the start. With
  `--session-dir` they are saved and restored.
- A reload runs the same memory check as any load. If it is refused, the request gets a `503`, the server's log says why, and a
  later request tries again. Nothing else is unloaded to make room.
- A base model with an `--adapter` on it stays loaded, as do the embedding and speech models.
- `POST /admin/models/unload` on a dormant model stops serving it.

**Admin: would this load fit?** `POST /admin/models/fit` takes the load's body (`path`, and `quant` / `lora` when the load
would name them) and answers what `POST /admin/models/load` would do with it, without loading anything. It resolves the
path as the load does: the same choice of the `.gguf` itself or its sidecar `.giw`, and the same quant (a family that per-vector
int8 activations break gets the load's substitute, named in `notes`). Then it runs the load's own memory check, priced
against the memory available now: `guard` is `resident` (weights, KV and the mapped source against 70% of available
memory) or `giw` (KV and scratch against available memory less 1 GB, because a `.giw`'s weights are file-backed). The answer carries
`fits`, `ctx` (the context priced; `ctx_capped` when the load would lower an unpinned one to fit), `ctx_pinned`,
`max_ctx`, `need_bytes`, `budget_bytes`, `weight_bytes`, `kv_bytes`, `available_bytes`, and `decline`, the load's
refusal text, when it does not fit. `retry` says when the load, refused, retries with weight streaming instead.
`decode_path` is the path the load reports. It is known before the weights are opened for the CPU backend, a GPU backend
this binary does not carry, or an architecture Metal's feature gate refuses (`cpu (int8int8)`).
- **A `.giw` on Metal:** the route opens the bundle without building a resident (mapped, its weights untouched; about
  3 MB of footprint, given back on close) and asks the checks Metal's build makes before it allocates: the features, the
  context, and the memory guard, which lowers an unpinned context before it declines. `decode_path` is then
  `metal-resident (int4)` with `resident_ctx`, the context the resident would hold, or the CPU path with the decline
  the load would report.
- **Not foreseen:** a decline inside the build itself, or by the startup self-test after it.
- **Otherwise it is `unknown`,** and `decode_path_unknown` says why: a `.gguf` or a directory on a GPU backend (opening
  one quantizes it), a backend whose residency is decided only by building it (CUDA, WebGPU), or a Metal int8 load,
  whose build decides between its native int8 kernels and a re-quantization to int4.

`fits` is
`null`, and `unknown` says why, when only a step the route does not take could tell: a `.gguf` whose sidecar `.giw` is
not built yet (`build` names it; the load builds it first), or an `hf:`/`demo:` reference (ask with its local path). The
route never loads a model: it takes a sidecar as current from its age and its header, where the load also checks that it
loads, so a sidecar that is current by header and does not load is priced here and rebuilt by the load.

**`--max-concurrent N` (default 4) lets one CPU model run N generations at once** (Experimental; MC3c of
`docs/tasks/parked/task-concurrency-2026-09.md`, 2026-09-26; default 4 by owner decision, and `1` restores strict
serialization). Each generation runs on its own session KV, so each
conversation's output is byte-identical to serving it alone, and admission stays FIFO. N is capped by `--kv-sessions`
(each running generation holds a session). A vision model always runs one.

**Concurrent generations on a weight-streaming model.** A `--stream-weights` model runs `--max-concurrent` generations
too, through the dense layer pager and the expert pager in either `--moe-pager` mode, and every reply stays
byte-identical to serving it alone. The layer pager and `mmap` mode only hint residency on the read-only `.giw` mapping,
so a page one generation releases faults back with the same bytes for another; `pool` mode holds its lock across each
generation's expert FFN, so its gain is the rest of the forward running side by side.
- The cost is memory over `--weight-cache`. A layer or expert one generation releases while another reads it faults back
  outside the pager's count and stays mapped until it is paged in and released again, so with several generations the
  layer pager and `mmap` mode can map up to the whole model. `pool` mode's owned buffers stay at the budget whatever N
  is.
- Those are clean, file-backed pages of the `.giw`, never more than the file, the most the same `.giw` maps when it is
  loaded without `--stream-weights`. Neither the load's memory check nor the per-request check counts a `.giw`'s weight
  pages, streamed or not: they are never swapped, and the kernel can drop them under memory pressure without writing
  anything. Each generation's KV is one of the `--kv-sessions` sessions the server keeps anyway, and the per-request
  check already splits its margin among the generations running at once.
- To hold a streamed model's resident weights to `--weight-cache`, run it with `--max-concurrent 1`.

**`--cpu-batch auto|on|off` (default `auto`) batches those generations' decode tokens** (MC3c step 2, 2026-09-27).
Concurrent CPU generations of one model join their decode tokens into one batched forward, which reads each weight once
for all of them. Every reply is bit-identical either way, and a lone request takes exactly the unbatched path.
- `auto` batches a plain dense model with at least 2 GiB of weights and leaves smaller models on the independent
  workers, where they are faster.
- On a 7B (qwen2.5-7b, Ryzen 7 3700X, W7, 4 clients): **2.19×** the workers' aggregate (5.4 → 11.9 tok/s), with the
  p99 turn 96 → 46 s and a lone request unchanged. See `measurements/concurrency-mc3c-step2-2026-09-27.md`.
- On the 0.5B, `on` reads 0.73× the workers.
- On macOS too: on an M1 Pro's CPU the 7B's batched step reads 1.54× (depth 128) and 1.38× (depth 512) the workers
  (`measurements/concurrency-mc2-2026-09-26.md`, "Mac 7B cell"). A served W7 run on the Mac has not been made.
- Not batched (they run as workers): MoE, recurrent, hybrid and non-standard-block families, `--kv i8` or `f16` (the banner says so; with `-cpu-batch on` either refuses the load), adapters,
  speculative decode and vision.
- The banner's concurrency line says which mode runs, and serve logs the batcher's step counts at shutdown.

**On Metal and CUDA, a dense resident model batches concurrent generations** (MC3: Metal 2026-09-26, CUDA
2026-09-27). From 2026-09-28 to 2026-09-30 the `--embed-int4` default kept a default Metal load off the resident, so it did
not batch; `--embed-int4` now defaults off on Metal (`quantization.md`). Under the same flag, each running generation holds its own resident KV slot (`--kv-sessions` sets the
count, 4 by default; 2 on Metal unless `--kv-sessions` is given, so pass `--kv-sessions 4` to batch 4 clients there). Their decode tokens run together in one step on the GPU, every logit bit-identical to serving
that conversation alone. *(Established per decode step and on 4x3-turn tests. End to end on CUDA with the default fast prefill, a long prompt's reply at a near-tied token can differ from the same prompt served alone, because rows it reused from the KV cache may have been computed by the exact kernels (a short earlier request) while the rest run on the fast ones; under concurrent load which rows it reuses was a race. Since 2026-10-02 a reuse under 64 tokens is declined on such a prompt, which removed every difference in the schedules tested; a longer reuse whose rows were computed by a different kernel class can still differ. `GOINFER_CUDA_FAST_PREFILL=0` removes it entirely. `cuda-backend.md` "Tensor-core fast prefill"; `measurements/mc4-candidate-cuda-2026-10-01.md`, ROOT CAUSE.)*
- On CUDA (RTX 2070 SUPER, W7, 4 clients): qwen2.5-coder-1.5b reads 1.38× the one-at-a-time build, with p99 per turn
  from 2.68 s to 2.02 s. qwen2.5-7b-instruct reads 1.83×, with p99 from 7.2 s to 4.1 s. A lone request is unchanged.
  - Greedy and sampled requests both batch.
  - Long prompts that arrive mid-decode are prefilled in chunks, as on Metal.
  - The bullets below are Metal's, except where they say CUDA. See `measurements/concurrency-mc3-cuda-2026-09-27.md`.
- Measured on qwen2.5-coder-1.5b (W7, 4 clients): 1.59× the serialized aggregate, and p99 per turn from 7.1 s to
  4.7 s; a lone request is unchanged. See `measurements/concurrency-mc3-2026-09-26.md`.
- Greedy and temperature-only sampled requests both batch; the latter at 1.62× at 4 clients
  (`measurements/concurrency-mc3-s2-2026-09-27.md`). A sampled draw is the same one a lone request would make.
- Since S3 (2026-09-27), a batched step's per-row work runs as one dispatch over all rows: 4 clients 1.26× faster
  again, and a turn under 4-client load takes ~1.9× a lone request's (`measurements/concurrency-mc3-s3-2026-09-27.md`).
- On qwen2.5-7b-instruct (W7, the whole stack against the serialized build), 4 clients read 1.79× and p99 per turn
  fell from 20.9 s to 12.4 s (`measurements/concurrency-mc3-7b-w7-2026-09-27.md`).
- Since S4 (2026-09-27), a two-sequence step runs its largest projections as production's own per-row GEMVs where the
  load-time calibration finds that cheaper. On the 7B, 2 clients read 1.12× the previous build (before, they gained
  ~2% over one at a time); on the 1.5B, 1.06× (`measurements/concurrency-mc3-s4-2026-09-27.md`). The choice is printed
  at load.
- A newcomer's long prompt no longer stalls the others (`-prefill-chunk`, default 512). A prompt that arrives while
  others are decoding is prefilled in 512-token chunks, with a decode step between chunks.
  - Measured with a ~3k-token newcomer, the decoders' longest wait fell from 5.4 s to 1.2 s, and the newcomer's
    time to first token rose ~11%.
  - Replies are unchanged, because Metal's prefill is chunk-invariant (`measurements/chunked-prefill-2026-09-27.md`).
  - `0` prefills whole.
- A newcomer's prefill runs between steps, in chunks when it is long (below).
- A model that uses `--spec`, a `--drafter` or an adapter keeps one generation at a time, as does any non-dense family. Where the
  startup features line says `n-gram asked for, not used`, `--spec` changes nothing else: the model batches, and has its reasoning
  budget, as without the flag.
  - On Metal, `--spec ngram` verifies its drafts on the batched step's kernels (since 2026-09-27), bit-identically.
    A lone greedy request measured 2.08× plain decode on verbatim-copy requests and 1.07× on chat (1.5B); the 7B
    measured 1.85× and 1.01× (`measurements/metal-spec-step-verify-2026-09-27.md`).
  - Its replies are identical to plain decode's on every turn. Before 2026-09-27, turns after the first diverged on
    Metal, because a generation ending at `max_tokens` left its last token unforwarded, and the next turn
    re-prefilled it through the f16 prefill. That is fixed.
  - It still takes the resident exclusively: under 4-client load it gives up batching, at 0.61× / 0.49× the batched
    aggregate (`measurements/spec-vs-batching-metal-2026-09-27.md`).
  - So on Metal, turn it on for one user or an agent loop (copy-heavy edits pay most), and leave it off for a server
    shared by several clients.
- The line printed after load (`"<name>" concurrency: …`) says which applies. A request's prefill shares the memory safety margin with the generations running or queued
ahead of it when it arrives (up to N), so a lone request keeps the whole margin. The trade: aggregate throughput rises (4 decode workers measured 2.0–2.5× on an M1 Pro's CPU,
`measurements/concurrency-mc2-2026-09-26.md`), while each request, sharing the cores, takes longer than it would
alone.

**`top_k` + `top_p` together are not HF/llama.cpp semantics** (N-03). When both are set, the
nucleus mass is computed over the FULL distribution and the result is then intersected with the
top-k set. HuggingFace and llama.cpp apply `top_k` first and take the nucleus over the
RENORMALIZED survivors, which is a strictly wider set for the same `top_p`. Either is a defensible
reading of two filters that OpenAI's API never defined together, but a client that tuned `top_p`
against HF will see a tighter cut here. Each filter alone matches.

**Sampling performance (corrected 2026-09-11, audit-2026-09-02.md N-36 — this section used to
recommend adding `top_k` for speed; that was right before P2b, 2026-08-09, and is backwards now).**
`top_k`/`top_p`/`min_p` use bounded
selection instead of a full-vocabulary sort (since v0.10.3), and plain `temperature` alone
normalizes over the entire vocabulary — but P2b made that full-vocabulary normalization itself
~3-4.7× cheaper (parallel chunked reduction), closing the gap this section used to describe.
Measured directly just now (`benchSample`, `decoder/sampler_selection_test.go`'s own harness,
best-of-3, same machine): at a 152k vocab, temperature-only and `temperature`+`top_k=20` cost
about the same (**0.99×**, noise-level); at 262k, temperature-only is **~15% FASTER** than adding
`top_k=20` (**0.86×**), not 3× slower. **Do not add `top_k` purely for speed** — it no longer
helps and can cost a little. `top_k`/`top_p`/`min_p` are still cheap in their own right (bounded
selection, not the old O(V·log V) sort) and remain the right choice when you want their actual
sampling behavior, just not as a performance workaround for plain `temperature` anymore.
(Removing the last full-vocabulary-normalization cost entirely is scoped in
`docs/ollama-chase.md` §8 D6.) Greedy (`temperature=0`) stays the fastest path and is unaffected.

**Update 2026-09-20 (R7, R7b) — on CUDA and WebGPU sampled decode now runs at greedy speed.** Two changes:
with `top_k`, `top_p` or `min_p` set, the resident reduces the logits row on-device and the host samples from the K
best; with none of them set (plain `temperature`, the OpenAI default), the resident draws the token on-device and
returns just its id. In both cases nothing applies that needs the whole row: no logit bias, repetition/presence/
frequency penalty, logprobs or constrained decoding. Measured on qwen2.5-coder-0.5b, same session, paired against
greedy: **CUDA plain `temperature` 0.744 → 1.008; `top_p` 0.95 0.653 → 0.951; `top_k` 40 0.969; `min_p` 0.05 0.972;
WebGPU plain `temperature` 0.796 → 1.035.** So the advice above no longer holds on those backends in either
direction: adding a filter is neither needed nor faster, and plain `temperature` is the fastest sampled shape. CPU
and Metal still sample on the host (Metal has no device kernel yet); their plain-`temperature` draw got ~1.8x cheaper
in the same change. `GOINFER_NO_TOPK_FASTPATH=1` and `GOINFER_NO_SAMPLE_FASTPATH=1` turn the device paths off.
Records: `docs/measurements/sampled-topk-2026-09-20.md`, `docs/measurements/sampled-gumbel-2026-09-20.md`.

> **Plain-`temperature` sampling draws a different stream (changed in the release after v0.19.0).** The draw is now
> Gumbel-max — the token is `argmax(logit/T + noise)`, the noise from a counter-based Philox generator keyed by
> the seed and the draw index — on every backend. The **distribution is unchanged** (statistically tested against the
> exact softmax and against the old sampler), but **for a given seed the tokens are not the ones earlier releases
> produced.** It applies only to temperature > 0 with no `top_k` / `top_p` / `min_p`; sampling with any of those
> is unchanged token for token. Logprobs, penalties and bias no longer change which token a seed yields: every
> plain-`temperature` request draws the same way. Speculative decoding keeps drawing accept/reject from its own
> stream (it needs explicit probabilities); its first token equals plain decoding's under the same seed.

> **Tie-break (changed in v0.10.3).** Tokens with *equal* probability now resolve by **ascending
> token id**. Before v0.10.3 the order came from an unstable sort and was arbitrary — an
> unspecified part of the result, since that order feeds the cumulative-probability draw. The
> distribution is unchanged, but a sampled sequence from a given seed may differ from v0.10.2 at
> tie points. Greedy argmax is unchanged.

**Request-body limits.** Every request body is capped, and an over-cap body is rejected with `413`
on `Content-Length` **before a byte is read**. `--max-body-bytes` sets the cap explicitly for every
route; left at `0` (the default) it is derived per route: the text cap from the largest served
model's context window (floored at 4 MiB, since a body that could never fit the window is not worth
reading), the vision routes get 32 MiB on top for base64 image data, and `/v1/embeddings` gets its
own 64 MiB — independent of any decoder, because a batch embeddings body scales with batch count,
not with a chat model's context. The resolved caps are printed on the startup line.

**Responses API.** `/v1/responses` honors `input` (string or message items),
`instructions`, `text.format` (→ the same constrained grammar), `tools`, and
streaming (`response.created`/`output_text.delta`/`completed`). Function tools and a named `tool_choice` are
accepted in the Responses shape (`{"type":"function","name":…,"parameters":…}`) or the Chat Completions one
(`{"type":"function","function":{…}}`). Tool types this server cannot run (`custom` freeform-grammar tools such as
Codex's apply_patch, `web_search`, `tool_search`, `namespace`) are left out of the prompt and named in the
`X-Goinfer-Tools-Dropped` response header; `/v1/chat/completions` does the same. `store` +
`previous_response_id` continue a conversation from an in-memory ring. As in OpenAI's API, `instructions` apply
to the request that sends them: a continuation is prompted with its own `instructions`, never the earlier response's,
and with none when it sends none. A continuation that sends the same `instructions` as the turn before it is a
prompt-prefix extension, so it rides the warm-KV cache below; one whose `instructions` differ or are left out differs
from its first token, and reuses nothing.
A request with no `max_output_tokens` may write up to a quarter of the context window, at least 1,024 tokens and at
most 8,192: the output limit `connect` gives an agent. Codex sends no cap of its own. The other routes default to 512.

**Anthropic Messages API.** `/v1/messages` and `/v1/messages/count_tokens` speak
the second de-facto standard (the one llama.cpp, Ollama, and LM Studio also
serve), so Anthropic-speaking tools — **Claude Code** included — can point at a
pure-Go single-binary runtime. It honors `system` (string or block array),
content blocks (`text`, `tool_use`/`tool_result` replay), `tools` (note:
`input_schema`), `tool_choice` (`auto`/`any`/`tool`), `stop_sequences`,
`output_config.format` (below), and streaming (the named-event SSE protocol: `message_start` → `content_block_*`
→ `message_delta` → `message_stop`, no `[DONE]`).

**`output_config.format` is Anthropic's structured output, constrained as `response_format` is.** A
`{"type": "json_schema", "schema": …}` becomes the OpenAI routes' `response_format` `json_schema` grammar, on
`/v1/messages` (text and image turns), its batches, and in `count_tokens`' rendering. The reply is the JSON in a `text`
block. What does not map is a 400 `invalid_request_error` naming the field, never a silently unconstrained reply: another
`type`, a missing schema, a schema the grammar compiler refuses, and `tools` in the same request (unless `tool_choice` is
`none`), because the constrained path holds one grammar. `output_config`'s other fields (`effort`, `task_budget`) are
accepted and ignored.

**`usage` on `/v1/messages` follows the Messages API's split.** `cache_read_input_tokens` is the prompt tokens a prior turn's
KV already held, so their prefill was skipped: the count `/v1/responses` reports as `cached_tokens`, and the request log as
`reused=`. `input_tokens` is the rest, the tokens this request prefilled, so the prompt is `input_tokens +
cache_read_input_tokens` (what `count_tokens` returns). That is the sum Anthropic's clients take: Claude Code sizes its context
from it. Reporting the whole prompt as `input_tokens`, with the reused count as a subset of it, would make every warm turn read
as up to twice its size there, and compact early. `cache_creation_input_tokens` is not reported: every prefix serve prefills it
keeps, with no separate cache write. A streamed reply's `message_start` goes out before the prefill decides the reuse, so it
reports the whole prompt as `input_tokens` and no `cache_read_input_tokens`. Its `message_delta` carries the final split, as a
whole-message total that replaces `message_start`'s, which is how the Anthropic SDKs accumulate it. The vision route and
message batches report it the same way. Until 2026-10-16, `input_tokens` was the whole prompt and no reuse was reported.

**What `tool_choice` actually constrains** (N-18, closed 2026-09-24): on the families whose call form a grammar holds — chatml and mellum2
(`<tool_call>`), mistral and ministral (`[TOOL_CALLS]`), llama3 and llama4 (bare JSON), deepseek_v3, phi4_mini, gemma4 and gpt-oss
(each its own markup) — a tool call cannot be malformed and cannot name a tool you did not
supply, with any number of tools:
- a NAMED tool (`{"type":"tool","name":…}`, OpenAI's `{"type":"function",…}`) is constrained to that tool from the first token, and
  naming a function that is not in `tools` is a 400;
- `required` / `any` is constrained from the first token to a call to ONE of the supplied tools, with that tool's argument schema;
- `auto` is constrained the same way from the moment the model writes its call opener, so it can still answer in prose — and a turn
  that answers in prose decodes exactly as it would with no constraint (same speed, byte-identical output). llama3 has no opener:
  under `auto` its call is constrained when the reply BEGINS as one (`{"name": "`, optionally after `<|python_tag|>`); a call that
  follows prose in the same reply is still only parsed. On a server started with speculative decoding, an `auto` turn speculates
  until the call's opener and then takes the constrained path a non-speculating server takes (plain constrained decoding, which on
  a GPU-resident server does not speculate) for the rest of the turn: a prose answer keeps its drafter and comes back unchanged.

**On a family with no such form** (GLM-4.5, a ChatML model under `-tool-format template`), a call is parsed, not
constrained. A named tool is a 400. `required` / `any` runs unconstrained and is checked once the reply is parsed: a reply with no
call is an error (a 500, or an error event on a stream), never prose, and no prose streams before the check.

**How each model enforces a forced call** is in its `/v1/models` entry (and `/health`) as `forced_tool_call`:
- `grammar`: the families listed above;
- `post-check`: a family whose call is only parsed;
- `off`: `GOINFER_TOOL_UNION=0`, where `required` / `any` over several tools is neither constrained nor checked.
The field is absent for a model whose template takes no tools.

**What the arguments are held to.** Where a call is constrained (a named tool, `required` / `any`, and `auto` from the call
opener), its form, the tool's name and the argument keys a tool declares always are; an unwrapped call under `auto` is parsed
and not constrained (below). Within the arguments, a value is held to the type the schema gives it, and what the grammar cannot
check is the tool's to validate:
- an integer's bounds and a string's length and `pattern` are enforced as they are for `response_format` (above); a
  `number`'s bounds other than `minimum: 0`, a pattern the grammar refuses, `multipleOf` and similar assertions are not;
- a value with no type, or under a composite keyword the grammar does not follow (`allOf`, `not`, `if`, …), may be any
  JSON value;
- a `type` list, `anyOf`, `oneOf` and a `$ref` into the tool's own schema are followed as they are for `response_format`
  (above), with `oneOf` held as `anyOf`: a parameter declared `["array", "null"]` of strings takes an array of strings or
  `null`, and nothing else. Where one cannot be followed (a `$ref` out of the schema, alternatives the grammar cannot tell
  apart, an assertion beside the union), that value may be any JSON value. Until 2026-11 every such value could be;
- an object that declares no properties may be any object, and one that also allows undeclared keys is held to its declared
  ones.

So an agent's real tool list (opencode's tools use `maximum` and `exclusiveMinimum`) is constrained rather than dropped. A
tool list that still cannot be constrained is reported on stderr, once per reason, and those calls are parsed only.
`response_format: json_schema` stays strict: an unsupported keyword there is a 400.

Families without a constrainable call form (GLM-4.5's XML, Qwen3.5's own XML form) are parsed only. This constrains the
call's FORM, not the model's choice of tool. `GOINFER_TOOL_UNION=0` turns the multi-tool constraint off. Measured in
`docs/measurements/tool-union-2026-09-24.md`: on the Qwen2.5-7B agent transcript that produced 14 unusable calls and 10 calls with
invalid arguments in 111, it produced none. (This paragraph previously said that with two or more tools the output was not
grammar-constrained, which was true until T1–T3.)

**Qwen3.5's own tool form is read too, and available on request (`-tool-format`).** The model's chat template asks for
`<tool_call><function=NAME><parameter=K>value</parameter></function></tool_call>`; goinfer prompts the ChatML families in the Hermes
JSON form instead (signatures and a JSON call, which `tool_choice` can constrain). The reply parser reads **both** forms whichever was
prompted, typing each XML parameter from the request's schema (a `"123"` for a string parameter stays a string). `-tool-format
template` prompts the model's own form instead, rendered byte for byte from its template; a `tool_choice` naming a function is then a
400, because that form has no JSON wrapper to constrain a decode to. **The default stays `hermes`**: measured on Qwen3.5-0.8B and 9B
(eight prompts, three samples each, with a follow-up turn after each call), the native prompt read its own tool history better (loops
answered 11/12 against 9/14 on the 0.8B, 21/21 against 20/21 on the 9B) but made the 0.8B call a tool less often (12/21 correct calls
against 14/21), and missed the pre-registered bar for changing the default by one reply. Neither prompt ever produced an unparsed XML call.
`docs/measurements/qwen35-tool-format-2026-09-30/RESULTS.md`.

**Gemma 4's tool loop follows its template where it is the canonical one.** Gemma 4 ships in two template versions; goinfer's managed rendering
(thinking, history, and this loop) is for the canonical one (Google's "Gemma 4 Canonical Chat Template", 2026-07-09 — the 26B-A4B checkpoint's and the
12B QAT's GGUFs). The older template (the E2B GGUF has it) is managed for thinking only: its thinking-off prompt is a bare `<|turn>model\n` (it has no closed scaffold — writing one made the model close a channel it never opened, and `<channel|>` leaked into `content`), thinking on is the `<|think|>` system line, and a reply's reasoning is split out of `content`, held to HuggingFace's rendering of that template; its tool loop stays the generic rendering. For the canonical template the
loop is the template's own, byte for byte against HuggingFace: consecutive assistant messages are **one model turn**; a tool result that carries only
`tool_call_id` names its function (OpenAI clients often omit `name`); and an assistant message with text beside a call has its **text after the
results, the turn closed, and no turn header after a tool result** — the template's order, **adopted as the default** after a pre-registered A/B
(Gemma-4-12B QAT: 21/21/3 on both arms, identical outcomes on every reply; `docs/measurements/gemma4-tool-text-order-2026-09-30/RESULTS.md`).
`-tool-format hermes` restores goinfer's earlier order (text before the call, the turn left open); `-thinking asis` keeps the pre-thinking bytes.
The A/B ruled out a worry, it did not show the template's order is better: the arms tied, on one model, eight prompts, a one-line preamble.

**An unwrapped call is accepted on the `<tool_call>` families (chatml, mellum2).** Qwen2.5-Coder at every size tested
practically never writes the `<tool_call>` wrapper under `auto`; it emits the call object alone, which earlier versions
returned as prose, so an agent got no call at all. An output whose first non-space byte opens a JSON object whose `name` is
exactly one of the supplied `tools` and whose arguments are an object is now returned as that one call (the first object only;
anything else stays prose, and a name you did not supply never becomes a call). This fixes the call's form, not the model's
choice of tool. Measured in `docs/measurements/tool-call-failure-t0-2026-09-23.md` (0 → 219–236 parsed calls of 300 on the
0.5B/1.5B; no other output changed). **An unwrapped call's arguments are not held to the tool's schema:** under `auto` the
constraint starts at the call opener, which such a reply never writes, so the arguments are checked only for being a JSON
object. A release smoke on 2026-11-28 saw one with a `null` where the schema says a string, on v0.25.0 and on the build that
became v0.26.0 alike (`docs/measurements/release-v0.26.0/tool-call-smoke/README.md`). Where the arguments must follow the
schema, name the tool or send `required`.

**A fenced call is accepted on request (`-lenient-tool-calls`, off by default).** Qwen2.5-Coder-7B under opencode (the cold-user run of 2026-10-05) twice wrote its edit call as a fenced
```` ```json ```` block, once after a sentence and once as the whole reply, and so made no edit. With the flag, a reply on the `<tool_call>` families is read as one call when exactly one fenced
block is the last thing in it, its tag is `json` or absent, it holds a single object whose only keys are `name`, `arguments` (or `parameters`) and `id`, `name` is a tool the request supplied, and
`arguments` validate against that tool's schema (required properties present, declared types and enums, `additionalProperties: false`). The text before the fence is the call's `content`. A reply that
does not meet all of it is prose exactly as before: a second block, an explanation after the fence, another language tag, a missing required argument, an unsupplied tool. **It cannot tell a shown call
from a meant one when a demonstration ends on a single valid call**, which is why it is off by default: use it with an agent whose client confirms before it edits or runs anything. Other families
and requests without the flag are unchanged. The rule and its pre-registered cases are in `chat/fenced_tool_call_test.go`; the open question is a private queue G39.

The `messages` array accepts **only `user` and `assistant`**, as upstream does; any
other role is a `400 invalid_request_error` naming the offending role. In particular
`system` is **not** a message role on this API — it is the top-level `system` field —
and `developer` (accepted as a `system` alias on the OpenAI-compatible routes) is not
one either. Point Claude Code at it — all three env vars are required:

```bash
go run ./cmd/serve --model ~/models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_AUTH_TOKEN=goinfer \
  ANTHROPIC_MODEL=qwen2.5-coder-1.5b-instruct-q4_k_m claude
```

Compatible, not full-spec (llama.cpp's bar): `thinking` / `cache_control` /
`metadata` are accepted and ignored. Agentic use wants a roomy-context model
(≥32k).

**Vision (image→text), pure Go.** With a vision-capable checkpoint loaded behind
`--vision <dir>` (auto-discovered when `--model` is a VL directory: `internal/app/serveapp/towerload/towerload.go:Discover`
detects Gemma 3's SigLIP projector, Qwen2.5-VL's own ViT, Gemma 4's vision
tower, a Qwen3.5+ checkpoint and a GLM-OCR checkpoint, and `internal/app/serveapp/towerload/towerload.go:Attach` routes each
to its own loader; goinfer-chat's `--image` and `--audio` load through the same two),
`cmd/serve` accepts images on both surfaces — OpenAI `image_url` content parts and Anthropic
`image` blocks — **base64 / `data:` URIs only** (a remote URL is never fetched: an SSRF guard,
returns 400). Images in the newest message are taken, up to 8, each its own block where its part sat among the text
(S11; `/v1/responses` `input_image` parts too). Images in earlier messages are replaced by a visible note and an
`X-Goinfer-Images-Omitted` header. GLM-OCR takes one image per request, and an audio clip must be the only media in its
request. An audio clip is an OpenAI `input_audio` part, on `/v1/chat/completions` and `/v1/responses` alike
(Responses also takes the flat `audio_url` base64 `data:` URI form), for a model with an audio tower (Gemma 4 E2B/E4B,
Qwen3-ASR, Voxtral). An image runs through the matching pure-Go vision tower into the
decoder's embed-by-vector seam; image tokens count in `usage`. `demo/agent`'s web UI takes a
dropped/pasted image too, for Gemma 3 only. Qwen3-VL is its text decoder only (no tower), and a
`mistral3` checkpoint's tower is ignored: an image on either is a 400 "this model has no vision tower".

**Video (Qwen2.5-VL, Qwen3-VL, Qwen3.5+, Gemma 4), as frames.** A clip is sent as its frames, in the shape Alibaba Model Studio's OpenAI-compatible
API documents for Qwen-VL: `{"type": "video", "video": ["data:image/jpeg;base64,...", ...], "fps": 2}` on
`/v1/chat/completions`. Every frame is a base64 `data:` URI and all share one size; at most 64 frames; `fps` (default 2,
above 0 and at most 60) is the rate they were taken at, and sets the video's time positions (Qwen2.5-VL) or the
timestamps written before each frame pair (Qwen3-VL, Qwen3.5+) or each frame (Gemma 4, as `MM:SS`). Every frame sent is used, as transformers' video
processors do by default, so sample the clip before sending it; on Qwen3-VL and Qwen3.5+ the frames share the
processor's pixel budget, so a longer clip is seen at a lower resolution, and take at least 2 frames; on Gemma 4 each
frame is at most 70 soft tokens. An animated GIF in an
`image_url` part is taken as a video on the same models: its frames composited as a viewer shows them, sampled to 2 fps
by their delays (at least 4, at most 64). goinfer decodes no video file: a `video_url` part, or a `"video"` holding one
data URI, is a 400 that names the frames shape (vLLM's and SGLang's `video_url` carry an encoded file). A model whose
tower takes no video refuses the part with a 400, and keeps a GIF's first frame. A video counts as one of the 8 media
parts, and earlier messages' videos are replaced by a note as images are.

**GGUF `mmproj` (Qwen3.5+).** `--vision` also takes a llama.cpp vision projector file beside a Qwen3.5 or 3.6 GGUF
model: one of unsloth's mmproj files (F32, F16 or BF16), or the `projector` layer Ollama ships with every `qwen3.5` and `qwen3.6`
tag (a blob under `~/.ollama/models/blobs/`). For example, `go run ./cmd/serve --model Qwen3.5-0.8B-Q8_0.gguf --vision
mmproj-BF16.gguf`. The tower loads from it on the first image and runs exactly as the checkpoint's own does: on the
0.8B the F32 and BF16 files and Ollama's blob give the safetensors tower's features bit for bit (the F16 file within
7e-5), and a Q8_0 text model gives the same 32-token answers with either tower (`docs/multimodal.md`, P8b / F5). The
image budget is the Qwen3.5 checkpoints' own (an mmproj carries none), under the same 1,024-token cap. Startup refuses
an mmproj that is not a Qwen3.5+ projector (another family's, such as Gemma 3's), one whose output width is another
model size's, and any mmproj beside a model that is not Qwen3.5+.

*Rewritten 2026-10-02 from an audit of the tree and a run on the CUDA box (`docs/measurements/multimodal-audit-2026-10-02.md`; the previous text of this paragraph said "SigLIP
path, CPU-heavy, 31.3 s" and "`--backend webgpu`/`--backend cuda` force the int8 tower", both true only of Gemma 3 on some backends). **Every Metal statement below is read from code; no Mac
was available.** Per family:*

| family | the vision tower | the decoder after the image |
|---|---|---|
| **Gemma 3** (SigLIP) | A device tower on CUDA, Metal and WebGPU, float32 by default (CUDA drops to int8 when the card cannot hold float32; `-vision-quant int8` asks for the int8 one); CPU, f32 under `-vision-device cpu` | CUDA and WebGPU: resident decode; CUDA also a resident image prefill. Metal: resident decode through the `UploadKV` bridge (read, unrun) |
| **Gemma 4 E2B, E4B** | A float32 device tower on CUDA, Metal and WebGPU; CPU, f32 under `-vision-device cpu` (int8 under `-vision-quant int8`) | **CPU for the whole model on every backend** (no backend implements the E-model features) |
| **Gemma 4 26B-A4B, 31B** | A float32 device tower on CUDA, Metal and WebGPU; CPU as above | CUDA: resident bidirectional image prefill and decode (S19, 2026-10-23; 26B-A4B run, 31B unverified). Elsewhere: CPU bidirectional prefill, then resident decode through the bridge (Metal and WebGPU unverified) |
| **Qwen2.5-VL** | A float32 device tower on CUDA, Metal and WebGPU; CPU as above | CUDA: resident m-RoPE prefill and decode; WebGPU and Metal: CPU prefill, then resident decode |
| **Qwen3.5+ dense** (0.8B, 9B gated; MoE sizes accepted but never run) | A float32 device tower on CUDA, Metal and WebGPU (CPU as above), loaded on the first image, at most 1,024 image tokens per image; from a checkpoint directory or a GGUF `mmproj` (below) | **CUDA: resident image prefill and decode** since 2026-10-06 (P26b; dense only); every other backend: CPU prefill and CPU decode (a recurrent family refuses the other resident branches); a repeated image does not re-run the tower (the feature cache) |
| **GLM-OCR** | A float32 device tower on CUDA, Metal and WebGPU; CPU, f32 under `-vision-device cpu` | CUDA: resident (pairwise rope); WebGPU: staged (no resident KV); Metal: CPU |

**The tower-quant and placement rule, as `towerInt8` and the placement functions in `main.go` apply them.** `-vision-quant int8` gives an int8 tower;
unset, **every family's tower is float32**, Gemma 3's included. A float32 tower runs on the GPU under `--backend cuda`, `--backend metal` and
`--backend webgpu` when the binary registers one for the family; `-vision-device cpu` keeps any tower on the CPU while the model keeps its backend,
and `-vision-device gpu` is the same as the default, except that it also puts on the device the towers the default keeps on the CPU under WebGPU (a discrete GPU, and a Qwen3.5+ `.gguf` mmproj tower). An int8 tower is a device tower only for Gemma 3; every other int8 tower is the CPU's. On an M1 Pro
each WebGPU tower encodes a large image in 0.36 to 0.49 of its CPU tower's time (five interleaved pairs each, 2026-10-11; Gemma 3's float32 tower 10.5 s against
24.3 s), which made them the default under `--backend webgpu` on a unified-memory Mac on 2026-11-07 (a discrete GPU keeps the CPU tower until its memory can be priced); they were opt-in (`-vision-device gpu`) before (the 33 s and 43 s an image this page
once quoted for Gemma 3 were measured before the tower's matmul was rewritten, and no longer describe it).

**Where a tower cannot be placed.** CUDA and Metal price the tower into the resident plan (`towerReserve`), so the KV plan leaves room for it. WebGPU prices its device tower the same way, before the
decoder loads. On a Mac (unified memory, where the device's buffers are host RAM) the tower is counted with the weights when the KV slots and the context are sized (a single-slot build too: its
context gives way, down to 4096, until slot, weights and tower fit), then checked once the decoder is resident against the memory available now. The 70% share of RAM is the sizing target for slots and
context; the check afterwards is the physical backstop (the tower must fit what is available) and applies no second fraction, so an explicit `-ctx`, or a floor context that still overshoots the share,
is not refused by the share (the context floor logs a warning). If the tower does not fit, serve **refuses the load** and says how much it needs: a float32 CPU tower would hold the same RAM, so moving
it is not a fallback. Free memory, lower `-ctx` or `-kv-sessions`, or pass `-vision-device cpu` to run the CPU tower anyway; for Gemma 3 only, `-vision-quant int8` is a smaller device tower (lossy). The
reserve stays counted if the tower later falls back to the CPU, which only leaves more room than needed. A Qwen3.5+ `.gguf` mmproj tower has no `config.json` to price, so under WebGPU it stays on the CPU
unless `-vision-device gpu` asks for the device (then nothing is reserved for it). A discrete GPU has no free-memory figure under WebGPU, so the towers are **not** the default there: the CPU tower runs unless `-vision-device gpu` asks for the device (for Gemma 3, an explicit `-vision-quant` asks too: its int8 form is the one WebGPU int8 tower), and an asked-for tower that cannot start is warned about at startup
(Gemma 3, Qwen2.5-VL, Gemma 4) and runs on the CPU, or refuses under `--require-backend`; the Qwen2.5-VL, Qwen3.5+, Qwen3-VL and GLM-OCR towers also fall back to the CPU for good at the first image that
runs them out of device memory (a message on stderr), while Gemma 3's and Gemma 4's fail that one request, naming `-vision-device cpu`.

**The int8 forms.** Qwen2.5-VL, Qwen3.5+, Gemma 4 and GLM-OCR keep an int8 tower on the CPU: until 2026-10-02 the first three were forced to int8 under cuda/webgpu, which
was not faster and was not close to f32 (relative L2 0.21 / 0.14 / 0.31 against each tower's own f32 on one image; `docs/measurements/vision-tower-int8-fidelity-2026-10-02.md`),
and GLM-OCR's int8 form is not gated on the real checkpoint. The f32 tower holds more host memory. `-vision-quant int8` (default `f32`) is a CPU option for them:
`docs/completed/task-cpu-vision-prefill.md` found it speeds the compute-bound prefill only on AVX512-VNNI hardware and measures a wash on plain AVX2, which is why f32 is the default.

**Speed, each figure with its record.** CPU SigLIP tower ~31.3 s/image at 896² (recorded 2026-09-08, `docs/benchmarks.md` §A "Vision tower CPU prefill", not re-measured). CUDA Gemma 3 tower
**4.1 s/image** (recorded 2026-09-21: 26.0 s with the exact attention kernel, 6.4x with the fused one that is the default since the owner's override; `GOINFER_CUDA_VISION_ATTN=exact`
restores the 26 s kernel; `docs/measurements/vision-tower-mma-2026-09-21.md`); a cold Gemma 3 image request took 4.9 s end to end on the 2070 SUPER on 2026-10-02 (exploratory). The WebGPU tower
is recorded at ~9x over the CPU (2026-06-11, before the 2026-08-25 re-anchor; not re-measured), and its cold request took 27.4 s end to end on 2026-10-02 (exploratory). On an 8 GB card
`--backend webgpu` needs `--ctx 4096 --kv-sessions 1` or more so that the tower fits beside the decoder's KV: at the default the load aborts at startup ("Not enough memory left"). A CPU
tower costs what the CPU costs: tens of seconds per Gemma 3 image; on 2026-10-02 a 336x336 image took 7 s on Qwen3.5-0.8B and 25 s on Gemma 4 E2B (the whole model on the CPU) on this box,
one sample each (exploratory). Nothing was timed on Metal.

**Release binaries.** The Linux `goinfer-serve` is built `CGO_ENABLED=0` with CUDA, so **a downloaded Linux binary on an NVIDIA box gets the resident Gemma 3 tower and resident decode after an image
for Gemma 3, Qwen2.5-VL and GLM-OCR (and Gemma 4 26B-A4B)** with no C toolchain. The macOS binaries carry Metal (no vision tower: the tower runs on the CPU) and the Windows binaries are CPU. WebGPU, the one cgo build,
is in no release binary.

**GLM-OCR** (a 0.9B document model; `model_type` `glm_ocr`) is auto-discovered from its checkpoint directory and uses aikit's own tower (`vision.GlmOcrVisionEncoder`, aikit v1.52.0), loaded on the
first image. An image is at most 6,144 image tokens (about 4.8 megapixels, the default; the owner chose to keep the model's own ceiling, 2026-10-04) and `-vision-max-pixels N` lowers the cap (it never raises it; `goinfer-chat --vision-max-pixels` likewise). The CPU tower costs about 29 s at 1 MP, 92 s at 2 MP and 7 min at 4.8 MP on an M1 Pro (`measurements/glm-ocr-tower-cost-2026-10.md`); one that does not fit the resolved context is refused with
`image_too_large_for_context` before the tower runs. The CPU tower costs about 44 s for a 1,656-token page on this class of machine (exploratory, one rendered invoice). Under `--backend metal` or `cuda` the float32 tower runs on the device (S2): about 5 s for that page on an M1 Pro (exploratory), and `goinfer-chat --image` takes the same device tower since 2026-10-09. Structured extraction with
`response_format` is described below; the measured accuracy is in `docs/measurements/glm-ocr-o5-2026-10/`.

```bash
go run ./cmd/serve --model ~/models/gemma-3-4b-it --vision ~/models/gemma-3-4b-it
# then POST an image_url data: URI to /v1/chat/completions, or an image block to /v1/messages
```

**Images with `response_format` json_schema; structured extraction from a document (GLM-OCR, 2026-10-02, O5).** The
vision chat route constrains decoding to the request's `response_format` exactly as the text route does, on every vision
family: the grammar masks each decode step, so the reply is JSON that has the schema's shape. On a **GLM-OCR** checkpoint
(`zai-org/GLM-OCR`; auto-discovered like the other towers) the request is also told *what to extract*, because that model
is prompted for extraction with a JSON **template**, not a JSON Schema: the card's instruction
`请按下列JSON格式输出图中信息:` followed by an object of blank values. Serve builds that template from the request's own
schema (`constrain.TemplateFromSchema`, one source with the grammar) and uses it as the prompt, with this rule:

| the request's text part | what the model is sent |
|---|---|
| absent, empty or whitespace | the instruction and the schema's template |
| exactly `Text Recognition:`, `Table Recognition:` or `Formula Recognition:` | the instruction and the schema's template (the task prompt would contradict the grammar) |
| anything else | **the user's text, unchanged** (their own extraction prompt, a question); the grammar still constrains the reply |

The template convention: properties in the schema's order, every property shown (optional ones too), nested objects
nested, `""` for a string, `0` for a number or integer, `false` for a boolean, one example element for an array (so a list of
line items shows what one looks like), a `$ref`'s target in its place (a recursive one is shown once: where it leads back
into a schema already being written out, the template has `{}`, or `[]` for an array), and for a nullable or union value
its first alternative that is not `null`. **Type the amounts as numbers.** The model answers a numeric column with a bare
number whatever the template shows for a string field, and a string grammar forbids a bare number: the only legal tokens
left are whitespace, so on `"quantity": ""` the measured reply was whitespace until `max_tokens`, with no error
(`docs/measurements/glm-ocr-o5-2026-10/string_typed_quantity_whitespace_runaway.txt`). With `integer` and `number` fields the
same page extracted cleanly. An invalid schema is a 400; `json_object` has no shape to build a template from and is left
alone. The reply is `finish_reason: "length"` and unparseable if `max_tokens` ends it first, since the grammar guarantees a valid
*prefix*; an invoice with many lines needs a generous `max_tokens` (the example reply is about 420 tokens for six lines).

```bash
python3 - <<'PY'
import base64, json, urllib.request
png = base64.b64encode(open("testdata/glm_ocr/invoice.png", "rb").read()).decode()
schema = json.load(open("testdata/glm_ocr/invoice.schema.json"))
body = {"model": "glm", "temperature": 0, "max_tokens": 1500, "goinfer_confidence": True,
        "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + png}}]}],
        "response_format": {"type": "json_schema", "json_schema": {"name": "invoice", "schema": schema}}}
r = urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}))
print(json.load(r)["choices"][0]["message"]["content"])
PY
```

The same flow in the terminal: `goinfer-chat --model ~/models/glm-ocr --image invoice.png --schema invoice.schema.json`
(one image, one answer, then exit). In Go: [`apps/examples/invoice`](../apps/examples/invoice/main.go).

**Prompt-prefix KV caching.** Across requests the server reuses the KV cache of a
warm session **whose entire token history is a prefix of the new prompt** —
not the longest prefix the two merely share (`internal/app/serveapp/sessions.go`'s
`bestExtend`: a session that diverges anywhere, even one token in, is not
reused at all; among the sessions that DO qualify, the longest — most
reused — one wins) — prefilling only the new suffix. So a continuing chat (or
an agent loop with a fixed system prompt + tool specs) skips re-encoding the
whole history, as long as each new turn's prompt still starts with the exact
tokens of a session already warm.

Reuse is exact — bit-identical to a cold prefill — under `GOINFER_CPU_FAST_ATTENTION=0`.
With the default fast prefill attention ON, a suffix of 512 tokens or more is prefilled
with a kernel whose reassociated arithmetic is not split-invariant, so a warm continuation
can differ in the last ulps from a one-shot generate of the same full prompt, and at
temperature 0 that can change a near-tie token. This is an accepted trade (2026-08-31): the
exact kernel costs 1.43x on a cold 2048-token turn. Below 512 tokens the fast path does not
engage and reuse is exact either way. `--kv-sessions N` sets how many conversations
to keep warm (default 4; 0 disables); `--session-dir DIR` persists the warm
sessions to disk and restores them on restart.

**GPU-resident models reuse prefixes too, by a different mechanism.** A `-backend
cuda`/`metal`/`webgpu` resident model has no session cache (the two are mutually
exclusive) — instead, resident prefix reuse (`internal/runtime/residency/reuse.go`) compares
the new prompt's committed token ids directly against the resident KV's own positions
and prefills only the divergent suffix, reported to the client as
`prefill_reused_tokens`. Its suffix goes through the same batched prefill path an
ordinary cold prefill uses, so it inherits that path's own exactness knob, not
`GOINFER_CPU_FAST_ATTENTION`: **Metal and CUDA** — `--exact-prefill` covers both
(`GOINFER_METAL_FAST_PREFILL=0`/`GOINFER_CUDA_FAST_PREFILL=0`). **WebGPU** — no
fast/exact split exists on this backend, so there is nothing to opt out of.

**Where a reuse came from.** Beside `prefill_reused_tokens`, an OpenAI chat or completions `usage` block carries
`prefill_reuse` whenever the count is above zero (another vendor extension; standard clients ignore it):
`{"own_tokens", "shared_tokens", "host_tokens", "disk_tokens", "promoted_blocks"}`. Own tokens were already in the
KV record the request ran on (its own continuation, or a previous conversation's matching prefix left in that slot);
shared tokens came from another slot's KV; host tokens a host snapshot restored onto the device, or a conversation's own rows brought back from host memory after the pool released them, counted in
`promoted_blocks`. A released idle conversation's rows are kept that way on CUDA when `--kv-host-bytes` names a size. That demotion is **experimental**: `auto` leaves it off, and a slot holding a wrapped upload (an image turn past a sliding window) is not kept. The disk tier is not
built yet, so `disk_tokens` reads 0. `/v1/models` says whether a request can take another conversation's rows at all, as
`kv_share`: `on`, `off: why` (the operator turned it off), or `none: why` (one KV slot, recurrent state, a backend
that copies no rows, or a model off the resident path).

**On Metal, CUDA and WebGPU, several conversations stay resident** (MC1 of `docs/tasks/parked/task-concurrency-2026-09.md`:
Metal 2026-09-26, CUDA and WebGPU 2026-09-27). `--kv-sessions N` also asks the resident for N GPU KV slots, one
conversation each. Each generation binds the slot that already holds its prompt's prefix; a new conversation
takes an empty slot, else the least recently used one. A slot that shares only a chat template's lead with the
prompt is never truncated to serve it. With `--max-concurrent` above 1, a dense model's generations also run at once,
one per slot, on Metal and CUDA (MC3, above); WebGPU runs them one at a time. The memory guard clamps N to what fits
Metal keeps 2 slots when `--kv-sessions` is not given (E-P09, 2026-10-02): on unified memory every slot's KV is
resident from the first token, so the default's other 2 cost about 224 MB on the 1.5B and 470 MB on the 7B. Two keep
batching for two concurrent clients and a second conversation's prefix, and `--kv-sessions N` asks for N.
(each slot is the full KV at the resident context, e.g. ~117 MB for Qwen2.5-1.5B at 4k on Metal, 448 MB at 8k in
CUDA's f32 KV), and the banner says what it allocated. On CUDA the slots alone, before MC3 batched the generations,
stopped interleaved conversations from evicting each other (qwen2.5-coder-1.5b, 4 clients: 1.25× the one-slot build,
`measurements/concurrency-mc1-cuda-2026-09-27.md`). WebGPU does the same, where a thrash cost more because Qwen2.5
prefilled one token at a time there when it was measured: 2.81× at 4 clients on an M1 Pro
(`measurements/concurrency-mc1-webgpu-2026-09-27.md`). Since 2026-10-12 a 4-bit dense model prefills in one batched pass
under WebGPU, so a thrash costs less than it did; the 2.81× has not been re-read.

**Sharing scope, and a known limit.** A conversation's prefix can be reused by another conversation in the same
sharing scope:
- one scope on loopback;
- one per API key when keys are configured;
- none when `serve` binds beyond loopback without API keys, or under `--kv-share off`.

A shared prefix makes a reply start sooner, so its time to first token says something about what another client
sent. Outside a shared scope only a continuation reuses rows: a request whose prompt extends everything a slot holds,
giving up less than one 64-token block of it. **Known limit:** a client that already knows all but the last 63 tokens
of another conversation can learn from its time to first token how far its guess matched. It learns nothing about a
conversation it cannot already reproduce up to that tail. API keys do not remove this limit: a continuation is
recognised by its tokens, not by who sent it. The design is a private task doc.

**Waiting for a prefix in flight** (`--kv-share-wait`, on by default). A conversation's rows can be reused once its whole
prompt is prefilled, and while another conversation is decoding that prefill runs in chunks. A second request that shares
its prefix and arrives in between therefore finds nothing to copy. Instead of prefilling the shared part again, it waits for
the prefill in flight and copies the rows:
- it waits only where that saves it at least 256 tokens of prefill, so a short request never waits out a much longer prompt;
- it holds no KV slot while it waits, but it does hold one of the `--max-concurrent` places, for up to about twice the time
  its own prefill would take (2 minutes if the prefill it waits for stops making progress). A burst of requests on one
  prefix can therefore queue unrelated requests while KV slots are free;
- if the prefill fails or its client disconnects, the waiting request goes on at once and prefills its own prompt;
- `--kv-share-wait=false` turns it off: every request then starts its own prefill at once;
- it never waits under `--kv-share off`, outside its sharing scope, or for recurrent state, which cannot be copied.

Replies are the same with and without it. The log names each wait (`kv share: waited ... ms`).

- **On WebGPU**, each slot is the full f32 KV at the resident context (~0.94 GB for Qwen2.5-1.5B at the default 16k).
  WebGPU has no free-memory query. On a Mac, slots are clamped to 70% of RAM and to what was available before the
  build, and **slots come before context there as on CUDA** (owner decision 2026-09-27): when `--ctx` is not set, the
  context gives up positions, down to 4096, until every requested slot fits, and it logs the shrink. A context the
  load-time fit guard chose for you counts as not set; an explicit `--ctx` is never shrunk. Elsewhere (a discrete
  GPU) a slot that fails to allocate, or that would leave under 384 MiB free, ends the count, and the context is not
  shrunk yet; pass a smaller `--ctx` for more slots. That half waits on a measurement of the clamp on real Vulkan
  hardware (`docs/completed/nobara-mc1-webgpu-2026-09.md`).
- **On CUDA, slots come before context** (owner decision 2026-09-27). When `--ctx` is not set, fit by default gives up
  context, down to 4096, until every requested slot fits, and it logs the shrink. Below 4096 the slots are clamped
  instead.
  - On an 8 GB card the 7B starts at about 4,980 tokens with 4 slots (1.35× at 4 clients against 2 slots at 8192).
  - The build makes the final trim against real free VRAM, and it logs both steps.
  - An explicit `--ctx` is never shrunk: it keeps that context and the slots that fit beside it.
- **One slot:** a recurrent family on a backend that keeps its state once per layer rather than once per slot (`RecurrentSlots` in
  `internal/runtime/program/support.go`), and a CUDA load with expert streaming on.

**Reranking (`POST /v1/rerank`).** Orders documents by how well each answers a query, in the request and reply shape Cohere,
Jina and vLLM share. It runs on the generative model being served; there is no separate reranking model to load. The numbers below only show the shape.

```json
{"model": "local", "query": "What is the capital of France?", "top_n": 2, "return_documents": true,
 "documents": ["Bread needs flour.", {"text": "Paris is the capital of France."}, "It rained."]}
```

```json
{"id": "rerank-…", "model": "local",
 "results": [{"index": 1, "relevance_score": 0.93, "document": {"text": "Paris is the capital of France."}},
             {"index": 2, "relevance_score": 0.08, "document": {"text": "It rained."}}],
 "usage": {"prompt_tokens": 251, "total_tokens": 251},
 "goinfer": {"route": "label", "template": "rerank-v1", "labels": ["yes", "no"], "calibrated": false}}
```

- **How a score is made.** Each document is put to the model with the query and the question whether it answers it. The score is
  the model's probability of `yes` against `no` as the next token: one prefill per document and no decode, as `/v1/systemone`
  does. Results are in descending order, `index` is the document's place in the request, and `top_n` keeps the first N.
- **What it is not: a trained reranker's score.** A general chat model's scores order the documents; they are not calibrated
  probabilities, and how good the order is depends on the model. No retrieval benchmark has been run on this route. The prompt is
  the wording published for Qwen3-Reranker, which is trained to answer it; that model has not been tested here either.
- **Cost.** Everything before the document (the instructions and the query) is prefilled once where the model can keep it, and
  each document is prefilled in full. `usage.prompt_tokens` counts every prompt whole.
- **Conversations.** On the CPU the conversations kept prefilled are untouched. On a GPU-resident model the prompts pass through
  its KV slots, so they can displace a conversation's, which then prefills again on its next turn.
- **Refused with a `400`:** more than 1,000 documents; a document that does not fit the context with the query (nothing is cut);
  a model with no recognized chat template, or whose tokenizer has neither `yes`/`no` nor `true`/`false` as single tokens; and an
  `--adapter` entry.

**Decisions (`POST /v1/systemone`).** This is TypeSafe's decisions wire shape: a state and named questions with a
closed answer set, returning a probability distribution per question. goinfer answers it by **label scoring on the
served model**: one prefill per question, reading the model's probabilities for the option labels, with no decode.
It exists so [jevx](https://github.com/muthuishere/jevx) and TypeSafe's SDKs work against goinfer unchanged. Point
them at goinfer, and set `model` to goinfer's served name; an unknown name such as `jev-latest` is refused with the
names that are served.
- **jevx:** a profile's `url` is the full endpoint, e.g. `"url": "http://127.0.0.1:8080/v1/systemone", "model": "local"`.
- **`typesafe-sdk` (Python) and `@typesafe-ai/sdk` (JS):** `base_url=` / `baseURL`, or the `TYPESAFE_BASE_URL`
  environment variable, set to the server root (`http://127.0.0.1:8080`).
- **The Vercel provider:** `baseURL` must include `/v1`.
- **LangChain:** the `base_url` / `baseUrl` field.

```json
{"model": "local", "state": "Help! My payouts have been failing for 3 days.",
 "questions": {"department": {"type": "choice", "instructions": "Which team should handle this?",
                              "criteria": {"billing": "Payments, invoicing, refunds", "technical": "Bugs, outages", "sales": null}},
               "is_urgent":  {"type": "noul", "instructions": "Is this urgent?"}}}
```

```json
{"model": "local",
 "answers": {"department": {"type": "choice", "choice": "billing", "confidence": 0.77,
                            "probabilities": {"billing": 0.85, "technical": 0.12, "sales": 0.03}},
             "is_urgent":  {"type": "noul", "noul": 0.91}},
 "usage": {"input_tokens": 212, "output_tokens": 0},
 "goinfer": {"route": "label", "template": "chat-v1", "calibrated": {"choice": false, "noul": false}}}
```

- **Kinds:**
  - `noul` returns P(true). Its optional `criteria` (`{"true": …, "false": …}`) is shown to the model.
  - `choice` takes 2–16 options, the letters A–P that label scoring reads; TypeSafe allows 255. The options come
    from the `criteria` keys, in the order sent, and each description is shown beside its option.
  - `score` takes 2–10 levels, one per `criteria` entry. It returns the expected level, a `legend` and the
    probabilities by level.
- **`confidence`** (choice and score) is the top probability's margin over uniform, `(n·p − 1)/(n − 1)`: 0 when the
  model cannot tell the options apart, 1 when it is certain. TypeSafe does not publish its formula; this is the
  form its docs' demo uses for three options. jevx compares it against its `min_confidence` (0.6).
- **`usage`:** `output_tokens` is 0, because nothing is decoded.
- **`goinfer`** says how the answer was made: the route, the template, and which kinds a fitted temperature
  calibrated.
- **What it is not: TypeSafe's hosted model.** Without a head (below), the probabilities are the served model's own over
  the options it was shown.
  - They are calibrated only for a kind whose temperature `--decisions-calibration` supplies: a `calibration.json`
    from `goinfer-chat decisions-calibrate`, fitted under the same template.
  - How good they are depends on the model. On Qwen3.5-9B, the authors of the open JEV models measured this method
    with their bare template at choice top-1 0.53, against their trained head's 0.90
    (`measurements/decisions-d0-prior-art-2026-09-27.md`).
  - goinfer's own measurement (D6a, `measurements/decisions-d6a-2026-09-28.md`) on Qwen3.5-9B Q4_K_M with its chat
    template, calibrated, is top-1 0.42 and ECE 0.17 on an out-of-distribution sample, against the trained JEV-9B's
    0.92. Label scoring is not a substitute for a trained head.
- **`--decisions-template`** is `chat-v1` (the default: the model's chat template, for instruct models) or
  `bare-v1` (JEV's own, no chat template). One prefill per question; each question re-prefills the state.
- **Many questions about one state: what they share is prefilled once, where the model can.** On the CPU path of a Qwen3.5-family model (which includes a Mac, where the
  9B does not run resident) a request's questions go to the model together: the prefix their prompts share is prefilled once and each question resumes from a copy of that
  cache (`measurements/decisions-d8-shared-state-2026-10-03.md`). Label scoring's chat template puts the state first, so all questions share it; a head's bare-v1 template puts
  the question's kind first, so only same-kind questions do. On a **GPU-resident** model nothing is shared yet: a request's cost there still grows with its question count,
  five times one on D7's CUDA run (1.76x, 3.21x and 4.47x as long as one schema-constrained generation that answers all five fields, at 256, 1,024 and 4,096 state tokens;
  4.6, 16.0 and 78.1 s against 2.6, 5.0 and 17.5 s, `measurements/decisions-d7-2026-09-28.md` section 5). For one question a decision is about as fast as a schema-constrained
  answer (1.24x, 1.07x and 1.01x faster at those sizes). The Clef route (below) reads the whole record in one pass whatever the device.
- **Refused:** a question that breaks a rule is a 422 before any prefill. A compute-time adapter entry cannot answer,
  since label scoring would read the base model. `/v1/models` lists each entry's `decisions` support.
- **With a trained decision head (Route B):** `--model jev=~/models/JEV-9B,head=~/models/JEV-9B`. `head=` takes a
  directory in autotrust's JEV layout (`judge_config.json`, `head.safetensors`, `calibration.json`, and `adapter/`
  when the head's weights are unmerged). That entry then answers `/v1/systemone` the way the JEV reference does:
  - **The answer:** the final-norm hidden state at the last prompt token goes through the head, then the kind's slots,
    then the head's own per-kind temperatures. `goinfer.route` is `"head"`, and `--decisions-template` /
    `--decisions-calibration` do not apply to it.
  - **The prompt is JEV's template, bare-v1**:
    - option descriptions are left out, as JEV's template has none, and `goinfer.descriptions_dropped` names the
      questions that had them;
    - a score must have JEV's six levels (0–5), or the question is a 422;
    - a state over 1024 tokens is cut to its first and last parts as the reference cuts it.
  - **The adapter is merged at load.** That entry's text generation is the decision model's, not the base model's.
    Serve the base model as another entry if you need both.
    - A `.giw` built with `prequant -lora DIR` carries the adapter already, so no merge happens at load.
    - `head=` checks the bundle's `.lora.json` sidecar and refuses a bundle built without that exact adapter.
  - **Precision: a model with `head=` loads at `int8int8` unless `quant=` or `--quant` says otherwise** (the owner's D6b decision, 2026-10-02). Against the transformers f32 reference on 150 items it agrees on 92.7% of top answers (mean KL 0.009; every one of its 11 disagreements is a near-tie, reference margin 0.10 or less)
    and is no worse calibrated; it does **not** meet the registered 98% top-1 bar, and nothing here says it does. f32 is exact (`quant=f32`, about 36 GB for JEV-9B, so it fits a large-RAM box and no GPU). That grading is of the CPU path: **int8int8 on a CUDA or Metal resident has not been graded**
    (`measurements/decisions-d6b-2026-09/results.md`).
  - **It runs on the GPU when the model is resident** (CUDA or Metal), through the same headless forward embeddings
    use, and falls back to the CPU otherwise.
    - On nobara's RTX 2070 SUPER, JEV-9B at int4 measured about 3 ms per prompt token, against about 65 ms on its
      CPU (exploratory, five items).
    - The GPU's int4 kernels are not the CPU's, so the two answers differ: slightly on most items, and on one of the 150 by a lot (a 0.956 option read as 0.362 on CUDA int4, unexplained). Until that is explained, do not rely on decisions from a CUDA-resident int4 model (D6b).
  - **How closely it tracks the reference** was graded on the CPU in D6b (`measurements/decisions-d6b-2026-09/results.md`): f32 exact; `int8int8`, the default, mean KL 0.0088 and top-1 0.927; `int4` KL 0.0298 and top-1 0.940; calibration no worse in any arm, and the top-1 bar of 0.98 missed by the quantized arms. The GPU `int8int8` is ungraded, and the CUDA int4 discrepancy above is open.
- **With Cloudflare's Clef (Route C):** `--model clef=~/models/clef-flash`. A model directory that carries `joint_head.safetensors`
  next to its backbone loads as a decision model; no `head=` is given (and giving one is refused). One backbone pass over the whole
  record answers every question, through the model's joint head, so the cost is one prefill however many questions there are.
  - **The request** is the same TypeSafe shape, read as the reference's encoder reads it, so a `choice` question's `criteria` is
    `{"option": description | null}`, a `score`'s is an ordered array, and a `noul`'s can override the two default descriptions.
    Option descriptions are read by this route (the JEV head ignores them). Images and videos are refused until multimodal P8a.
  - **The answer** is the reference's: `noul` is P(true); `choice` is the option with the highest probability (the first listed wins a
    tie) with the probabilities in the order you sent the options; `score` is the expected level. **`confidence` is the top
    probability**, not the margin over uniform the label route reports (owner decision 2026-10-03), and
    `goinfer.confidence: "top_probability"` says so. Probabilities are rounded to four decimals, as the reference rounds them.
  - **Request text is literal.** A `<|im_start|>` or `<|im_end|>` written in a state, an instruction or an option is plain text
    here. Cloudflare's reference would turn it into a control token (and a customer's message could then forge a turn boundary);
    the answer is identical to the reference on any input without such text.
  - **A state that does not fit is cut to its first tokens** (the reference's rule, default 16,384 tokens in all) and
    `goinfer.state_tokens_truncated` counts what was cut. A schema that alone does not fit is a 422.
  - **Precision:** it loads at `int8int8` unless `quant=` or `--quant` says otherwise. **It is graded against the reference at f32 on 150
    records (D13, `measurements/decisions-d13-clef-fidelity-2026-10-03.md`).** goinfer's f32 pipeline agrees with Cloudflare's code to about 1e-7. `int8int8`, the default, reads mean KL 0.0165 and agrees on the top
    answer for 90.7% of records (it changes the argmax on 14 of 150, mostly near-ties), with calibration not resolvably different from the reference's; that misses the registered 98% bar and the default stands under the rule. **`int4` is worse (KL 0.051, top-1 84.0%, and the same on CUDA) and a Clef
    model is not served at it: `quant=int4` is refused at load** (owner decision 2026-10-03). Use `int8int8` (default) or `f32`. Speed is D14's (`measurements/decisions-d14-clef-speed-2026-10-03.md`). The backbone runs on the CPU except on a CUDA- or Metal-resident model, where it runs on the
    device. On CUDA that measured 3.2 ms per token against about 54 to 68 on the CPU (the 150-record CUDA int4 arm). Metal runs it per token, as `HiddenLast` does, and a 16 GB Mac cannot hold the 9B Clef-flash resident, so there it stays on the CPU. **That path is ungraded.** `--embed-int4` only applies at int4, which a Clef model refuses, so it does not reach this route (D13 measured it before the refusal: single answers moved by up to 0.53 in P(true), its mean effect on fidelity unresolved).
    pipeline against the official reference to 1.8e-7 on a tiny model (`measurements/decisions-d12-clef-encoder-2026-10-02.md`).

**Reasoning models (thinking).** Qwen3, Qwen3.5 and Gemma 4 can think before they answer, and their own chat templates
disagree about the default — Qwen3 and Qwen3.5-9B think unless told not to, Qwen3.5-0.8B and Gemma 4 do not. serve reads
the default from the checkpoint's own template (nothing is hard-wired per family) and keeps one rule on every route:
**`content` is the answer and never carries `<think>` markup; the reasoning travels in a separate field a client is free
to ignore.**

| client | what it sends | what it gets |
|---|---|---|
| OpenAI SDK / curl, reasoning-unaware | nothing special | clean `message.content`; an extra `reasoning_content` it ignores |
| Reasoning-aware OpenAI-compatible | `chat_template_kwargs: {"enable_thinking": true\|false}` | `reasoning_content` (streamed as `delta.reasoning_content`, all of it before any `content`) |
| Clients that parse `<think>` tags themselves | `reasoning_format: "none"` (or `-reasoning-format none`) | the raw text, tags and all, in `content` — exactly what serve sent before |
| Both at once | `reasoning_format: "deepseek-legacy"` | `reasoning_content` filled and the tags kept in `content` |
| Anthropic `/v1/messages` | `thinking: {"type": "enabled"\|"adaptive"\|"disabled"}` | a `thinking` block first, then `text` (and `tool_use`); with no `thinking` field, text only — reasoning is dropped |
| `/v1/responses` | `reasoning: {"effort": "none"}` turns it off | clean `output_text`, with the reasoning as a `reasoning` output item ahead of it (see "Reasoning items on /v1/responses" below) |

- **Defaults.** `-thinking template` (the default) renders what each checkpoint's own chat template renders when thinking
  is unspecified, so serve behaves as the model's card says: Qwen3.5-0.8B and Gemma 4 do not think; Qwen3.5-9B and Qwen3 do.
  `-thinking asis` renders the prompt serve produced before thinking was modelled (nothing written after the assistant tag,
  the model decides); `on` and `off` force it. A request overrides the flag. What changed from that older behaviour: a small
  Qwen3.5 now gets its closed empty think block and answers directly, as HuggingFace's default does; Qwen3, Qwen3.5-9B and
  Gemma 4 prompts decode the same as before. `reasoning_effort: "none"` turns thinking off; any other value changes
  nothing, because clients such as dsh send a bare `reasoning_effort` to every endpoint and must not have their prompts
  flipped by it.
- **A thinking reply always gets room to answer (the reasoning budget).** `max_tokens` counts thinking too, so a thinking
  reply could run out of tokens inside its block and return nothing (empty `content`, `finish_reason: length`). serve prevents
  that: once the block has used its budget, the next token is forced to be the block's closing token and the model writes its
  answer in what remains. The budget is the smaller of what the request asked for (`thinking_token_budget` in an OpenAI-style
  body, or Anthropic's `thinking.budget_tokens`; else `-reasoning-budget N`) and what leaves room to answer: thinking takes at
  most three quarters of `max_tokens` (and leaves at least 2 tokens). `-reasoning-budget auto` (the default) applies only that
  room rule; `unlimited` applies none of serve's own (a request's budget still holds). The budget costs nothing until it is
  due — the decode fast paths stay on until then. **It does not apply** under `-spec` or `-drafter` (any logit processor would
  silently turn the drafter off for every thinking request), to a turn shorter than 4 tokens, to a model with no recognised
  thinking control, or to a model whose tokenizer has no single token for the block's delimiters. A reply that ends inside its
  block anyway (one of those cases) has empty `content`, `reasoning_content` holding what was written, and `finish_reason:
  length` (`stop_reason: max_tokens` with only a thinking block on `/v1/messages`).
- **Empty answers say why, and a call read from the reasoning is marked (Experimental vendor extension).** A turn that
  ends (not cut off) with no answer text and no tool call is never returned as a clean one, and on a tool request a turn
  with no answer text whose reasoning holds a tool call returns that call: a thinking model sometimes writes its call
  inside the block and ends its turn there. Both are goinfer extensions, **Experimental**: the field names and the set of
  reason values may still change, so a client should treat an unknown reason as "no answer" and not depend on the exact
  set yet.

  | route | an empty answer | a call read from the reasoning |
  |---|---|---|
  | `/v1/responses` | `status: "incomplete"`, `incomplete_details: {"reason", "detail"}` (streamed: in `response.completed`) | `goinfer_tool_calls_from_reasoning: true` on the response object |
  | `/v1/chat/completions` | `goinfer_empty_answer: {"reason", "detail"}` on the choice (streamed: on the chunk carrying `finish_reason`) | `goinfer_tool_calls_from_reasoning: true` on the same choice or chunk |
  | `/v1/messages` | `goinfer_empty_answer: {"reason", "detail"}` on the message (streamed: on the `message_delta` event) | `goinfer_tool_calls_from_reasoning: true` on the same message or event |

  | `reason` | meaning |
  |---|---|
  | `ended_in_reasoning` | the model ended its turn inside its reasoning block without closing it: all it wrote is reasoning |
  | `reasoning_only` | the model closed its reasoning block and ended its turn without writing an answer |
  | `stop_sequence` | a stop string matched before any answer text |
  | `no_output` | the model wrote no answer text and no reasoning (an end of turn at its first token, or whitespace only) |

  `detail` is a sentence for a person, with the token count; do not parse it. A turn cut off by its token limit keeps its
  usual reason (`finish_reason: length`, `incomplete_details.reason: max_output_tokens`, `stop_reason: max_tokens`), and a
  cancelled one its `cancelled` reason. `/v1/completions`, batches and jobs do not carry either field. A call drafted in the
  reasoning of a turn that went on to answer in prose is not taken.
- **Reasoning items on /v1/responses.** A reply that reasons returns a `reasoning` output item ahead of its message and
  calls: `summary` is empty (serve writes no summary), `content` holds the reasoning as one `reasoning_text` part, and
  `encrypted_content` holds the same bytes, base64, after the prefix `goinfer-reasoning-v1:` (or, with the reply's token
  ids, `goinfer-reasoning-v2:`: "Carried token ids" below). That value is not encrypted,
  and it is opaque only by convention: it exists so the client sends it back unchanged. Streamed, the item opens on the
  first reasoning fragment, the text arrives as `response.reasoning_text.delta` events, and the item closes before the
  message or the first call opens.
  A reasoning item sent back in `input` is **rendered, not dropped**. Its text becomes the replayed reasoning of the
  assistant turn after it (the next `function_call` or assistant `message`), and the model's own chat template then decides
  where it appears, as for `reasoning_content` on the chat route ("Replayed reasoning (history)" below). For Qwen3,
  Qwen3.5 and Mellum2.1, the turns of the tool loop in progress keep their reasoning and earlier turns drop it, which is
  what their Hugging Face templates render. A template with no history rule ignores it. The text is read from serve's own
  `encrypted_content` first, then from `reasoning_text` content, then from the `summary_text`. An item may carry either
  form or both, and **`encrypted_content` wins when they disagree**, since it is the bytes the model generated. An
  `encrypted_content` from another server is ignored. One with serve's prefix that does not decode is a 400, not a
  silent drop. A reasoning item with no assistant turn after it is dropped.
  **Why render:** the reasoning is in the KV the reply left behind. A client that resends the turn without it (Codex
  before this change) makes the next prompt leave the KV where the reasoning began. The turn then re-prefills from there,
  in full on CUDA windowed-KV models, where a rollback past the window's slack forces a cold prefill. Sent back, the
  next prompt extends the previous prompt plus the generated tokens. `usage.input_tokens_details.cached_tokens` reports
  the prompt tokens a prior turn's KV covered.
- **Carried token ids on /v1/responses and /v1/messages.** Echoed text re-tokenizes to the tokenizer's own split of it, which is not always
  the split the model generated (about one reply in eleven on Codex traffic: a JSON escape, `"]}` in prose, a lone space),
  and the next prompt then leaves the KV inside the reply. So the reasoning item's `encrypted_content` carries the reply's
  generated token ids as well: `goinfer-reasoning-v2:` then base64 of the reasoning text, the ids (varint-packed), the
  identity of the model and tokenizer, the namespace, a key id and an HMAC-SHA256 over everything but the text. The key is
  32 random bytes made at start and never written (`--ids-key-file` names a file to use instead, 32 bytes or more, mode
  0600; not checked on Windows, whose mode bits do not carry it, and serve warns at startup there), to keep the ids valid across restarts or between servers sharing it). A reply with no reasoning gets a
  **carrier-only** reasoning item (empty `content`, the blob alone) when the request asked for
  `include: ["reasoning.encrypted_content"]`, as Codex does; without that, or when the client drops reasoning items, a
  reply's ids do not ride back. Streamed, the reasoning item closes when the answer starts, so a streamed answer's item
  carries the ids up to the end of the reasoning block only; a call is emitted after the turn ends, so the item before it
  carries the whole turn. A streamed reply with no reasoning and no call gets no carrier-only item: its message opens at the
  first token, before the turn's ids are complete, and the carrier only ever comes first, so that turn re-tokenizes from its
  text when echoed.
  When the turn is echoed back, its ids are used **only** if the blob verifies (this server's key id and MAC, this model,
  this namespace) and the ids decode exactly to the turn's text as the template renders it, special tokens on the
  template's special tokens, or differ from it only in formatting the template writes itself: newlines next to the
  reasoning delimiters, and JSON whitespace around the separators of a tool-call block outside its strings (the model
  writing `Now</think>` where the template renders `Now\n</think>`, or `"arguments":{` for `"arguments": {`). Then the
  model's own bytes stand in for the template's over that turn. Anything else tokenizes the turn exactly as a request with
  no blob, and is counted: `v1` (no ids), `parse`, `mac`, `key` (another key: after a restart with the default key),
  `model`, `ns`, `special`, `decode` (the content differs: a client edit), `history` (the template drops this turn's
  reasoning, as Mellum2.1 and the Qwen families do for turns before the last user query), `template` (the difference is
  formatting only, but the ids have no single place in the render). `-log-requests` writes
  `ids=<used>/<carried> ids_fallback=<reasons>`, then `ids_fmt=<n>` when n of the used turns replaced template formatting,
  per request, and `GET /admin/status` the totals since start (`carried_ids`). The prompt ids are then a function of the
  request alone, never of what the KV holds. On `/v1/messages` the same blob rides in the reply's `thinking` block as its
  `signature` (streamed, in the `signature_delta`), and a reply that asked for thinking and had none gets a carrier-only
  `redacted_thinking` block whose `data` is the blob, first, when no other block has opened; a thinking block whose
  signature this server did not mint carries nothing. A client sends `tool_use` input back as JSON it parsed, so arguments
  the model spaced return compacted: the closed list above keeps their ids. Not covered: Chat Completions (no carrier), and
  a reply whose calls the client echoes as separate turns.
- **A MoE expert cache without its pinned host copy** (`-moe-experts-unpinned`, with `-moe-cache-experts`, CUDA). The expert slots upload from
  pageable pages of a packed-experts file written beside the model, unlinked while mapped and never on tmpfs, instead of a pinned copy.
  It saves that copy's host memory, about 12 GiB on Gemma 4 26B, and is slower by design: measured at 0.82x decode at short context and
  0.75x at 4,096 keys (`docs/measurements/mem10-2026-11/ab-registration.md`). Off by default. The load's memory refusal names it only when the
  pinned copy is what does not fit (`docs/bigger-than-memory.md`). An Inkling 2 model loaded from its `.giw` sidecar uploads from the
  sidecar's own mapping instead and writes no file.
- **Prefix snapshots in host memory** (`-kv-host-bytes`). A GPU card with one KV slot loses the previous session's prompt the moment
  the next session starts, and a coding agent's sessions share almost all of their first prompt (the system prompt, the tool
  definitions, the environment). After a **cold first prefill of 2,048 ids or more**, a GPU-resident model copies the prompt's full
  blocks of KV to **pinned host memory**, keyed by the token ids under the same root KV sharing uses (namespace, model, adapter, KV
  precision); a later request whose prompt starts with those ids **restores** the rows into its slot by device copy and prefills only
  the rest. The rows are prefill-class rows copied before any decode step, so the restored prefix is the prefix computed and the reply
  is the cold one. The budget defaults to **a tenth of the machine's RAM, at most 8 GiB** (`-kv-host-bytes` sets it: `0` turns the
  feature off, or a byte count with an optional K, M or G). Memory is held only while a snapshot is, so an idle server holds
  none; the least recently restored snapshot goes first, and a longer prompt of a held prefix replaces the shorter snapshot. A
  snapshot is never written to disk, never crosses a namespace, and `-kv-share off` turns snapshots off too. A windowed model serves
  a restore only within the window's rollback of the snapshot's end, so a prompt whose part after the shared prefix is longer than
  that does not qualify; `/admin/status` counts those (`kv_snapshots.<model>.unqualified`) with the snapshots held, taken, restored,
  evicted and declined by reason. The startup banner states the budget; a restored request's `-log-requests` line ends with
  `snap=<rows>`. CUDA only today (`docs/completed/task-kv7-prefix-snapshot-2026-10.md`).
- **A declined batched prefill is visible.** When the batched prefill declines and another path runs the prompt:
  - stderr says why: a Gemma 4 E-model on Metal once per request, with the prompt's length; otherwise once per distinct
    reason;
  - that request's `-log-requests` line ends with `prefill_fallback=<path> prefill_fallback_reason="<why>"`, where
    `sequential` is the token-by-token loop and `layer-major` is a Gemma 4 E-model's pass on decode's kernels;
  - `--log-token-ids` carries the path and the reason (`prefill_fallback`, `prefill_fallback_reason`).

  On Metal, a model with a head dim the fused attention kernel does not take (over 128) runs the exact kernel, which holds
  4,096 keys. Past that it tiles its scores (head dims up to 512) and the prompt stays on the batched pass. Its banner's
  `prefill path:` line says so.
- **A fast alias for side requests.** A served model `N` also answers to `N-fast`: the same weights, chat template and KV slot,
  with thinking off (the request's own thinking controls are overridden) and nothing else different: its output limit is the
  request's, or the main model's default, with no cap of its own (`-fast-alias=false` turns the alias off). It is for the requests
  an agent sends for its own bookkeeping, a session title, which a reasoning model otherwise spends seconds of GPU time thinking
  through. `GET /v1/models` advertises it in the model's own entry (`fast_model`); the alias is not an entry of its own, so a listing is still one model. A
  model served under the alias's name takes the name. `-log-requests` ends a request that named the alias with ` fast=1`. `connect`
  points Claude Code's small/fast model and opencode's `small_model` at it. A request under the model's own name is unchanged.
  A request through the alias is also read-only for the KV cache, and so is a request under any name that sends the header
  `X-Goinfer-KV-Read-Only: 1` (or `true`), for a client that cannot change the model name: it reuses the prefix the cache
  holds, saves no recurrent checkpoint and no prefix snapshot, and leaves the slot's checkpoint in place when it continues
  the same conversation; on the CPU, a session that holds only such requests is evicted first. The header changes nothing
  else: thinking and the output limit stay the request's.
- **The KV precision a request ran at.** `--kv f32`, `f16` or `i8` is delivered on the path the load resolves to, or the load refuses
  at startup and says why (`docs/kv-precision-matrix.md` has every backend and family; `auto` is the backend's pick). The banner's
  context line prints each cache's precision with the one requested, and `-log-requests` gives every generating request ` kv=<f32|f16|i8|n/a>`,
  the precision of the cache it wrote. `--kv i8` on CUDA (the dense llama, Mistral, Qwen2, Qwen3 and Phi-3 families without a sliding
  window; opt-in, never an `auto` pick) holds about half f16's KV bytes. Its measured cost (nobara, RTX 2070 SUPER, 2026-11-08, against an
  f32 cache): about f16's quality on qwen2.5-7b at 8,000 keys (mean KL 1.080x f32's, f16's own 1.057x), a measurable loss on
  qwen2.5-coder-1.5b at 3,900 keys (27 hard flips against 9, KL 1.688x). Its speed: decode is 0.72x to 0.95x f16's at 128 and 512 keys and
  0.99x at 4,096 and 16,384, and a cold prefill is near f16's (0.99x at 4,096 keys, 1.02x at 16,384 on the 7B: 16.2 s against 16.0 s), on the
  tensor-core tiles. It buys context, about twice f16's positions in the same VRAM. The banner names the cost;
  `docs/kv-precision-matrix.md` has the figures.
- **Constrained requests render thinking-off.** A `response_format` of `json_object`/`json_schema` (or Anthropic's
  `output_config.format`), and a tool call the
  server forces from the first token (a named or lone tool, or `required`), are grammar-constrained from token 1; a prompt
  that ends inside an open `<think>` would contradict the grammar, so those requests are rendered with thinking off.
- **Stop strings are matched against the answer only.** A `stop` (OpenAI) or `stop_sequences` (Anthropic) string is a request
  about what the model says to you, so it is checked against the answer, not the thinking: a stop string that appears in the
  model's reasoning no longer ends the reply there with no answer — the reasoning stays whole and the answer is written. A
  stop string in the answer ends the reply exactly as before, and one split across the thinking/answer boundary is not a
  match. Exceptions, where `content` carries the thinking too: `reasoning_format: "none"` and `deepseek-legacy` return the raw
  text, so a stop string in the thinking still stops the reply there.
- **Replayed reasoning (history).** A client that sends the model's reasoning back — `reasoning_content` or `reasoning` on an
  OpenAI assistant message, `thinking` blocks on an Anthropic one (Claude Code sends them with every turn of a tool loop) —
  has it rendered the way the model's own chat template would: **kept for the turns of the tool loop in progress** (those after
  the last user query) and **dropped for turns before it**. The families differ in the details and follow their own templates:
  Qwen3.5 always writes the `<think>` block for those turns (empty when there is no reasoning), Qwen3 only for the last message
  or a turn that has reasoning, Gemma 4 a thought channel when there is reasoning. A client that left `<think>…</think>` inside
  `content` instead has it extracted the way the Qwen templates do, so an old turn's tags are stripped rather than re-sent as prose.
  An Anthropic user message carrying `tool_result` blocks plus reminder text (Claude Code's shape) does **not** count as a new
  query, or the turn after the first tool result would lose its reasoning. Under `-thinking asis` replayed reasoning is ignored
  (the pre-thinking prompt). Consequence for the KV cache: when a new user query arrives, the previous loop's turns lose their
  reasoning, so the cached prefix is reusable only up to the first such turn — the templates' own design, not serve's.
  Not replicated: the templates also trim every message's content and Gemma 4 has a `preserve_thinking` option.
- **Not split:** a model whose template has no recognised thinking control (everything else, and any template shape not
  read from a real checkpoint) is served exactly as before. `goinfer-chat` and the demo agent apply the same separation (below).
- **`goinfer-chat` and the demo agent.** Both run the same machinery. `goinfer-chat` takes `--thinking template|asis|on|off` (default
  `template`, as serve; `/think <mode>` changes it mid-session) and `--show-thinking` (default true): the reasoning prints dimmed
  before the answer, the answer in cyan, and only the answer enters the conversation history; `--show-thinking=false` prints a
  `(thinking…)` marker instead. The reasoning budget applies (three quarters of `--max`), except under `--schema` / JSON mode (whose
  prompt is rendered thinking-off), `--draft`, and `--spec ngram` on a model that uses it. The demo agent takes the same `-thinking` flag; its DECIDE phase
  (a JSON grammar) is always thinking-off; `stdlib-agent` prints the reasoning dimmed, `agent-web` drops it (its page keeps its own
  "Thinking…" indicator).
- **Jobs and batches** apply the same split; a job's result and a batch line's `content` are the clean answer.
- **Muse Glimmer 1.5.** Its reply is channel messages too: `to=self` is `reasoning_content`, `to=commentary` and `to=user` are
  `content` (several are joined by a blank line), and a message addressed to a tool is a tool call, its ATEM parameters typed
  by the tool's schema. It always reasons; `reasoning_effort` takes `"low"`, `"medium"`, `"high"` or `"xhigh"` (the default,
  as the model's template has it) and any other value is a 400. Its calls have no grammar: under `tool_choice` `"auto"` they
  are parsed from the reply, a named or `"required"` choice is checked after generation, and prose is buffered on a
  tool-capable request. The reasoning budget does not apply to it. Muse Glimmer 1.0 has no native renderer: it runs its own
  template through the Jinja engine, with no reasoning split and no tool calls.
- **gpt-oss (Harmony).** Its reply is not one `<think>` span but channel messages — `analysis`, then `final`, and `commentary`
  when it acts — and the same rule holds: `content` is the answer, `reasoning_content` the `analysis` channel, no `<|channel|>`
  markup in either. `final` and a `commentary` preamble are content (several messages are joined by a blank line); a message
  addressed to a function (`to=functions.…`) is a tool call (below), shown in neither stream.
  gpt-oss always reasons: its prompt has no off form, so `-thinking off` / `enable_thinking: false` cannot stop it and the
  reasoning still arrives in `reasoning_content` (the load log says so). What it does take is an effort:
  **`reasoning_effort: "low" | "medium" | "high"`** (chat completions, and `reasoning.effort` on `/v1/responses`, jobs and batches)
  is written on the template's own `Reasoning:` line — medium when the request says nothing — and a lower effort spends fewer tokens
  before the answer. Two other families take an effort too: Inkling 2 maps low, medium, high and `"xhigh"` to its numeric effort
  level, and Qwen 4 takes `"xhigh"`, `"high"`, `"low"` and `"off"` and answers `"medium"` with a 400, as its reference encoder
  refuses it. On every other model `reasoning_effort` still means just `"none"`, so a client that sends a bare `"high"` to every
  endpoint (dsh does) changes no other prompt; an unrecognised value is ignored, never a 400.
  `goinfer-chat` has `--reasoning-effort` and `/effort`, and a `--batch` line's own `reasoning_effort` overrides the flag. **The reasoning budget applies to it** (`-reasoning-budget`,
  `thinking_token_budget`, on by default): once the analysis has used its share, serve forces `<|end|><|start|>assistant<|channel|>
  final<|message|>` — the whole sequence, not one token, or the model could open another channel and still never answer — so a
  small `max_tokens` returns an answer instead of an empty `content`. For gpt-oss the budget counts the channel headers too (about
  nine tokens), because the answer starts only after them. It is off where speculative decoding is in use and under JSON grammars, as for the
  others. `-reasoning-format none` restores the raw text, markers included. A conversation's earlier
  assistant turns are replayed on the `final` channel, as the model's own template does, with their reasoning dropped.
- **gpt-oss tool calls** work on `/v1/chat/completions`, `/v1/responses` and `/v1/messages` with the same request and response shapes as
  every other family. Tools are declared in the developer message the way the model's own template writes them — a TypeScript-like
  `namespace functions { … }` — and a call and its result replay as the template renders them; both are pinned byte for byte against
  HuggingFace's rendering of the template from the GGUF, quirks included. Limits, stated plainly:
  - **A forced call skips the reasoning.** A named `tool_choice` or `required` holds the reply to the call message from its first
    token, so there is no analysis before it. Under `auto` the model reasons first, and the call is constrained from
    `to=functions.` in its header (the name to an offered tool, the body to its schema).
  - **Prose is buffered, not streamed** on a tool-capable request; the reasoning still streams as `reasoning_content`.
  - Only `functions.NAME` recipients are calls: gpt-oss's built-in `browser` and `python` are never declared and are ignored if the
    model reaches for them. The model stops at the first call, so parallel calls in one turn do not occur; a history that carries
    several is replayed as several call messages.
  - The reasoning budget can end the analysis before the model has chosen to call a tool; with a tool-using agent, give it room
    (`-reasoning-budget unlimited`, or a larger `max_tokens`).
  - **Run live with a real Claude Code** (2026-10-01, `docs/measurements/claude-code-gptoss-2026-10-01/`): a `Read` tool loop completed through `/v1/messages` — thinking, tool call,
    result, answer. One finding: the model's first call named the tool `read`, not `Read`; Claude Code's own error ("tool names are case-sensitive: call Read instead") was enough for it to retry. A
    harness that does not say so would stop there. One run, one tool; not a measurement.

**Batch files — over HTTP, or locally with `goinfer-chat --batch` and no server.** One JSONL file, two ways to run it. Each
input line is `{"custom_id": "a1", "method": "POST", "url": "/v1/chat/completions", "body": {chat request}}`; `custom_id` is
required and must be unique (a duplicate is refused, naming both positions). Over HTTP it is `POST /v1/files` then `POST /v1/batches` (OpenAI) — or inline requests to
`POST /v1/messages/batches` (Anthropic). Locally:

```sh
goinfer-chat --model ~/models/qwen2.5-7b-instruct-q4_k_m.gguf --batch in.jsonl -o out.jsonl
```

Uploaded files and batch results are held in memory. The server keeps at most 256 of them and `--max-file-store-bytes` of their contents (1 GiB), dropping the oldest
first and always keeping the newest upload, or the newest batch's output and error files together, so download a batch's results before uploading much more. A dropped file's id answers 404.

The output is the real API's: `out.jsonl` holds a line per request that produced a response, `{"custom_id", "response":
{"status_code", "body"}, "error": null}`, and the lines that failed — `{"custom_id", "response": null, "error": {"code",
"message"}}` — go to `out.errors.jsonl` beside it (over HTTP, the batch's output and error files). The format is one piece of
code (`internal/batchio`) used by both, and `TestBatch_cliAndServeAgree` runs a file through both on the same model and checks
the replies are identical, line for line.

- **Resumable.** Each finished line is appended to `-o` and fsynced before the next starts. Rerun the same command after a
  crash, a Ctrl-C or a power cut and lines whose `custom_id` is already in the output are skipped; a final line the process died
  in the middle of is cut off and run again. A line that failed is not done, so a rerun retries it (`out.errors.jsonl` is
  rewritten each run and holds only that run's failures). A run with nothing left to do exits without loading the model.
- **A line that states no sampling settings gets the API's defaults** (the model's recommended sampling where it carries
  one, else temperature 1 with no top-k/top-p; 512 tokens, a random seed, no system prompt; "Sampling defaults" above), not
  `goinfer-chat`'s interactive ones — unless you pass the flag (`--temp 0`, `--seed`, `--max`, `--system`…), which is an
  instruction about this run. Put `temperature` and `seed` in the line for a reproducible file.
- **Scope is text chat,** as over HTTP. Supported per line: `messages` (string or text-part content, `system`/`developer`,
  replayed `reasoning_content`), `temperature`, `top_p`, `top_k`, `max_tokens` / `max_completion_tokens`, `seed`,
  `frequency_penalty`, `presence_penalty`, `stop`, `response_format` (`json_object`, `json_schema`), and the thinking controls
  (`chat_template_kwargs.enable_thinking`, `reasoning_effort: "none"`, `thinking_token_budget`, `reasoning_format`
  `deepseek`|`none`). A line asking for what the runner cannot do — tools, tool messages, images, `logprobs`, `n` above 1,
  `goinfer_confidence` — is refused with an error line naming it, never answered without it.
- **Progress** goes to stderr, one line per finished line (`[137/20000] id ok  212 tok  18.3 tok/s  elapsed 4m12s  eta ~38m`;
  the estimate appears after ten lines and is a mean — lines differ in cost) and a `… still running` line each minute inside a
  slow one. The exit status is 0 when every line produced a response, 1 when some failed, 130 when interrupted.

**Speech to text.** Point `--model` at an OpenAI Whisper checkpoint in Hugging Face's layout (`config.json` with `model_type: whisper`, `tokenizer.json`, `generation_config.json`, the safetensors: `openai/whisper-small` and its siblings; the 128-mel
large ones load the same way) and the server answers OpenAI's `POST /v1/audio/transcriptions` and `POST /v1/audio/translations`. It is a pure-Go Whisper in float32, held on the CPU to transformers' own generation token for
token (docs/completed/task-multimodal-support-2026-10.md, G-S14f to G-S14i). Checked against transformers on 73 LibriSpeech clips, texts byte-equal on all 73: `whisper-small`,
`whisper-large-v3-turbo`, `whisper-large-v3` and `distil-large-v3` on the CPU, and turbo with both halves on CUDA (docs/measurements/is-b3-whisper-2026-12/RESULTS.md); turbo with both halves on Metal gives the CPU's tokens on ten of those clips and one long one (docs/measurements/is-d2-metal-audio-2026-12/README.md); other checkpoints load but are not checked.
When a request names no `language`, the checkpoint's `generation_config.json` `language` is used if it sets one (distil-large-v3 sets English), as transformers does, and the language is detected otherwise. A Whisper model is served beside decoders, listed in `GET /v1/models` with `"capabilities": ["audio.transcriptions", "audio.translations"]` (an English-only checkpoint, which has no translate task, lists only the first), and has no chat route.
Under `--backend cuda` the encoder and the decoder both run on the GPU, also in float32, except that weights float16 holds exactly are kept and computed in float16: on a card of compute 8.0 or newer whatever type the file stores, and on a compute 7.5 card when the file stores float16 (large-v3-turbo's and large-v3's do; small's does not); each falls back to the CPU on its own if the card has no room, and the load line says where each one is. `--vision-device cpu` keeps both on the CPU.

```bash
go run ./cmd/serve --model ~/models/whisper-small
curl http://127.0.0.1:8080/v1/audio/transcriptions -F file=@clip.wav -F response_format=verbose_json
```

`file` is a 16-bit PCM WAV, an MP3 or a FLAC (16- or 24-bit) at any sample rate and channel count, at most 600 s; the length is read from the headers before anything is decoded. M4A/AAC, Ogg (Opus, Vorbis) and WebM are a 400 that names the format and gives an `ffmpeg` line to convert it; other bytes are a 400. Longer than 30 s is transcribed window by window, each window from the end of the last
segment, as Whisper does. Fields: `model` (optional when one speech model is served), `language` (a code such as `en` or the English name; absent means detected), `response_format` (`json`, `text`, `srt`, `vtt`, `verbose_json`),
`temperature`. With `temperature` absent or 0 the request runs OpenAI's decode policy: the temperature ladder 0 to 1.0, a window falling back when its compression ratio is over 2.4 or its average log-probability under -1.0, a silent
window skipped, each window conditioned on the earlier text. Whisper also writes text for silence that those thresholds let through, so the server skips a window whose audio holds no sound (no 90 ms that is over -60 dBFS and over the lower of two levels: 35 dB under the
clip's loud parts, and 10 dB over the window's own background) and keeps no text timed after the clip's end. A window with nothing within 20 dB of the clip's loud parts is decoded without the earlier text, which Whisper otherwise repeats there; one with
nothing within 35 dB is also skipped when it holds under half a second of sound, and dropped when its text has under one token a second of sound; a `temperature` above 0 is one attempt at that temperature. `verbose_json` carries each segment's `seek`, `start`, `end`, `text`, `tokens`, `temperature`,
`avg_logprob`, `compression_ratio` and `no_speech_prob`. `prompt` is text the clip follows, its last 223 tokens at most for a released checkpoint: Whisper keeps its spellings and names. `timestamp_granularities[]=word` (with `verbose_json` only, as OpenAI's) adds `words`, each `{word, start, end}`, timed from the checkpoint's alignment heads as transformers' `return_token_timestamps` does, at one extra decoder pass on the CPU a 30 s window; `word` alone leaves `segments` out, `word` and `segment` return both, and a checkpoint with no `alignment_heads` refuses it. `chunking_strategy` (OpenAI's field; off when absent) runs Silero VAD v5, in pure Go with its weights embedded, and transcribes only the speech it finds, every time mapped back to the clip's: `auto` takes threshold 0.5, 300 ms padding, 100 ms of silence to end speech, and keeps up to 1 s of the silence between two stretches (the settings `docs/measurements/is-c1-vad-final-2026-12/RESULTS.md` checked), and `{"type": "server_vad", "threshold", "prefix_padding_ms", "silence_duration_ms"}` sets them, each absent field at OpenAI's default (0.5, 300 ms, 200 ms); the padding is kept on both sides of each stretch of speech, and `server_vad` keeps no other silence between them. With no `language` it is detected once, from the clip before it is cut, as without `chunking_strategy`; that costs one more encoder pass. Where 2 s or more of the clip is cut between two stretches, the second starts a new Whisper window, so speech after a long pause is not lost with the rest of the window before it; that can cost one more window a pause. Where Whisper's text stops with more than 3 s of that speech left in its window, the next window goes on from there. A window with more than 1 s of that speech is never dropped as silent by Whisper's no-speech rule, so speech that is hard to make out comes back as Whisper's best guess. It removes the text Whisper invents over long noise that the energy guard counts as sound (`docs/measurements/is-c1-silero-vad-2026-12/RESULTS.md`). Sampling above temperature 0 draws from a seeded stream of this server's, not transformers';
greedy decoding is what the checks compare. The request body is capped by `--max-body-bytes`, else 256 MiB. One transcription runs at a time per model unless `--speech-concurrent N` says more (CPU only: a Whisper on a GPU runs one); four more requests wait, and past that a request gets a 429.

`stream=true` answers with OpenAI's server-sent events (https://developers.openai.com/api/reference/resources/audio/subresources/transcriptions/methods/create): one `data: {"type":"transcript.text.delta","delta":"..."}` as each window's
segments are decoded, then `data: {"type":"transcript.text.done","text":"..."}`, whose text is the deltas joined and the non-stream response's. There is no `event:` line and no `[DONE]`; the optional `logprobs`, `usage` and `languages` are
not sent. It takes `response_format` `json` or `text` (other formats are a 400). A client that disconnects stops the decode at its next token. An error after the first event is a `data: {"error": ...}` frame.

`POST /v1/audio/translations` is OpenAI's translation route: English text from speech in any language the checkpoint knows, by Whisper's own translate task. It takes the transcription route's form and decode policy, and answers in
the same five formats (`verbose_json` says `"task": "translate"`, and its `language` is the language detected in the clip), with the fields OpenAI documents for it: `file`, `model`, `prompt` (English text, as OpenAI asks), `response_format`
and `temperature`, and with `chunking_strategy`, which OpenAI does not document there. `language`, `stream` and `timestamp_granularities[]` are refused by name; so is an English-only checkpoint (`whisper-small.en` and the like), which has no translate task. It shares the transcription route's queue
and `--speech-concurrent` bound. On whisper-small, a French clip's greedy translation is transformers' `generate(task="translate")` token for token (`TestWhisperSmall_translate`).

**Embeddings.** Point `--embed-model` at a [CodeRankEmbed](https://huggingface.co/nomic-ai/CodeRankEmbed)
HF snapshot to serve `/v1/embeddings` (`--embed-quant f32|q8`). `--model` and
`--embed-model` are each optional and can run together — generation and
embeddings from one process, or either alone:

```bash
go run ./cmd/serve --embed-model ~/models/coderankembed         # /v1/embeddings only
go run ./cmd/serve --embed-model hf:nomic-ai/CodeRankEmbed:safetensors   # fetched once, then from the cache
```

`hf:<owner>/<repo>:safetensors` fetches an encoder checkpoint as one verified set, its sentence-transformers pooling
config included, and refuses any `model_type` but the NomicBert this encoder loads before downloading the weights. A
decoder used as an embedder (qwen3-embedding, embeddinggemma) is a GGUF, `hf:<owner>/<repo>:<quant>`.

`input` (string or array), `encoding_format: float|base64`, and `dimensions`
(truncate + renormalize) follow the OpenAI shape; vectors are L2-normalized. For
this encoder's asymmetric query/document encoding, an optional `input_type:
"query"|"document"` (default `document`, the Cohere/Voyage convention) selects the
query instruction prefix.

**EmbeddingGemma 2** (`google/embeddinggemma-2`, text only) loads the same way, from its HF directory or
`hf:google/embeddinggemma-2:safetensors`: `--embed-model ~/models/embeddinggemma-2`. It runs in float32, on the GPU
when `--backend` is (or resolves to) `metal` on a Mac and otherwise on the CPU, and the startup line says which
(`--embed-quant` other than `f32` is refused), with a 768-wide vector that `dimensions` truncates to 512 and nothing
else (any other width is a 400 naming 768 and 512). The model card also lists 256 and 128; measured here, they lost
too much retrieval to offer (recall@10 0.89x and 0.68x of the full width on this repo's docs). Its quality depends on a task prompt, and the OpenAI shape has nowhere
for one, so it takes a non-standard field:

- `task` names one of the model's own 20 prompts (`query`, `document`, `STS`, `Classification`, `Clustering`,
  `CodeRetrieval`, …; an unknown name is a 400 listing them), or `"none"`;
- without `task`, `input_type` selects the model's `query` or `document` prompt;
- with neither, **no prompt is applied**, which is what sentence-transformers does by default, so an unmodified OpenAI
  client gets the reference model's own output.

A text input may be up to 8,192 tokens, the prompt and `<bos>`/`<eos>` included, or fewer with `--embed-max-tokens`.
A longer input is a 400, since a silently cut input embeds a different text
than the one sent, unless the request sends `"truncate": true` (TEI's and Ollama's field): then it is cut to the limit,
the prompt and the text's first tokens kept, and `usage` counts the tokens embedded; a limit too low to keep any of the
text after the task prompt is still a 400. In a request mixing text and images, `truncate` cuts the text inputs; an
image's caption is not cut. The per-input byte cap (1 MiB) still applies before any cut. The other encoders cut at their
own max length and ignore `truncate`.

**Images.** EmbeddingGemma 2 also embeds images into the same space as text, so text can find images and the other
way round. An `input` element may be an image, in either of two shapes, mixed freely with plain strings in one
request (one vector per element, in order):

```json
{"input": [
  "a plain text input",
  {"image": "data:image/png;base64,iVBOR...", "text": "optional text after the image"},
  [{"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBOR..."}}, {"type": "text", "text": "optional"}]
]}
```

The object form also takes bare base64 for `image`. A lone `{"type": "image_url", ...}` part is a one-part input.
Images are inline only, a base64 `data:` URI (never a URL the server fetches), at most one per input with any text
after it (text before the image is a 400 for now), at most 16 per request and 16 MiB each, decoded. `task` and
`input_type` choose the prompt as for text, and `usage` counts the image's soft tokens (256 to 280). The vision tower
loads on the first image request, so a text-only server never pays for it. It runs on Metal with the encoder when
the encoder is on Metal (startup says where, and so does a line when the first image loads it), on the CPU otherwise. The image is resized as the reference's processor does it (torchvision's antialiased
bicubic, reproduced bit for bit), and an image embedding then matches sentence-transformers' to cosine 1.000000000 on
the gate's 12 cases (`docs/completed/task-embeddinggemma2.md`, Phase V). `--embed-image-resize bilinear` selects aikit's
bilinear resize instead (0.9992 to 0.9999 from the reference); `bicubic` is the default.

**Audio.** EmbeddingGemma 2 embeds audio into the same space too. An `input` element may be `{"audio": "<data:
URI or bare base64 of a WAV, MP3 or FLAC>", "text": "optional text after it"}`, or the OpenAI part
`{"type": "input_audio", "input_audio": {"data": "<base64>", "format": "wav"}}` (`format` `wav`, `mp3` or `flac`; the bytes decide) (alone, or before a text part):

```json
{"input": [{"audio": "data:audio/wav;base64,UklGR..."}, "a dog barking"]}
```

The clip is a 16-bit PCM WAV, an MP3 or a FLAC, at most 30 s; it is averaged to mono and resampled to 16 kHz. Anything else is a 400; nothing is cut.
One image or one audio clip per input, at most 16 clips per request. `usage` counts the clip's soft tokens, 25 a
second. The audio tower loads on the first audio request, and runs on Metal with the encoder when the encoder is on Metal, on the CPU otherwise. On the gate's nine cases the embeddings
match sentence-transformers' to cosine 1.000000000 (`docs/completed/task-embeddinggemma2.md`, Phase A).

Every response says which prompt it applied, in a `goinfer_task: {"name", "prompt"}` field and an
`X-Goinfer-Embedding-Task` header. Index and query with the prompts the model intends: an index built under one prompt
and queried under another retrieves worse without any error, and the echo is there so that can be seen. Its checks
against sentence-transformers are in `docs/completed/task-embeddinggemma2.md`.

**Startup self-tests, and `check --hardware`.** goinfer is built and measured on two machines, and a wrong kernel on hardware nobody here owns does not crash: it returns slightly wrong numbers (an AVX-512 VNNI
accumulator bug did exactly that in September, and surfaced only because one CI runner happened to have the CPU). So the first model load of a process runs aikit's `linalg.SelfCheck`: the dispatched CPU kernels
(`dotI8`, `dotW4A8`, the activation quantizer, and the activation-sum centering of the W4A8 fold) against their portable references on a small fixed input, held to **the agreement aikit's own tests assert for each**
(exact, or a relative 1e-5), in about a millisecond (1.2-1.3 ms on a Ryzen 7 3700X). On a mismatch the highest active ISA tier (AVX-512 VNNI, then AVX2; DotProd on arm64) is stepped down and the kernels are checked
again, so a bad tier degrades to the next one instead of producing wrong numbers, and one `WARN: self-test:` line on stderr names the kernel, the observed and allowed figures and the tier stepped off. Each result is in
`GET /health` under `selftest` (always an array: `backend`, `status` of `pass`, `repaired`, `declined` or `skipped`, `elapsed_ms`, and `mismatches` and `stepped_down` when there are any). `-no-selftest` skips it (on `goinfer-chat`
too) for a machine it misjudges; `check --hardware` says what it found.

A GPU backend gets the same treatment at model level: once per process and quant, right after the first resident is built (so the device context is already held), five tiny committed checkpoints (a dense Llama,
Gemma 3's GELU-tanh and QK-norm, two Qwen3.5 hybrids with DeltaNet layers, one a MoE, one reaching past 256 keys, and a dense head-dim-64 Llama over a 512-position prompt) run through the resident path and through the CPU path in the same binary. Every position's logits
must agree with the CPU's to cosine 0.995 and relative L2 0.10 (the bars the resident-versus-CPU parity gates already hold), and a batched prefill is held to the same. **On a mismatch or non-finite logits that model's
resident is dropped and it continues on the CPU path**, with the reason on its decode path and one `WARN: self-test:` line; nothing crashes. A checkpoint that cannot go resident on that backend at that quant (Phi-3 on CUDA, a
MoE at int8 on CUDA) is named in the result and counts as unchecked, never as passed. **Cost: about 0.9 s once per process and quant** on an RTX 2070 SUPER (0.6 s of it the 264-position Qwen3.5 fixture), and about 1.8 s
when `check --hardware` runs it cold, because the device context is then created for it; the first figure is far over the 5 ms the plan hoped for, and `-no-selftest` skips it. On that card the margins are cosine 0.9994
and relative L2 0.035 (int4), and 0.9999 and 0.017 (int8int8): the report prints the observed worst figures beside the bars. **CUDA, WebGPU and Metal are covered.** The fifth checkpoint's prompt is 512 positions, CUDA's fast prefill floor, so its batched prefill takes the kernels a
prompt that long takes (the fused attention, and the tensor-core GEMMs `gemm_w4a8_mma` and, on compute capability 8.0 and newer, `gemm_w4a8_tc80`); a test holds
the longest probe at that floor. The cost and margin figures in this paragraph were measured with the first four checkpoints; on the CPU side the fifth adds about
0.1 s to about 0.2 s (an Intel MacBook Pro running Linux). `gemm_w4a8_tc80` has never run on a machine of this project's (`docs/hardware-matrix.md`). On Metal the same four checkpoints take about 0.5 s at int4 and 0.2 s at int8int8 once per process and quant (about 1.4 s cold in `check --hardware`), with margins on an
M1 Pro of cosine 0.99937 and relative L2 0.0358 (int4, all four checkpoints) and 0.99971 and 0.0243 (int8int8). At int8int8 Metal re-quantizes the two Qwen3.5 hybrids to int4 (it has no native int8 path
for DeltaNet), so those two are named as re-quantized and not compared: judging an int4 resident against the CPU at int8int8 would decline a healthy Mac. int4mix is not probed (it is GGUF-only and the
checkpoints are not). **Those bars were measured on that one Mac**; other Apple GPUs (M2, M3, M4) are held to them unmeasured, with the same risk of a false decline as below. On WebGPU the same four checkpoints take 1.2-1.4 s once per process and quant,
with margins on an RTX 2070 SUPER over Vulkan of cosine 0.99988 and relative L2 0.0155 (int4), and 0.99929 and 0.0378 (int8int8), all four checkpoints going resident at both quants. **Those bars were measured
on that one adapter.** A Metal-backed adapter was measured too, on the same M1 Pro through wgpu's Metal backend, with the same figures to the digits shown, all four checkpoints at both quants. AMD, Intel and DirectX 12 adapters are held to them unmeasured, so a healthy one near the bar could be declined to the CPU path (the WARN line and `/health` say so, and
`-no-selftest` skips it). A **software adapter** (lavapipe, llvmpipe, SwiftShader) is not probed at all and is reported as skipped with that reason, since its limits and math are not a GPU's. `check --hardware`
also prints the WebGPU adapter's name, vendor, graphics API, adapter type, limits and whether the integer dot-product builtin compiles; WebGPU does not expose VRAM or the driver version, and the report says so.

**A q4k load is probed with its own fixture**, a tiny synthetic Q4_K llama GGUF built into the binary (about 0.65 MB),
against the same bars; a disagreement drops that model's resident like any other quant's. Where any probe compares
nothing (no fixture can go resident on that backend at that quant), one `WARN: self-test:` line at load says the
kernels are unverified.

`goinfer-serve check --hardware` and `goinfer-chat check --hardware` print the block a hardware bug report needs and exit, with no server involved: the build, OS and kernel, the CPU model and thread count, which CPU kernel tiers the
CPU supports against which are in use (and any a build tag forced off), host memory, the backends linked into the binary with each one's device facts (the CUDA build prints the device name, compute capability and whether
its PTX is native or JIT-compiled forward for this card, the multiprocessor count, memory and the driver's CUDA version; the Metal build prints the GPU's name, unified memory, threadgroup memory and the macOS version and build, and says it cannot report the GPU family), and the self-test results. `--fit MODEL` adds the fit decisions for a model. **Nothing is sent
anywhere**: it is printed for you to paste (the bug-report form asks for it), and it carries no hostname, user name, home directory or network address.

### Use goinfer with DeepSeek Harness (dsh)

A fully local agent stack: dsh's harness, goinfer's single binary, no cloud. **Verified end to end
on 2026-08-26** — dsh drove a multi-turn, tool-using task (`glob` → `read` → answer) against a
CUDA-resident goinfer across a network, completing in 277 s with no retries. Every step below comes
from that run; see `docs/measurements/dsh-tier0-run-2026-08-25.md` for what it cost to learn.

**1. Install dsh.** The documented `npx @deepseek-ai/dsh` **hangs** — its ~30 first-party packages
are all prerelease-pinned with 1000+ peer edges, which npm's resolver cannot get through (observed:
6 m of CPU, no output, SIGTERM ignored). Install with peer resolution off, then add the peers it
skips:

```bash
npm install @deepseek-ai/dsh@0.1.1-rc.2 --legacy-peer-deps
# --legacy-peer-deps skips peers, and cordis plugins ARE peers, so the first run
# dies with ERR_MODULE_NOT_FOUND. Add them explicitly (19 at rc.2 — the error names
# one at a time; installing them together is one command):
npm install --legacy-peer-deps @deepseek-ai/cordis-plugin-group @deepseek-ai/dsh-fs \
  @deepseek-ai/dsh-shell @deepseek-ai/dsh-sandbox @deepseek-ai/dsh-workflow ...
```

**2. Start goinfer.** A model that can hold an agent loop is the requirement — not just a context
window. It must emit a tool call *and then answer from the result*; a model that re-calls the same
tool forever looks like a server bug and is not one. A 1.5B failed this; **Qwen2.5-7B-Instruct
passes**. Prefill dominates an agent turn (the harness sends a ~4 KB system prompt plus ~25 tool
schemas, ~8k tokens), so a GPU backend is strongly preferred: measured **270 tok/s prefill on an
RTX 2070 SUPER** vs ~30 tok/s on an M1 Pro CPU. This trades the session-based prompt-prefix KV
caching above for a different mechanism, not a loss of prefix reuse itself: GPU-resident models
(`-backend cuda`/`metal`/`webgpu`) take a STATELESS decode path with no session, but still get
resident prefix reuse (above) against their own resident KV — so a typical agent turn still
reprefills only the divergent suffix (the new tool result and reply), not the whole ~8k-token
history, as long as the fixed system prompt and tool schemas stay a genuine prefix of the next
turn. That is still the right trade here (measured 13 tok/s stateless
CPU/staged fallback vs ~460 resident on a 0.5B, RTX 2070 SUPER — the loss from going stateless is
far smaller than the loss from leaving the GPU's resident decode path); the doc's usual advice to
expect reuse across turns still applies once `-backend cuda` is in play, just via resident prefix
reuse rather than the session cache.

```bash
# Loopback:
goinfer-serve -model coder=~/models/qwen2.5-7b-instruct-q4_k_m.gguf -quant int4 -backend cuda -ctx 16384

# Across a network: non-loopback REQUIRES an API key (serve refuses to start otherwise).
GOINFER_API_KEY=<secret> goinfer-serve -model coder=... -backend cuda -addr 0.0.0.0:8080 -ctx 16384
```

**3. Point dsh at it** — `$DSH_HOME/settings.yaml`. Three details each cost a debugging cycle:
the section is namespaced **`llm-pi-ai:`** (a top-level `providers:` block loads fine and then fails
at request time with `NO_ADAPTER`); `providers` is a **dict keyed by route**, not a list; and
**`apiKeyEnv` is required** for a hand-declared route even on loopback, despite the docs — omit it
and you get `PI_AI_ERROR: No API key`. On loopback the value is unused, so any non-empty string
does; off loopback it must match goinfer's `-api-key`.

```yaml
llm-pi-ai:
  providers:
    goinfer:
      apiKeyEnv: GOINFER_API_KEY
      api: openai-completions
      baseURL: http://127.0.0.1:8080/v1     # or http://<host>:8080/v1
      defaultContextWindow: 32768
      defaultMaxTokens: 2048
      models:
        - id: coder
          contextWindow: 32768
          maxTokens: 2048
```

**4. Select the model.** dsh defaults to `deepseek-official`; that is plugin config, not settings,
so it needs a `--patch` overlay:

```yaml
# goinfer-patch.yml
- id: agent-default-model
  name: '@deepseek-ai/dsh-agent-default-model'
  config: {provider: goinfer, model: coder}
```

```bash
GOINFER_API_KEY=<secret> dsh --profile web --patch ./goinfer-patch.yml      # browser UI
GOINFER_API_KEY=<secret> dsh --profile headless --patch ./goinfer-patch.yml "your task"
```

**No compatibility flags are needed.** dsh sends a reasoning model's system prompt as
`role: "developer"`, the output cap as `max_completion_tokens`, and a bare `reasoning_effort` to any
endpoint it does not recognize — which is every goinfer deployment. goinfer accepts all three, so
leave `compat.supportsDeveloperRole` at its default. (Before v0.15.0, `developer` was silently
demoted to a *user* turn, delivering the agent scaffold as the user's first message; if you are on
an older build, set that flag to `false`.)

**What to expect.** Agent turns are prefill-heavy and mostly silent while the model decides on a
tool call — goinfer streams SSE keep-alives during that window so harness idle timeouts do not fire,
and abandons the work if the client disconnects. On families whose tool syntax allows it (ChatML/Qwen,
Mellum, Gemma 4), any prose the model writes before the call streams as it is generated, on all three
routes — `/v1/messages` (a text block, then the `tool_use` blocks), `/v1/chat/completions` and
`/v1/responses` — rather than arriving in one piece at the end. Deep context slows decode (see the benchmarks
below). If a turn hangs and no keep-alives arrive, you are on a pre-v0.15.0 build.

# goinfer

[![Go Reference](https://pkg.go.dev/badge/github.com/townsendmerino/goinfer.svg)](https://pkg.go.dev/github.com/townsendmerino/goinfer)
[![codecov](https://codecov.io/gh/townsendmerino/goinfer/graph/badge.svg)](https://codecov.io/gh/townsendmerino/goinfer)

**Run an open-weight LLM inside your Go program.** Pure Go, no cgo: `go get` it, import it,
cross-compile it like anything else. No Python, no llama.cpp, no C toolchain, no daemon.

- **Output your types guarantee** — constrain generation to a Go struct or a JSON Schema; an
  invalid token is unreachable, not retried.
- **One static binary** — and, if you want, the model baked into it.
- **73 model families** — 69 compared with a reference on released weights, 1 (Kimi K2) running DeepSeek-V3's code, and 3 (Muse Glimmer, Nanbeige, SenseNova Loop) compared on tiny random checkpoints only; each is behind a [logit-parity gate](docs/what-parity-gated-means.md) against a reference forward.
- **CPU, CUDA and Metal**, cgo-free; **WebGPU** as an opt-in cgo build.
- **Runs offline** — no telemetry, no update check, no account. The one thing that reaches the network is fetching a
  model when you ask for one, from HuggingFace: `pull`, an `hf:` or `demo:` model reference, or the web UI's search and
  download. A model already on disk, or baked into the binary, needs no network at all.

Also ships as a ready-made server (`goinfer-serve`: OpenAI and Anthropic APIs, web UI) and a
single-shot chat binary (`goinfer-chat`).

**[goinfer.dev](https://goinfer.dev)** — [models](https://goinfer.dev/models/) ·
[download](https://goinfer.dev/download/) · [docs](https://goinfer.dev/docs/) ·
[an inference primer for Go engineers](https://goinfer.dev/book/)

[![goinfer chat — an entire LLM in one file](docs/assets/demo.gif)](docs/assets/demo.gif)

*A 1.5B model and its runtime in one file: runs offline on Apple Silicon Metal (`darwin-arm64`,
Apple M1 Pro). CPU decode figures on Apple Silicon and x86 are in
[`docs/measurements/demo-chat-macbook-2026-08-22.md`](docs/measurements/demo-chat-macbook-2026-08-22.md).*

## A Go struct the model cannot violate

Derive a JSON Schema from a struct, constrain generation to it, and `json.Unmarshal` the result.
The constraint is a logit mask over an incremental byte-level grammar: at every step, tokens that
would break the schema are set to −∞.

```go
package main

import (
	"context"
	"fmt"
	"log"

	"github.com/townsendmerino/goinfer/infer"
)

type Person struct {
	Name  string   `json:"name"`
	Age   int      `json:"age"`
	Langs []string `json:"langs"`
	Email string   `json:"email,omitempty"` // omitempty (or a pointer) makes a field optional
}

func main() {
	ctx := context.Background()
	m, err := infer.Open(ctx, "hf:Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF:q4_k_m")
	if err != nil {
		log.Fatal(err)
	}
	defer m.Close()

	p, err := infer.GenerateStruct[Person](ctx, m, "",
		infer.User("Extract name, age and langs: Ann Lee, 34, writes Go and Rust."),
		infer.Options{MaxTokens: 128})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("%+v\n", p) // shape guaranteed; whether the values are right is still the model's
}
```

Underneath, `constrain.GrammarFromStruct` and `constrain.JSONSchema(bytes)` compile to a `constrain.NewMasker` you can
attach directly to `decoder.SamplingParams` ([apps/examples/structured](apps/examples/structured/main.go)), and from
the command line: `goinfer-chat --model … --schema person.schema.json`.

Supported subset: objects (required and optional, `additionalProperties:false`, up to 256 properties),
arrays (`items`/`minItems`/`maxItems`), `string` (`minLength`/`maxLength`, RE2 `pattern`, and `format` for `date`,
`time`, `date-time`, `uuid`, `ipv4` and `email`), `number` and `integer` (`minimum`/`maximum`/`exclusiveMinimum`/`exclusiveMaximum`;
`GrammarFromStruct` bounds `int8`..`int32` and `uint8`..`uint32` automatically), `boolean`/`null`, `enum`/`const` (up to
1,024 values), `allOf`, `not` (over a type or literals), `$defs`/`definitions` with a local `$ref` (recursive ones
included), nullable values and unions (`type` lists, `anyOf`, `oneOf`, objects with or without a discriminator), and
nesting to 64 levels. Those cover the shapes Pydantic gives a nested model, an optional field, a recursive model and a
discriminated union. A keyword outside the subset is a compile error; [docs/server.md](docs/server.md) lists
what is still refused, under "What a `json_schema` may contain". A property-based test asserts
that every constrained generation validates against its schema.

**Tool calls get the same treatment.** On the Qwen families (Qwen2 through Qwen4),
Nemotron-3-Nano, Mellum2 and Granite 4.2, and through grammar-held renderers for Llama 3.x, Llama 4,
Gemma 4, `gpt-oss` (Harmony), DeepSeek-V3, Ministral 3 and Phi-4-mini, a tool call cannot
be malformed or name a tool you did not send, with any number of tools, and a turn that answers in prose
runs as fast as it would unconstrained ([docs/tool-call-coverage.md](docs/tool-call-coverage.md)). GLM-4.5,
Muse Glimmer 1.5, Flint and Inkling 2 have native tool parsers without a call grammar (parsed-only; a forced
call is checked after generation), and checkpoints without a native Go renderer fall back to a built-in
pure-Go Jinja template engine (`--chat-template`).

**How sure was it?** `.CaptureConfidence(...)` on the masker reports, for each enum, boolean and
integer field, the model's probability over what the schema allowed at the deciding position
(server: `"goinfer_confidence": true` beside a `json_schema` `response_format`). Useful for
routing ("ask a person below 0.7"). It is not the probability that the value is right, and it is
not calibrated — see [docs/server.md](docs/server.md) and
[apps/examples/confidence](apps/examples/confidence/main.go).

**A scanned invoice in, a Go struct out.** GLM-OCR (a 0.9B document model) reads the image; the struct is both the
prompt (`constrain.TemplateFromStruct`, the JSON template the model is trained to fill) and the guarantee
(`constrain.GrammarFromStruct`). One line: `goinfer-chat --model ~/models/glm-ocr --image invoice.png --schema
invoice.schema.json`; in Go: [apps/examples/invoice](apps/examples/invoice/main.go); over HTTP, an `image_url` part plus
`response_format` `json_schema` ([docs/server.md](docs/server.md)). Field accuracy on rendered test invoices, not real scans:
[docs/measurements/glm-ocr-o5-2026-10/](docs/measurements/glm-ocr-o5-2026-10/).

## Layout

Where things live (library packages, GPU backend modules, binaries, satellites, scripts): [`docs/layout.md`](docs/layout.md).

## Use it as a library

```bash
# <!-- smoke --> from inside your own module (`go mod init …` first)
go get github.com/townsendmerino/goinfer/infer@latest
```

Name a package you import, as above. The root package (`github.com/townsendmerino/goinfer`) carries
package documentation only with no imports of its own, so naming `infer` fetches the module and its
transitive `go.sum` entries in one command — covering `decoder`, `tokenizer`, `chat`, `constrain` and
`server` as well. Until a file of yours imports one of them, `go.mod` marks goinfer `// indirect`;
`go mod tidy` after the first import clears that (ordinary Go behaviour, not a goinfer quirk).

The short path is package `infer` ([`apps/examples/chat/main.go`](apps/examples/chat/main.go), 58 lines):
`infer.Open` loads a `.gguf`, a `.giw`, a safetensors directory or an `hf:` reference with
`decoder.DefaultOptions()`, its tokenizer and its chat template together; `m.Chat`, `m.StreamChat` and
`m.NewSession` run turns (reusing prompt KV across a session); `infer.GenerateStruct[T]` returns a
schema-constrained Go struct; and `m.Embed` and `m.Rerank` score embeddings and documents. Package `server`
(`server.NewHandler` + `server.Transport`) exposes the full OpenAI/Anthropic HTTP surface in-process with
no port or daemon.

For lower-level control, [`apps/examples/embed/main.go`](apps/examples/embed/main.go) (79 lines) drives
`decoder.Load` directly with `decoder.DefaultOptions()` (matching the binaries' `int4` weights and `auto`
KV/backend settings; a zero `decoder.Options{}` loads `f32` on CPU) and resolves the checkpoint's template
with `chat.DetectFor` before encoding:

```bash
# <!-- smoke --> or, when importing only the lower-level packages directly
go get github.com/townsendmerino/goinfer/decoder@latest github.com/townsendmerino/goinfer/tokenizer@latest
```

Requires Go 1.27+. A walkthrough of both levels, struct and schema constraints, and
per-field confidence, with every code block taken from a tested example:
[docs/use-from-go.md](docs/use-from-go.md). Which surfaces v1.0 will semver-bind is already
decided: [docs/api-tiers.md](docs/api-tiers.md).

## Or run it as a binary

Nothing to build and no Go toolchain needed. Binaries for macOS, Linux and Windows (Intel and
ARM) are on the [latest release](https://github.com/townsendmerino/goinfer/releases/latest) and
the [download page](https://goinfer.dev/download/), with sizes and sha256.

| asset | what it is |
| --- | --- |
| `goinfer-serve-<os>-<arch>` | the **server** — OpenAI + Anthropic APIs, web UI, GPU built in |
| `goinfer-chat-<os>-<arch>` | the single-shot runtime; point it at your own GGUF |
| `goinfer-chat-0.5b-<os>-<arch>` | runtime **and** model in one file — no download, no install |
| `goinfer-chat-1.5b-<os>-<arch>` | same, with the 1.5B coder model |
| `goinfer-serve-webgpu-<os>-<arch>` | opt-in cgo **WebGPU server** (Vulkan / DX12) for `linux-amd64`, `linux-arm64` and `windows-amd64` |

Each of the first four comes for darwin, linux and windows on amd64 and arm64 (a Windows file ends in `.exe`), 24 static binaries beside
`checksums.txt` and two notice files; macOS and Linux builds carry Metal and CUDA (below), while those Windows builds are CPU only. The three
WebGPU server binaries ship alongside their own `checksums-webgpu.txt`.

```bash
# macOS arm64; swap the suffix for your platform
curl -fsSL -o goinfer-serve https://github.com/townsendmerino/goinfer/releases/latest/download/goinfer-serve-darwin-arm64
chmod +x goinfer-serve
```

On macOS the binaries are unsigned: downloading with `curl` as above avoids browser quarantine, whereas a file saved from a browser
needs `xattr -d com.apple.quarantine ./goinfer-serve-darwin-arm64` after checking its sha256. Each release carries `checksums.txt`
(`checksums-webgpu.txt` for WebGPU) and a build attestation for every asset; verify provenance with
`gh attestation verify goinfer-serve --repo townsendmerino/goinfer`.

```bash
# model included — nothing else to fetch; this starts an interactive chat
./goinfer-chat-1.5b-darwin-arm64

# one prompt, one answer, then exit (only the answer goes to stdout)
./goinfer-chat-1.5b-darwin-arm64 -p "Write a Go function that reverses a string."

# or bring your own GGUF
./goinfer-chat-darwin-arm64 --model ~/models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf
```

### Getting a model

The runtime fetches GGUFs straight from HuggingFace; there is no extra tool to install.

```bash
# <!-- smoke-model --> see what a repo publishes
./goinfer-chat-darwin-arm64 pull Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF

# <!-- smoke-model --> fetch one quant (case-insensitive; verified against the sha256 HuggingFace declares)
./goinfer-chat-darwin-arm64 pull Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF:q4_k_m

# <!-- smoke-model --> or the models goinfer itself vets and pins
./goinfer-chat-darwin-arm64 pull demo:1.5b
```

`--model` takes the same references and fetches on first use, so one command goes from nothing to
a running endpoint:

```bash
goinfer-serve -model hf:Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF:q4_k_m
goinfer-chat  --model demo:0.5b
```

The repository's `Dockerfile` builds the CPU server and chat binary for a container, and releases after v0.27.0 publish it as `ghcr.io/townsendmerino/goinfer` (`docker run -p 127.0.0.1:8080:8080 -e GOINFER_API_KEY=change-me -v goinfer-models:/models ghcr.io/townsendmerino/goinfer` boots straight into the web UI; [container guide](docs/server.md#running-in-a-container)).

Interrupted transfers resume. Downloads land in your user cache dir and print the exact `--model`
command to run them; `goinfer-chat cache` lists what is there, and `goinfer-chat cache prune-sidecars` the old-format `.giw` sidecars it can reclaim. A family that ships no GGUF (safetensors only) is fetched whole with
`:safetensors` — `pull HuggingFaceTB/SmolLM3-3B:safetensors`, or `--model hf:…:safetensors` — as one verified set
of config, tokenizer and weight shards; nothing lands until every file has checked out. A gated or private repo needs a
HuggingFace token: `pull --hf-token-file <file>` (or `--hf-token`, `HF_TOKEN`, or the token `huggingface-cli login` saved),
sent only to `https://huggingface.co`, never to the download CDN. Without one, a gated repo is detected and named before
the transfer starts. A plain path still means a plain path — only the `hf:` and `demo:` prefixes are
special.

To see the checkpoints this project has actually run:

```bash
# <!-- smoke-help --> lists known-good checkpoints; every row traces to a parity-gated family
goinfer-chat models
# <!-- smoke-model -->
goinfer-chat pull qwen2.5-coder-0.5b        # short name, no repo path to look up
```

The same list, with a page per family, is at [goinfer.dev/models](https://goinfer.dev/models/).
Both derive from [`docs/capability-matrix.json`](docs/capability-matrix.json). goinfer hosts no
weights; any other GGUF works through the explicit `owner/repo:quant` form.

### Server and web UI

```bash
goinfer-serve -web -model ~/models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf
```

`-web` adds a local UI at `http://127.0.0.1:8080` for chat and for browsing and pulling models.
It is embedded in the binary, uses no external assets, is off by default, and starts fine with no
model at all.

One request, from the shell and from the `openai` Python package. The `model` is the id the server
prints at startup and lists at `/v1/models` (for a `.gguf`, its file name without the extension);
with no `-api-key` set, any API key string is accepted.

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen2.5-coder-1.5b-instruct-q4_k_m",
  "messages": [{"role": "user", "content": "Write a Go function that reverses a string."}],
  "temperature": 0
}'
```

`"temperature": 0` (greedy) makes the output repeatable. A request that sends no sampling fields samples at the model's
`generation_config.json` values, or at temperature 1.0 when it has none.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="unused")
resp = client.chat.completions.create(
    model="qwen2.5-coder-1.5b-instruct-q4_k_m",
    messages=[{"role": "user", "content": "Write a Go function that reverses a string."}],
)
print(resp.choices[0].message.content)
```

The HTTP surface (OpenAI, Anthropic, Responses, multi-model, vision, audio, embeddings, admin) is in
[docs/server.md](docs/server.md). Pointing a real agent (Claude Code, opencode, Codex) at it:
[docs/integrations/](docs/integrations).

```bash
goinfer-serve -model coder=~/models/qwen2.5-7b-instruct-q4_k_m.gguf -ctx 32768
goinfer-serve check
goinfer-serve connect claude-code -write   # or: opencode | codex (-undo restores)
```

- **`goinfer-serve connect <claude-code|opencode|codex>`** reads `/v1/models` from the running server, checks that the
  agent's first request fits `context_window` (Codex ~5.9k tokens, opencode ~7.2k–11.1k, Claude Code ~19.7k–20.2k — use
  `-ctx 16384` for Codex/opencode and `-ctx 32768` for Claude Code), sizes compaction and output caps, points title/fast
  requests at `<model>-fast` (thinking off), and with `-write` patches the agent's config file in place (`-undo` restores
  it byte for byte).
- **`goinfer-serve check`** probes the running server before an agent does: `tools, selection` runs four coding tasks
  without naming a tool, `tools, forced call` reports how required calls are enforced, and `tools, agent request` sends
  an opencode-scale prompt ([record](docs/measurements/cold-user-2026-12-12-mbp2.md), scenario B; `-agent-budget 0` forces
  it when slow). Small 0.5B–3B checkpoints skip or fail unprompted tool selection; the measured working baseline is
  Qwen2.5-7B-Instruct `q4_k_m` on an 8 GB RTX 2070 SUPER ([measured table](docs/integrations/opencode.md#picking-a-model)).

`POST /v1/systemone` answers TypeSafe's decisions wire shape, so clients such as jevx work against
it ([recipe](docs/integrations/typesafe-jevx.md)). By default it scores the option labels with the
served model: one prefill per question, no decode. Answer quality then depends on the model, and
it is well short of a trained head: on Qwen3.5-9B Q4_K_M, calibrated, top-1 0.42 against the
trained JEV-9B's published 0.92 on an out-of-distribution sample
([record](docs/measurements/decisions-d6a-2026-09-28.md)). A trained decision head in the JEV
layout can be loaded with `--model name=DIR,head=DIR`
([docs/server.md](docs/server.md)). TypeSafe's hosted model is not included.

### Building from source

```bash
# <!-- smoke --> installs as `serve` or `chat` (the directory name); rename if you want
go install github.com/townsendmerino/goinfer/cmd/serve@latest
go install github.com/townsendmerino/goinfer/demo/chat@latest
```

Those are the CPU binaries. Each GPU backend has its own entrypoints (`-tags metal` or `-tags cuda`
on `cmd/serve` fails the build and says so):

```bash
go install github.com/townsendmerino/goinfer/backend/metal/cmd/serve@latest              # macOS (Metal)
go install github.com/townsendmerino/goinfer/backend/metal/cmd/chat@latest
go install -tags cuda  github.com/townsendmerino/goinfer/backend/cuda/cmd/serve@latest   # Linux + NVIDIA
go install -tags cuda  github.com/townsendmerino/goinfer/backend/cuda/cmd/chat@latest
```

The released `goinfer-serve` and `goinfer-chat` assets include Metal on macOS and CUDA on Linux,
and use them by default: `--backend auto` picks CUDA when a device answers, else Metal on Apple
silicon (resident for `int4`, `q4k`, and eligible dense or MoE `int8int8` and `int4mix` loads;
other shapes run on the CPU), else the CPU, and prints one line saying which. `--backend cpu` names
the CPU. `goinfer-serve --version` prints which backends a binary carries.

## Ship a model as one file

The two model-included downloads are this pipeline run for two models. From a source checkout you
can run it for any supported checkpoint and any OS/arch:

```bash
go run ./demo/chat pull bartowski/google_gemma-3-4b-it-GGUF:Q4_K_M -embed darwin/arm64 linux/amd64
# → demo/chat/dist/goinfer-chat-google_gemma-3-4b-it-{darwin-arm64,linux-amd64}
```

Out comes a static, cgo-free binary with the weights inside: no runtime, no download, no install.
Useful for air-gapped machines, workshops, and handing a demo to a colleague. The binary is
model-sized, and the model's licence travels with it — if you redistribute one, that licence is
yours to satisfy.

## Small devices

Because the build is `CGO_ENABLED=0`, a 64-bit ARM Linux board is an ordinary cross-compile and a
copy:

```bash
GOOS=linux GOARCH=arm64 CGO_ENABLED=0 go build -o goinfer-serve ./cmd/serve
scp goinfer-serve pi@raspberrypi.local:
```

A 512 MB board (Pi Zero 2 W) is the low end, with one 270M–0.5B model and a short context; the
fast arm64 kernels need the DotProd extension (Pi 5 and newer). No Pi figure is published yet.
Microcontrollers and TinyGo are out of scope. Details: [docs/small-devices.md](docs/small-devices.md).

## Which quantization

`--quant int4` is the default (on CUDA, a `.gguf` with `Q4_K` layer tensors opens directly at
`--quant q4k` with no `.giw` sidecar unless `--quant int4` asks for one, only the mapped sidecar
fits, or CUDA has no `q4k` kernels for the family, such as MoE and Gemma 4). Use `--quant int8int8` when accuracy matters more than RAM (Metal runs eligible dense and
resident MoE models natively at W8A8, and re-quantizes unsupported hybrid or paged families to
`int4`; see [docs/quantization.md](docs/quantization.md)).

goinfer reads 15 GGUF types and computes in five precisions, and those are separate questions:
a Q2_K file loaded at `--quant int8int8` gives Q2_K quality computed carefully, not int8 quality.
[docs/quantization.md](docs/quantization.md) lists which quants the project stands behind, which
it has measured and refused, and which read paths have no quality evidence yet.

## Bigger than your RAM or your GPU

A 20–35B-class MoE does not fit in 16 GB of RAM or on an 8 GB GPU. Two flags cover it.

**RAM — `-stream-weights`.** Only the experts a token routes to stay resident, so memory is capped
near `-weight-cache` (per generation: several at once map more, see [docs/server.md](docs/server.md)). A 21 GB 35B-A3B on an M1 Pro / 16 GB: without the flag, +7.8 GB of swap in
five seconds; with it, RSS peaked at 8.95 GB with zero swapouts.

```bash
# <!-- smoke-model --> a 20-35B-class MoE, real and resolvable — goinfer-chat models for the full entry
goinfer-chat pull gpt-oss-20b
```

Before loading it, ask how this machine would place it. For each backend `fit` prints the plan, or a refusal that names the flag to use instead.
It is not free: each GPU line loads the model as that backend would, with the same memory and load time; only the cpu line of
a `.gguf` whose sidecar is not built yet reads just the header:

```bash
goinfer-chat fit ~/models/gpt-oss-20b-MXFP4.gguf
```

```bash
# <!-- smoke-help --> the flag to reach for whenever the checkpoint file is larger than about half your physical RAM
goinfer-serve -stream-weights -weight-cache 6 -model ~/models/gpt-oss-20b-MXFP4.gguf
```

`goinfer-chat` takes the same two flags (`goinfer-chat --stream-weights --weight-cache 6 --model …`). On macOS and Linux
either binary loads a `.gguf` through a sidecar `.giw` it writes once beside it, about the model's size on disk, so
resident weights are mapped rather than copied (`-direct-load` skips it; on CUDA a `Q4_K` `.gguf` at default options opens
directly at `--quant q4k` without a sidecar unless memory or the model's family requires the `int4` sidecar). The progress line reads `sidecar: transcoding …` either way: it is the sidecar build, not weight streaming.
There is one sidecar per backend: loading the same model on another backend writes another; `goinfer-chat cache` lists them,
and `goinfer-chat cache prune-sidecars` reclaims those in a format this build no longer reads ([one version at a time](docs/giw-bundles.md#one-version)).

**GPU — `-moe-cache-experts`.** The non-expert core stays in VRAM and experts stream host→VRAM on
demand: 48.0 tok/s at ctx 2048 for `gemma-4-26b-a4b` on an 8 GB RTX 2070 SUPER (2027-01-01;
[docs/benchmarks.md](docs/benchmarks.md) §B4 and §B19,
[peer refresh](docs/measurements/peer-refresh-llamacpp-1.3.0-2027-01/README.md)).
That figure is bound by PCIe transfer. A dense model bigger than your card has no partial-GPU path here.

```bash
# <!-- smoke-model --> the checkpoint this project has the most measurements on at this size
goinfer-chat pull gemma-4-26b-a4b
```

```bash
# <!-- smoke-help --> default-on when routed experts exceed GPU memory; -moe-cache-experts forces it on
goinfer-serve -backend cuda -moe-cache-experts -model ~/models/gemma-4-26B_q4_0-it.gguf
```

On both CUDA and Metal this is the default whenever a routed MoE's dense weights fit in GPU memory
and its experts do not: the experts stream or page through the backend's expert cache with no flag,
and a MoE that fits stays fully resident. `-moe-cache-experts=false` sends an over-budget MoE to
the CPU instead.

Evidence and caveats: [docs/bigger-than-memory.md](docs/bigger-than-memory.md).

## Performance next to Ollama

Every row is a dated record on one machine, not a promise for yours.

| measure | result | date | record |
| --- | --- | --- | --- |
| Nothing → first answer, M1 Pro / 16 GB | 25 s against Ollama's 33 s, from that day's 8 MB binary with no daemon | 2026-09-06 | [cold-user run](docs/measurements/cold-user-2026-09-06.md), scenario E |
| Greedy decode, CUDA (RTX 2070 SUPER) at the defaults, depth 128, five dense models | ahead of Ollama on all five: 0.5B 1.06×, 1.5B 1.12×, 7B 1.03×, gemma3-1b 1.05×, phi3-mini 1.05× | 2027-01-01 | [peer refresh](docs/measurements/peer-refresh-llamacpp-1.3.0-2027-01/README.md) |
| The same at depth 3,900 | behind on the 0.5B, 7B and gemma3-1b (0.92×, 0.96×, 0.87×); the 1.5B reads 1.03×, too close to grade; phi3-mini level at 1,024 | 2027-01-01 | [peer refresh](docs/measurements/peer-refresh-llamacpp-1.3.0-2027-01/README.md) |
| CUDA with `--quant int4` | decode at depth 128 ahead on the 0.5B, 1.5B, 7B and gemma3-1b, 1.04–1.33×; first token after 3,900 tokens ahead on the 1.5B and 7B, 1.30× and 1.10× | 2027-01-01 | [peer refresh](docs/measurements/peer-refresh-llamacpp-1.3.0-2027-01/README.md) |
| Gemma 4 26B-A4B on that 8 GB card | decode 1.57× Ollama, with every expert run on the card; first token 0.70× | 2027-01-01 | [peer refresh](docs/measurements/peer-refresh-llamacpp-1.3.0-2027-01/README.md) |
| Qwen3.6-35B-A3B on that card, a 16,375-token prompt and three follow-ups, against llama.cpp v1.3.0 | with its expert cache on (`--moe-cache-fit`), llama.cpp is ahead on all four requests: goinfer 0.41–0.62×. Against its defaults goinfer is ahead on the first three, 1.45–1.75×, and behind on the fourth, 0.73× | 2027-01-01 | [peer refresh](docs/measurements/peer-refresh-llamacpp-1.3.0-2027-01/README.md) |
| Greedy decode, Apple Metal (M1 Pro), 1.5B / 7B | ahead of Ollama: 1.54× / 1.48× at depth 128, 1.27× / 1.34× at 3,900 | 2026-12-23 | [peer refresh](docs/measurements/peer-refresh-post-v0.27.0-2026-12/README.md) |
| First token after 3,900 tokens, Apple Metal, 0.5B / 1.5B / 7B | ahead of Ollama, 1.27× / 1.15× / 1.14× | 2026-12-23 | [peer refresh](docs/measurements/peer-refresh-post-v0.27.0-2026-12/README.md) |

The 2027-01-01 rows are readings of a build after v0.28.0 (`e0e51e4d0`) against Ollama 0.40.26, and the 2026-12-23 rows of a build after v0.27.0 (`4169173a6`) against Ollama 0.40.25; neither is a release. Every arm was sent the same seed, context and sampling fields.
The CUDA run also read llama.cpp v1.3.0 ([benchmarks §B19](docs/benchmarks.md#b19--cuda-against-llamacpp-v130-and-ollama-04026-2027-01-01)): at the defaults goinfer's decode at depth 128 is ahead of it on the 1.5B, 7B and phi3-mini (1.03–1.11×) and level
on the 0.5B and gemma3-1b, and at 3,900 tokens behind it on the 0.5B, 7B and gemma3-1b (0.81–0.96×). The Mac run read llama.cpp v1.2.0 and mlx-lm 0.32.2
([benchmarks §B18](docs/benchmarks.md#b18--cuda-and-apple-silicon-after-v0270-against-current-peers-2026-12-23)).

Where it is behind: the first token on CUDA at the default quant, 0.56–0.95× Ollama after 3,900 tokens, where `--quant int4` is ahead or has no graded claim; long prompts on a mixture-of-experts model larger than the card, against llama.cpp with `--moe-cache-fit`; graphics memory on CUDA, where it uses more than
Ollama and llama.cpp on every model; Phi-3 mini on Apple Metal (decode 0.87× Ollama and 0.88× llama.cpp at depth 1,024, first token after 512 tokens 0.87× and 0.88×); and most of the CPU path on both machines.
On x86 (Ryzen 9 5900XT, clock boost off, so a 3.3 GHz ceiling), v0.27.0 decodes at depth 128 at 0.85× Ollama and 0.85× llama.cpp on the 1.5B and on phi3-mini, and at 0.93× llama.cpp on the 0.5B (0.97× Ollama, too close to grade).
At 3,900 tokens it decodes at 0.82–0.90× Ollama on the three, and ahead of llama.cpp on the 0.5B (1.16×) and the 1.5B (1.04×), behind it on phi3-mini (0.93×). Its first token comes at 0.79–0.89× either peer's speed on the 1.5B and
phi3-mini, at 512 and at 3,900 tokens; on the 0.5B it is ahead of both at 3,900 (1.07× / 1.06×), with no graded claim at 512 (2026-12-19, [benchmarks §B14](docs/benchmarks.md#b14--x86-cpu-against-ollama-and-llamacpp-05b-15b-and-phi-3-mini-2026-12-19)).
The 7B and gpt-oss 20B, measured there the same day, decode at depth 128 at 0.96× and 0.94× either peer. At 512 tokens gpt-oss's first token comes at 0.53× Ollama's speed and 0.54× llama.cpp's; the 7B's reads 0.72× and 0.82×, behind in every pair but too spread to grade.
Against mlx-lm on Metal it is ahead on the 1.5B's decode at depth 128 (1.16×) and behind on the 7B's at 3,900 tokens (0.89×), on the first token there (0.95× on the 1.5B, 0.94× on the 7B) and on Phi-3 mini
(0.63×). CPU decode on a Mac (M1 Pro) at depth 128 reads 0.88× llama.cpp on the 0.5B and 0.79× on the 1.5B ([2026-12-21](docs/measurements/arm64-cpu-peer-2026-12-21/README.md)), and 0.57× llama.cpp and Ollama on phi3-mini
(2026-12-23); the 1.5B and phi3-mini readings were too uneven to grade. The Metal decode figures are for the resident GPU path. `--embed-int4` defaults off on
Metal, because that path does not take an int4 embedding table yet
([docs/quantization.md](docs/quantization.md)).

Phi-3-mini figures at prompts past 2,047 tokens were measured with full attention, on a file that omits the model's
2,047-token window and whose replies break down at that length. In this section that is its x86 decode and first token at 3,900 tokens; the 2026-12-23 and 2027-01-01 figures stay inside the window.

Steady-state results are mixed and machine-dependent. Every figure names its machine, checkpoint,
quant and date in [docs/benchmarks.md](docs/benchmarks.md). To measure on your own hardware:
`go run ./cmd/repotool bench-peer-suite` (graded by `go run ./cmd/repotool bench-peer-grade`;
`bench-peer` and `bench-peer-prefill` for single-phase runs) — same weights both sides,
interleaved in one session.

## What it has been run on

goinfer is built, measured and checked on three machines: a MacBook Pro (M1 Pro, 16 GB, Metal), a desktop with an RTX 2070 SUPER (8 GB, CUDA), and the CPU in that same desktop (a Ryzen 9 5900XT since 2026-11-30, a Ryzen 7 3700X before).
Every speed in this README came from one of them and does not carry over to other hardware. Other machines, other GPU generations and other operating systems have mostly not been run by us:
[the generated hardware matrix](docs/hardware-matrix.md#verified-on-what-has-actually-run) lists which hardware-selected paths have executed, on what, and how (real hardware, a CI runner, a build tag that forces a
narrower path, or emulation), and which have never executed at all.

What stands between you and a wrong answer on a machine we have not seen is a check goinfer runs at start: it runs the compute kernels it is about to use against a reference on a small fixed input, and if one disagrees
it steps down to a slower path, or declines that backend, rather than giving wrong numbers. Today that covers the CPU kernels, CUDA, WebGPU on a real GPU (not on a software renderer), and Metal; each GPU backend's margins were
measured on a few devices so far (WebGPU's on an RTX 2070 SUPER, an M1 Pro and an Intel Iris Plus 645; AMD and DX12 have not been run) ([docs/server.md](docs/server.md)). `goinfer-serve check --hardware` prints what it found on your machine and sends nothing anywhere. If something is wrong, paste it into
[a bug report](https://github.com/townsendmerino/goinfer/issues/new?template=bug.yml); that is the most useful thing you can send.

## What it is, and isn't

goinfer targets **single-user local inference**: one process, one machine,
deployed by copying a file.

It is **not a serving engine**: there is no continuous batching. A server can run a
few generations of one model at once (`--max-concurrent`, default 4, sharing a paged KV pool on
CUDA and Metal), and on Metal and CUDA a resident model can batch their decode steps, but requests
beyond that wait in a bounded queue ([docs/server.md](docs/server.md)). To saturate a datacentre GPU with concurrent
requests, use vLLM. It is also not a provider-orchestration library; it runs the weights itself,
in-process. Longer form: [docs/positioning.md](docs/positioning.md).

## What it runs

- **73 model families** (69 compared with a reference on released weights, Kimi K2 running DeepSeek-V3's code, and Muse Glimmer, Nanbeige and SenseNova Loop compared on tiny random checkpoints only) — Gemma 1/2/3/4 (and CodeGemma), the Qwen line (Qwen 1, Qwen2, Qwen2.5, Qwen3, Qwen3-MoE, Qwen3-Next, Qwen3.5-MoE, Qwen3.8, Qwen4-MoE, Qwen2.5-VL,
  Qwen3-VL and its MoE, Qwen3-ASR), Llama, Mistral, Mixtral, Phi-3, DeepSeek/MLA,
  GLM, Kimi, Granite, Nemotron, Mellum, Olmo 3, Olmo Hybrid (on Metal at `int4` only; on WebGPU read only on the M1 Pro's adapter), Flint, Inkling-2-Mini (resident on CUDA, Metal and WebGPU) and more; one page each at
  [goinfer.dev/models](https://goinfer.dev/models/), generated from the `decoder` registry
  ([capability-matrix.md](docs/capability-matrix.md)).
- **All four sequence-mixing families** — softmax·GQA, gated-linear (DeltaNet), state-space
  (Mamba-2), latent-KV (MLA) — plus dense and sparse-MoE.
- **Loaders** — GGUF, safetensors, GPTQ, AWQ, and prequantized [`.giw` bundles](docs/giw-bundles.md).
- **Quantization** — f32, int8, int8int8, int4 (W4A8) and int4mix, with a
  [logit-parity gate per family](docs/what-parity-gated-means.md) against a reference forward (HuggingFace
  `transformers` or [refforward](https://github.com/townsendmerino/refforward)). A parity run proves
  what its fixtures cover, and a missing fixture skips rather than fails, so quote a run's counts
  (`28 ran / 20 skipped / 0 failed`): see `docs/parity-coverage-policy.md`.
- **GPU** — CUDA and Metal are cgo-free: at runtime they open the vendor's own driver API
  (`libcuda.so.1`, Metal.framework) and run kernels shipped in the binary, so there is no CUDA
  toolkit to build against, and without the driver the load declines to the CPU path. WebGPU
  (opt-in, `-tags gpu`) is the one cgo build: it links the prebuilt wgpu-native library, which
  drives the system's Vulkan, Metal or DX12 driver, so building it needs a C toolchain. The main release binaries do not include it; since v0.25.0 prebuilt WebGPU
  binaries for Linux (amd64, arm64) and Windows (amd64) are separate release assets (the Windows one has not been run on a GPU). Nothing that performs inference is loaded from outside the binary: no
  llama.cpp, no libllama, no Python runtime. The library's `go.mod` has six direct requirements —
  `github.com/townsendmerino/aikit/v2`, `golang.org/x/image`, `golang.org/x/sys`, `golang.org/x/text`,
  `github.com/hajimehoshi/go-mp3` and `github.com/mewkiz/flac` — while each GPU backend is its own module.
  Dense and MoE models; anything unsupported declines at load and falls back to CPU. See [docs/cuda-backend.md](docs/cuda-backend.md)
  and [docs/gpu-residency-coverage.md](docs/gpu-residency-coverage.md). On CUDA, prompts of 512
  tokens or more use a fused FlashAttention-style kernel and a tensor-core int4 GEMM (3.9×
  end-to-end prefill at a 3900-token prompt on a 1.5B int4;
  [record](docs/measurements/prefill-l2l3-phase3-2026-09-05.md);
  `GOINFER_CUDA_FAST_PREFILL=0` restores the previous path).
- **Serving** — OpenAI-compatible and Anthropic Messages endpoints, multi-model, vision,
  embeddings: [docs/server.md](docs/server.md).

## Images and audio

Images (up to 8 per message, each in its place among the text) and audio on the OpenAI, Anthropic and Responses
endpoints. Notes per model, and how fast each runs, are in [docs/multimodal.md](docs/multimodal.md).

<!-- BEGIN images-and-audio support table: generated by `go test ./decoder -run SupportTable -update` (decoder/support_table_test.go); the cells are computed from code, edit the notes there -->

Each cell: where the image or audio **tower** runs / where the **decoder** runs after the image or clip.

| family (`model_type`) | CPU | CUDA | Metal | WebGPU |
|---|---|---|---|---|
| Gemma 3 (`gemma3`) | CPU / CPU | GPU / GPU | GPU / GPU | GPU / GPU |
| Gemma 4 E2B, E4B (`gemma4`) | CPU / CPU | GPU / GPU | GPU / GPU | GPU / GPU |
| Gemma 4 E2B, E4B audio (`gemma4`) | CPU / CPU | GPU / GPU | GPU / GPU | CPU / GPU |
| Gemma 4 26B (`gemma4`) | CPU / CPU | GPU / GPU | GPU / GPU | GPU / GPU |
| Gemma 4 31B (`gemma4`) | CPU / CPU | GPU / GPU | GPU / GPU | GPU / GPU |
| Qwen2.5-VL (`qwen2_5_vl`) | CPU / CPU | GPU / GPU | GPU / GPU | GPU / GPU |
| Qwen3.5+ dense (`qwen3_5`) | CPU / CPU | GPU / GPU | GPU / GPU | GPU / CPU |
| Qwen3.5+ MoE (`qwen3_5_moe`) | CPU / CPU | GPU / GPU | GPU / CPU | GPU / CPU |
| Qwen3-VL (`qwen3_vl`) | CPU / CPU | GPU / GPU | GPU / GPU | GPU / GPU |
| Qwen3-VL MoE (`qwen3_vl_moe`) | CPU / CPU | GPU / GPU | GPU / GPU | GPU / GPU |
| GLM-OCR (`glm_ocr`) | CPU / CPU | GPU / GPU | GPU / GPU | GPU / GPU |
| LFM2.5-VL (`lfm2_vl`) | CPU / CPU | CPU / GPU | CPU / GPU | CPU / CPU |
| Ministral 3 (`mistral3`) | CPU / CPU | CPU / GPU | CPU / GPU | CPU / GPU |
| Qwen3-ASR (`qwen3_asr`) | CPU / CPU | GPU / GPU | GPU / GPU | CPU / GPU |
| Voxtral Mini (`voxtral`) | CPU / CPU | GPU / GPU | GPU / GPU | CPU / GPU |
| Whisper (`whisper`) | CPU / CPU | GPU / GPU | GPU / GPU | CPU / CPU |

<!-- END images-and-audio support table -->

Video comes as a list of frames or an animated GIF on Qwen2.5-VL, Qwen3-VL, Qwen3.5+ and Gemma 4; no video file is decoded (docs/multimodal.md). Under `--backend webgpu` the Gemma 3, Gemma 4, Qwen2.5-VL, Qwen3.5+, Qwen3-VL and GLM-OCR towers run on the GPU by default on a unified-memory Mac (the table's WebGPU column; `--vision-device cpu` keeps them on the CPU). A discrete GPU keeps the CPU tower until `--vision-device gpu` asks, since WebGPU cannot price a card's memory, and a Qwen3.5+ `.gguf` mmproj tower likewise; the other families' towers have no WebGPU form.
Qwen3-VL MoE (a 30B model, too large for a 16 GB Mac or an 8 GB card) has been checked against HuggingFace on the CPU and on CUDA's paged path: on an RTX 2070 SUPER (8 GB), int4 picks the same next token as HuggingFace's float32 model at 91.5% of 200 positions, against 92.5% for int4 on the CPU (2026-11-08). That comparison used one image per prompt; a two-image reply on that path has differed in wording from the CPU's, and has not itself been graded against HuggingFace.

## Docs

[goinfer.dev](https://goinfer.dev) is the readable front door and is rebuilt at each release; the
repo is the source of truth in between. The [primer](https://goinfer.dev/book/) is eleven chapters
on how a language model runs, written for someone who knows Go and not machine learning, each
ending in a measured number from this repo. Chapter 11, on how measurements here have gone wrong,
is the one to read if you read only one. Source: [docs/book/](docs/book).

| page | what's in it |
| --- | --- |
| [docs/README.md](docs/README.md) | **the map of the docs** — what each kind of page is, and which are current claims |
| [docs/how-inference-works.md](docs/how-inference-works.md) | the book's ground in ten minutes, anchored to source lines |
| [docs/server.md](docs/server.md) | the HTTP surface |
| [docs/benchmarks.md](docs/benchmarks.md) | every measured number, with machine, checkpoint, quant and date |
| [docs/capability-matrix.md](docs/capability-matrix.md) | generated per-architecture support map |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | modules, packages, and how the pieces fit |
| [docs/bigger-than-memory.md](docs/bigger-than-memory.md) · [docs/small-devices.md](docs/small-devices.md) | running past your RAM or GPU; running on a Raspberry Pi |
| [docs/giw-bundles.md](docs/giw-bundles.md) | prequantized `.giw` bundles and `cmd/prequant` |
| [docs/positioning.md](docs/positioning.md) | what goinfer is for, and what it is not |
| [docs/api-tiers.md](docs/api-tiers.md) | which surfaces v1.0 will semver-bind |
| [CONTRIBUTING.md](CONTRIBUTING.md) | how to build, test and send a change, for a person or an AI tool |

Demos: `demo/chat` (single-binary local chat), `demo/agent` (fully-local stdlib RAG coding agent).

## Part of the stack

goinfer is one piece of a pure-Go local coding stack:

- **[tack](https://github.com/townsendmerino/tack)** — a coding agent for macOS that runs only on local models, built on `goinfer` and `ken` (pre-release).
- **goinfer** — this repository: in-process LLM inference, constrained output, CLI and local server.
- **[ken](https://github.com/townsendmerino/ken)** — hybrid lexical + semantic code search and Go type queries in one binary (`ken` CLI and `ken-mcp` MCP server).
- **[aikit](https://github.com/townsendmerino/aikit)** — pure-Go retrieval, quantization and SIMD tensor primitives that `goinfer` and `ken` build on.
- **[refforward](https://github.com/townsendmerino/refforward)** — pinned reference forward passes anchoring `goinfer`'s per-family parity gates.

**How this is built.** Most of the Go in this repository is written by AI coding sessions directed and reviewed by Francis Townsend-Merino. Every change lands behind automated lint, reference-forward parity gates, and reproducible measurement records with negative results left on the record.

## Status

Pre-1.0. The forward-pass and quantization contract is parity-gated and stable; the loader and
architecture-descriptor surface is still moving as new model families land. See `CHANGELOG.md`.

The Hard tier that v1.0 will bind is what the demos and `serve` use: load a model, tokenize,
render a chat prompt, generate, optionally constrain. The backend/residency seam, family
descriptors, drafters, multimodal and serialization plumbing are Experimental and stay outside
the promise. The split takes effect at the v1.0 tag ([docs/api-tiers.md](docs/api-tiers.md),
signed off 2026-08-18).

## License

Apache-2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE). To report a vulnerability, see [SECURITY.md](SECURITY.md).

# Use it from Go

goinfer is a Go module. You import it, and the model runs inside your own process: no cgo, no
daemon, no Python, and it cross-compiles like any other Go program. This page is the path for
that use. The HTTP server is covered separately in [server.md](server.md).

Package documentation is on [pkg.go.dev](https://pkg.go.dev/github.com/townsendmerino/goinfer).
The short path is the `infer` package; the packages under it are `decoder` (load and generate), `tokenizer`, `chat` (prompt
templates) and `constrain` (structured output).

Every code block below is copied from a program under
[`apps/examples/`](https://github.com/townsendmerino/goinfer/tree/main/apps/examples). CI builds and vets
those programs, and a test fails if a block here stops matching its source, so what you read
here compiles.

## Install

Requires Go 1.27 or newer. From inside your own module (`go mod init …` first):

```bash
go get github.com/townsendmerino/goinfer/decoder@latest github.com/townsendmerino/goinfer/tokenizer@latest
```

Name the packages you import, as above. A `go get` of the bare module path, with no package,
records the requirement but does not fetch enough to build against, and the next build fails
with `missing go.sum entry for module providing package …`. One command like the one above is
enough for every other package in the module (`infer`, `chat`, `constrain`, …).

You also need a model file. Any GGUF of a [supported family](https://goinfer.dev/models/)
works; `goinfer-chat pull qwen2.5-coder-0.5b` fetches a small one.

### GPU backends (optional)

The core module is pure Go and runs on the CPU out of the box. To accelerate inference on a GPU, add a blank import of
the backend submodule to your `main` package, run `go mod tidy` so Go records the submodule requirement, and build as
shown:

| backend | blank import in Go | build flags |
|---|---|---|
| Apple Metal | `import _ "github.com/townsendmerino/goinfer/backend/metal"` | none (registers on `darwin`, no-op on other OSes so cross-compilation works) |
| NVIDIA CUDA | `import _ "github.com/townsendmerino/goinfer/backend/cuda"` | `-tags cuda` (`CGO_ENABLED=0` works; `libcuda` / `nvcuda.dll` loads at runtime) |
| WebGPU | `import _ "github.com/townsendmerino/goinfer/backend/webgpu"` | `CGO_ENABLED=1 -tags gpu` (explicit `Backend: "webgpu"` or `infer.WithBackend("webgpu")`) |

With Metal or CUDA linked, `decoder.DefaultOptions()` and `infer.Open` select the GPU automatically (`Backend: "auto"`).
Set `decoder.Options{Backend: "auto", RequireBackend: true}` (or `infer.WithModifyOptions(func(o *decoder.Options) { o.RequireBackend = true })`)
to refuse the CPU fallback with `decoder.ErrBackendDeclined` when no GPU backend is linked or no device answers.

## The short path: `infer`

[`apps/examples/chat/main.go`](../apps/examples/chat/main.go) streams an answer and then fills in a Go struct.
`infer.Open` loads the weights with `decoder.DefaultOptions()`, the tokenizer and the chat template together, from a
`.gguf`, a `.giw`, a safetensors directory or an `hf:` reference:

```go
	ctx := context.Background()
	m, err := infer.Open(ctx, os.Args[1]) // a .gguf, a .giw, a safetensors directory, or an hf: reference
	check(err)
	defer m.Close()

	turns := infer.User(os.Args[2])
	answer := ""
	for piece, err := range m.StreamChat(ctx, "Answer briefly.", turns, infer.Options{MaxTokens: 200}) {
		check(err)
		fmt.Print(piece)
		answer += piece
	}
	fmt.Println()
```

`Model.Chat` returns the whole reply instead, with a thinking model's reasoning apart from the answer, the token count and
whether the reply was cut off. Breaking out of a `StreamChat` loop stops the generation. The zero `infer.Options` is
greedy, at most 1,024 tokens, and auto-caps a thinking model's reasoning so answer room remains (`Options.ReasoningBudget`;
set a negative value for uncapped reasoning); pass `Sampling: m.RecommendedSampling()` to use the checkpoint's own
sampling defaults instead of greedy decoding.

`infer.GenerateStruct` returns a value of the type you name, with generation constrained to that type's JSON Schema:

```go
	list, err := infer.GenerateStruct[Algorithms](ctx, m, "Answer briefly.", turns, infer.Options{MaxTokens: 200})
	check(err)
	for _, a := range list.Items {
		fmt.Printf("%s: %s\n", a.Name, a.Cost)
	}
```

The shape is guaranteed and the values are not ([below](#output-shaped-like-a-go-struct)). The schema is not added to the
prompt, so ask for the fields in words. A document the token limit cut short is an error wrapping `infer.ErrTruncated`.

A conversation is a `Session` ([`apps/examples/session`](../apps/examples/session/main.go)). It keeps the turns and the KV they
left, so each turn runs only the tokens that are new, and the replies are the ones `Model.Chat` gives for the same turns:

```go
	s := m.NewSession("Answer briefly.")
	for _, message := range os.Args[2:] {
		r, err := s.Chat(ctx, message, infer.Options{MaxTokens: 200}) // or s.StreamChat
		check(err)
		fmt.Printf("%s\n(%d prompt tokens reused)\n", r.Text, r.Reused)
	}
```

A turn joins the conversation when it succeeds; after an error, or a break out of `StreamChat`, the conversation is as it was.
`Session.Turns` returns it, and `NewSession` takes such a history to start from.

`Model.EmbedQuery` embeds a search query with the checkpoint's query prompt, and `Model.Embed` returns one unit-length
vector per document, the vectors `/v1/embeddings` gives for documents
([`apps/examples/search`](../apps/examples/search/main.go)):

```go
	embedder, err := infer.Open(ctx, os.Args[1]) // an embedding GGUF, or an encoder's safetensors directory
	check(err)
	qvec, err := embedder.EmbedQuery(ctx, query)
	check(err)
	vecs, err := embedder.Embed(ctx, docs...)
	check(err)
	for i, v := range vecs {
		fmt.Printf("%.3f  %s\n", dot(qvec, v), docs[i]) // unit vectors: the dot product is the cosine similarity
	}
```

It takes a decoder trained as an embedder (Qwen3-Embedding) or an encoder checkpoint (`nomic_bert` or `embedding_gemma2`
safetensors), which `Open` recognizes and which does nothing else.

`Model.Rerank` orders documents by how well they answer a query, with the scoring behind [`/v1/rerank`](server.md):

```go
	ranked, err := m.Rerank(ctx, query, docs)
	check(err)
	for _, r := range ranked { // best first
		fmt.Printf("%.3f  %s\n", r.Score, docs[r.Index])
	}
```

`infer.WithBackend`, `WithQuant`, `WithTemplate`, `WithDirectLoad`, `WithContext`, `WithModifyOptions` and `WithOptions`
change how `Open` loads; `infer.Turn`, `ThinkMode` and `Assistant` avoid a separate `chat` import. `Model.Decoder`,
`Tokenizer` and `Template` hand out the parts, for tools, images or logprobs. `infer` is new and
[Experimental](api-tiers.md); the rest of this page is the same work done with the packages it is built on.

## The smallest program on `decoder` itself

[`apps/examples/embed/main.go`](../apps/examples/embed/main.go) loads a GGUF, renders a chat prompt,
generates and prints. `decoder.Load` takes the path to the model file itself:

```go
	// Load takes the PATH TO THE .gguf FILE (or a directory of safetensors) — not a directory
	// containing one, which is the guess a cold reader makes from the parameter name.
	m, err := decoder.Load(path, decoder.DefaultOptions())
	check(err, "load")
	defer m.Close()
```

`decoder.DefaultOptions()` is what the command-line tools load with: int4 weights, which take
about a quarter of the memory of f32, and the rest of the table below. The zero `decoder.Options`
loads the weights at f32 with an f32 KV cache.

On macOS and Linux, the first `Load` of a `.gguf` (or a safetensors directory) writes a `.giw`
file beside it, at that quant and backend, and every later `Load` maps that file instead of
building the weights in memory, as `goinfer-serve` and `goinfer-chat` do. The weights are then
file-backed pages that the system can drop and re-read, not a copy on the Go heap: the 0.5B at
int4 holds 1 MiB of heap after a load this way, and 647 MiB without it. The first load takes a
little longer, and the `.giw` takes about as much disk as the model. A `.gguf` in a directory
that cannot be written to is refused with an error that says so; set `Options{DirectLoad: true}`
to load it into memory without the `.giw`. Go test binaries load directly unless a test asks
otherwise, so a test suite does not write files beside its fixtures.

### Answering as the server does

`goinfer-serve` and `goinfer-chat` load with `decoder.DefaultOptions()`, not a zero
`decoder.Options`, so a program that starts from a zero value can give a different answer at
temperature 0 from the server's for the same model and prompt.
The KV cache alone is enough: the binaries' `KVQuant: "auto"` keeps an f16 cache on the CPU for
most families, where the zero value keeps f32, and on the Qwen2.5-Coder 1.5B the two caches name
the function in "Write a Go function that reverses a string" differently. These are the fields
the binaries set when no flag is given (`internal/app/loadflags`), and what each does:

<!-- binary-defaults:start -->
| field | the binaries' value | the zero value, and what it changes |
|---|---|---|
| `Quant` | `"int4"` | f32 weights; int4 takes about a quarter of the memory |
| `KVQuant` | `"auto"` | an f32 CPU KV cache; `"auto"` is f16 where the family allows it (`decoder.ResolveKV`), else f32 |
| `KVPrecision` | `"auto"` | the same as `"auto"`; it sets a GPU-resident KV cache |
| `EmbedInt4` | `true` | an int8 embedding and output head; with `EmbedInt4Default` it is int4 below 1B parameters. Off on Metal |
| `EmbedInt4Default` | `true` | marks `EmbedInt4` as a default, so a model of 1B parameters or more keeps the int8 head |
| `Backend` | `"auto"` | `"cpu"`; `"auto"` takes a GPU backend the binary links and a device answers for |
| `Knobs` | `GOINFER_AMD64_ROW4=1, GOINFER_CPU_FAST_ATTENTION=1` | the environment's values. The binaries set the row4 int4 layout on amd64 only when the backend is the CPU, and fast attention explicitly so an inherited variable cannot turn it off |
| `NativeExperts` | `true` | a GGUF's low-bit MoE experts re-quantized to `Quant` rather than kept as the file's blocks |
| `NativeExpertsDefault` | `true` | marks `NativeExperts` as a default, so a file with no native experts is not refused |
| `MoECacheExpertsDefault` | `true` | a Metal MoE whose experts do not fit declines to the CPU rather than taking the expert cache |
| `MoEWidePrefill` | `true` | CUDA reads a long prompt of an expert-cached MoE in the narrower passes that fit beside the whole cache |
| `FlashDecodeHD96` | `true` | the exact attention path for head dimension 96 on CUDA and Metal |
| `FlashDecodeHD96Default` | `true` | marks `FlashDecodeHD96` as a default, which CUDA applies only at a context of 4096 or less |
| `ResidentMoEStep` | `true` | Metal decodes each MoE generation alone rather than in a batched step |
| `ResidentWindowedKV` | `true` | CUDA keeps the whole context's K/V for a sliding-window layer |
<!-- binary-defaults:end -->

`MoEPager` is left at the platform default either way. `goinfer-serve` also sets the fields that
run several conversations at once (`ResidentKVSlots`, `CPUBatchDecode`, the KV-sharing fields);
they are its `-kv-sessions`, `-cpu-batch` and `-kv-*` flags. `decoder.DefaultOptions()` returns
the table, and `Load` resolves `"auto"` and turns `EmbedInt4Default` off on Metal automatically.
`Knobs` carries `GOINFER_AMD64_ROW4` for the CPU fallback on amd64; delete it from `Knobs` when
naming a GPU backend that will not fall back.
Two more things can differ outside `Options`: the server encodes a chat with `EncodeSegments`, as
this example does, and a request that sends no sampling fields is sampled with the model's
recommended settings (`decoder.SamplingParamsFor(m.Config().Sampling)`), or at temperature 1.0
when it has none, where a zero `decoder.SamplingParams` is greedy. For multi-turn KV prefix reuse
on `decoder`, GPU-resident models reuse matching prefixes automatically across `Model.Generate`
calls, whereas `Model.NewSession` owns a host-CPU `KVCache` for the CPU path.

`tokenizer.Load` opens a `.gguf`, a `.giw` bundle, a safetensors directory, or a `tokenizer.json`
directly. `PreTokenizerDecline` names a pre-tokenizer the checkpoint declares and goinfer does not
implement. Text can then split into different tokens than the reference tokenizer would produce,
and the example says so rather than staying quiet:

```go
	tok, err := tokenizer.Load(path)
	check(err, "tokenizer")
	if d := tok.PreTokenizerDecline(); d != "" {
		fmt.Fprintln(os.Stderr, "!! tokenizer:", d)
	}
```

**Why `chat.DetectFor` comes before encoding.** `Model.Generate` is a raw completion primitive: it
continues whatever token sequence it is given, and it has no idea of chat turns. An instruct
model was trained on its own template (special tokens around each turn), and fed a bare
question it tends to repeat itself instead of answering. `chat.DetectFor` reads the template the
checkpoint ships, returns a renderer for it, and prepares the tokenizer for it, so
`EncodeSegments` of its `RenderSegments` gives the token ids goinfer's server gives: the
template's markers become their control tokens, and text in the prompt cannot forge one. (To use
a template you name, such as `chat.GlmOCR()`, call its `PrepareTokenizer` once instead.) When it
does not recognize the template (`chat.ErrUnknownTemplate`), the example falls back to the raw
prompt. A rendered template already carries the model's own beginning-of-sequence marker, so only
the fallback asks the tokenizer to add one:

```go
// buildPrompt renders the checkpoint's own chat template when DetectFor recognizes it (ErrUnknownTemplate
// means fall back to the raw prompt) and encodes it as goinfer's server does: the template's markers as
// special segments, the prompt as content, so text in the prompt cannot forge a marker. A rendered template
// already carries the family's own BOS marker (chat/chat.go:Template.Render); addBOS=true would double it on
// Gemma/Llama-3/Mistral. Only the raw-text fallback needs the tokenizer to prepend one.
func buildPrompt(tok *tokenizer.Tokenizer, prompt string) ([]int, []int, error) {
	tmpl, err := chat.DetectFor(tok)
	if err != nil {
		ids, err := tok.Encode(prompt, true)
		return ids, nil, err
	}
	ids, err := tok.EncodeSegments(tmpl.RenderSegments("", []chat.Turn{{Role: "user", Content: prompt}}), false)
	return ids, tmpl.StopIDs(tok), err
}
```

`Generate` returns a channel of token ids, which closes when generation ends, and a
`*decoder.Generation`: once the channel has closed, its `Err` reports an error that stopped
generation. Pass `StopIDs` from `Template.StopIDs` so end-of-turn markers not listed in the
checkpoint's raw EOS config still end the turn cleanly:

```go
	out, gen := m.Generate(context.Background(), ids, 256, decoder.SamplingParams{StopIDs: stop})
	// A Stream, not tok.Decode per id: it keeps each piece's leading space and holds half a multi-byte character
	// until the next token completes it.
	stream := tok.NewStream()
	for id := range out {
		s, err := stream.Write(id)
		check(err, "decode")
		fmt.Print(s)
	}
	fmt.Print(stream.Flush())
	check(gen.Err(), "generate")
	fmt.Println()
```

**Print tokens through a `Stream`, not `Decode` one id at a time.** `Decode` treats each id as a
whole sequence, so on a SentencePiece tokenizer (Llama-2, Mistral, Phi-3, Gemma) it drops every
piece's leading space and the answer prints as `ThecapitalofFranceisParis.`, with no error. A
character can also arrive split over several tokens (an emoji is up to four byte-fallback tokens),
and printing each token's bytes as they come writes half of it. `tok.NewStream()` handles both:
`Write(id)` returns the text that is complete so far (possibly empty), `Flush()` returns what is
left at the end, and what it wrote, joined, equals `Decode` of all the ids. Use one `Stream` per
generation. To decode a whole finished sequence, `Decode(ids)` is still the call.

## Output shaped like a Go struct

[`apps/examples/structured/main.go`](../apps/examples/structured/main.go) derives a JSON Schema from a
struct's `json` tags and constrains generation to it. A field is required unless it is a pointer
or has `omitempty`:

```go
type Person struct {
	Name  string   `json:"name"`
	Age   int      `json:"age"`
	Langs []string `json:"langs"`
	Email string   `json:"email,omitempty"` // omitempty (or a pointer) makes a field optional
}
```

The constraint is a logit mask. At every step, `Masker.Process` sets every token that would
break the schema to −∞, so an invalid token cannot be sampled at all; nothing is retried.
`StopWhenComplete` ends generation at the first complete document. The stop ids, from
`Template.StopIDs`, are the model's end-of-sequence and end-of-turn tokens and the template's own
stop markers, which the masker allows only once the document is complete:

```go
	// The stop ids end generation; the masker allows them only once the document is complete.
	stop := tmpl.StopIDs(tok)
```

```go
	g, err := constrain.GrammarFromStruct(Person{}) // struct -> JSON Schema -> grammar
	check(err, "grammar")
	mask := constrain.NewMasker(g, constrain.TokenBytes(m.Config().VocabSize, tok.TokenText), stop).StopWhenComplete()

	ch, gen := m.Generate(context.Background(), ids, 128, decoder.SamplingParams{LogitProcessor: mask.Process, StopIDs: stop})
	var out []int
	for id := range ch {
		out = append(out, id)
	}
	check(gen.Err(), "generate")
	raw, err := tok.Decode(out)
	check(err, "decode")

	var p Person
	check(json.Unmarshal([]byte(raw), &p), "unmarshal") // the shape is guaranteed; a value can still be wrong
	fmt.Printf("%+v\n", p)
```

**What is guaranteed is the shape**: the keys, which are required, and each value's JSON type (pointer
fields `*T` are optional and accept JSON `null` alongside `T`), with
an `int8`/`int16`/`int32` or `uint8`/`uint16`/`uint32` field held to its range so `json.Unmarshal`
cannot overflow it. **What is not** is the magnitude of an `int`, `int64`, `uint` or `uint64` field
(a 20-digit number makes `json.Unmarshal` return an error), and that the values are correct. The
model can still fill in the wrong name. `GrammarFromStruct` refuses a type it cannot describe:
a `map` field (open key sets cannot be expressed as a closed-object grammar), a recursive type, a
struct with no exported fields, a string field tagged `,string`, and a type of any kind with its own
`UnmarshalJSON` (except `time.Time` and `json.RawMessage`, which map to a string). A type that decodes
through `UnmarshalText` maps to a string, a number or bool field tagged `,string` to a string, and an
embedded pointer to an unexported struct is skipped.

## Output shaped like a JSON Schema

`constrain.JSONSchema` compiles a schema you already have.
[`apps/examples/confidence/main.go`](../apps/examples/confidence/main.go) uses this one:

```go
const schema = `{"type":"object","additionalProperties":false,"required":["category","urgent","orders"],"properties":{
  "category":{"enum":["billing","technical","shipping","other"]},
  "urgent":{"type":"boolean"},
  "orders":{"type":"integer"}}}`
```

```go
	g, err := constrain.JSONSchema([]byte(schema))
	check(err, "schema")
```

The supported subset:

- objects, with required and optional properties and `additionalProperties: false`;
- arrays, with `items`, `minItems` and `maxItems`;
- `string`, `number`, `integer`, `boolean` and `null`;
- an integer's `minimum`, `maximum`, `exclusiveMinimum` and `exclusiveMaximum` (each within
  ±10^18), and the same four on a `number`, which is then written as a plain decimal of at most 15
  digits with no exponent (`minimum: 0` alone leaves it free);
- `allOf`, merged into one schema when it is compiled, and `not` around a type, an `enum` or a
  `const`;
- a string's `minLength` and `maxLength`, counted in characters, and `pattern`, a regular expression
  in the RE2 syntax that matches anywhere in the string unless anchored with `^` and `$`. A
  string held to one of these is written as valid UTF-8 with the short escapes only (`\n`, `\"`,
  …, never `\u`). A pattern RE2 cannot parse (lookaround, a backreference), one with `\b` or a
  multi-line anchor, and one whose automaton passes 1,024 states are refused;
- a string's `format`, held for `date`, `time`, `date-time`, `uuid`, `ipv4` and `email` (any other
  format is an annotation, so the string stays free);
- `enum` and `const`;
- `$defs` (or `definitions`) with a `$ref` into the same document, which may be recursive: the
  grammar follows a recursive reference down to its nesting limit;
- `type` as a list, and `anyOf` or `oneOf` between alternatives a value's first character tells
  apart (a string or `null`, a number or a string, an object or `null`);
- `anyOf` or `oneOf` between objects, with a `discriminator` or without: the keys and values
  written so far decide which alternatives the object can still be;
- nesting, to 64 levels.

An object may have up to 256 properties, an enum up to 1,024 values and a union up to 64
alternatives (whose objects declare up to 64 properties between them). A keyword or shape outside
the subset is an error from `JSONSchema`, so a constraint that could not be enforced is never
silently dropped: `multipleOf`, `if` and an `allOf` whose branches no value fits are refused, as are a union whose alternatives the grammar cannot tell
apart (two arrays with different `items`) and a `oneOf` whose alternatives are not shown to
exclude each other. [`docs/server.md`](server.md), under "What a `json_schema` may contain", has
the whole list. A property-based test in `constrain` checks that every constrained generation
validates against its schema.

## How sure was it: `CaptureConfidence`

The same example turns on confidence capture on the masker, then asks for it per field once
generation is done:

```go
	mask := constrain.NewMasker(g, constrain.TokenBytes(m.Config().VocabSize, tok.TokenText), stop).
		StopWhenComplete().CaptureConfidence(constrain.ConfidenceOptions{})
```

```go
	fields, err := mask.FieldConfidence(out)
	check(err, "confidence")
	for _, f := range fields {
		fmt.Printf("%-10s %-12s confidence %.2f", f.Path, f.Value, f.Confidence)
		if f.Distribution != nil {
			fmt.Printf("  %v", f.Distribution)
		}
		fmt.Println()
	}
```

For each enum, boolean and integer field, `FieldConfidence` reports the model's probability over
the values the schema allowed, at the position that decided the value. A low number is wrong
more often ([measurement](measurements/confidence-c0-2026-09-27.md)), which makes it useful for
routing, such as "ask a person below 0.7".

It is **not** the probability that the value is right, and it is **not calibrated**: 0.9 does
not mean right nine times in ten. [server.md](server.md) has the full description; the server
exposes the same numbers with `"goinfer_confidence": true`.

## An image in, a struct out (GLM-OCR)

[`apps/examples/invoice/main.go`](../apps/examples/invoice/main.go) reads a scanned invoice into a Go struct. The struct is the one source
for both halves of the request: `constrain.TemplateFromStruct(Invoice{})` is the prompt, because GLM-OCR is prompted for extraction
with a JSON *template* (an object of blank values) and not a JSON Schema, and `constrain.GrammarFromStruct(Invoice{})` is the
guarantee. Type the amounts as numbers (`float64`, `int`): the model answers a numeric column with a bare number, and a
string-typed field would leave the grammar only whitespace to emit (see `docs/server.md`). The image reaches the decoder through
`multimodal.QwenPreprocess`, `multimodal.LoadGlmOcrTower` and `Model.GenerateQwenVL`, with the image block spliced into the
prompt by `multimodal.SpliceImageBlock`. Needs the GLM-OCR checkpoint (`zai-org/GLM-OCR`, about 2.7 GB); about a minute and a half
on a CPU. Over HTTP the same request is an `image_url` part plus `response_format` (`docs/server.md`); in the terminal it is
`goinfer-chat --model ~/models/glm-ocr --image invoice.png --schema invoice.schema.json`.

## Closing a model

`defer m.Close()` is the right way to finish, and it is safe while a generation is still running:

- `Close` cancels every generation in flight (`Generate`, `Session.Generate`, the speculative calls),
  waits for each to stop, and only then releases the weights and the GPU. A generation it ends has
  its channel closed and `Generation.Err()` reports `decoder.ErrClosed`; a generation you cancelled
  yourself through its `ctx` still reports your `ctx` error.
- It does not matter whether you are still reading the channel: a generation blocked on sending its
  next token is cancelled too. `Close` can wait as long as one decode step or one prefill chunk.
- A generation started after `Close` is refused: the channel is already closed, with no token, and
  `Err()` is `decoder.ErrClosed`. A second `Close` returns nil.
- Do not call `Close` from inside a callback a generation runs (a `LogitProcessor`, a drafter): it
  would wait for the generation that is calling it.
- The calls that read the weights for you are guarded the same way: `HiddenLast`, `PromptHidden`,
  `PromptHiddenAll`, `PromptHiddenMany`, `PromptLogitsMany`, `ForwardCapture`,
  `OutputEmbeddingRow`, `NewBlockSpec` and `LoadAdapter`. One running at `Close` is cancelled (or
  waited for, when it takes no context) and one made afterward returns `decoder.ErrClosed`.
- Not guarded: the accessors that return slices of the weights (`Weights`, `Layer(l).MLAWeights` and
  the like) hand out views of the file mapping, which is gone after `Close`; keep them only while
  the model is open. `Config`, `Dims`, `Quant`, `NewCache` and `NewSession` only read the config or
  allocate, and still work afterward.

## Errors and logging

`decoder.Load` refuses a model you can branch on with `errors.Is`: `decoder.ErrUnsupportedModel`, `decoder.ErrUnknownQuant`,
`decoder.ErrUnknownBackend`, and `decoder.ErrWontFitResident` for one the fit guard turned away.

The library says what it decided (a context capped, a path declined, a fallback taken) as plain lines on stderr. To take them instead,
call `decoder.SetLogger` with a `*slog.Logger`: each message becomes a record at debug, info or warn, attributed to the line that wrote it,
and nothing reaches stderr. It covers `decoder` and the GPU backends. It does not cover the banner and request log of a server embedded
with `server.NewHandler`, or `pull`'s download progress.

## What v1.0 will bind

goinfer is pre-1.0, so any of this can still change. Which surfaces the v1.0 tag will hold to
semver was decided on 2026-08-18 in [api-tiers.md](api-tiers.md). Its Hard tier covers the core
primitives this page uses from `decoder`, `tokenizer`, `chat` and `constrain`:

- `decoder.Load`, `decoder.DefaultOptions`, `decoder.Options` (with `Quant` and `LoRA`),
  `Model.Generate`, `Close`, `Config` and `NewSession`, `decoder.Session`, `decoder.SamplingParams`,
  `decoder.Generation` (`Err`) and `decoder.ErrClosed`;
- `tokenizer.Load`, `tokenizer.LoadGGUF`, and the `tokenizer.Tokenizer` methods used here (`Encode`,
  `EncodeSegments`, `Decode`, `NewStream` and `Stream`'s `Write` and `Flush`, `TokenText`, `TokenID`,
  `Has`, `Special`, `ChatTemplate`);
- `chat.Detect`, `chat.DetectFor`, `chat.Meta`, `chat.ErrUnknownTemplate`, `chat.Template`'s `Render`,
  `RenderSegments`, `StopIDs` and `PrepareTokenizer`, and the `chat.Turn` and `chat.Stops` types;
- from `constrain`: `NewMasker`, `Masker`'s `Process` and `StopWhenComplete`, `TokenBytes`,
  `SchemaFromStruct`, `GrammarFromStruct`, `TemplateFromStruct` and `JSONSchema`.

The surfaces listed under Experimental in [api-tiers.md](api-tiers.md) — `infer`, the GPU backend
submodules, `CaptureConfidence` and `FieldConfidence`, `multimodal` and `Model.GenerateQwenVL`,
`decoder.SetLogger`, `decoder.SamplingParamsFor`, `Load`'s error kinds (`ErrUnsupportedModel`,
`ErrUnknownQuant`, `ErrUnknownBackend`, `ErrBackendDeclined`, `ErrWontFitResident`),
`Tokenizer.PreTokenizerDecline`, and `Template.Stops` — may still move between minor releases.

## Run the examples

```bash
go run ./apps/examples/chat       ~/models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf "Name two sorting algorithms and their cost"
go run ./apps/examples/session    ~/models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf "Name a sorting algorithm." "How fast is it?"
go run ./apps/examples/search     <embedding model> <chat model> "reset a password" "first document" "second document"
go run ./apps/examples/embed      ~/models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf "Reverse a string in Go"
go run ./apps/examples/structured ~/models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf "Ann Lee, 34, writes Go and Rust"
go run ./apps/examples/confidence ~/models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf "I was charged twice for order #123. - Ann"
go run ./apps/examples/invoice    ~/models/glm-ocr testdata/glm_ocr/invoice.png    # GLM-OCR checkpoint, not a GGUF
```

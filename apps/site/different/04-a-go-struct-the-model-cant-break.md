---
title: "A Go struct the model can't break"
area: "Structured output"
order: 4
summary: "Give goinfer a Go struct and the model can only write JSON that fits it, so json.Unmarshal parses it. It fixes the shape, not whether the values are right."
stand: "goinfer turns a Go struct's json tags into a grammar and holds the model to it while it writes. The output is always the struct's shape. What each field says is still the model's."
measured: 2026-09-02
reviewed: 2026-12-21
facts:
  - {label: "output", value: "always the struct's shape, so json.Unmarshal parses it"}
  - {label: "not guaranteed", value: "that a value is true, or that a 64-bit integer fits"}
  - {label: "cost of the mask", value: "1.21x a 6.2 ms decode step, on one PC, for one document"}
  - {label: "a parse rate on a real model", value: "not measured"}
doesnt:
  - title: "It doesn't check what the values say."
    text: "The grammar knows a field is a string or an integer, not whether it is correct. An age of 412 fits an int. Free text inside a string is the model's own. A special control token that is not a stop token can also appear there as plain text: a known audit finding, deferred and not fixed."
  - title: "It doesn't bound 64-bit integers from a Go struct."
    text: "GrammarFromStruct bounds int8, int16, int32, uint8, uint16 and uint32 fields to their exact Go ranges and stops unsigned fields from going negative, while int, int64, uint and uint64 carry no upper bound — so a 20-digit integer can still make json.Unmarshal return an overflow error. In an explicit JSON Schema, integer and number minimum, maximum, exclusiveMinimum and exclusiveMaximum are enforced."
  - title: "It doesn't take every schema."
    text: "Supported: objects (up to 256 properties, additionalProperties false), arrays with items, minItems and maxItems, string (with minLength, maxLength, RE2 pattern, and format for date, time, date-time, uuid, ipv4 and email), number and integer (with minimum, maximum, exclusiveMinimum and exclusiveMaximum), boolean, null, enum and const (up to 1,024 entries), allOf, not (over a type or literals), $defs or definitions with a local $ref (recursive ones cut at 64 levels), and alternatives (a type list, anyOf, oneOf) told apart by a value's first character or an object's keys and values. Anything outside that subset (if/then/else, multipleOf, uniqueItems, additionalProperties other than false, external $ref, lookaround or backreference patterns, or nesting past 64) is a compile error, not a silent skip."
  - title: "It doesn't take every Go type."
    text: "Maps, interfaces and self-referential Go struct types are refused (write recursive shapes as a JSON Schema with $ref instead), as is a type with its own UnmarshalJSON other than time.Time and json.RawMessage (types implementing encoding.TextUnmarshaler map to string). Only json tags are read, so a struct has no way to say 'one of these three strings'; for that, write the schema by hand. A pointer field is optional, and its schema does not include null."
  - title: "It can't finish a document the token budget won't fit."
    text: "The grammar holds the model to valid prefixes; it does not make it hurry. If generation stops at the request's token limit (max_tokens) before the closing brace, you get a valid prefix that will not parse. The server reports that stop as finish_reason length."
figures:
  - {text: "1.299 ms/step", source: "docs/QUEUE.md"}
  - {text: "1.21×", source: "docs/QUEUE.md"}
  - {text: "1.18×", source: "docs/QUEUE.md"}
  - {text: "1.72×", source: "docs/QUEUE.md"}
  - {text: "6.2 ms", source: "docs/QUEUE.md"}
  - {text: "7.4 ms", source: "docs/QUEUE.md"}
  - {text: "151,936", source: "docs/QUEUE.md"}
  - {text: "96.88%", source: "docs/QUEUE.md"}
  - {text: "1.65×", source: "docs/QUEUE.md"}
  - {text: "3000", source: "constrain/constrain_test.go"}
  - {text: "200", source: "constrain/schema_test.go"}
sources:
  - "constrain"
  - "docs/QUEUE.md"
  - "docs/server.md"
  - "README.md"
  - "apps/examples/confidence"
---
## The problem

Ask a language model for JSON and you usually get JSON. Usually. Sometimes there is a trailing comma, a key spelled differently, a number where you wanted a string, or a sentence of chat before the opening brace. Go's `json.Unmarshal` rejects each of these. The common answer is a retry loop: parse, fail, ask again, and hope. That costs time, and it never becomes a guarantee.

## What goinfer does

You give `infer.GenerateStruct` (or the lower-level `constrain` package) your Go struct type. goinfer reads the type and its `json` tags, derives a JSON Schema, and compiles the schema into a grammar. A model writes one token at a time (a token is a word or a piece of one). While it writes, goinfer removes every next token that would take the output outside that grammar. This is the complete program from the project's [README](https://github.com/townsendmerino/goinfer/blob/main/README.md):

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

Underneath, `infer.GenerateStruct` builds a `constrain.Masker` and attaches it to `decoder.SamplingParams`. You can drive that layer directly — for example in [`apps/examples/confidence`](https://github.com/townsendmerino/goinfer/blob/main/apps/examples/confidence/main.go), which uses a hand-written schema and turns on per-field confidence ([How sure was it?](/different/02-how-sure-was-it/)). This is its generation half, unchanged:

```go
g, err := constrain.JSONSchema([]byte(schema))
check(err, "schema")
mask := constrain.NewMasker(g, constrain.TokenBytes(m.Config().VocabSize, tok.TokenText), stop).
	StopWhenComplete().CaptureConfidence(constrain.ConfidenceOptions{})

ch, gen := m.Generate(context.Background(), ids, 128, decoder.SamplingParams{LogitProcessor: mask.Process, StopIDs: stop})
var out []int
for id := range ch {
	out = append(out, id)
}
check(gen.Err(), "generate")
```

To see what a struct becomes, `constrain.SchemaFromStruct` returns the schema itself. The package's tests check this exact output (`ExampleSchemaFromStruct`), for a `Person` with `Name`, `Age` and an `Email string` tagged `json:"email,omitempty"`:

```json
{"additionalProperties":false,"properties":{"age":{"type":"integer"},"email":{"type":"string"},"name":{"type":"string"}},"required":["name","age"],"type":"object"}
```

Fields without `omitempty`, and not pointers, are required. `omitempty` and pointer fields are optional.

## How it works

At each step the model gives every token in its vocabulary a score. The Qwen2.5 models have 151,936 tokens. `Masker.Process` runs before the sampler, the step that picks the next token from those scores. For each token it asks the grammar whether that token's bytes keep the output a valid start of a document that fits the schema. If not, the token's score becomes minus infinity, so the sampler cannot pick it. Nothing is retried; the bad token is unreachable.

The grammar works on bytes, so a token that spans structure, like a closing quote and brace together, is judged correctly. Keys are matched against the properties not yet written, each at most once, in any order. The end-of-sequence token stays blocked until the document is complete, and `StopWhenComplete` then ends generation at the first complete document.

A schema keyword the compiler cannot enforce is an error when you build the grammar, so you never believe a constraint is in force when it is not.

## What was measured

No record in the repo measures a parse rate on a real model. Nothing was counted as "N answers, N parsed". What does exist is tests of the grammar itself. They drive the masker with random choices over a small made-up vocabulary, not a model, and assert that it never dead-ends and that the output is valid:

<table>
<thead><tr><th>what</th><th>what it asserts</th><th>where</th></tr></thead>
<tbody>
<tr><td>5 schemas, 200 random generations each</td><td>output parses and conforms, checked by an independent validator</td><td><code>TestSchema_propertyValidates</code></td></tr>
<tr><td>a struct with nested and optional fields, 200 generations</td><td>output unmarshals into the struct with unknown fields disallowed</td><td><code>TestGrammarFromStruct_roundTrip</code></td></tr>
<tr><td>3000 random walks over the plain JSON grammar</td><td>every finished document is valid per <code>encoding/json</code></td><td><code>TestConstrainedDecode_alwaysValidJSON</code></td></tr>
</tbody>
</table>

The cost of the mask was measured once, on 2026-09-02. It is recorded in the project's work queue, [`docs/QUEUE.md`](https://github.com/townsendmerino/goinfer/blob/main/docs/QUEUE.md), in the entry on the cost of constrained decoding. The mask work is the same size whatever the model is. Timed at every step of a 17-token JSON document, with a 151,936-token vocabulary, it averaged 1.299 ms/step.

The record compares that with a decode step, the time to produce one token, for a 1.5B model (Qwen2.5-Coder-1.5B, 8-bit weights) held on the GPU of the Linux PC (Ryzen 7 3700X, RTX 2070 SUPER 8 GB). The record does not say which machine timed the mask itself. That step took 6.2 ms at the 64th token of context and 7.4 ms at the 512th. With the mask, constrained decoding took 1.21× the unconstrained time at 6.2 ms per step, and 1.18× at 7.4 ms. The slowest single grammar state would give at most 1.72×. That is an upper bound, not a typical step.

A large part of that came from one fix. Inside a JSON string, 96.88% of the vocabulary's tokens hold no quote, backslash or control byte. Those tokens are always allowed there and leave the grammar where it was, so goinfer answers them with one bit test instead of checking each byte against the grammar.

The record also says where this stops holding. One PC, one vocabulary and one small struct were timed. The mask does not get cheaper for a faster model, so against a step of about 2 ms it would be about 1.65×. And it left two costs unmeasured, both with one cause: a request that runs a mask like this one skips some faster decode paths. On setups that use those paths, the real cost is higher than these ratios.

## Use it

```sh
go get github.com/townsendmerino/goinfer/infer@latest
```

Import `github.com/townsendmerino/goinfer/infer` for `infer.Open` and `infer.GenerateStruct[T]` (`apps/examples/chat`), or `go get github.com/townsendmerino/goinfer/decoder@latest github.com/townsendmerino/goinfer/tokenizer@latest` and import `github.com/townsendmerino/goinfer/constrain` for direct `Masker` control (`apps/examples/structured`, `apps/examples/confidence`). From a clone of the repo:

```sh
go run ./apps/examples/confidence ~/models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf "I was charged twice for order #123. - Ann"
```

The chat demo takes a schema file with `--schema` (from the README: `go run ./demo/chat --model … --schema person.schema.json`). The HTTP server, `goinfer-serve`, takes the same schema subset in a request's `response_format`, as `{"type":"json_schema", …}`. That path has no Go struct in it, so it takes a schema. Sketch, not run: a Go client can call `constrain.SchemaFromStruct(Person{})` and send those bytes as the `schema`.

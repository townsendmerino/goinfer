// Package goinfer is open-weight LLM inference in pure Go. This root package holds no code: it names the packages a
// program imports, so that `go get github.com/townsendmerino/goinfer@latest` resolves.
//
//   - infer is the short path: it opens a model with its tokenizer and chat template, answers a conversation, and fills
//     in a Go struct.
//   - decoder loads a checkpoint (Load, with DefaultOptions for the binaries' settings) and generates tokens.
//   - tokenizer encodes and decodes text, and EncodeSegments keeps a chat template's markers apart from user text.
//   - chat renders a model's chat template (DetectFor) and parses its tool calls.
//   - constrain restricts generation to a grammar: JSON Schema, a Go struct's shape, or a tool call.
//   - server serves the OpenAI- and Anthropic-compatible HTTP API from inside a Go program.
//
// The core module is pure Go and runs on the CPU out of the box. Link an optional GPU backend by blank-importing its
// submodule: `_ "github.com/townsendmerino/goinfer/backend/metal"` (registers on darwin, no-op elsewhere),
// `_ "github.com/townsendmerino/goinfer/backend/cuda"` built with `-tags cuda` (cgo-free), or
// `_ "github.com/townsendmerino/goinfer/backend/webgpu"` built with `CGO_ENABLED=1 -tags gpu`.
//
// docs/use-from-go.md walks through a whole program; docs/api-tiers.md lists the names v1.0 holds stable.
package goinfer

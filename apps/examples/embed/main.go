// Command embed is the smallest complete goinfer program: load a GGUF, render a chat prompt,
// generate, print. It exists because a cold-user run reached this API only by probing pkg.go.dev
// URLs for an HTTP 200 — there was no "use it as a library" example to copy
// (docs/measurements/cold-user-2026-09-06.md, scenario C).
//
// Kept short on purpose: 40 lines was the scenario's own bar, and a longer example would stop
// being the thing you can read in one sitting. CI builds and vets it, so it cannot rot into the
// state the README's `constrain` snippet was in — referencing identifiers that do not exist.
//
//	go run ./apps/examples/embed ~/models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf "Reverse a string in Go"
package main

import (
	"context"
	"fmt"
	"os"

	"github.com/townsendmerino/goinfer/chat"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/tokenizer"
)

func main() {
	if len(os.Args) < 3 {
		fmt.Fprintln(os.Stderr, "usage: embed <model.gguf> <prompt>")
		os.Exit(2)
	}
	path, prompt := os.Args[1], os.Args[2]

	// DefaultOptions is what goinfer-serve and goinfer-chat load with (int4 weights, an f16 CPU KV cache for most
	// families, and more), so at temperature 0 this answers as they do. A zero Options loads f32 weights and an f32 cache.
	//
	// Load takes the PATH TO THE .gguf FILE (or a directory of safetensors) — not a directory
	// containing one, which is the guess a cold reader makes from the parameter name.
	m, err := decoder.Load(path, decoder.DefaultOptions())
	check(err, "load")
	defer m.Close()

	tok, err := tokenizer.Load(path)
	check(err, "tokenizer")
	if d := tok.PreTokenizerDecline(); d != "" {
		fmt.Fprintln(os.Stderr, "!! tokenizer:", d)
	}

	ids, stop, err := buildPrompt(tok, prompt)
	check(err, "encode")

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
}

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

func check(err error, what string) {
	if err != nil {
		fmt.Fprintln(os.Stderr, what+":", err)
		os.Exit(1)
	}
}

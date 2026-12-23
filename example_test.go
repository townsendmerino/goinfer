package goinfer_test

import (
	"context"
	"fmt"
	"log"

	"github.com/townsendmerino/goinfer/chat"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// Load a GGUF with the settings goinfer-serve uses, render one user turn through the checkpoint's own chat template, and
// print the greedy reply. The path is the model file itself, not its directory.
func Example() {
	const path = "qwen2.5-0.5b-instruct-q8_0.gguf"
	m, err := decoder.Load(path, decoder.DefaultOptions())
	if err != nil {
		log.Fatal(err)
	}
	defer m.Close()
	tok, err := tokenizer.Load(path)
	if err != nil {
		log.Fatal(err)
	}
	tmpl, err := chat.DetectFor(tok)
	if err != nil {
		log.Fatal(err)
	}
	ids, err := tok.EncodeSegments(tmpl.RenderSegments("", []chat.Turn{{Role: "user", Content: "Say hello."}}), false)
	if err != nil {
		log.Fatal(err)
	}
	stream := tok.NewStream()
	out, gen := m.Generate(context.Background(), ids, 64, decoder.SamplingParams{StopIDs: tmpl.StopIDs(tok)})
	for id := range out {
		s, err := stream.Write(id)
		if err != nil {
			log.Fatal(err)
		}
		fmt.Print(s)
	}
	fmt.Print(stream.Flush())
	if err := gen.Err(); err != nil {
		log.Fatal(err)
	}
}

// DefaultOptions is the settings goinfer-serve loads with; a zero decoder.Options loads f32 weights instead.
func Example_defaultOptions() {
	o := decoder.DefaultOptions()
	fmt.Println(o.Backend, o.Quant, o.KVQuant)
	// Output: auto int4 auto
}

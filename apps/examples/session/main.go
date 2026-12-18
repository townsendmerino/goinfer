// Command session holds a conversation with package infer: each turn runs only the tokens that are new. docs/use-from-go.md
// walks through it.
//
//	go run ./apps/examples/session ~/models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf "Name a sorting algorithm." "How fast is it?"
package main

import (
	"context"
	"fmt"
	"os"

	"github.com/townsendmerino/goinfer/infer"
)

func main() {
	if len(os.Args) < 3 {
		fmt.Fprintln(os.Stderr, "usage: session <model> <message>...")
		os.Exit(2)
	}
	ctx := context.Background()
	m, err := infer.Open(ctx, os.Args[1])
	check(err)
	defer m.Close()

	s := m.NewSession("Answer briefly.")
	for _, message := range os.Args[2:] {
		r, err := s.Chat(ctx, message, infer.Options{MaxTokens: 200}) // or s.StreamChat
		check(err)
		fmt.Printf("%s\n(%d prompt tokens reused)\n", r.Text, r.Reused)
	}
}

func check(err error) {
	if err != nil {
		fmt.Fprintln(os.Stderr, "session:", err)
		os.Exit(1)
	}
}

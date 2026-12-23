// Command chat is the short way in: package infer opens a model with its tokenizer and chat template, streams an
// answer, then fills in a Go struct from it. docs/use-from-go.md walks through it; the embed and structured examples
// show the same work done with the packages underneath.
//
//	go run ./apps/examples/chat ~/models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf "Name two sorting algorithms and their cost"
package main

import (
	"context"
	"fmt"
	"os"

	"github.com/townsendmerino/goinfer/chat"
	"github.com/townsendmerino/goinfer/infer"
)

type Algorithms struct {
	Items []struct {
		Name string `json:"name"`
		Cost string `json:"cost"`
	} `json:"items"`
}

func main() {
	if len(os.Args) < 3 {
		fmt.Fprintln(os.Stderr, "usage: chat <model> <question>")
		os.Exit(2)
	}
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

	turns = append(turns,
		chat.Turn{Role: "assistant", Content: answer},
		chat.Turn{Role: "user", Content: "List those algorithms as JSON: items, each with name and cost."})
	list, err := infer.GenerateStruct[Algorithms](ctx, m, "Answer briefly.", turns, infer.Options{MaxTokens: 200})
	check(err)
	for _, a := range list.Items {
		fmt.Printf("%s: %s\n", a.Name, a.Cost)
	}
}

func check(err error) {
	if err != nil {
		fmt.Fprintln(os.Stderr, "chat:", err)
		os.Exit(1)
	}
}

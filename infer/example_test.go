package infer_test

import (
	"context"
	"fmt"
	"log"

	"github.com/townsendmerino/goinfer/infer"
)

func ExampleOpen() {
	ctx := context.Background()
	m, err := infer.Open(ctx, "qwen2.5-0.5b-instruct-q8_0.gguf")
	if err != nil {
		log.Fatal(err)
	}
	defer m.Close()

	for piece, err := range m.StreamChat(ctx, "Answer briefly.", infer.User("Name two sorting algorithms."), infer.Options{MaxTokens: 200}) {
		if err != nil {
			log.Fatal(err)
		}
		fmt.Print(piece)
	}
	fmt.Println()
}

func ExampleModel_NewSession() {
	ctx := context.Background()
	m, err := infer.Open(ctx, "qwen2.5-0.5b-instruct-q8_0.gguf")
	if err != nil {
		log.Fatal(err)
	}
	defer m.Close()

	s := m.NewSession("Answer briefly.")
	for _, msg := range []string{"Name a sorting algorithm.", "What is its time complexity?"} {
		r, err := s.Chat(ctx, msg, infer.Options{MaxTokens: 200})
		if err != nil {
			log.Fatal(err)
		}
		fmt.Println(r.Text)
	}
}

func ExampleModel_EmbedQuery() {
	ctx := context.Background()
	m, err := infer.Open(ctx, "qwen3-embedding-0.6b-q8_0.gguf")
	if err != nil {
		log.Fatal(err)
	}
	defer m.Close()

	q, err := m.EmbedQuery(ctx, "reset a password")
	if err != nil {
		log.Fatal(err)
	}
	docs, err := m.Embed(ctx, "Use Account Settings to reset your password.", "Quarterly revenue grew 12%.")
	if err != nil {
		log.Fatal(err)
	}
	var sim float32
	for i := range q {
		sim += q[i] * docs[0][i]
	}
	fmt.Printf("%.3f\n", sim)
}

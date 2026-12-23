// Command search ranks documents against a query with package infer, first by embedding and then by reranking.
// docs/use-from-go.md walks through it.
//
//	go run ./apps/examples/search qwen3-embedding-0.6b-q8_0.gguf qwen2.5-1.5b-instruct-q4_k_m.gguf "reset a password" "..." "..."
package main

import (
	"context"
	"fmt"
	"os"

	"github.com/townsendmerino/goinfer/infer"
)

func main() {
	if len(os.Args) < 5 {
		fmt.Fprintln(os.Stderr, "usage: search <embedding model> <chat or reranking model> <query> <document>...")
		os.Exit(2)
	}
	ctx := context.Background()
	query, docs := os.Args[3], os.Args[4:]

	embedder, err := infer.Open(ctx, os.Args[1]) // an embedding GGUF, or an encoder's safetensors directory
	check(err)
	qvec, err := embedder.EmbedQuery(ctx, query)
	check(err)
	vecs, err := embedder.Embed(ctx, docs...)
	check(err)
	for i, v := range vecs {
		fmt.Printf("%.3f  %s\n", dot(qvec, v), docs[i]) // unit vectors: the dot product is the cosine similarity
	}
	check(embedder.Close())

	m, err := infer.Open(ctx, os.Args[2])
	check(err)
	defer m.Close()
	ranked, err := m.Rerank(ctx, query, docs)
	check(err)
	for _, r := range ranked { // best first
		fmt.Printf("%.3f  %s\n", r.Score, docs[r.Index])
	}
}

func dot(a, b []float32) (sum float32) {
	for i := range a {
		sum += a[i] * b[i]
	}
	return sum
}

func check(err error) {
	if err != nil {
		fmt.Fprintln(os.Stderr, "search:", err)
		os.Exit(1)
	}
}

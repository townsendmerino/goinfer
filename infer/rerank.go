package infer

import (
	"context"
	"errors"
	"fmt"
	"strings"

	"github.com/townsendmerino/goinfer/internal/decide"
)

// RerankScore is one document's place in a Rerank result.
type RerankScore struct {
	Index int     // the document's position in the call
	Score float64 // how well it answers the query, between 0 and 1
}

// Rerank orders documents by how well each answers the query, best first, equal scores in their given order. It is what
// POST /v1/rerank does: the score is the model's probability of "yes" against "no" to whether the document meets the
// query, from one prefill per document with the query's part shared, and nothing is decoded. The scores order one call's
// documents; they are not calibrated probabilities. A Qwen3-Reranker is trained for this prompt, and any instruct model
// can be asked.
//
// It fails when a prompt does not fit the model's context.
func (m *Model) Rerank(ctx context.Context, query string, documents []string) ([]RerankScore, error) {
	if m.enc != nil {
		return nil, ErrEmbeddingOnly
	}
	if strings.TrimSpace(query) == "" {
		return nil, errors.New("infer: Rerank needs a query")
	}
	rr, err := m.reranker()
	if err != nil {
		return nil, fmt.Errorf("infer: this model cannot rerank: %w", err)
	}
	limit := m.dec.Config().MaxPositions
	prompts := make([][]int, len(documents))
	for i, d := range documents {
		if prompts[i], err = rr.Prompt(query, d); err != nil {
			return nil, fmt.Errorf("infer: document %d: %w", i, err)
		}
		if n := len(prompts[i]); limit > 0 && n >= limit {
			return nil, fmt.Errorf("infer: document %d: its prompt, the query included, is %d tokens and the context is %d", i, n, limit)
		}
	}
	odds, err := rr.LogOdds(ctx, prompts)
	if err != nil {
		return nil, fmt.Errorf("infer: %w", err)
	}
	scores := make([]RerankScore, len(odds))
	for k, i := range decide.Rank(odds) {
		scores[k] = RerankScore{Index: i, Score: decide.Relevance(odds[i])}
	}
	return scores, nil
}

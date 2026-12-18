package infer

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sync"

	"github.com/townsendmerino/aikit/v2/embed"
	"github.com/townsendmerino/aikit/v2/encoder"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/embeddinggemma2"
	"github.com/townsendmerino/goinfer/pull"
)

// ErrEmbeddingOnly reports a call to generate or rerank on a Model that holds an embedding encoder.
var ErrEmbeddingOnly = errors.New("infer: this checkpoint is an embedding encoder: it has Embed and no text generation")

// Embed returns one vector of unit length per input, so the dot product of two is their cosine similarity. They are the
// vectors POST /v1/embeddings gives for documents: an encoder checkpoint pools as it was trained to, and a decoder gives
// its final hidden state at the last token, which means something only for one trained as an embedder (Qwen3-Embedding).
//
// The inputs are embedded as documents. A model trained with an instruction for queries needs it written before the
// query's text: its model card has the wording. An input over the model's own token limit is cut to it, or refused by
// EmbeddingGemma 2; an empty input to a decoder is an error.
func (m *Model) Embed(ctx context.Context, inputs ...string) ([][]float32, error) {
	var vecs [][]float32
	var err error
	if m.enc != nil {
		vecs, err = m.enc.embed(ctx, inputs)
	} else {
		vecs, _, err = m.embedder().EncodeBatchCountedContext(ctx, inputs, make([]bool, len(inputs)), 0)
	}
	if err != nil {
		return nil, fmt.Errorf("infer: %w", err)
	}
	for _, v := range vecs {
		embed.L2Normalize(v)
	}
	return vecs, nil
}

// textEncoder is an embedding encoder with the lock that keeps close from unmapping weights an embed is reading.
type textEncoder struct {
	mu     sync.RWMutex
	closed bool
	encoder.Encoder
}

func (e *textEncoder) embed(ctx context.Context, inputs []string) ([][]float32, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed {
		return nil, decoder.ErrClosed
	}
	vecs := make([][]float32, len(inputs))
	for i, text := range inputs {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		v, err := e.Encode(text, false)
		if err != nil {
			return nil, fmt.Errorf("embed input %d: %w", i, err)
		}
		vecs[i] = v
	}
	return vecs, nil
}

func (e *textEncoder) close() error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed {
		return nil
	}
	e.closed = true
	if c, ok := e.Encoder.(interface{ Close() error }); ok {
		return c.Close()
	}
	return nil
}

// encoderFamily is the embedding encoder a checkpoint directory holds (pull.EncoderLoads), "" for anything else.
func encoderFamily(dir string) string {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return ""
	}
	var c struct {
		ModelType string `json:"model_type"`
	}
	if json.Unmarshal(raw, &c) != nil {
		return ""
	}
	family, err := pull.EncoderLoads(c.ModelType)
	if err != nil {
		return ""
	}
	return family
}

func openEncoder(dir, family, quant string) (*Model, error) {
	var e encoder.Encoder
	var err error
	switch {
	case family == pull.EmbeddingGemma2Family:
		e, err = embeddinggemma2.LoadEncoder(dir)
	case quant == "int8":
		e, err = encoder.LoadQ8(dir)
	default:
		e, err = encoder.Load(dir)
	}
	if err != nil {
		return nil, fmt.Errorf("infer: loading the embedding encoder: %w", err)
	}
	return &Model{enc: &textEncoder{Encoder: e}}, nil
}

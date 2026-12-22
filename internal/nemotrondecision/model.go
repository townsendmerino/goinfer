package nemotrondecision

import (
	"context"
	"fmt"
	"math"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// TokenizerFunc adapts a *tokenizer.Tokenizer to Tokenize (honoring parseSpecial so request text
// cannot inject control tokens).
func TokenizerFunc(tk *tokenizer.Tokenizer) Tokenize {
	return func(text string, parseSpecial bool) ([]int, error) {
		return tk.EncodeSegments([]tokenizer.Segment{{Text: text, Special: parseSpecial}}, false)
	}
}

// Model joins a bidirectional decoder.Model (ministral3 with is_causal=false), its decision.json
// config, and a tokenizer callback.
type Model struct {
	backbone *decoder.Model
	cfg      *Config
	tokenize Tokenize
}

// NewModel creates a Nemotron Decision runner.
func NewModel(backbone *decoder.Model, cfg *Config, tok Tokenize) (*Model, error) {
	if backbone == nil || cfg == nil || tok == nil {
		return nil, fmt.Errorf("nemotrondecision: NewModel needs a backbone, a config, and a tokenizer")
	}
	return &Model{backbone: backbone, cfg: cfg, tokenize: tok}, nil
}

// Answer is one question's scored result in request option order.
type Answer struct {
	ID      string
	Type    string
	Options []string
	Probs   []float64
}

// Result holds all answers for a /v1/systemone request and total input tokens read.
type Result struct {
	Answers     []Answer
	InputTokens int
}

// RequestError marks a client-side request error (4xx).
type RequestError struct{ Err error }

func (e *RequestError) Error() string { return e.Err.Error() }
func (e *RequestError) Unwrap() error { return e.Err }

// Decide encodes the request, runs one bidirectional forward pass per question, reads the final
// hidden state at the readout token, projects only the candidate option rows of lm_head, applies
// temperature scaling, and returns per-option probabilities.
func (m *Model) Decide(ctx context.Context, request []byte) (*Result, error) {
	batches, err := Prepare(request, m.tokenize, m.cfg, 0)
	if err != nil {
		return nil, &RequestError{err}
	}
	hiddenDim := m.backbone.HiddenSize()
	row := make([]float32, hiddenDim)
	res := &Result{Answers: make([]Answer, 0, len(batches))}
	for _, b := range batches {
		hidden, err := m.backbone.PromptHidden(ctx, b.InputIDs)
		if err != nil {
			return nil, err
		}
		temp := m.cfg.TemperatureFor(b.Question.Type)
		logits := make([]float64, len(b.Question.CandidateIDs))
		for i, tokID := range b.Question.CandidateIDs {
			if err := m.backbone.OutputEmbeddingRow(tokID, row); err != nil {
				return nil, fmt.Errorf("nemotrondecision: option %q (token %d): %w", b.Question.Options[i], tokID, err)
			}
			var dot float64
			for j, h := range hidden {
				dot += float64(h) * float64(row[j])
			}
			logits[i] = dot / temp
		}
		res.InputTokens += len(b.InputIDs)
		res.Answers = append(res.Answers, Answer{
			ID:      b.Question.Name,
			Type:    b.Question.Type,
			Options: b.Question.Options,
			Probs:   softmax(logits),
		})
	}
	return res, nil
}

func softmax(logits []float64) []float64 {
	if len(logits) == 0 {
		return nil
	}
	maxV := logits[0]
	for _, v := range logits[1:] {
		if v > maxV {
			maxV = v
		}
	}
	out := make([]float64, len(logits))
	var sum float64
	for i, v := range logits {
		e := math.Exp(v - maxV)
		out[i] = e
		sum += e
	}
	inv := 1.0 / sum
	for i := range out {
		out[i] *= inv
	}
	return out
}

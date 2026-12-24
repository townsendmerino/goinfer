package infer

import (
	"encoding/json"
	"math"
	"testing"

	"github.com/townsendmerino/goinfer/chat"
	"github.com/townsendmerino/goinfer/decoder"
)

func TestGenerateStructWithConfidence_andConstrainedToolVotes(t *testing.T) {
	m := openTiny(t, chatMLTemplate)
	bias := map[int]float32{}
	for _, ws := range []string{" ", "\t", "\r"} {
		if ids, err := m.Tokenizer().Encode(ws, false); err == nil {
			for _, id := range ids {
				bias[id] = -50
			}
		}
	}

	type flags struct {
		A bool  `json:"a"`
		B uint8 `json:"b"`
	}
	val, fields, err := GenerateStructWithConfidence[flags](
		t.Context(),
		m,
		"",
		User("go"),
		Options{
			MaxTokens:         100,
			Sampling:          decoder.SamplingParams{LogitBias: bias},
			CaptureConfidence: &ConfidenceOptions{},
		},
	)
	if err != nil {
		t.Fatalf("GenerateStructWithConfidence: %v", err)
	}
	_ = val
	if len(fields) != 2 {
		t.Fatalf("len(fields) = %d, want 2 (bool + uint8): %+v", len(fields), fields)
	}

	tools := []chat.Tool{
		{
			Name:        "read",
			Description: "read a file",
			Parameters:  json.RawMessage(`{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false}`),
		},
		{
			Name:        "done",
			Description: "finish",
			Parameters:  json.RawMessage(`{"type":"object","properties":{},"additionalProperties":false}`),
		},
	}
	_, calls, votes, err := m.ConstrainedToolVotes(
		t.Context(),
		"",
		User("go"),
		tools,
		Options{
			MaxTokens: 300,
			Sampling:  decoder.SamplingParams{LogitBias: bias},
		},
	)
	if err != nil {
		t.Fatalf("ConstrainedToolVotes: %v", err)
	}
	if len(calls) != 1 || len(votes) != 1 {
		t.Fatalf("calls=%+v votes=%+v, want 1 of each", calls, votes)
	}
	sum := votes[0].Distribution["read"] + votes[0].Distribution["done"]
	if math.Abs(sum-1.0) > 1e-4 {
		t.Fatalf("tool vote distribution sum = %v, want 1.0: %+v", sum, votes[0])
	}
}

package decoder

import (
	"context"
	"math"
	"slices"
	"testing"
)

// vlTurn is one image turn's observable result: the logits decode started from, the streamed tokens, the Generation, and how
// many times the tower ran.
type vlTurn struct {
	logits []float32
	tokens []int
	gen    *Generation
	towers int
}

// runQwenVLTurn runs one Qwen image turn on s (or, with s nil, on m's whole-prompt CPU path) and records its first logits row
// through the sampler's LogitProcessor hook.
func runQwenVLTurn(t *testing.T, m *Model, s *Session, scope KVScope, ids []int, spans []ImageSpan, g qwen35VLGold, maxTokens int) vlTurn {
	t.Helper()
	var r vlTurn
	features := func() ([]float32, [][]float32, error) {
		r.towers++
		return g.ImageFeatures, nil, nil
	}
	sp := SamplingParams{Temperature: 0, LogitProcessor: func(prev []int, logits []float32) {
		if len(prev) == 0 {
			r.logits = slices.Clone(logits)
		}
	}}
	grids := slices.Repeat([][3]int{g.GridTHW[0]}, len(spans))
	ctx := WithKVScope(context.Background(), scope)
	var stream <-chan int
	if s == nil {
		stream, r.gen = m.GenerateQwenVLDeepstackSpans(ctx, ids, spans, features, grids, qwen35VLMerge, g.ImageToken, maxTokens, sp)
	} else {
		stream, r.gen = s.GenerateQwenVLDeepstackSpans(ctx, ids, spans, features, grids, qwen35VLMerge, g.ImageToken, maxTokens, sp)
	}
	for id := range stream {
		r.tokens = append(r.tokens, id)
	}
	if err := r.gen.Err(); err != nil {
		t.Fatalf("image turn: %v", err)
	}
	return r
}

// bitEqual reports whether a and b hold the same float32 bit patterns, and the first index where they differ.
func bitEqual(a, b []float32) (bool, int) {
	if len(a) != len(b) {
		return false, -1
	}
	for i := range a {
		if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
			return false, i
		}
	}
	return true, 0
}

func checkBitEqual(t *testing.T, what string, got, want []float32) {
	t.Helper()
	if ok, i := bitEqual(got, want); !ok {
		if i < 0 {
			t.Fatalf("%s: %d logits, want %d", what, len(got), len(want))
		}
		t.Fatalf("%s: logit %d is %v, the cold run's %v (not bit-identical)", what, i, got[i], want[i])
	}
}

// TestSessionQwenVL_resendReuses is IS-B1's gate on the Gated-DeltaNet hybrid: a byte-identical resend of an image prompt on
// a CPU session restores the state its first turn saved, runs no tower, and starts decode from logits bit-identical to a cold
// run's. Without Keep the checkpoint sits at the prompt's end and keeps that row's logits; with Keep it sits at Keep's cut, and
// the resend prefills only the rows after it, as the cold run's second segment did.
func TestSessionQwenVL_resendReuses(t *testing.T) {
	m, g := loadQwen35VLTiny(t)
	ids := g.InputIDs
	spans := []ImageSpan{{Pos: g.ImageStart, Len: g.NImageTokens, Hash: 0xfeed}}
	const maxTokens = 6
	for _, tc := range []struct {
		name      string
		keep      int
		wantReuse int
	}{
		{"no keep: saved at the prompt's end", 0, len(ids)},
		{"keep: saved at the cut", len(ids) - 3, len(ids) - 3},
	} {
		t.Run(tc.name, func(t *testing.T) {
			scope := KVScope{Keep: tc.keep}
			whole := runQwenVLTurn(t, m, nil, scope, ids, spans, g, maxTokens)
			s := m.NewSession(0)
			cold := runQwenVLTurn(t, m, s, scope, ids, spans, g, maxTokens)
			if tc.keep == 0 {
				checkBitEqual(t, "a cold session turn against the whole-prompt path", cold.logits, whole.logits)
			}
			if !slices.Equal(cold.tokens, whole.tokens) {
				t.Fatalf("cold session turn streamed %v, the whole-prompt path %v", cold.tokens, whole.tokens)
			}
			if cold.gen.PrefillReused != 0 || cold.towers != 1 {
				t.Fatalf("cold turn: reused %d, %d tower calls; want 0 and 1", cold.gen.PrefillReused, cold.towers)
			}
			resend := runQwenVLTurn(t, m, s, scope, ids, spans, g, maxTokens)
			t.Logf("resend: reused %d of %d, restored at %d, saved %v, %d tower calls", resend.gen.PrefillReused, len(ids),
				resend.gen.CheckpointRestored, resend.gen.CheckpointSaved, resend.towers)
			if resend.gen.PrefillReused != tc.wantReuse || resend.gen.CheckpointRestored != tc.wantReuse {
				t.Fatalf("resend reused %d (restored at %d), want %d", resend.gen.PrefillReused, resend.gen.CheckpointRestored, tc.wantReuse)
			}
			if resend.towers != 0 {
				t.Errorf("resend ran the tower %d times; every image lies before the restored row", resend.towers)
			}
			checkBitEqual(t, "resend against the cold turn", resend.logits, cold.logits)
			if !slices.Equal(resend.tokens, cold.tokens) {
				t.Errorf("resend streamed %v, the cold turn %v", resend.tokens, cold.tokens)
			}
		})
	}
}

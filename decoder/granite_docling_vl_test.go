package decoder

import (
	"context"
	"math"
	"slices"
	"testing"
)

// TestGraniteDoclingVL_causalDeepstack verifies GenerateVLCausalDeepstackSpans on both Model and Session:
//   - DeepStack sets are added after decoder layers 0..len(deep)-1 at the image span positions (and omitting them changes logits);
//   - Model.GenerateVLCausalDeepstackSpans and Session.GenerateVLCausalDeepstackSpans match the prefill's argmax and produce identical tokens;
//   - a malformed DeepStack set length returns an error.
func TestGraniteDoclingVL_causalDeepstack(t *testing.T) {
	m, err := Load("../testdata/granite-dense-tiny", Options{Backend: "cpu", Quant: "f32"})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer m.Close()

	hidden := m.w.Arch.HiddenDim
	ids := []int{1, 3, 5, 7, 10, 10, 10, 10, 12, 14}
	spans := []ImageSpan{{Pos: 4, Len: 4, Hash: 0xfeed}}
	nImg := 4

	// Deterministic non-zero image features and two DeepStack sets (granite-dense-tiny has 2 layers).
	feats := make([]float32, nImg*hidden)
	deep := make([][]float32, min(2, m.w.Arch.NumLayers))
	for i := range feats {
		feats[i] = float32(math.Sin(float64(i+1)*0.17)) * 0.5
	}
	for l := range deep {
		deep[l] = make([]float32, nImg*hidden)
		for i := range deep[l] {
			deep[l][i] = float32(math.Cos(float64((l+1)*100+i)*0.13)) * 2.0
		}
	}

	ctx := context.Background()
	cacheWith := m.NewCache(len(ids) + 4)
	cacheWith.c.Deepstack = &deepstackRows{Spans: spans, Rows: deep}
	logitsWith, err := m.prefillLogitsVLSpans(ctx, ids, spans, feats, cacheWith, true)
	cacheWith.c.Deepstack = nil
	if err != nil {
		t.Fatalf("prefillLogitsVLSpans with DeepStack: %v", err)
	}
	wantFirst := 0
	for i := 1; i < len(logitsWith); i++ {
		if logitsWith[i] > logitsWith[wantFirst] {
			wantFirst = i
		}
	}

	// Without DeepStack, logits must differ (proving DeepStack actually ran).
	cacheNo := m.NewCache(len(ids) + 4)
	logitsNo, err := m.prefillLogitsVLSpans(ctx, ids, spans, feats, cacheNo, true)
	if err != nil {
		t.Fatalf("prefillLogitsVLSpans without DeepStack: %v", err)
	}
	var maxDiff float64
	for i := range logitsWith {
		if d := math.Abs(float64(logitsWith[i] - logitsNo[i])); d > maxDiff {
			maxDiff = d
		}
	}
	if maxDiff < 1e-4 {
		t.Fatalf("DeepStack had negligible effect on logits: maxDiff=%.3e", maxDiff)
	}

	packed := slices.Clone(feats)
	for _, set := range deep {
		packed = append(packed, set...)
	}
	featFn := func() ([]float32, error) { return packed, nil }
	streamM, gM := m.GenerateVLCausalSpans(ctx, ids, spans, featFn, 3, SamplingParams{})
	var toksM []int
	for id := range streamM {
		toksM = append(toksM, id)
	}
	if err := gM.Err(); err != nil {
		t.Fatalf("Model.GenerateVLCausalSpans: %v", err)
	}
	if len(toksM) == 0 || toksM[0] != wantFirst {
		t.Fatalf("Model tokens = %v, want first %d", toksM, wantFirst)
	}

	sess := m.NewSession(0)
	streamS, gS := sess.GenerateVLCausalSpans(ctx, ids, spans, featFn, 3, SamplingParams{})
	var toksS []int
	for id := range streamS {
		toksS = append(toksS, id)
	}
	if err := gS.Err(); err != nil {
		t.Fatalf("Session.GenerateVLCausalSpans: %v", err)
	}
	if !slices.Equal(toksM, toksS) {
		t.Fatalf("Session tokens %v != Model tokens %v", toksS, toksM)
	}

	// Too many packed DeepStack sets (> num_layers) must fail cleanly.
	tooMany := make([]float32, (m.w.Arch.NumLayers+2)*nImg*hidden)
	badFn := func() ([]float32, error) { return tooMany, nil }
	streamBad, gBad := m.GenerateVLCausalSpans(ctx, ids, spans, badFn, 1, SamplingParams{})
	for range streamBad {
	}
	if gBad.Err() == nil {
		t.Fatal("expected error for excess packed DeepStack sets, got nil")
	}
}

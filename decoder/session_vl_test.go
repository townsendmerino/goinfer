package decoder

import (
	"context"
	"math"
	"slices"
	"testing"
)

// vlFixture is a tiny Qwen VL checkpoint and one image's merged tower rows, its grid and the placeholder id.
type vlFixture struct {
	m          *Model
	ids        []int // the golden prompt, one image at imgPos
	imgPos     int
	feats      []float32
	grid       [3]int
	imageToken int
}

func qwen35VLFixture(t *testing.T) vlFixture {
	m, g := loadQwen35VLTiny(t)
	return vlFixture{m, g.InputIDs, g.ImageStart, g.ImageFeatures, g.GridTHW[0], g.ImageToken}
}

func qwen25VLFixture(t *testing.T) vlFixture {
	m, g := loadQwen25VLTiny(t)
	return vlFixture{m, g.InputIDs, g.ImageStart, g.ImageFeatures, g.GridTHW[0], g.ImageToken}
}

// span is the fixture's image placed at pos under hash.
func (f vlFixture) span(pos int, hash uint64) ImageSpan {
	return ImageSpan{Pos: pos, Len: len(f.feats) / f.m.w.Arch.HiddenDim, Hash: hash}
}

// vlTurn is one image turn's observable result: the logits decode started from, the streamed tokens, the Generation, and how
// many times the tower ran.
type vlTurn struct {
	logits []float32
	tokens []int
	gen    *Generation
	towers int
}

// run runs one image turn on s (or, with s nil, on the model's whole-prompt CPU path) and records its first logits row through
// the sampler's LogitProcessor hook. Every span is the fixture's image.
func (f vlFixture) run(t *testing.T, s *Session, scope KVScope, ids []int, spans []ImageSpan, maxTokens int) vlTurn {
	t.Helper()
	var r vlTurn
	features := func() ([]float32, [][]float32, error) {
		r.towers++
		return slices.Repeat(f.feats, len(spans)), nil, nil
	}
	sp := SamplingParams{Temperature: 0, LogitProcessor: func(prev []int, logits []float32) {
		if len(prev) == 0 {
			r.logits = slices.Clone(logits)
		}
	}}
	grids := slices.Repeat([][3]int{f.grid}, len(spans))
	ctx := WithKVScope(context.Background(), scope)
	var stream <-chan int
	if s == nil {
		stream, r.gen = f.m.GenerateQwenVLDeepstackSpans(ctx, ids, spans, features, grids, qwen35VLMerge, f.imageToken, maxTokens, sp)
	} else {
		stream, r.gen = s.GenerateQwenVLDeepstackSpans(ctx, ids, spans, features, grids, qwen35VLMerge, f.imageToken, maxTokens, sp)
	}
	for id := range stream {
		r.tokens = append(r.tokens, id)
	}
	if err := r.gen.Err(); err != nil {
		t.Fatalf("image turn: %v", err)
	}
	return r
}

// bitEqual reports whether a and b hold the same float32 bit patterns, and the first index where they differ (-1: lengths).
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

func checkReuse(t *testing.T, what string, r vlTurn, reuse, restored, towers int) {
	t.Helper()
	t.Logf("%s: reused %d, restored at %d, saved %v, %d tower calls, streamed %v", what, r.gen.PrefillReused, r.gen.CheckpointRestored,
		r.gen.CheckpointSaved, r.towers, r.tokens)
	if r.gen.PrefillReused != reuse || r.gen.CheckpointRestored != restored || r.towers != towers {
		t.Fatalf("%s: reused %d, restored at %d, %d tower calls; want %d, %d, %d", what, r.gen.PrefillReused, r.gen.CheckpointRestored,
			r.towers, reuse, restored, towers)
	}
}

// TestSessionQwenVL_resendReuses is IS-B1's gate on the Gated-DeltaNet hybrid: a byte-identical resend of an image prompt on
// a CPU session restores the state its first turn saved, runs no tower, and starts decode from logits bit-identical to a cold
// run's. Without Keep the checkpoint sits at the prompt's end and keeps that row's logits; with Keep it sits at Keep's cut, and
// the resend prefills only the rows after it, as the cold run's second segment did.
func TestSessionQwenVL_resendReuses(t *testing.T) {
	f := qwen35VLFixture(t)
	ids, spans := f.ids, []ImageSpan{f.span(f.imgPos, 0xfeed)}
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
			whole := f.run(t, nil, scope, ids, spans, maxTokens)
			s := f.m.NewSession(0)
			cold := f.run(t, s, scope, ids, spans, maxTokens)
			if tc.keep == 0 {
				checkBitEqual(t, "a cold session turn against the whole-prompt path", cold.logits, whole.logits)
			}
			if !slices.Equal(cold.tokens, whole.tokens) {
				t.Fatalf("cold session turn streamed %v, the whole-prompt path %v", cold.tokens, whole.tokens)
			}
			checkReuse(t, "cold", cold, 0, 0, 1)
			if !cold.gen.CheckpointSaved {
				t.Fatal("the cold turn saved no checkpoint")
			}
			resend := f.run(t, s, scope, ids, spans, maxTokens)
			checkReuse(t, "resend", resend, tc.wantReuse, tc.wantReuse, 0)
			checkBitEqual(t, "resend against the cold turn", resend.logits, cold.logits)
			if !slices.Equal(resend.tokens, cold.tokens) {
				t.Errorf("resend streamed %v, the cold turn %v", resend.tokens, cold.tokens)
			}
			// A resend restored at Keep keeps that checkpoint: a later turn parts there, so moving it to the end would send it cold.
			again := f.run(t, s, scope, ids, spans, maxTokens)
			checkReuse(t, "second resend", again, tc.wantReuse, tc.wantReuse, 0)
			checkBitEqual(t, "second resend against the cold turn", again.logits, cold.logits)
			t.Logf("checkpoint: %d host bytes", s.vl.ckpt.bytes())
		})
	}
}

// TestSessionQwenVL_laterTurnsReuse covers the conversation after an image turn on the hybrid, each turn's continuation
// against a cold session's: a text turn that strictly extends prompt and reply continues the live state with no tower call;
// a turn that parts from the prompt at Keep (the reply re-rendered) restores the checkpoint there; a second image after the
// first runs the tower once and still reuses through the first.
func TestSessionQwenVL_laterTurnsReuse(t *testing.T) {
	f := qwen35VLFixture(t)
	ids, img := f.ids, f.span(f.imgPos, 0xfeed)
	const maxTokens = 4
	text := []int{11, 12, 13}
	keep := len(ids) - 2
	cold := func(ids []int, spans []ImageSpan) vlTurn {
		return f.run(t, f.m.NewSession(0), KVScope{}, ids, spans, maxTokens)
	}
	check := func(what string, got, want vlTurn) {
		t.Helper()
		if !slices.Equal(got.tokens, want.tokens) {
			t.Errorf("%s streamed %v, a cold session %v", what, got.tokens, want.tokens)
		}
		eq, _ := bitEqual(got.logits, want.logits)
		t.Logf("%s: first logits bit-identical to a cold session's: %v (cosine %.9f)", what, eq, logitCosine(got.logits, want.logits))
	}

	s := f.m.NewSession(0)
	first := f.run(t, s, KVScope{Keep: keep}, ids, []ImageSpan{img}, maxTokens)
	ext := slices.Concat(ids, first.tokens, text)
	r := f.run(t, s, KVScope{}, ext, []ImageSpan{img}, maxTokens)
	checkReuse(t, "strict extension", r, len(ids)+len(first.tokens), 0, 0)
	check("strict extension", r, cold(ext, []ImageSpan{img}))

	s = f.m.NewSession(0)
	f.run(t, s, KVScope{Keep: keep}, ids, []ImageSpan{img}, maxTokens)
	parted := slices.Concat(ids[:keep], text)
	r = f.run(t, s, KVScope{}, parted, []ImageSpan{img}, maxTokens)
	checkReuse(t, "parts at Keep", r, keep, keep, 0)
	check("parts at Keep", r, cold(parted, []ImageSpan{img}))

	s = f.m.NewSession(0)
	first = f.run(t, s, KVScope{}, ids, []ImageSpan{img}, maxTokens)
	n := len(ids) + len(first.tokens)
	img2 := f.span(n+1, 0xbeef)
	two := slices.Concat(ids, first.tokens, []int{11}, slices.Repeat([]int{f.imageToken}, img2.Len), text)
	r = f.run(t, s, KVScope{}, two, []ImageSpan{img, img2}, maxTokens)
	checkReuse(t, "second image", r, n, 0, 1)
	check("second image", r, cold(two, []ImageSpan{img, img2}))
}

// TestSessionQwenVL_otherImageGoesCold: the same placeholder ids under another image's hash reuse nothing of the first image's
// rows (the hybrid's state has seen them), and the tower runs; on an attention family the turn reuses the text before the image.
func TestSessionQwenVL_otherImageGoesCold(t *testing.T) {
	for _, tc := range []struct {
		name  string
		fix   func(*testing.T) vlFixture
		reuse func(f vlFixture) int
	}{
		{"qwen3.5 hybrid", qwen35VLFixture, func(vlFixture) int { return 0 }},
		{"qwen2.5-vl", qwen25VLFixture, func(f vlFixture) int { return f.imgPos }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f := tc.fix(t)
			s := f.m.NewSession(0)
			f.run(t, s, KVScope{}, f.ids, []ImageSpan{f.span(f.imgPos, 0xfeed)}, 4)
			r := f.run(t, s, KVScope{}, f.ids, []ImageSpan{f.span(f.imgPos, 0xbeef)}, 4)
			checkReuse(t, "another image", r, tc.reuse(f), 0, 1)
		})
	}
}

// TestSessionQwenVL_attentionResend: on an attention family (Qwen2.5-VL) a resend truncates the KV to all but the prompt's last
// row, runs no tower, and its continuation is the cold turn's.
func TestSessionQwenVL_attentionResend(t *testing.T) {
	f := qwen25VLFixture(t)
	spans := []ImageSpan{f.span(f.imgPos, 0xfeed)}
	whole := f.run(t, nil, KVScope{}, f.ids, spans, 6)
	s := f.m.NewSession(0)
	cold := f.run(t, s, KVScope{}, f.ids, spans, 6)
	checkBitEqual(t, "a cold session turn against the whole-prompt path", cold.logits, whole.logits)
	resend := f.run(t, s, KVScope{}, f.ids, spans, 6)
	checkReuse(t, "resend", resend, len(f.ids)-1, 0, 0)
	if !slices.Equal(resend.tokens, cold.tokens) {
		t.Errorf("resend streamed %v, the cold turn %v", resend.tokens, cold.tokens)
	}
	eq, _ := bitEqual(resend.logits, cold.logits)
	t.Logf("resend logits bit-identical to the cold turn's: %v (cosine %.9f)", eq, logitCosine(resend.logits, cold.logits))
}

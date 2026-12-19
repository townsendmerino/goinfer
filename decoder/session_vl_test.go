package decoder

import (
	"context"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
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

// vlSpansCase is a GenerateVLSpans prompt on a tiny checkpoint: text around image spans whose rows are synthetic features.
type vlSpansCase struct {
	name   string
	dir    string
	causal bool
	ids    []int
	spans  []ImageSpan
}

// runVLSpans runs one GenerateVLSpans / GenerateVLCausalSpans turn on s (or, with s nil, on the model's whole-prompt path).
func runVLSpans(t *testing.T, m *Model, s *Session, c vlSpansCase, ids []int, spans []ImageSpan, feats []float32, maxTokens int) vlTurn {
	t.Helper()
	var r vlTurn
	features := func() ([]float32, error) { r.towers++; return feats, nil }
	sp := SamplingParams{Temperature: 0, LogitProcessor: func(prev []int, logits []float32) {
		if len(prev) == 0 {
			r.logits = slices.Clone(logits)
		}
	}}
	var stream <-chan int
	switch {
	case s == nil && c.causal:
		stream, r.gen = m.GenerateVLCausalSpans(context.Background(), ids, spans, features, maxTokens, sp)
	case s == nil:
		stream, r.gen = m.GenerateVLSpans(context.Background(), ids, spans, features, maxTokens, sp)
	case c.causal:
		stream, r.gen = s.GenerateVLCausalSpans(context.Background(), ids, spans, features, maxTokens, sp)
	default:
		stream, r.gen = s.GenerateVLSpans(context.Background(), ids, spans, features, maxTokens, sp)
	}
	for id := range stream {
		r.tokens = append(r.tokens, id)
	}
	if err := r.gen.Err(); err != nil {
		t.Fatalf("image turn: %v", err)
	}
	return r
}

// TestSessionVLSpans_reuse is IS-B1's gate for the 1-D image generators on a CPU session, on Gemma 3 (bidirectional blocks),
// Ministral 3 (Pixtral's causal spans) and LFM2 (causal, with conv windows, whose checkpoint the session keeps at the
// prompt's end). A cold session turn matches the whole-prompt path bit for bit; a resend reuses all but the last row on an attention
// family and the whole prompt on LFM2, with the same tokens; a text turn extending prompt and reply reuses all of it
// with no tower call; the same ids under another image's hash reuse nothing past that image's start.
func TestSessionVLSpans_reuse(t *testing.T) {
	for _, c := range []vlSpansCase{
		{"gemma3 bidirectional", "../testdata/gemma3-vl-tiny", false, []int{2, 5, 6, 7, 30, 30, 30, 30, 8, 9, 10, 11}, []ImageSpan{{Pos: 4, Len: 4, Hash: 0xfeed}}},
		{"ministral3 causal", "../testdata/ministral3-tiny", true, []int{1, 3, 5, 7, 10, 10, 10, 12, 10, 10, 10, 13, 20, 21, 22}, []ImageSpan{{Pos: 4, Len: 3, Hash: 0xfeed}, {Pos: 8, Len: 3, Hash: 0xfeed}}},
		{"lfm2 causal, recurrent", "../testdata/lfm2-tiny", true, []int{1, 3, 5, 7, 10, 10, 10, 10, 20, 21, 22}, []ImageSpan{{Pos: 4, Len: 4, Hash: 0xfeed}}},
	} {
		t.Run(c.name, func(t *testing.T) {
			m, err := Load(c.dir, Options{})
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = m.Close() })
			hidden, n := m.w.Arch.HiddenDim, imageSpansTotal(c.spans)
			r := rand.New(rand.NewPCG(7, 11))
			feats := make([]float32, n*hidden)
			for i := range feats {
				feats[i] = float32(r.NormFloat64()) * 0.5
			}
			recurrent := m.hasRecurrentState()
			const maxTokens = 4
			whole := runVLSpans(t, m, nil, c, c.ids, c.spans, feats, maxTokens)
			s := m.NewSession(0)
			cold := runVLSpans(t, m, s, c, c.ids, c.spans, feats, maxTokens)
			checkBitEqual(t, "a cold session turn against the whole-prompt path", cold.logits, whole.logits)
			checkReuse(t, "cold", cold, 0, 0, 1)

			resend := runVLSpans(t, m, s, c, c.ids, c.spans, feats, maxTokens)
			wantReuse, wantRestored := len(c.ids)-1, 0
			if recurrent { // from the checkpoint at the prompt's end, with that row's logits
				wantReuse, wantRestored = len(c.ids), len(c.ids)
			}
			checkReuse(t, "resend", resend, wantReuse, wantRestored, 0)
			if !slices.Equal(resend.tokens, cold.tokens) {
				t.Errorf("resend streamed %v, the cold turn %v", resend.tokens, cold.tokens)
			}
			eq, _ := bitEqual(resend.logits, cold.logits)
			t.Logf("resend logits bit-identical to the cold turn's: %v (cosine %.9f)", eq, logitCosine(resend.logits, cold.logits))
			if recurrent { // a later turn parting after the prompt continues from the restored windows, not from the reply's
				part := slices.Concat(c.ids, []int{11, 12, 13})
				got := runVLSpans(t, m, s, c, part, c.spans, feats, maxTokens)
				checkReuse(t, "parting at the checkpoint", got, len(c.ids), len(c.ids), 0)
				want := runVLSpans(t, m, m.NewSession(0), c, part, c.spans, feats, maxTokens)
				checkBitEqual(t, "a turn resumed at the checkpoint against a cold one", got.logits, want.logits)
				if !slices.Equal(got.tokens, want.tokens) {
					t.Errorf("a turn resumed at the checkpoint streamed %v, a cold session %v", got.tokens, want.tokens)
				}
				resend = runVLSpans(t, m, s, c, c.ids, c.spans, feats, maxTokens) // the strict extension below starts at the prompt
			}

			ext := slices.Concat(c.ids, resend.tokens, []int{11, 12})
			got := runVLSpans(t, m, s, c, ext, c.spans, feats, maxTokens)
			checkReuse(t, "strict extension", got, len(c.ids)+len(resend.tokens), 0, 0)
			if want := runVLSpans(t, m, m.NewSession(0), c, ext, c.spans, feats, maxTokens); !slices.Equal(got.tokens, want.tokens) {
				t.Errorf("strict extension streamed %v, a cold session %v", got.tokens, want.tokens)
			}

			// At most the text before the image: a windowed ring may not rewind that far exactly, and then goes cold.
			other := slices.Clone(c.spans)
			other[0].Hash = 0xbeef
			got = runVLSpans(t, m, s, c, c.ids, other, feats, maxTokens)
			t.Logf("another image: reused %d, %d tower calls", got.gen.PrefillReused, got.towers)
			if got.gen.PrefillReused > c.spans[0].Pos || (recurrent && got.gen.PrefillReused != 0) || got.towers != 1 {
				t.Errorf("another image: reused %d with %d tower calls; want at most %d (0 when recurrent) and 1", got.gen.PrefillReused, got.towers, c.spans[0].Pos)
			}
		})
	}
}

// runGemma4VL runs one GenerateGemma4VLSpans turn on s (or, with s nil, on the model's path).
func runGemma4VL(t *testing.T, m *Model, s *Session, ids []int, spans []ImageSpan, feats []float32, maxTokens int) vlTurn {
	t.Helper()
	var r vlTurn
	features := func() ([]float32, error) { r.towers++; return feats, nil }
	sp := SamplingParams{Temperature: 0, LogitProcessor: func(prev []int, logits []float32) {
		if len(prev) == 0 {
			r.logits = slices.Clone(logits)
		}
	}}
	var stream <-chan int
	if s == nil {
		stream, r.gen = m.GenerateGemma4VLSpans(context.Background(), ids, spans, features, maxTokens, sp)
	} else {
		stream, r.gen = s.GenerateGemma4VLSpans(context.Background(), ids, spans, features, maxTokens, sp)
	}
	for id := range stream {
		r.tokens = append(r.tokens, id)
	}
	if err := r.gen.Err(); err != nil {
		t.Fatalf("image turn: %v", err)
	}
	return r
}

// TestSessionGemma4VL_reuse is IS-B1's gate for Gemma 4 image turns on a CPU session, on synthetic GGUFs: the E2B shape
// (PLE, a shared-KV tail; causal, a media row run with PadTokenID for PLE) and the 26B shape with bidirectional image
// attention set (chunk passes that keep the image whole). A cold session turn matches the model's path bit for bit; a resend
// reuses all but the last row with logits bit-identical to the cold turn's and no tower call; a text turn extending prompt and
// reply reuses all of it; a turn adding a second image reuses everything before it and prefills the image bit-identically to a
// cold session; another image's hash reuses nothing past that image's start.
func TestSessionGemma4VL_reuse(t *testing.T) {
	for _, c := range []struct {
		v     g4Variant
		bidir bool
	}{
		{g4Variant{name: "e2b", ple: true, sharedKV: 1, layers: 4, ffnGlobal: 256, noisy: true}, false},
		{g4Variant{name: "26b", moe: true, kEqV: true, layers: 4, ffnGlobal: 128, noisy: true}, true},
	} {
		t.Run(c.v.name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "gemma4-"+c.v.name+".gguf")
			if err := os.WriteFile(path, tinyGemma4GGUF(c.v), 0o644); err != nil {
				t.Fatal(err)
			}
			m, err := Load(path, Options{Backend: "cpu", Quant: "f32"})
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = m.Close() })
			if c.bidir {
				m.w.Cfg.UseBidirectionalAttention = "vision"
			}
			if got := gemma4IsEModel(m.w.Arch); got == c.bidir {
				t.Fatalf("gemma4IsEModel = %v on the %s shape", got, c.v.name)
			}
			ids := []int{2, 5, 6, 7, 40, 40, 40, 40, 40, 8, 9, 10, 11}
			spans := []ImageSpan{{Pos: 4, Len: 5, Hash: 0xfeed}}
			hidden := m.w.Arch.HiddenDim
			r := rand.New(rand.NewPCG(3, 5))
			feats := make([]float32, imageSpansTotal(spans)*hidden)
			for i := range feats {
				feats[i] = float32(r.NormFloat64()) * 0.5
			}
			const maxTokens = 3
			whole := runGemma4VL(t, m, nil, ids, spans, feats, maxTokens)
			// The bit-identity checks below see a wrong resume only if the last row's logits depend on the image rows.
			moved := slices.Clone(feats)
			for i := range hidden {
				moved[i] += 1
			}
			if eq, _ := bitEqual(runGemma4VL(t, m, nil, ids, spans, moved, maxTokens).logits, whole.logits); eq {
				t.Fatal("the last row's logits do not depend on the image rows: the fixture cannot see a wrong resume")
			}
			s := m.NewSession(0)
			cold := runGemma4VL(t, m, s, ids, spans, feats, maxTokens)
			checkBitEqual(t, "a cold session turn against the model's path", cold.logits, whole.logits)
			checkReuse(t, "cold", cold, 0, 0, 1)

			resend := runGemma4VL(t, m, s, ids, spans, feats, maxTokens)
			checkReuse(t, "resend", resend, len(ids)-1, 0, 0)
			checkBitEqual(t, "a resend against the cold turn", resend.logits, cold.logits)
			if !slices.Equal(resend.tokens, cold.tokens) {
				t.Errorf("resend streamed %v, the cold turn %v", resend.tokens, cold.tokens)
			}

			ext := slices.Concat(ids, resend.tokens, []int{12, 13})
			got := runGemma4VL(t, m, s, ext, spans, feats, maxTokens)
			checkReuse(t, "strict extension", got, len(ids)+len(resend.tokens), 0, 0)
			want := runGemma4VL(t, m, m.NewSession(0), ext, spans, feats, maxTokens)
			checkBitEqual(t, "a strict extension against a cold session", got.logits, want.logits)

			// A second image past the reused rows: the resume prefills it at its prompt positions.
			ext2 := slices.Concat(ext, got.tokens, []int{3, 40, 40, 40, 40, 4})
			spans2 := append(slices.Clone(spans), ImageSpan{Pos: len(ext) + len(got.tokens) + 1, Len: 4, Hash: 0xcafe})
			feats2 := slices.Clone(feats)
			for range 4 * hidden {
				feats2 = append(feats2, float32(r.NormFloat64())*0.5)
			}
			got = runGemma4VL(t, m, s, ext2, spans2, feats2, maxTokens)
			checkReuse(t, "second image", got, len(ext)+maxTokens, 0, 1)
			want = runGemma4VL(t, m, m.NewSession(0), ext2, spans2, feats2, maxTokens)
			checkBitEqual(t, "a second image's turn against a cold session", got.logits, want.logits)

			other := slices.Clone(spans)
			other[0].Hash = 0xbeef
			got = runGemma4VL(t, m, s, ids, other, feats, maxTokens)
			if got.gen.PrefillReused > spans[0].Pos || got.towers != 1 {
				t.Errorf("another image: reused %d with %d tower calls; want at most %d and 1", got.gen.PrefillReused, got.towers, spans[0].Pos)
			}
		})
	}
}

package decoder

import (
	"encoding/json"
	"errors"
	"io/fs"
	"math"
	"os"
	"runtime"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/sampling"
)

// gemma4MoEForwardParity is the whole-model gemma4 forward gate shared by the
// plain-MoE and K=V-global variants: Load of a tiny enable_moe_block checkpoint
// (the safetensors loader's gemma4 branch — per-layer attention widths, dense MLP
// + layer_scalar + the parallel MoE sub-block) driving the Gemma 4 program walk with
// gemma4MoEFFN wired in, against the HF oracle in scripts/pin_gemma4_moe*.py. f32
// weights, so this is TIGHT: the last-token argmax must match, the full-vocab
// logits must match by cosine, and the greedy continuation must be byte-identical.
// The scaling params (norms / router.scale / per_expert_scale / layer_scalar) are
// strengthened in the generator, so an identity/no-op bug can't hide.
func gemma4MoEForwardParity(t *testing.T, goldenPath, ckpt, pinner string) {
	t.Helper()
	raw, err := os.ReadFile(goldenPath)
	if errors.Is(err, fs.ErrNotExist) {
		t.Skipf("no golden — run %s", pinner)
	}
	if err != nil {
		t.Fatalf("read golden: %v", err)
	}
	var g struct {
		PromptIDs       []int     `json:"prompt_ids"`
		Argmax          int       `json:"argmax"`
		LastLogits      []float64 `json:"last_logits"`
		NNew            int       `json:"n_new"`
		ContinuationIDs []int     `json:"continuation_ids"`
	}
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("parse golden: %v", err)
	}
	if _, err := os.Stat(ckpt); errors.Is(err, fs.ErrNotExist) {
		t.Skipf("no tiny checkpoint (%s) — run %s", ckpt, pinner)
	}
	m, err := Load(ckpt, Options{Quant: "f32"})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer m.Close()

	// Last-token logits over the full prompt.
	cache := m.NewCache(len(g.PromptIDs) + g.NNew)
	for _, id := range g.PromptIDs[:len(g.PromptIDs)-1] {
		if _, err := m.runLayers(id, cache); err != nil {
			t.Fatalf("prefill runLayers: %v", err)
		}
	}
	logits, err := m.forward(g.PromptIDs[len(g.PromptIDs)-1], cache)
	if err != nil {
		t.Fatalf("forward: %v", err)
	}
	if len(logits) != len(g.LastLogits) {
		t.Fatalf("got %d logits, want %d", len(logits), len(g.LastLogits))
	}

	got := sampling.Argmax(logits)
	t.Logf("argmax: got %d (logit %.4f) | want %d (golden logit %.4f)",
		got, logits[got], g.Argmax, logits[g.Argmax])
	if got != g.Argmax {
		t.Errorf("argmax = %d, want %d", got, g.Argmax)
	}

	// Full-vocab cosine + maxAbs (f32 checkpoint vs fp32 oracle — tight).
	var dot, na, nb, maxAbs float64
	for i, want := range g.LastLogits {
		a := float64(logits[i])
		if d := math.Abs(a - want); d > maxAbs {
			maxAbs = d
		}
		dot += a * want
		na += a * a
		nb += want * want
	}
	cos := dot / (math.Sqrt(na)*math.Sqrt(nb) + 1e-12)
	t.Logf("last-logit parity: cosine=%.8f maxAbs=%.3e over %d vocab", cos, maxAbs, len(g.LastLogits))
	if cos < 0.9999 {
		t.Errorf("cosine %.8f < 0.9999", cos)
	}
	if maxAbs > 5e-2 {
		t.Errorf("maxAbs %.3e > 5e-2", maxAbs)
	}

	// Greedy continuation must be byte-identical (argmax at every step).
	cur := slices.Clone(g.PromptIDs)
	cont := make([]int, 0, g.NNew)
	for range g.NNew {
		c2 := m.NewCache(len(cur))
		for _, id := range cur[:len(cur)-1] {
			if _, err := m.runLayers(id, c2); err != nil {
				t.Fatalf("continuation runLayers: %v", err)
			}
		}
		lg, err := m.forward(cur[len(cur)-1], c2)
		if err != nil {
			t.Fatalf("continuation forward: %v", err)
		}
		nxt := sampling.Argmax(lg)
		cont = append(cont, nxt)
		cur = append(cur, nxt)
	}
	t.Logf("continuation: got %v | want %v", cont, g.ContinuationIDs)
	for i := range cont {
		if i >= len(g.ContinuationIDs) || cont[i] != g.ContinuationIDs[i] {
			t.Errorf("continuation[%d] = %d, want %d", i, cont[i], g.ContinuationIDs[i])
			break
		}
	}
}

// TestGemma4MoE_forwardParity is the Phase-2b gate: the tiny enable_moe_block
// checkpoint (v_proj on every layer) end-to-end vs the HF oracle.
func TestGemma4MoE_forwardParity(t *testing.T) {
	gemma4MoEForwardParity(t,
		"../testdata/gemma4_moe_forward_golden.json",
		"../testdata/gemma4-moe-tiny",
		"the gemma4_moe_forward pin script (refforward's docs/anchors.md) for the checkpoint, go generate -run refforward ./decoder/ for the golden")
}

// TestGemma4MoEUnified_forwardParity is the Phase-4 loader gate: the real 26B-A4B
// ships as a Gemma4ForConditionalGeneration — the text decoder under
// model.language_model.*, the arch nested in text_config, and a vision tower to
// ignore. This loads a synthetic unified re-keying of the tiny MoE checkpoint
// (scripts/make_gemma4_moe_unified.py — byte-identical weights, +1 dummy vision
// tensor) and asserts it reproduces the SAME golden, proving the prefix
// auto-detection + text_config flatten + vision-skip path without the 51 GB download.
func TestGemma4MoEUnified_forwardParity(t *testing.T) {
	gemma4MoEForwardParity(t,
		"../testdata/gemma4_moe_forward_golden.json",
		"../testdata/gemma4-moe-unified-tiny",
		"scripts/make_gemma4_moe_unified.py")
}

// TestGemma4DenseTwoGeom_forwardParity is the Split-A (9a-P2) CPU oracle for the
// GPU-resident bring-up: a DENSE gemma4 (no enable_moe_block) with TWO attention
// geometries — local head_dim=16 / global head_dim=512 — and attention_k_eq_v on the
// global layer (no v_proj; V = v_norm(k)). The CPU forward must reproduce the HF golden
// before the resident geometry seam is asked to carry two live variants. Shares the
// generic Load+forward helper; the "MoE" name is historical (the helper is arch-generic).
func TestGemma4DenseTwoGeom_forwardParity(t *testing.T) {
	gemma4MoEForwardParity(t,
		"../testdata/gemma4_dense_twogeom_golden.json",
		"../testdata/gemma4-dense-twogeom-tiny",
		"the gemma4_dense_twogeom pin script (refforward's docs/anchors.md) for the checkpoint, go generate -run refforward ./decoder/ for the golden")
}

// TestGemma4DenseScaled_forwardParity is the SCALED dense oracle (hidden 1024, 12 layers, 5:1
// sliding/full, REAL head dims local 256 / global 512, K=V globals). It is goinfer's CPU forward's
// FIRST exercise of a 256-local head_dim — the tiny Split-A fixture's local layer is hd=16, a
// documented coverage gap. The CPU forward must reproduce the HF
// golden here before the resident kernel is asked to carry it (cuda/TestGemma4DenseScaled_residentParity).
func TestGemma4DenseScaled_forwardParity(t *testing.T) {
	gemma4MoEForwardParity(t,
		"../testdata/gemma4_dense_scaled_golden.json",
		"../testdata/gemma4-dense-scaled",
		"go generate -run refforward ./decoder/ for the golden; the checkpoint's generator was removed (see git history)")
}

// TestGemma4MoEKV_forwardParity is the Phase-4 gate for the K=V global layers the
// real 26B-A4B uses (attention_k_eq_v, num_global_key_value_heads=1): the global
// layer carries NO v_proj — V is v_norm(k_proj output) — exercising the loader's
// VFromK path and the forward's copy-K-into-V branch, which the plain-MoE golden
// (v_proj everywhere) never touches.
func TestGemma4MoEKV_forwardParity(t *testing.T) {
	// Both are committed, so the helper's skip on a missing file would hide a lost fixture.
	for _, p := range []string{"../testdata/gemma4_moe_kv_forward_golden.json", "../testdata/gemma4-moe-kv-tiny/model.safetensors"} {
		if _, err := os.Stat(p); err != nil {
			t.Fatalf("committed fixture: %v", err)
		}
	}
	gemma4MoEForwardParity(t,
		"../testdata/gemma4_moe_kv_forward_golden.json",
		"../testdata/gemma4-moe-kv-tiny",
		"GOWORK=off go generate -run refforward ./decoder/ (the checkpoint is committed)")
}

// A decode stream reuses its per-token working buffers (Gemma 4's position state and its attention, MoE sub-block, dense-FFN and
// PLE buffers; the non-gated MLP's activation): the logits must be bit-identical to a stream given a brand-new decode scratch
// before every token, and a warm token must allocate measurably less than such a fresh one. minSaved is a floor on the
// allocations a warm token no longer makes, set below what the reuse saves; Nemotron-H's saving (its non-gated MLP's
// activation) is too small to separate from noise, so it gates bit-identity only. uses names the operations a case is there
// to cover, and the case fails if its program lacks one.
func TestDecodeScratch_reuseIsBitIdenticalAndAllocatesLess(t *testing.T) {
	isMoE := func(o *op) bool { return o.Kind == opGemma4MoE }
	isPLE := func(o *op) bool { return o.Kind == opPLE }
	isDense := func(o *op) bool { return o.Kind == opFFN && o.FFN.Form == ffnGemma4Dense }
	for _, tc := range []struct {
		ckpt     string
		minSaved uint64
		uses     map[string]func(*op) bool
	}{
		{"../testdata/gemma4-moe-kv-tiny", 20, map[string]func(*op) bool{"Gemma 4 MoE": isMoE}},
		// A dense E-model: per-layer embeddings, KV sharing and the double-wide dense FFN.
		{"../testdata/gemma4-emodel-tiny", 8, map[string]func(*op) bool{"PLE": isPLE, "Gemma 4 dense FFN": isDense}},
		{"../testdata/nemotron-tiny", 0, nil},
	} {
		t.Run(tc.ckpt[len("../testdata/"):], func(t *testing.T) {
			if _, err := os.Stat(tc.ckpt); errors.Is(err, fs.ErrNotExist) {
				t.Skipf("no tiny checkpoint at %s", tc.ckpt)
			}
			m, err := Load(tc.ckpt, Options{Quant: "f32"})
			if err != nil {
				t.Fatalf("Load: %v", err)
			}
			defer m.Close()
			for name, use := range tc.uses {
				if !m.program().AnyOp(use) {
					t.Fatalf("test bug: %s has no %s operation", tc.ckpt, name)
				}
			}
			const steps = 24
			warm, fresh := m.NewCache(steps+8), m.NewCache(steps+8)
			vocab := m.w.Arch.VocabSize
			var mWarm, mFresh []uint64
			for pos := range steps {
				id := (pos*37 + 11) % vocab
				fresh.c.Scr = newDecodeScratch(m.w.Arch, fresh.c.Knobs)
				var got, want []float32
				mWarm = append(mWarm, mallocsDuring(func() { got, err = m.forward(id, warm) }))
				if err != nil {
					t.Fatalf("warm forward: %v", err)
				}
				mFresh = append(mFresh, mallocsDuring(func() { want, err = m.forward(id, fresh) }))
				if err != nil {
					t.Fatalf("fresh forward: %v", err)
				}
				for i := range want {
					if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
						t.Fatalf("pos %d: logit %d = %v on the reused scratch, %v on a fresh one", pos, i, got[i], want[i])
					}
				}
			}
			// The first tokens grow the buffers; judge the steady state by its median.
			w, f := medianU64(mWarm[steps/2:]), medianU64(mFresh[steps/2:])
			t.Logf("allocations per token (median of the last %d): %d reused, %d fresh", steps-steps/2, w, f)
			if w+tc.minSaved > f {
				t.Errorf("a warm token allocates %d times, a fresh one %d: want at least %d fewer", w, f, tc.minSaved)
			}
		})
	}
}

// mallocsDuring is the heap allocation count while f runs.
func mallocsDuring(f func()) uint64 {
	var a, b runtime.MemStats
	runtime.ReadMemStats(&a)
	f()
	runtime.ReadMemStats(&b)
	return b.Mallocs - a.Mallocs
}

func medianU64(xs []uint64) uint64 {
	s := slices.Clone(xs)
	slices.Sort(s)
	return s[len(s)/2]
}

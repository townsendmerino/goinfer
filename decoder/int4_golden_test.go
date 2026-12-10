package decoder

import (
	"encoding/json"
	"errors"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/sampling"
)

// Q1(c): the int4 forward goldens. int4 is the runtime's documented default quantization, so it needs a golden of its own: an
// f32 golden proves f32 numerics and nothing else, including through `scripts/refresh_parity_hashes.sh`, the sanctioned
// freeze-exception path and the only numeric proof a `decoder/` core edit gets.
//
// WHAT AN int4 GOLDEN IS, and what it deliberately is NOT. It is **int4 output compared against recorded int4 output**. It is
// NOT int4 compared to f32 within a tolerance: a tolerance band against f32 measures how lossy the quantizer is, which is a
// real question with its own gate (the policy's quant axis: quant-vs-f32 argmax + cosine), and it would read on a dashboard
// as "int4 is covered" while proving nothing about whether the int4 CODE PATH still computes what it computed yesterday. Only
// a self-comparison catches a regression in the W4A8 path itself, which is what the freeze is protecting.
//
// The comparison is argmax-exact plus a tight value tolerance on recorded samples and moments, matching the existing goldens'
// treatment and for the same reason: the CPU reference is bit-identical WITHIN an architecture but not across one (see
// parity-coverage-policy.md), so a bit-exact checksum would be a machine assertion rather than a code assertion.
//
// SCOPE: every testdata fixture with a safetensors checkpoint that loads at int4. int4 has no divisibility constraint
// (`nGroups` is a ceiling divide), so the limit is which fixtures exist, not which families are eligible. Recorded absences,
// which are NOT counted as gaps: `gpt_oss` is MXFP4-prequant and rejects a conflicting `--quant` by design;
// `siglip_vision_model` is an encoder, not a decoder; `gpt2`, `mellum`, `qwen2` and `qwen3` have no tiny safetensors fixture;
// `qwen2_moe` and the `gemma4-dense-scaled-{24,48,64}` variants have incomplete fixture dirs (no config.json).
//
// Regenerate with: GOINFER_INT4_GOLDEN_UPDATE=1 go test ./decoder/ -run TestInt4_forwardParity
const int4GoldenPath = "../testdata/int4_forward_goldens.json"

type int4Golden struct {
	ModelType string    `json:"model_type"`
	IDs       []int     `json:"ids"`
	Vocab     int       `json:"vocab_size"`
	Argmax    int       `json:"argmax"`
	Sum       float64   `json:"sum"`
	SumSq     float64   `json:"sum_sq"`
	Min       float64   `json:"min"`
	Max       float64   `json:"max"`
	Samples   []float64 `json:"samples"` // logits at a fixed stride, so a localised change shows
}

// int4GoldenIDs is a deterministic, vocab-independent prompt. Small ids exist in every tokenizer's
// range, and the sequence is >1 token so the KV path participates rather than only a single step.
func int4GoldenIDs(vocab int) []int {
	ids := []int{1, 2, 3, 4, 5}
	for i, id := range ids {
		if id >= vocab {
			ids[i] = vocab - 1
		}
	}
	return ids
}

func int4Sample(logits []float32) []float64 {
	const n = 32
	out := make([]float64, 0, n)
	stride := max(1, len(logits)/n)
	for i := 0; i < len(logits) && len(out) < n; i += stride {
		out = append(out, float64(logits[i]))
	}
	return out
}

// centeredCosine is cosine similarity after subtracting each vector's own mean — plain (uncentered)
// cosine on logits sharing a large common offset (e.g. gpt2's samples all sit around -84) is nearly
// 1.0 regardless of the actual per-element agreement, since the shared DC component dominates the
// dot product. Centering removes that and leaves a metric that actually discriminates real
// divergence from noise. Panics-free: a zero-variance input (both vectors constant) returns 0.
func centeredCosine(a, b []float64) float64 {
	n := min(len(a), len(b))
	if n == 0 {
		return 0
	}
	var ma, mb float64
	for i := range n {
		ma += a[i]
		mb += b[i]
	}
	ma /= float64(n)
	mb /= float64(n)
	var dot, na, nb float64
	for i := range n {
		da, db := a[i]-ma, b[i]-mb
		dot += da * db
		na += da * da
		nb += db * db
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return dot / math.Sqrt(na*nb)
}

func int4Moments(logits []float32) (sum, sumSq, mn, mx float64) {
	mn, mx = math.Inf(1), math.Inf(-1)
	for _, v := range logits {
		f := float64(v)
		sum += f
		sumSq += f * f
		mn = math.Min(mn, f)
		mx = math.Max(mx, f)
	}
	return
}

// int4FixtureDirs lists every testdata fixture with a safetensors checkpoint. Enumerated rather than
// listed by name so a new family's fixture is picked up without editing this file — the
// sibling-drift remedy applied to a gate.
func int4FixtureDirs(t *testing.T) []string {
	t.Helper()
	all, err := filepath.Glob("../testdata/*")
	if err != nil {
		t.Fatalf("glob testdata: %v", err)
	}
	var dirs []string
	for _, d := range all {
		if fi, err := os.Stat(d); err != nil || !fi.IsDir() {
			continue
		}
		if _, err := os.Stat(filepath.Join(d, "model.safetensors")); err != nil {
			continue
		}
		if _, err := os.Stat(filepath.Join(d, "config.json")); err != nil {
			continue
		}
		dirs = append(dirs, d)
	}
	slices.Sort(dirs)
	return dirs
}

func int4RunOne(t *testing.T, dir string) (*int4Golden, bool) {
	t.Helper()
	m, err := Load(dir, Options{Quant: "int4"})
	if err != nil {
		return nil, false // encoders and unsupported model_types: a recorded absence, not a failure
	}
	defer m.Close()
	vocab := m.w.Arch.VocabSize
	if vocab <= 1 {
		return nil, false
	}
	ids := int4GoldenIDs(vocab)
	cache := m.NewCache(len(ids))
	for _, id := range ids[:len(ids)-1] {
		if _, err := m.runLayers(id, cache); err != nil {
			t.Fatalf("%s: runLayers: %v", filepath.Base(dir), err)
		}
	}
	logits, err := m.forward(ids[len(ids)-1], cache)
	if err != nil {
		t.Fatalf("%s: forward: %v", filepath.Base(dir), err)
	}
	sum, sumSq, mn, mx := int4Moments(logits)
	return &int4Golden{
		ModelType: m.w.Arch.Name,
		IDs:       ids,
		Vocab:     len(logits),
		Argmax:    sampling.Argmax(logits),
		Sum:       sum, SumSq: sumSq, Min: mn, Max: mx,
		Samples: int4Sample(logits),
	}, true
}

// TestInt4_forwardParity is the gate. The name ends in _forwardParity deliberately: that is the
// selector scripts/refresh_parity_hashes.sh runs, so every future core refresh carries int4 proof
// without anyone remembering to add it.
func TestInt4_forwardParity(t *testing.T) {
	if testing.Short() {
		t.Skip("slow: loads every tiny fixture at int4")
	}
	dirs := int4FixtureDirs(t)
	if len(dirs) == 0 {
		t.Skip("no tiny fixtures present — build them with their pin scripts (refforward's docs/anchors.md)")
	}

	if os.Getenv("GOINFER_INT4_GOLDEN_UPDATE") != "" {
		got := map[string]*int4Golden{}
		for _, d := range dirs {
			if g, ok := int4RunOne(t, d); ok {
				got[filepath.Base(d)] = g
			}
		}
		out, err := json.MarshalIndent(got, "", "  ")
		if err != nil {
			t.Fatalf("marshal: %v", err)
		}
		if err := os.WriteFile(int4GoldenPath, append(out, '\n'), 0o644); err != nil {
			t.Fatalf("write: %v", err)
		}
		t.Logf("wrote %s with %d int4 goldens", int4GoldenPath, len(got))
		return
	}

	raw, err := os.ReadFile(int4GoldenPath)
	if errors.Is(err, fs.ErrNotExist) {
		t.Skipf("no int4 goldens at %s — regenerate with GOINFER_INT4_GOLDEN_UPDATE=1", int4GoldenPath)
	}
	if err != nil {
		t.Fatalf("read goldens: %v", err)
	}
	var want map[string]*int4Golden
	if err := json.Unmarshal(raw, &want); err != nil {
		t.Fatalf("parse goldens: %v", err)
	}

	// Tolerance on RECORDED int4 values, not on a distance from f32. Loose enough to survive a
	// different FMA contraction on another architecture, tight enough that a real change to the
	// W4A8 path moves it — the same 5e-3 the family goldens use.
	const valTol = 5e-3
	// gpt2 is the ONLY real, fully-trained checkpoint this gate runs (every other fixture is a tiny/near-random test config,
	// which quantizes far more cleanly than real learned weights with outlier features). Its int4-vs-f32 relative hidden-state
	// error is already large at LAYER 0 and stays so through all 12 layers, with int8 showing the SAME shape at ~7-8x smaller
	// error: ordinary round-to-nearest int4 noise on a trained model, not a logic bug. So gpt2 is held to argmax-exactness plus a
	// floor on centered cosine similarity (the bar TestGPT2_forwardParity's f32 golden uses), not the tiny fixtures' tight
	// per-sample absolute gate.
	//
	// The floor is mutation-checked (int4GroupSize 32->64, decoder/weightmat.go, moves individual samples by up to 7.39 while
	// argmax stays unchanged, so only a cosine floor catches it). The goldens are arm64-baked, so amd64 carries a fixed
	// FMA-contraction offset; 0.995 sits between that healthy offset and the mutation's deficit. Do NOT raise this toward
	// 0.999 without baking per-arch goldens first: 0.999 is BELOW the natural cross-arch baseline and fails a correct build.
	// Figures and the re-calibration: docs/code-notes/decoder.md#gpt2CosFloor
	const gpt2CosFloor = 0.995
	ran := 0
	for _, d := range dirs {
		name := filepath.Base(d)
		w, ok := want[name]
		if !ok {
			continue // a fixture with no recorded golden yet; the census below reports it
		}
		t.Run(name, func(t *testing.T) {
			requireFixtureIdentity(t, d) // a re-pinned tiny fixture reads as an int4 regression otherwise
			g, ok := int4RunOne(t, d)
			if !ok {
				t.Skipf("%s no longer loads at int4", name)
			}
			ran++
			if g.Argmax != w.Argmax {
				t.Errorf("argmax = %d, want %d — the int4 forward changed", g.Argmax, w.Argmax)
			}
			if g.Vocab != w.Vocab {
				t.Fatalf("vocab = %d, want %d", g.Vocab, w.Vocab)
			}
			if len(forcedFallbacks()) > 0 {
				// A forced narrower kernel is another numeric realization of the same arithmetic, so the recorded samples cannot be
				// matched to 5e-3. The argmax above is still exact; the samples are held to a centered-cosine floor, the way gpt2
				// is (see forced_fallbacks_test.go for the measurement).
				if cos := centeredCosine(g.Samples, w.Samples); cos < forcedInt4CosFloor {
					t.Errorf("forced %v: centered cosine(samples) = %g, want >= %g — the forced int4 forward changed", forcedFallbacks(), cos, forcedInt4CosFloor)
				}
				return
			}
			if name == "gpt2" {
				if cos := centeredCosine(g.Samples, w.Samples); cos < gpt2CosFloor {
					t.Errorf("centered cosine(samples) = %g, want >= %g — the int4 forward changed", cos, gpt2CosFloor)
				}
				return
			}
			for i := range w.Samples {
				if i < len(g.Samples) && math.Abs(g.Samples[i]-w.Samples[i]) > valTol {
					t.Errorf("sample[%d] = %g, want %g (Δ %g > %g)",
						i, g.Samples[i], w.Samples[i], math.Abs(g.Samples[i]-w.Samples[i]), valTol)
				}
			}
			for _, c := range []struct {
				n          string
				got, want_ float64
			}{{"sum", g.Sum, w.Sum}, {"sum_sq", g.SumSq, w.SumSq}, {"min", g.Min, w.Min}, {"max", g.Max, w.Max}} {
				// Moments scale with vocab, so the tolerance is relative.
				tol := math.Max(valTol, math.Abs(c.want_)*1e-4)
				if math.Abs(c.got-c.want_) > tol {
					t.Errorf("%s = %g, want %g (Δ %g > %g)", c.n, c.got, c.want_, math.Abs(c.got-c.want_), tol)
				}
			}
		})
	}
	// A count of zero must not read as a pass — the shape this whole item exists to close.
	if ran == 0 {
		t.Fatal("no int4 golden ran: every fixture is absent or unrecorded, so a green result here " +
			"would assert nothing about the int4 path")
	}
	t.Logf("int4 goldens: %d fixtures compared against recorded int4 output", ran)
}

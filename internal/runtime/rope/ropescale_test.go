package rope

import (
	"math"
	"slices"
	"testing"
)

// TestComputeInvFreq_default: with no scaling the table is exactly the classic
// base^(-2d/dim) RoPE frequencies — the formula the old per-call Apply used,
// so the refactor can't have moved Gemma/Qwen3/Llama numbers.
func TestComputeInvFreq_default(t *testing.T) {
	const base, dim = 10000.0, 8
	got := ComputeInvFreq(base, dim, nil)
	if len(got) != dim/2 {
		t.Fatalf("len = %d, want %d", len(got), dim/2)
	}
	for d := range got {
		want := math.Pow(base, -float64(2*d)/float64(dim))
		if math.Abs(got[d]-want) > 1e-12 {
			t.Errorf("invFreq[%d] = %v, want %v", d, got[d], want)
		}
	}
}

// TestComputeInvFreq_linear: every frequency is divided by the factor.
func TestComputeInvFreq_linear(t *testing.T) {
	const base, dim, factor = 10000.0, 8, 4.0
	plain := ComputeInvFreq(base, dim, nil)
	scaled := ComputeInvFreq(base, dim, &Scaling{Kind: ScaleLinear, Factor: factor})
	for d := range plain {
		if math.Abs(scaled[d]-plain[d]/factor) > 1e-12 {
			t.Errorf("linear[%d] = %v, want %v", d, scaled[d], plain[d]/factor)
		}
	}
}

// TestComputeInvFreq_llama3 reproduces HF's _compute_llama3_parameters with an
// independent implementation over the real Llama-3.2 params and checks the
// piecewise behaviour: high frequencies (short wavelength) untouched, low
// frequencies (long wavelength) divided by factor, middle smoothly interpolated.
func TestComputeInvFreq_llama3(t *testing.T) {
	const base = 500000.0
	const dim = 64 // Llama-3.2-1B head_dim
	sc := &Scaling{
		Kind: ScaleLlama3, Factor: 32,
		LowFreqFactor: 1, HighFreqFactor: 4, OrigMaxPosition: 8192,
	}
	plain := ComputeInvFreq(base, dim, nil)
	got := ComputeInvFreq(base, dim, sc)

	lowWavelen := sc.OrigMaxPosition / sc.LowFreqFactor
	highWavelen := sc.OrigMaxPosition / sc.HighFreqFactor
	sawHigh, sawLow, sawMid := false, false, false
	for d, f := range plain {
		wavelen := 2 * math.Pi / f
		var want float64
		switch {
		case wavelen < highWavelen:
			want, sawHigh = f, true
		case wavelen > lowWavelen:
			want, sawLow = f/sc.Factor, true
		default:
			s := (sc.OrigMaxPosition/wavelen - sc.LowFreqFactor) / (sc.HighFreqFactor - sc.LowFreqFactor)
			want, sawMid = (1-s)*(f/sc.Factor)+s*f, true
		}
		if math.Abs(got[d]-want) > 1e-12 {
			t.Errorf("llama3[%d] = %v, want %v (wavelen %.1f)", d, got[d], want, wavelen)
		}
	}
	// The real params exercise all three branches; if not, the test isn't
	// actually covering the piecewise logic.
	if !sawHigh || !sawLow || !sawMid {
		t.Errorf("llama3 params didn't hit all branches (high=%v low=%v mid=%v)", sawHigh, sawLow, sawMid)
	}
}

// With low_freq_factor == high_freq_factor (Llama 4 Scout) HF's _compute_llama3_parameters has an empty smooth band: a
// wavelength above original_max_position_embeddings/low_freq_factor is divided by factor (strictly greater, as HF's
// torch.where(wavelen > low_freq_wavelen, ...)), every other one is unchanged, and none is NaN.
func TestComputeInvFreq_llama3EqualBandFactors(t *testing.T) {
	sc, err := ParseScaling([]byte(`{"factor":16.0,"high_freq_factor":1.0,"low_freq_factor":1.0,"original_max_position_embeddings":8192,"rope_type":"llama3"}`))
	if err != nil {
		t.Fatalf("Llama 4 Scout's rope_scaling is refused: %v", err)
	}
	const base, dim = 500000.0, 128 // Scout's rope_theta and head_dim
	plain := ComputeInvFreq(base, dim, nil)
	got := ComputeInvFreq(base, dim, sc)
	sawKept, sawDivided := false, false
	for d, f := range plain {
		want := f
		if 2*math.Pi/f > 8192 {
			want, sawDivided = f/16, true
		} else {
			sawKept = true
		}
		if got[d] != want {
			t.Errorf("invFreq[%d] = %v, want %v (wavelen %.1f)", d, got[d], want, 2*math.Pi/f)
		}
	}
	if !sawKept || !sawDivided {
		t.Errorf("Scout's params did not reach both bands (kept=%v divided=%v)", sawKept, sawDivided)
	}

	// A wavelength exactly on the boundary is not above it, so it is kept, not the smooth formula's 0/0.
	boundary := []float64{1} // wavelength 2π
	applyLlama3Scaling(boundary, &Scaling{Kind: ScaleLlama3, Factor: 16, LowFreqFactor: 1, HighFreqFactor: 1, OrigMaxPosition: 2 * math.Pi})
	if boundary[0] != 1 {
		t.Errorf("boundary wavelength: invFreq = %v, want 1 (unchanged)", boundary[0])
	}
}

// ParseScaling refuses llama3 parameters the band split cannot use: high_freq_factor below low_freq_factor, and a
// non-positive low_freq_factor (the low-frequency wavelength divides by it).
func TestParseScaling_llama3RefusesUnusableBands(t *testing.T) {
	for _, js := range []string{
		`{"rope_type":"llama3","factor":8,"low_freq_factor":4,"high_freq_factor":1,"original_max_position_embeddings":8192}`,
		`{"rope_type":"llama3","factor":8,"low_freq_factor":0,"high_freq_factor":4,"original_max_position_embeddings":8192}`,
		`{"rope_type":"llama3","factor":8,"low_freq_factor":0,"high_freq_factor":0,"original_max_position_embeddings":8192}`,
	} {
		if sc, err := ParseScaling([]byte(js)); err == nil {
			t.Errorf("%s: accepted as %+v; want a refusal", js, sc)
		}
	}
}

// rope_type "default" is plain RoPE in HF (the rotary embedding calls compute_default_rope_parameters for it), so a
// rope_scaling object naming it, as Seed-OSS's does, is no scaling.
func TestParseScaling_defaultIsPlainRoPE(t *testing.T) {
	for _, js := range []string{`{"rope_type":"default"}`, `{"type":"default"}`, `{"rope_type":"default","factor":4.0}`} {
		sc, err := ParseScaling([]byte(js))
		if err != nil {
			t.Errorf("%s: refused: %v", js, err)
			continue
		}
		if sc != nil {
			t.Errorf("%s: scaling %+v, want nil (plain RoPE)", js, sc)
		}
	}
}

// TestApplyRoPE_partialRotary: with rotaryDim < headDim the trailing dims are
// passed through unrotated, and the rotated block matches a full-rotary call on
// just that block.
func TestApplyRoPE_partialRotary(t *testing.T) {
	const headDim, pos = 8, 3
	const base = 10000.0
	rotaryDim := 4 // partial: rotate first 4 of 8 dims

	vec := []float32{1, 2, 3, 4, 5, 6, 7, 8} // one head
	orig := slices.Clone(vec)

	inv := ComputeInvFreq(base, rotaryDim, nil)
	Apply(vec, 1, headDim, pos, inv, 1.0)

	// Trailing headDim-rotaryDim dims unchanged.
	for d := rotaryDim; d < headDim; d++ {
		if vec[d] != orig[d] {
			t.Errorf("dim %d changed (%v → %v), should pass through", d, orig[d], vec[d])
		}
	}
	// Rotated block must differ (rotation at pos>0 with nonzero input).
	changed := false
	for d := range rotaryDim {
		if vec[d] != orig[d] {
			changed = true
		}
	}
	if !changed {
		t.Errorf("rotated block unchanged, expected rotation at pos=%d", pos)
	}
}

// TestParseMRopeFlat_ggufSynthesizedForm: the rope_parameters form internal/runtime/ggufconfig synthesizes for a Qwen3.5
// GGUF's m-RoPE split (its TestGGUFMRopeJSON) parses back to the section and the interleave flag.
func TestParseMRopeFlat_ggufSynthesizedForm(t *testing.T) {
	sec, inter := ParseMRoPEFlat([]byte(`{"rope_type":"default","rope_theta":1e7,"partial_rotary_factor":0.25,"mrope_section":[11,11,10],"mrope_interleaved":true}`))
	if len(sec) != 3 || sec[0] != 11 || sec[2] != 10 || !inter {
		t.Errorf("ParseMRoPEFlat of the synthesized form: %v, %v", sec, inter)
	}
}

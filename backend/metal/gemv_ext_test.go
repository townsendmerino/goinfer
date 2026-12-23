//go:build darwin

package metal

import (
	"bytes"
	"errors"
	"log/slog"
	"math"
	"math/rand"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/backend/metal/kernels"
	"github.com/townsendmerino/goinfer/decoder"
	dresident "github.com/townsendmerino/goinfer/decoder/resident"
)

// TestGemvExt_bitIdentical is D-B04's identity gate (docs/audit-metal-2026-09-30.md): teacher-forced decode on the tiny
// Qwen3.5 hybrid (DeltaNet layers, and MoE layers with a gated shared expert) with gemvExtOn against the same tokens
// with it off, each on its own freshly built resident. Every logit at every position must match bit for bit, and the
// on arm must have dispatched the coal rows kernel (DeltaNet qkv/z, the shared expert's down) and the SA rows kernel
// (the shared expert's gate|up), or the comparison is of a path with itself.
func TestGemvExt_bitIdentical(t *testing.T) {
	if _, err := CreateSystemDefaultDevice(); err != nil {
		t.Skipf("no metal device: %v", err)
	}
	const steps = 24
	run := func(on bool) ([][]float32, [3]int) {
		prev := gemvExtOn
		gemvExtOn = on
		defer func() { gemvExtOn = prev }()
		m, err := decoder.Load(filepath.Join("../../testdata/qwen35-tiny"), decoder.Options{Quant: "int4", ResidentContext: 256, ResidentKVSlots: 1})
		if err != nil {
			t.Fatalf("load: %v", err)
		}
		defer m.Close()
		r, err := buildResident(m, metalCtxPlan{})
		if err != nil {
			t.Fatalf("build: %v", err)
		}
		defer r.Close()
		var out [][]float32
		e := make([]float32, r.H)
		for pos := range steps {
			r.embed.Row((pos*131+7)%r.V, e)
			out = append(out, slices.Clone(r.ForwardEmb(e, pos)))
		}
		return out, r.gemvExtRows
	}
	ref, off := run(false)
	got, on := run(true)
	if off != [3]int{} {
		t.Fatalf("the off arm dispatched rows kernels: %v", off)
	}
	if on[gemvExtKCoal] == 0 || on[gemvExtKSA] == 0 {
		t.Fatalf("the on arm dispatched coal/sa/resid rows kernels %v: the fixture did not reach the coal and SA sites", on)
	}
	diff := 0
	for p := range ref {
		for i := range ref[p] {
			if math.Float32bits(ref[p][i]) != math.Float32bits(got[p][i]) {
				diff++
			}
		}
	}
	t.Logf("%d positions x %d logits: %d differ; rows-form dispatches coal/sa/resid %v", steps, len(ref[0]), diff, on)
	if diff != 0 {
		t.Fatalf("%d logits differ with gemvExtOn: the rows kernels are not bit-identical to the ones they replace", diff)
	}
}

// TestW4F16QMV_residentDecodeLane exercises the default zero-SRAM half2 W4F16 QMV + fused
// gate+up+activation + f16 down_proj path through buildResident, encodeMixerWalk,
// encodeAttentionWalk, encodeFFNWalk, and StepBatch via GOINFER_METAL_DECODE_LANE.
// Covers:
//   - default decode (GOINFER_METAL_DECODE_LANE="") enables W4F16 and dispatches pQmvF16BiasExact,
//     pQmvF16Resid, and pQmvF16Swiglu (skipping swiglu_quant) on SiLU (synthetic dense) and GeGLU (gemma1-tiny);
//   - explicit GOINFER_METAL_DECODE_LANE=w4a8 disables W4F16 (decodeLaneW4F16 == false, zero pQmvF16* dispatches);
//   - excluded families (sandwich norm, gemma2-tiny) stay bit-identical between default and w4a8;
//   - B >= 2 batched concurrency (buildBatch / StepBatch) remains active under default W4F16 and stays
//     bit-identical to single-slot Forward;
//   - Close drives the device ledger to 0/0.
func TestW4F16QMV_residentDecodeLane(t *testing.T) {
	if _, err := CreateSystemDefaultDevice(); err != nil {
		t.Skipf("no metal device: %v", err)
	}

	runFixture := func(t *testing.T, modelPath string, laneEnv string, toks []int) ([][]float32, map[Pipeline]int, *resident, func()) {
		t.Helper()
		t.Setenv("GOINFER_METAL_DECODE_LANE", laneEnv)
		m, err := decoder.Load(modelPath, decoder.Options{Quant: "int4", ResidentContext: 32})
		if err != nil {
			t.Fatalf("load %s (lane=%q): %v", modelPath, laneEnv, err)
		}
		r, err := buildResident(m, metalCtxPlan{})
		if err != nil {
			_ = m.Close()
			t.Fatalf("buildResident %s (lane=%q): %v", modelPath, laneEnv, err)
		}
		counts := map[Pipeline]int{}
		r.d.SetDispatchHook(func(pl Pipeline) { counts[pl]++ })
		out := make([][]float32, len(toks))
		for pos, id := range toks {
			lg := r.Forward(id, pos)
			if err := r.takeExecErr(); err != nil {
				r.d.SetDispatchHook(nil)
				r.Close()
				_ = m.Close()
				t.Fatalf("Forward(%s, lane=%q, pos=%d): %v", modelPath, laneEnv, pos, err)
			}
			for j, v := range lg {
				if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
					r.d.SetDispatchHook(nil)
					r.Close()
					_ = m.Close()
					t.Fatalf("Forward(%s, lane=%q, pos=%d) logit[%d] = %v", modelPath, laneEnv, pos, j, v)
				}
			}
			out[pos] = slices.Clone(lg)
		}
		r.d.SetDispatchHook(nil)
		cleanup := func() {
			r.Close()
			if a, o := r.d.LedgerLen(); a != 0 || o != 0 {
				t.Errorf("%s (lane=%q): after Close, LedgerLen = %d/%d, want 0/0", modelPath, laneEnv, a, o)
			}
			_ = m.Close()
		}
		return out, counts, r, cleanup
	}

	assertCosine := func(t *testing.T, a, b [][]float32, minCos float64) {
		t.Helper()
		for pos := range a {
			var dot, na, nb float64
			for i := range a[pos] {
				x, y := float64(a[pos][i]), float64(b[pos][i])
				dot += x * y
				na += x * x
				nb += y * y
			}
			cos := dot / (math.Sqrt(na)*math.Sqrt(nb) + 1e-300)
			if cos < minCos {
				t.Errorf("pos %d: W4F16 vs W4A8 logit cosine = %.6f, want >= %.2f", pos, cos, minCos)
			}
		}
	}

	toks := []int{1, 7, 13, 5, 2, 9}

	t.Run("silu_dense_synthetic", func(t *testing.T) {
		w := genTinyWeights(rand.New(rand.NewSource(42)))
		dir := t.TempDir()
		writeDense(t, dir, w)

		w4a8, countsOff, rOff, cleanOff := runFixture(t, dir, "w4a8", toks)
		if rOff.decodeLaneW4F16 {
			cleanOff()
			t.Fatal("GOINFER_METAL_DECODE_LANE=w4a8 left decodeLaneW4F16 true")
		}
		if countsOff[rOff.pQmvF16BiasExact] != 0 || countsOff[rOff.pQmvF16Resid] != 0 || countsOff[rOff.pQmvF16Swiglu] != 0 {
			cleanOff()
			t.Fatalf("GOINFER_METAL_DECODE_LANE=w4a8 dispatched W4F16 kernels: qkv=%d resid=%d swiglu=%d",
				countsOff[rOff.pQmvF16BiasExact], countsOff[rOff.pQmvF16Resid], countsOff[rOff.pQmvF16Swiglu])
		}
		cleanOff()

		w4f16, counts, rOn, cleanOn := runFixture(t, dir, "", toks)
		defer cleanOn()
		if !rOn.decodeLaneW4F16 {
			t.Fatal("default GOINFER_METAL_DECODE_LANE=\"\" did not enable decodeLaneW4F16")
		}
		for l := range rOn.nL {
			if !rOn.canUseF16Lane(l) {
				t.Fatalf("layer %d: canUseF16Lane = false on eligible dense model", l)
			}
		}
		wantPerTok := rOn.nL * len(toks)
		if counts[rOn.pQmvF16BiasExact] != wantPerTok {
			t.Errorf("pQmvF16BiasExact dispatches = %d, want %d", counts[rOn.pQmvF16BiasExact], wantPerTok)
		}
		if counts[rOn.pQmvF16Resid] != 2*wantPerTok { // o-proj + down-proj
			t.Errorf("pQmvF16Resid dispatches = %d, want %d (o-proj + down-proj)", counts[rOn.pQmvF16Resid], 2*wantPerTok)
		}
		if counts[rOn.pQmvF16Swiglu] != wantPerTok {
			t.Errorf("pQmvF16Swiglu dispatches = %d, want %d", counts[rOn.pQmvF16Swiglu], wantPerTok)
		}
		if counts[rOn.pSw] != 0 {
			t.Errorf("swiglu_quant dispatches = %d, want 0 on fused W4F16 lane", counts[rOn.pSw])
		}
		assertCosine(t, w4a8, w4f16, 0.99)
	})

	t.Run("geglu_gemma1_tiny", func(t *testing.T) {
		p := filepath.Join("../../testdata/gemma1-tiny")
		w4a8, countsOff, rOff, cleanOff := runFixture(t, p, "w4a8", toks)
		if rOff.decodeLaneW4F16 || countsOff[rOff.pQmvF16BiasExact] != 0 || countsOff[rOff.pQmvF16Resid] != 0 || countsOff[rOff.pQmvF16Swiglu] != 0 {
			cleanOff()
			t.Fatalf("gemma1-tiny w4a8 opt-out failed: lane=%v dispatches=(%d,%d,%d)",
				rOff.decodeLaneW4F16, countsOff[rOff.pQmvF16BiasExact], countsOff[rOff.pQmvF16Resid], countsOff[rOff.pQmvF16Swiglu])
		}
		cleanOff()

		w4f16, counts, rOn, cleanOn := runFixture(t, p, "", toks)
		defer cleanOn()
		if !rOn.decodeLaneW4F16 {
			t.Fatal("default GOINFER_METAL_DECODE_LANE=\"\" did not enable decodeLaneW4F16 on gemma1-tiny")
		}
		for l := range rOn.nL {
			if !rOn.canUseF16Lane(l) {
				t.Fatalf("gemma1-tiny layer %d: canUseF16Lane = false", l)
			}
		}
		wantPerTok := rOn.nL * len(toks)
		if counts[rOn.pQmvF16BiasExact] != wantPerTok || counts[rOn.pQmvF16Resid] != 2*wantPerTok || counts[rOn.pQmvF16Swiglu] != wantPerTok {
			t.Errorf("gemma1-tiny W4F16 dispatch counts = (qkv:%d resid:%d swiglu:%d), want (%d %d %d)",
				counts[rOn.pQmvF16BiasExact], counts[rOn.pQmvF16Resid], counts[rOn.pQmvF16Swiglu], wantPerTok, 2*wantPerTok, wantPerTok)
		}
		assertCosine(t, w4a8, w4f16, 0.99)
	})

	t.Run("excluded_sandwich_gemma2_tiny_bit_identical", func(t *testing.T) {
		p := filepath.Join("../../testdata/gemma2-tiny")
		w4a8, _, _, cleanOff := runFixture(t, p, "w4a8", toks)
		cleanOff()

		w4f16, counts, rOn, cleanOn := runFixture(t, p, "", toks)
		defer cleanOn()
		for l := range rOn.nL {
			if rOn.canUseF16Lane(l) {
				t.Fatalf("gemma2-tiny (sandwich) layer %d: canUseF16Lane = true, want false", l)
			}
		}
		if counts[rOn.pQmvF16BiasExact] != 0 || counts[rOn.pQmvF16Resid] != 0 || counts[rOn.pQmvF16Swiglu] != 0 {
			t.Errorf("gemma2-tiny dispatched W4F16 QMV kernels despite sandwich exclusion: qkv=%d resid=%d swiglu=%d",
				counts[rOn.pQmvF16BiasExact], counts[rOn.pQmvF16Resid], counts[rOn.pQmvF16Swiglu])
		}
		for pos := range w4a8 {
			for i := range w4a8[pos] {
				if math.Float32bits(w4a8[pos][i]) != math.Float32bits(w4f16[pos][i]) {
					t.Fatalf("gemma2-tiny pos %d logit[%d] differed under default W4F16 (%v vs %v); excluded family must stay bit-identical",
						pos, i, w4a8[pos][i], w4f16[pos][i])
				}
			}
		}
	})

	t.Run("excluded_mla_deepseek_tiny_bit_identical", func(t *testing.T) {
		p := filepath.Join("../../testdata/deepseek-tiny")
		w4a8, _, _, cleanOff := runFixture(t, p, "w4a8", toks)
		cleanOff()

		w4f16, counts, rOn, cleanOn := runFixture(t, p, "", toks)
		defer cleanOn()
		for l := range rOn.nL {
			if rOn.canUseF16Lane(l) {
				t.Fatalf("deepseek-tiny (MLA) layer %d: canUseF16Lane = true, want false", l)
			}
		}
		if counts[rOn.pQmvF16BiasExact] != 0 || counts[rOn.pQmvF16Resid] != 0 || counts[rOn.pQmvF16Swiglu] != 0 {
			t.Errorf("deepseek-tiny dispatched W4F16 kernels despite MLA exclusion: qkv=%d resid=%d swiglu=%d",
				counts[rOn.pQmvF16BiasExact], counts[rOn.pQmvF16Resid], counts[rOn.pQmvF16Swiglu])
		}
		for pos := range w4a8 {
			for i := range w4a8[pos] {
				if math.Float32bits(w4a8[pos][i]) != math.Float32bits(w4f16[pos][i]) {
					t.Fatalf("deepseek-tiny pos %d logit[%d] differed under default W4F16 (%v vs %v)",
						pos, i, w4a8[pos][i], w4f16[pos][i])
				}
			}
		}
	})

	t.Run("excluded_kda_bailing_hybrid_tiny_bit_identical", func(t *testing.T) {
		p := filepath.Join("../../testdata/bailing_hybrid-tiny")
		w4a8, _, _, cleanOff := runFixture(t, p, "w4a8", toks)
		cleanOff()

		w4f16, counts, rOn, cleanOn := runFixture(t, p, "", toks)
		defer cleanOn()
		for l := range rOn.nL {
			if rOn.canUseF16Lane(l) {
				t.Fatalf("bailing_hybrid-tiny (KDA) layer %d: canUseF16Lane = true, want false", l)
			}
		}
		if counts[rOn.pQmvF16BiasExact] != 0 || counts[rOn.pQmvF16Resid] != 0 || counts[rOn.pQmvF16Swiglu] != 0 {
			t.Errorf("bailing_hybrid-tiny dispatched W4F16 kernels despite KDA exclusion: qkv=%d resid=%d swiglu=%d",
				counts[rOn.pQmvF16BiasExact], counts[rOn.pQmvF16Resid], counts[rOn.pQmvF16Swiglu])
		}
		for pos := range w4a8 {
			for i := range w4a8[pos] {
				if math.Float32bits(w4a8[pos][i]) != math.Float32bits(w4f16[pos][i]) {
					t.Fatalf("bailing_hybrid-tiny pos %d logit[%d] differed under default W4F16 (%v vs %v)",
						pos, i, w4a8[pos][i], w4f16[pos][i])
				}
			}
		}
	})

	t.Run("env_parsing_trimmed_case_and_unknown_warning", func(t *testing.T) {
		var buf bytes.Buffer
		decoder.SetLogger(slog.New(slog.NewTextHandler(&buf, &slog.HandlerOptions{Level: slog.LevelWarn})))
		defer decoder.SetLogger(nil)

		for _, tc := range []struct {
			in      string
			want    bool
			wantWrn bool
		}{
			{"", true, false},
			{"w4f16", true, false},
			{" W4F16 ", true, false},
			{"w4a8", false, false},
			{" W4A8 ", false, false},
			{"bogus-lane", true, true},
		} {
			buf.Reset()
			got := metalDecodeLaneW4F16(tc.in)
			if got != tc.want {
				t.Errorf("metalDecodeLaneW4F16(%q) = %v, want %v", tc.in, got, tc.want)
			}
			hasWrn := strings.Contains(buf.String(), "unrecognized GOINFER_METAL_DECODE_LANE")
			if hasWrn != tc.wantWrn {
				t.Errorf("metalDecodeLaneW4F16(%q) warning=%v (%q), want %v", tc.in, hasWrn, buf.String(), tc.wantWrn)
			}
		}
	})

	t.Run("batched_step_active_and_bit_identical_under_default_w4f16", func(t *testing.T) {
		t.Setenv("GOINFER_METAL_DECODE_LANE", "")
		p := filepath.Join("../../testdata/llama-tiny")
		m, err := decoder.Load(p, decoder.Options{Quant: "int4", ResidentContext: 64, ResidentKVSlots: 2})
		if err != nil {
			t.Fatalf("load llama-tiny: %v", err)
		}
		defer m.Close()
		r, err := buildResident(m, metalCtxPlan{})
		if err != nil {
			t.Fatalf("buildResident llama-tiny: %v", err)
		}
		defer func() {
			r.Close()
			if al, ob := r.d.LedgerLen(); al != 0 || ob != 0 {
				t.Errorf("llama-tiny: after Close, LedgerLen = %d/%d, want 0/0", al, ob)
			}
		}()
		a := &metalResident{r: r}
		if !r.decodeLaneW4F16 || !r.canUseF16Lane(0) {
			t.Fatalf("llama-tiny default W4F16 inactive: decodeLaneW4F16=%v canUseF16Lane(0)=%v", r.decodeLaneW4F16, r.canUseF16Lane(0))
		}
		if why := r.stepInputs().ineligible(); why != "" {
			t.Fatalf("batched step declined under default W4F16: %s", why)
		}
		lo, hi := a.BatchStepRange()
		if r.batch == nil || lo != batchMinSeqs || hi < 2 {
			t.Fatalf("BatchStepRange = (%d, %d), batch=%v; want active B>=2 batching under default W4F16", lo, hi, r.batch != nil)
		}

		// Unequal-depth rows: slot 0 runs pos 0..3 while slot 1 is pre-populated at pos 0..1 and batched at pos 2..5.
		seq0 := []int{1, 7, 13, 5}
		seq1 := []int{9, 2, 11, 3, 15, 6}
		emb := func(id int) []float32 {
			e := make([]float32, r.H)
			r.embed.Row(id, e)
			return e
		}
		// Reference: single-slot Forward per sequence.
		ref := make([][][]float32, 2)
		for s, ids := range [][]int{seq0, seq1} {
			if err := a.UseKVSlot(s); err != nil {
				t.Fatalf("UseKVSlot(%d): %v", s, err)
			}
			a.Reset()
			ref[s] = make([][]float32, len(ids))
			for pos, id := range ids {
				lg, err := a.Forward(emb(id), pos)
				if err != nil {
					t.Fatalf("Forward ref slot %d pos %d: %v", s, pos, err)
				}
				ref[s][pos] = slices.Clone(lg)
			}
		}
		// Batched B=2 StepBatch on reset slots with unequal depths (slot 0 at 0..3, slot 1 at 2..5).
		for s := range 2 {
			if err := a.UseKVSlot(s); err != nil {
				t.Fatalf("UseKVSlot(%d): %v", s, err)
			}
			a.Reset()
		}
		if err := a.UseKVSlot(1); err != nil {
			t.Fatalf("UseKVSlot(1): %v", err)
		}
		for pos := range 2 {
			if _, err := a.Forward(emb(seq1[pos]), pos); err != nil {
				t.Fatalf("pre-populate slot 1 pos %d: %v", pos, err)
			}
		}
		counts := map[Pipeline]int{}
		r.d.SetDispatchHook(func(pl Pipeline) { counts[pl]++ })
		defer r.d.SetDispatchHook(nil)
		const steps = 4
		for i := range steps {
			pos0, pos1 := i, i+2
			out, err := a.StepBatch([]dresident.BatchSeq{
				{Slot: 0, Pos: pos0, Emb: emb(seq0[pos0])},
				{Slot: 1, Pos: pos1, Emb: emb(seq1[pos1])},
			})
			if err != nil {
				t.Fatalf("StepBatch step %d (pos %d/%d): %v", i, pos0, pos1, err)
			}
			for j, v := range out[0].Logits {
				if math.Float32bits(v) != math.Float32bits(ref[0][pos0][j]) {
					t.Fatalf("slot 0 pos %d logit[%d]: StepBatch %v != Forward %v under default W4F16",
						pos0, j, v, ref[0][pos0][j])
				}
			}
			for j, v := range out[1].Logits {
				if math.Float32bits(v) != math.Float32bits(ref[1][pos1][j]) {
					t.Fatalf("slot 1 pos %d logit[%d]: StepBatch %v != Forward %v under default W4F16",
						pos1, j, v, ref[1][pos1][j])
				}
			}
		}
		want := steps * r.nL // both rows on one read of the weights
		if counts[r.pQmvF16BiasRows[2]] != want || counts[r.pQmvF16ResidRows[2]] != 2*want || counts[r.pQmvF16SwigluRows[2]] != want || counts[r.pSw] != 0 {
			t.Errorf("StepBatch W4F16 two-row dispatches = (qkv:%d resid:%d swiglu:%d pSw:%d), want (%d %d %d 0)",
				counts[r.pQmvF16BiasRows[2]], counts[r.pQmvF16ResidRows[2]], counts[r.pQmvF16SwigluRows[2]], counts[r.pSw], want, 2*want, want)
		}
	})

	t.Run("phi3_tiny_w4f16_admitted_and_w4a8_declined", func(t *testing.T) {
		p := filepath.Join("../../testdata/phi3-tiny")
		// Default Metal W4F16 admits phi3-tiny int4, dispatches W4F16 kernels, and produces finite logits.
		t.Setenv("GOINFER_METAL_DECODE_LANE", "")
		m, err := decoder.Load(p, decoder.Options{Backend: "metal", Quant: "int4", ResidentContext: 64, RequireBackend: true})
		if err != nil {
			t.Fatalf("phi3-tiny Metal int4 default W4F16 load failed: %v", err)
		}
		defer m.Close()
		if dp := m.DecodePath(); !strings.HasPrefix(dp, "metal-resident (int4") {
			t.Fatalf("phi3-tiny DecodePath = %q, want metal-resident (int4...)", dp)
		}
		logits, counts, rOn, cleanOn := runFixture(t, p, "", toks)
		defer cleanOn()
		if !rOn.decodeLaneW4F16 {
			t.Fatal("phi3-tiny: decodeLaneW4F16 = false under default W4F16")
		}
		for l := range rOn.nL {
			if !rOn.canUseF16Lane(l) {
				t.Fatalf("phi3-tiny layer %d: canUseF16Lane = false", l)
			}
		}
		if counts[rOn.pQmvF16BiasExact] == 0 || counts[rOn.pQmvF16Resid] == 0 || counts[rOn.pQmvF16Swiglu] == 0 || counts[rOn.pSw] != 0 {
			t.Errorf("phi3-tiny W4F16 dispatches = (qkv:%d resid:%d swiglu:%d pSw:%d), want >0 >0 >0 0",
				counts[rOn.pQmvF16BiasExact], counts[rOn.pQmvF16Resid], counts[rOn.pQmvF16Swiglu], counts[rOn.pSw])
		}
		for pos, row := range logits {
			for i, v := range row {
				if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
					t.Fatalf("phi3-tiny pos %d logit[%d] = %v (non-finite)", pos, i, v)
				}
			}
		}
		if err := rOn.checkActQuantHazard("phi3"); err != nil {
			t.Errorf("checkActQuantHazard(phi3) under W4F16 = %v, want nil", err)
		}
		// Runtime LoRA bind must be rejected on a hazard-bearing resident (LoRA disables W4F16 into W4A8).
		if err := rOn.SetAdapter(make([]decoder.ResidentAdapterLayer, rOn.nL)); err == nil ||
			!strings.Contains(err.Error(), "W4A8") || !strings.Contains(err.Error(), "Phi-3's activation outliers") {
			t.Errorf("SetAdapter(non-nil) on phi3-tiny = %v, want W4A8/H2 rejection", err)
		}
		if rOn.loraLayers != nil {
			t.Error("SetAdapter(non-nil) left r.loraLayers non-nil after rejection")
		}
		if err := rOn.SetAdapter(nil); err != nil {
			t.Errorf("SetAdapter(nil) on phi3-tiny = %v, want nil", err)
		}
		rOn.decodeLaneW4F16 = false
		if err := rOn.checkActQuantHazard("phi3"); err == nil || !strings.Contains(err.Error(), "Phi-3's activation outliers") {
			t.Errorf("checkActQuantHazard(phi3) with W4F16 off = %v, want H2 error", err)
		}
		rOn.decodeLaneW4F16 = true

		// End-to-end buildResident teardown path: Metal-layout phi3-tiny declined at Admit under w4a8 must also fail
		// at finishLayerSteps/checkActQuantHazard when buildResident is called directly and cleanly unwind device allocations.
		knobs := decoder.Knobs{"GOINFER_METAL_DECODE_LANE": "w4a8"}
		mDeclined, err := decoder.Load(p, decoder.Options{Backend: "metal", Quant: "int4", ResidentContext: 64, Knobs: &knobs})
		if err != nil {
			t.Fatalf("phi3-tiny Metal-layout w4a8 load: %v", err)
		}
		defer mDeclined.Close()
		if badRes, err := buildResident(mDeclined, metalCtxPlan{}); err == nil {
			badRes.Close()
			t.Fatal("buildResident(phi3-tiny, w4a8) succeeded, want checkActQuantHazard error")
		} else if !strings.Contains(err.Error(), "cannot use W4F16 lane") || !strings.Contains(err.Error(), "Phi-3's activation outliers") {
			t.Fatalf("buildResident(phi3-tiny, w4a8) error = %v, want checkActQuantHazard H2 error", err)
		}

		// Explicit GOINFER_METAL_DECODE_LANE=w4a8 must keep H2 enforced and decline Metal residency.
		mOff, err := decoder.Load(p, decoder.Options{Backend: "metal", Quant: "int4", ResidentContext: 64, RequireBackend: true, Knobs: &knobs})
		if err == nil {
			dp := mOff.DecodePath()
			mOff.Close()
			t.Fatalf("phi3-tiny Metal int4 with GOINFER_METAL_DECODE_LANE=w4a8 was admitted (%s); must decline H2", dp)
		}
		if !errors.Is(err, decoder.ErrBackendDeclined) || !strings.Contains(err.Error(), "Phi-3's activation outliers") {
			t.Fatalf("phi3-tiny w4a8 error = %v, want ErrBackendDeclined naming H2", err)
		}
	})
}

// TestW4F16Step_rowsShareWeightReads holds the batched step on the W4F16 lane at every batch size it takes: each row's logits are
// single-token decode's bits, and the projections run on the kernels that read the weights once for several rows, never once per row.
func TestW4F16Step_rowsShareWeightReads(t *testing.T) {
	if _, err := CreateSystemDefaultDevice(); err != nil {
		t.Skipf("no metal device: %v", err)
	}
	t.Setenv("GOINFER_METAL_DECODE_LANE", "")
	const depth = 3 // row i starts at position depth+i of its own slot
	for _, name := range []string{"llama-tiny", "gemma1-tiny", "smollm3-tiny", "ministral3-tiny", "phi3-tiny", "granite-dense-tiny"} {
		t.Run(name, func(t *testing.T) {
			m, err := decoder.Load(filepath.Join("..", "..", "testdata", name), decoder.Options{Quant: "int4", ResidentContext: 32, ResidentKVSlots: 2 * batchMaxSeqs})
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			r, err := buildResident(m, metalCtxPlan{})
			if err != nil {
				t.Fatal(err)
			}
			defer r.Close()
			if r.batch == nil {
				t.Fatalf("no batched step: %s", r.batchIneligible())
			}
			for l := range r.layers {
				if !r.canUseF16Lane(l) {
					t.Fatalf("layer %d is not on the W4F16 lane", l)
				}
			}
			// slot s and its twin s+batchMaxSeqs hold the same history; the twin decodes alone.
			for s := range 2 * batchMaxSeqs {
				if err := r.useKVSlot(s); err != nil {
					t.Fatal(err)
				}
				for pos := range depth + s%batchMaxSeqs {
					r.ForwardEmb(mc3Emb(r, (pos*7+s%batchMaxSeqs*13+1)%r.V), pos)
				}
			}
			for B := 2; B <= batchMaxSeqs; B++ {
				seqs := make([]batchSeq, B)
				ref := make([][]float32, B)
				for i := range seqs {
					seqs[i] = batchSeq{slot: i, pos: depth + i, emb: mc3Emb(r, (B*11+i*5+2)%r.V)}
					if err := r.useKVSlot(i + batchMaxSeqs); err != nil {
						t.Fatal(err)
					}
					ref[i] = slices.Clone(r.ForwardEmb(seqs[i].emb, seqs[i].pos))
				}
				counts := map[Pipeline]int{}
				r.stopExec()
				r.d.SetDispatchHook(func(p Pipeline) { counts[p]++ })
				got, _, err := r.forwardMulti(seqs)
				r.d.SetDispatchHook(nil)
				if err != nil {
					t.Fatal(err)
				}
				diff := 0
				for i := range got {
					for j := range got[i] {
						if math.Float32bits(got[i][j]) != math.Float32bits(ref[i][j]) {
							diff++
						}
					}
				}
				if diff != 0 {
					t.Errorf("B=%d: %d of %d logits differ from single-token decode", B, diff, B*r.V)
				}
				if n := counts[r.pQmvF16BiasExact] + counts[r.pQmvF16Resid] + counts[r.pQmvF16Swiglu]; n != 0 {
					t.Errorf("B=%d: %d projections read the weights for one row alone, want 0", B, n)
				}
				rows := 0
				for n := 2; n <= kernels.W4F16RowsMax; n++ {
					if a, o, g := counts[r.pQmvF16BiasRows[n]], counts[r.pQmvF16ResidRows[n]], counts[r.pQmvF16SwigluRows[n]]; a != g || o != 2*a {
						t.Errorf("B=%d: %d-row dispatches: qkv %d, o and down %d, gate|up %d; want o and down at twice the others", B, n, a, o, g)
					}
					rows += n * counts[r.pQmvF16BiasRows[n]]
				}
				if rows != B*r.nL {
					t.Errorf("B=%d: the shared reads served %d rows over %d layers, want %d", B, rows, r.nL, B*r.nL)
				}
			}
		})
	}
}

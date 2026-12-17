//go:build cuda && goinfer_testhooks

package cuda

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	gc "github.com/eitamring/gocudrv/cuda"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
)

// Whole-model parity for the Gated-DeltaNet hybrid ON CUDA: the resident runner vs the
// CPU program walker, fed the SAME fixed token sequence, logits compared as the run gets long.
//
// Long is the point. Three of every four layers carry a recurrent state that COMPOUNDS, so the
// wiring errors this family invites — a mixer misroute, a conv ring slip, the state left un-reset,
// the value-head → key-head GVA map inverted — do not show as a bad first token. They show as a
// cosine that decays. A single-token check would pass on all of them.
//
// The gated softmax layers are gated here too, and they are the half the residency PLAN did not
// anticipate: q_proj is double width ([query ‖ gate] per head) and the context is scaled by
// sigmoid(gate) before o_proj. Reading that weight as an ordinary q_proj produces plausible logits
// from the wrong tensor, which is exactly what an argmax-only check would wave through.
func TestQwen35ResidentParityCUDA(t *testing.T) {
	if os.Getenv("GOINFER_DNET_PARITY_CUDA") == "" {
		t.Skip("qwen3.5 DeltaNet resident parity (set GOINFER_DNET_PARITY_CUDA=1)")
	}
	if err := gc.Init(); err != nil {
		t.Skipf("cuInit failed (no driver): %v", err)
	}
	if _, err := gc.GetDevice(0); err != nil {
		t.Skipf("no CUDA device: %v", err)
	}
	// BOTH siblings. The MoE one is load-bearing twice over: it is the only CUDA coverage of a
	// DeltaNet mixer paired with a sparse FFN in the same layer, AND the only coverage of the
	// SIGMOID-GATED shared expert (qwen3_5_moe carries shared_expert_gate, inherited from
	// Qwen2-MoE) that FeatMoEGatedShared claims. That feature is declared on the strength of
	// this subtest, not ahead of it.
	// int4 for the MoE one, and that is a real constraint rather than a convenience: this
	// backend's stacked-expert GEMVs are W4A8 only and decline int8 experts outright. The dense
	// sibling has no experts, so it runs at the same int8int8 the WebGPU gate uses.
	for _, fx := range []struct{ name, quant string }{
		{"qwen3_5-tiny", "int8int8"},
		{"qwen3_5_moe-tiny", "int4"},
		{"olmicro-tiny", "int4"},
		{"lfm3-tiny", "int4"},
		{"spark2-5-tiny", "int4"},
		{"glm4-tiny", "int4"},
		{"exaone4-tiny", "int4"},
		{"olmo2-tiny", "int4"},
		{"granitemoe-tiny", "int4"},
		{"starcoder2-tiny", "int4"},
		{"gpt-bigcode-tiny", "int4"},
		{"qwen1-tiny", "int4"},
		{"arcee-tiny", "int4"},
		{"seed-oss-tiny", "int4"},
		{"ernie4-5-tiny", "int4"},
		{"helium-tiny", "int4"},
		{"stablelm-tiny", "int4"},
		{"olmo-tiny", "int4"},
		{"hunyuan-dense-tiny", "int4"},
		{"olmoe-tiny", "int4"},
		{"dots1-tiny", "int4"},
		{"glm1-tiny", "int4"},
		{"hunyuan-moe-tiny", "int4"},
	} {
		t.Run(fx.name, func(t *testing.T) {
			qwen35ResidentParityCUDA(t, "../../decoder/testdata/"+fx.name, fx.quant)
		})
	}
	if ck := os.Getenv("GOINFER_DNET_CKPT_CUDA"); ck != "" { // a bigger/real checkpoint, opt-in
		t.Run("env", func(t *testing.T) { qwen35ResidentParityCUDA(t, ck, "int8int8") })
	}
}

func qwen35ResidentParityCUDA(t *testing.T, ckpt, quant string) {
	if _, err := os.Stat(ckpt + "/model.safetensors"); err != nil {
		// Stat the weights, not the directory, so a partial or absent external fixture skips cleanly.
		t.Skipf("no qwen3_5 fixture at %s (committed tiny fixtures are in decoder/testdata; refforward's docs/anchors.md names their pin script): %v", ckpt, err)
	}
	if v := os.Getenv("GOINFER_DNET_QUANT_CUDA"); v != "" {
		quant = v
	}

	mRes, err := decoder.Load(ckpt, decoder.Options{Backend: "cuda", Quant: quant})
	if err != nil {
		t.Fatalf("load cuda: %v", err)
	}
	defer mRes.Close()
	rf := mRes.ResidentForwardForTest()
	if rf == nil {
		// Non-vacuity: this test is worthless if it silently measures CPU-vs-CPU, and a declined
		// residency is exactly how that happens.
		t.Fatalf("qwen3.5 did not go resident (BuildResident refused) — decode path %q; decline: %s", mRes.DecodePath(), mRes.ResidentDecline())
	}
	t.Logf("resident decode path: %s", mRes.DecodePath())

	// The CPU arm runs at the SAME weight quant, so what is being measured is WIRING, not the
	// int8 gap. The resident path still quantizes activations the CPU keeps in f32, which is the
	// floor this cosine sits on — it should be flat, not decaying.
	mCPU, err := decoder.Load(ckpt, decoder.Options{Backend: "cpu", Quant: quant})
	if err != nil {
		t.Fatalf("load cpu: %v", err)
	}
	defer mCPU.Close()

	ntok := 128
	if v := os.Getenv("GOINFER_DNET_NTOK_CUDA"); v != "" {
		if n, e := strconv.Atoi(v); e == nil {
			ntok = n
		}
	}
	_, _, _, _, _, _, vocab := mCPU.Dims()
	checks := map[int]bool{1: true, 2: true, 4: true, 8: true, 16: true, 64: true, 128: true, 512: true}

	cache := mCPU.NewCache(ntok + 1)
	rf.Reset()
	worst, first, agree := 1.0, 1.0, 0
	var firstRun [][]float32 // the resident's own opening logits, for the replay check below
	for i := range ntok {
		tok := (i*131 + 7) % vocab
		lc, err := mCPU.ForwardForTest(tok, cache)
		if err != nil {
			t.Fatalf("cpu forward[%d]: %v", i, err)
		}
		lr, err := rf.Forward(mRes.EmbedResidentForTest(tok), i)
		if err != nil {
			t.Fatalf("resident forward[%d]: %v", i, err)
		}
		if len(firstRun) < 16 {
			firstRun = append(firstRun, slices.Clone(lr))
		}
		if argmaxF32(lc) == argmaxF32(lr) {
			agree++
		}
		cos, maxAbs := cosF32(lc, lr)
		if i == 0 {
			first = cos
		}
		if cos < worst {
			worst = cos
		}
		if checks[i+1] || i+1 == ntok {
			t.Logf("  tok %4d: cosine=%.6f maxAbs=%.4g argmax_match=%v", i+1, cos, maxAbs, argmaxF32(lc) == argmaxF32(lr))
		}
	}
	t.Logf("  worst cosine over %d tokens: %.6f (tok1 %.6f, drift %.4f); argmax agree %d/%d",
		ntok, worst, first, first-worst, agree, ntok)

	// DRIFT is the wiring signal, and it is checked separately from the absolute floor on
	// purpose: a recurrence that is merely coarse sits flat and low, while one that is wired
	// wrong decays. Conflating the two into a single floor loses that distinction — and it is
	// the distinction that says whether to widen a tolerance or go find a bug.
	if first-worst > 0.02 {
		t.Errorf("cosine DRIFTS over the run: tok1 %.6f → worst %.6f (Δ%.4f). The recurrent state "+
			"compounds; a decaying cosine is a wiring error, not quantization noise", first, worst, first-worst)
	}
	if worst < 0.95 {
		t.Errorf("worst cosine %.6f < 0.95 — below the resident-path floor the other families hold", worst)
	}

	// SECOND GENERATION on the same model — a REPLAY, not another CPU comparison.
	//
	// The recurrent state compounds and is NOT positional, so unlike a KV cache the next sequence
	// cannot simply overwrite it; it has to be zeroed (audit C-01). The first loop cannot see
	// that: the state buffers are allocated zeroed, so a runner that never resets still passes
	// its first generation.
	//
	// Comparing generation 2 against the CPU does not see it either — measured. Deleting the
	// DeltaNet arm of residentDecoder.Reset and re-running left the cosine above 0.95, because
	// the decay gate shrinks the stale state faster than 16 tokens of comparison can notice. So
	// this replays the FIRST run's opening tokens and requires the resident to reproduce ITS OWN
	// logits. Same inputs + same (reset) state ⇒ the same output, to f32 determinism — a bound
	// nothing but leftover state can break, and one no tolerance argument can absorb.
	const replay = 16
	rf.Reset()
	worstReplay := 1.0
	for i := range replay {
		lr, err := rf.Forward(mRes.EmbedResidentForTest((i*131+7)%vocab), i)
		if err != nil {
			t.Fatalf("resident replay[%d]: %v", i, err)
		}
		if cos, _ := cosF32(firstRun[i], lr); cos < worstReplay {
			worstReplay = cos
		}
	}
	t.Logf("  replay of the first %d tokens after Reset: worst self-cosine %.9f", replay, worstReplay)
	if worstReplay < 0.9999999 {
		t.Errorf("replaying the same tokens after Reset gives DIFFERENT logits (worst self-cosine "+
			"%.9f): the recurrent state carried over from the first sequence. residentDecoder.Reset "+
			"must zero {win, dnState}, not just Mamba's {win, ssm}", worstReplay)
	}
}

// Olmo Hybrid on CUDA against the CPU. The family's DeltaNet layers
// widen the write gate to [0, 2) (NegEigval) and run the output norm at an epsilon of their own (ONormEps); the bar is the one
// the other DeltaNet families hold in TestQwen35ResidentParityCUDA: worst cosine >= 0.95, drift <= 0.02, and the replay after
// Reset reproducing the first run. Each setting is then dropped at the build (dnSettingPlantForTest) and the run is scored
// again against the same CPU logits.

const olmoParityTokens = 128

// olmoParity is one CUDA run against the CPU's logits at the same tokens.
type olmoParity struct {
	worst, first, replay float64
	agree                int
}

func (p olmoParity) red() bool {
	return p.first-p.worst > 0.02 || p.worst < 0.95 || p.replay < 0.9999999
}

func olmoCPULogits(t *testing.T, ckpt, quant string) ([][]float32, int) {
	t.Helper()
	m, err := decoder.Load(ckpt, decoder.Options{Backend: "cpu", Quant: quant})
	if err != nil {
		t.Fatalf("load cpu: %v", err)
	}
	defer m.Close()
	_, _, _, _, _, _, vocab := m.Dims()
	cache := m.NewCache(olmoParityTokens + 1)
	out := make([][]float32, olmoParityTokens)
	for i := range olmoParityTokens {
		l, err := m.ForwardForTest((i*131+7)%vocab, cache)
		if err != nil {
			t.Fatalf("cpu forward[%d]: %v", i, err)
		}
		out[i] = slices.Clone(l)
	}
	return out, vocab
}

func olmoCUDARun(t *testing.T, ckpt, quant string, cpu [][]float32, vocab, plant int) olmoParity {
	t.Helper()
	dnSettingPlantForTest = plant
	defer func() { dnSettingPlantForTest = 0 }()
	m, err := decoder.Load(ckpt, decoder.Options{Backend: "cuda", Quant: quant})
	if err != nil {
		t.Fatalf("load cuda: %v", err)
	}
	defer m.Close()
	rf := m.ResidentForwardForTest()
	if rf == nil {
		t.Fatalf("olmo_hybrid did not go resident on CUDA (path %q): %s", m.DecodePath(), m.ResidentDecline())
	}
	rf.Reset()
	p := olmoParity{worst: 1, first: 1, replay: 1}
	var opening [][]float32
	for i := range olmoParityTokens {
		lr, err := rf.Forward(m.EmbedResidentForTest((i*131+7)%vocab), i)
		if err != nil {
			t.Fatalf("resident forward[%d]: %v", i, err)
		}
		if len(opening) < 16 {
			opening = append(opening, slices.Clone(lr))
		}
		if argmaxF32(cpu[i]) == argmaxF32(lr) {
			p.agree++
		}
		cos, _ := cosF32(cpu[i], lr)
		if i == 0 {
			p.first = cos
		}
		p.worst = min(p.worst, cos)
	}
	rf.Reset()
	for i := range opening {
		lr, err := rf.Forward(m.EmbedResidentForTest((i*131+7)%vocab), i)
		if err != nil {
			t.Fatalf("resident replay[%d]: %v", i, err)
		}
		cos, _ := cosF32(opening[i], lr)
		p.replay = min(p.replay, cos)
	}
	return p
}

// olmoParityWithPlants runs the CPU once, the unplanted CUDA build and each plant; it returns the plants' results.
func olmoParityWithPlants(t *testing.T, ckpt, quant string) map[string]olmoParity {
	t.Cleanup(func() { dnSettingPlantForTest = 0 })
	cpu, vocab := olmoCPULogits(t, ckpt, quant)
	base := olmoCUDARun(t, ckpt, quant, cpu, vocab, 0)
	t.Logf("%s at %s, %d tokens: worst cosine %.6f (tok1 %.6f, drift %.4f), argmax agree %d/%d, replay self-cosine %.9f",
		ckpt, quant, olmoParityTokens, base.worst, base.first, base.first-base.worst, base.agree, olmoParityTokens, base.replay)
	if base.red() {
		t.Errorf("olmo_hybrid on CUDA fails the DeltaNet families' bar against the CPU (worst >= 0.95, drift <= 0.02, replay >= 0.9999999)")
	}
	plants := map[string]olmoParity{}
	for _, pl := range []struct {
		name string
		kind int
	}{{"NegEigval dropped", dnSettingPlantDropNegEigval}, {"ONormEps dropped", dnSettingPlantDropONormEps}} {
		p := olmoCUDARun(t, ckpt, quant, cpu, vocab, pl.kind)
		t.Logf("plant %q: worst cosine %.6f (tok1 %.6f, drift %.4f), argmax agree %d/%d, red=%v",
			pl.name, p.worst, p.first, p.first-p.worst, p.agree, olmoParityTokens, p.red())
		plants[pl.name] = p
	}
	return plants
}

// O-2: the tiny fixture. Both plants must be red (the ONormEps one too, which O-2 read at 0.620; the kernel chain carries it as
// well, O-1).
func TestOlmoHybridResidentParityCUDA_tiny(t *testing.T) {
	const ckpt = "../../testdata/olmo_hybrid-tiny"
	requireDeviceAndFixture(t, ckpt)
	if _, err := os.Stat(ckpt + "/model.safetensors"); err != nil {
		t.Skipf("no olmo_hybrid-tiny weights: %v", err)
	}
	plants := olmoParityWithPlants(t, ckpt, "int8int8")
	for _, name := range []string{"NegEigval dropped", "ONormEps dropped"} {
		if !plants[name].red() {
			t.Errorf("the %s plant is not red at the family bar on olmo_hybrid-tiny", name)
		}
	}
}

// O-3: a real checkpoint, named by GOINFER_OLMO_HYBRID_CKPT (from ~/models, never the archive), at int4 on both sides. Both
// plants are logged; neither is required red.
func TestOlmoHybridResidentParityCUDA_real(t *testing.T) {
	ckpt := os.Getenv("GOINFER_OLMO_HYBRID_CKPT")
	if ckpt == "" {
		t.Skip("set GOINFER_OLMO_HYBRID_CKPT to a real Olmo Hybrid checkpoint")
	}
	requireDeviceAndFixture(t, ckpt)
	olmoParityWithPlants(t, ckpt, "int4")
}

// O-4: olmo_hybrid-tiny builds resident on CUDA under the KV options the admission census's olmo_hybrid cells read, which
// OP4cu-c1's table declined: the default, the resident cache at f32, and the CPU-side KV cache at i8 and f16 (KVQuant, serve's
// --kv mapped onto the CPU cache). A resident cache at f16 or i8 (KVPrecision) is refused at load for this family before the
// build, by the f16 KV family list and the missing CUDA int8 KV cache, on main as here; the test requires those two refused by
// the KV cache.
func TestOlmoHybridResident_kvOptions(t *testing.T) {
	const ckpt = "../../testdata/olmo_hybrid-tiny"
	requireDeviceAndFixture(t, ckpt)
	if _, err := os.Stat(ckpt + "/model.safetensors"); err != nil {
		t.Skipf("no olmo_hybrid-tiny weights: %v", err)
	}
	for _, c := range []struct {
		name     string
		o        decoder.Options
		required bool
	}{
		{"default", decoder.Options{}, true},
		{"KVPrecision f32", decoder.Options{KVPrecision: "f32"}, true},
		{"KVQuant i8", decoder.Options{KVQuant: "i8"}, true},
		{"KVQuant f16", decoder.Options{KVQuant: "f16"}, true},
		{"KVPrecision f16", decoder.Options{KVPrecision: "f16"}, false},
		{"KVPrecision i8", decoder.Options{KVPrecision: "i8"}, false},
	} {
		o := c.o
		o.Backend, o.Quant = "cuda", "int8int8"
		m, err := decoder.Load(ckpt, o)
		if err != nil {
			if c.required {
				t.Errorf("%s: load: %v", c.name, err)
			} else if !strings.Contains(err.Error(), "cannot be delivered on the cuda KV cache") {
				t.Errorf("%s: refused at load, but not by the KV cache: %v", c.name, err)
			} else {
				t.Logf("%s: refused at load by the KV cache, as on main (not this change's): %v", c.name, err)
			}
			continue
		}
		if !c.required {
			m.Close()
			t.Errorf("%s: loaded; the resident KV cache refuses it for this family", c.name)
			continue
		}
		if m.ResidentForwardForTest() == nil {
			t.Errorf("%s: not resident (path %q): %s", c.name, m.DecodePath(), m.ResidentDecline())
		} else {
			t.Logf("%s: resident, path %s", c.name, m.DecodePath())
		}
		m.Close()
	}
}

func runQwen4Parity(t *testing.T, ckpt, quant string, cacheExperts bool, cacheSlots int, seq []int, minCos float64, minAgree int) ([][]float32, *decoder.Model) {
	t.Helper()
	opts := decoder.Options{
		Backend:         "cuda",
		Quant:           quant,
		MoECacheExperts: cacheExperts,
		MoECacheSlots:   cacheSlots,
	}
	mRes, err := decoder.Load(ckpt, opts)
	if err != nil {
		t.Fatalf("load cuda (%s, cache=%v): %v", quant, cacheExperts, err)
	}
	rf := mRes.ResidentForwardForTest()
	if rf == nil {
		mRes.Close()
		t.Fatalf("qwen4 did not go resident (%s, cache=%v) — path=%q decline=%s", quant, cacheExperts, mRes.DecodePath(), mRes.ResidentDecline())
	}
	t.Logf("resident decode path (%s, cache=%v): %s", quant, cacheExperts, mRes.DecodePath())

	mCPU, err := decoder.Load(ckpt, decoder.Options{Backend: "cpu", Quant: quant})
	if err != nil {
		mRes.Close()
		t.Fatalf("load cpu (%s): %v", quant, err)
	}
	defer mCPU.Close()

	cache := mCPU.NewCache(len(seq) + 1)
	rf.Reset()

	var cudaLogits [][]float32
	worst, first, agree := 1.0, 1.0, 0
	for i, tok := range seq {
		lc, err := mCPU.ForwardForTest(tok, cache)
		if err != nil {
			mRes.Close()
			t.Fatalf("cpu forward[%d]: %v", i, err)
		}
		lr, err := rf.Forward(mRes.EmbedResidentForTest(tok), i)
		if err != nil {
			mRes.Close()
			t.Fatalf("cuda forward[%d]: %v", i, err)
		}
		cudaLogits = append(cudaLogits, slices.Clone(lr))
		if argmaxF32(lc) == argmaxF32(lr) {
			agree++
		}
		cos, maxAbs := cosF32(lc, lr)
		if i == 0 {
			first = cos
		}
		if cos < worst {
			worst = cos
		}
		if i == 0 || i == 7 || i == 11 || i == len(seq)-1 {
			t.Logf("  pos %2d (tok %3d): cos=%.6f maxAbs=%.4g argmax=%d/%d", i, tok, cos, maxAbs, argmaxF32(lr), argmaxF32(lc))
		}
	}
	t.Logf("  summary (%s, cache=%v): worst=%.6f first=%.6f drift=%.4f argmax=%d/%d",
		quant, cacheExperts, worst, first, first-worst, agree, len(seq))
	if worst < minCos {
		t.Errorf("cosine too low (%s, cache=%v): worst %.6f < %.6f", quant, cacheExperts, worst, minCos)
	}
	if first-worst > 0.02 {
		t.Errorf("cosine drifted (%s, cache=%v): tok0 %.6f -> worst %.6f", quant, cacheExperts, first, worst)
	}
	if agree < minAgree {
		t.Errorf("argmax agreement too low (%s, cache=%v): %d/%d < %d/%d", quant, cacheExperts, agree, len(seq), minAgree, len(seq))
	}
	return cudaLogits, mRes
}

// TestQwen4_cudaResidentParity verifies CUDA GPU-resident Qwen4-MoE against the CPU path and the HF golden
// across int8int8, int4, C' expert caching, Reset() second-sequence bit-identity, EOS PLE boundaries,
// sparse QSA block selection past indexer_budget=8 (pos >= 11), and explicit named declines.
func TestQwen4_cudaResidentParity(t *testing.T) {
	requireCUDADevice(t)
	const ckpt = "../../decoder/testdata/qwen4-moe-tiny"
	if _, err := os.Stat(ckpt + "/model.safetensors"); err != nil {
		t.Skipf("qwen4-moe-tiny fixture missing: %v", err)
	}

	rawGold, err := os.ReadFile("../../decoder/testdata/qwen4_moe_tiny_text_golden.json")
	if err != nil {
		t.Fatalf("read golden: %v", err)
	}
	var gold struct {
		PromptIDs  []int     `json:"prompt_ids"`
		Argmax     int       `json:"argmax"`
		LastLogits []float32 `json:"last_logits"`
	}
	if err := json.Unmarshal(rawGold, &gold); err != nil {
		t.Fatalf("parse golden: %v", err)
	}

	seq := append(slices.Clone(gold.PromptIDs), 17, 29, 2, 41, 53, 67, 89, 101, 123, 145, 167, 189, 211, 233, 19, 31)

	t.Run("int8int8", func(t *testing.T) {
		logits, mRes := runQwen4Parity(t, ckpt, "int8int8", false, 0, seq, 0.995, 28)
		defer mRes.Close()
		pLast := logits[len(gold.PromptIDs)-1]
		cosG, _ := cosF32(gold.LastLogits, pLast)
		t.Logf("  vs HF f32 golden: cos=%.6f argmax=%d (golden=%d)", cosG, argmaxF32(pLast), gold.Argmax)
		if cosG < 0.99 {
			t.Errorf("int8int8 vs HF golden cosine %.6f < 0.99", cosG)
		}
		if argmaxF32(pLast) != gold.Argmax {
			t.Errorf("int8int8 argmax = %d, want golden %d", argmaxF32(pLast), gold.Argmax)
		}

		rf := mRes.ResidentForwardForTest()
		rf.Reset()
		for i, tok := range seq[:16] {
			lr, err := rf.Forward(mRes.EmbedResidentForTest(tok), i)
			if err != nil {
				t.Fatalf("replay forward[%d]: %v", i, err)
			}
			for j := range lr {
				if math.Float32bits(lr[j]) != math.Float32bits(logits[i][j]) {
					t.Fatalf("Reset replay diverged at pos %d vocab %d: got %g, want %g", i, j, lr[j], logits[i][j])
				}
			}
		}
	})

	var int4Logits [][]float32
	t.Run("int4", func(t *testing.T) {
		var mRes *decoder.Model
		int4Logits, mRes = runQwen4Parity(t, ckpt, "int4", false, 0, seq, 0.98, 27)
		defer mRes.Close()
	})

	t.Run("int4_cache_experts", func(t *testing.T) {
		cachedLogits, mRes := runQwen4Parity(t, ckpt, "int4", true, 2, seq, 0.98, 27)
		defer mRes.Close()
		rf := mRes.ResidentForwardForTest()
		cr, ok := rf.(*cudaResident)
		if !ok {
			t.Fatalf("expected *cudaResident, got %T", rf)
		}
		st, enabled := cr.ExpertCacheStats()
		if !enabled || st.Hits+st.Misses == 0 {
			t.Fatalf("C' expert cache did not run: enabled=%v stats=%+v", enabled, st)
		}
		t.Logf("  C' expert cache stats: slots=%d hits=%d misses=%d", st.Slots, st.Hits, st.Misses)
		if len(int4Logits) != len(cachedLogits) {
			t.Fatalf("int4 reference logits missing (%d vs %d) — cannot verify C' cache bit-identity", len(int4Logits), len(cachedLogits))
		}
		for i := range cachedLogits {
			for j := range cachedLogits[i] {
				if math.Float32bits(cachedLogits[i][j]) != math.Float32bits(int4Logits[i][j]) {
					t.Fatalf("C' cached int4 diverged from uncached int4 at pos %d vocab %d: %g vs %g",
						i, j, cachedLogits[i][j], int4Logits[i][j])
				}
			}
		}
	})

	t.Run("declines", func(t *testing.T) {
		mG32, err := decoder.Load(ckpt, decoder.Options{Backend: "cuda", Quant: "int8int8", ActQuantGroup: 32})
		if err != nil {
			t.Fatalf("load actG32: %v", err)
		}
		defer mG32.Close()
		if mG32.ResidentForwardForTest() != nil {
			t.Errorf("actG32 should decline for Qwen4-MoE, got resident")
		}
		if !strings.Contains(mG32.ResidentDecline(), "Qwen4-MoE") {
			t.Errorf("actG32 decline %q should name Qwen4-MoE", mG32.ResidentDecline())
		}

		if mI8, err := decoder.Load(ckpt, decoder.Options{Backend: "cuda", Quant: "int4", KVPrecision: "i8"}); err == nil {
			mI8.Close()
			t.Errorf("expected error for explicit KVPrecision=i8 on qwen4_moe")
		} else if !strings.Contains(err.Error(), "qwen4_moe") {
			t.Errorf("kv i8 error %q should name qwen4_moe", err.Error())
		}

		mRes, err := decoder.Load(ckpt, decoder.Options{Backend: "cuda", Quant: "int4"})
		if err != nil {
			t.Fatalf("load default int4: %v", err)
		}
		defer mRes.Close()
		rf := mRes.ResidentForwardForTest()
		if rf == nil {
			t.Fatalf("default int4 load should stay resident; decline=%s", mRes.ResidentDecline())
		}
		cr := rf.(*cudaResident)
		if cr.kvI8 || cr.kvF16 {
			t.Errorf("Qwen4-MoE default KV must stay f32, got kvF16=%v kvI8=%v", cr.kvF16, cr.kvI8)
		}
		if batched, why := cr.PrefillPath(); batched || !strings.Contains(why, "Qwen4-MoE") {
			t.Errorf("PrefillPath() = (%v, %q), want sequential naming Qwen4-MoE", batched, why)
		}
		if batched, _ := cr.VerifyPath(); batched {
			t.Errorf("VerifyPath() = batched, want sequential for Qwen4-MoE")
		}
	})
}

// TestQwen4_cudaPrefixReuseMatchesFresh exercises decoder.Model's Generate reset and prefix-reuse
// wiring on the GPU: two Generate calls on the same CUDA-resident model where the second reuses
// the first call's prefix (PrefillReused > 0), followed by a divergent third call (PrefillReused == 0),
// asserting bit-identical generated tokens against fresh CUDA loads for the same prompts.
func TestQwen4_cudaPrefixReuseMatchesFresh(t *testing.T) {
	requireCUDADevice(t)
	const ckpt = "../../decoder/testdata/qwen4-moe-tiny"
	if _, err := os.Stat(ckpt + "/model.safetensors"); err != nil {
		t.Skipf("qwen4-moe-tiny fixture missing: %v", err)
	}

	genGreedy := func(t *testing.T, m *decoder.Model, prompt []int, n int) ([]int, *decoder.Generation) {
		t.Helper()
		ch, g := m.Generate(context.Background(), prompt, n, decoder.SamplingParams{Temperature: 0})
		var out []int
		for tok := range ch {
			out = append(out, tok)
		}
		if err := g.Err(); err != nil {
			t.Fatalf("Generate: %v", err)
		}
		if g.ResidentDeclined != "" {
			t.Fatalf("Generate declined resident path: %q", g.ResidentDeclined)
		}
		return out, g
	}

	mShared, err := decoder.Load(ckpt, decoder.Options{Backend: "cuda", Quant: "int8int8"})
	if err != nil {
		t.Fatalf("Load shared: %v", err)
	}
	defer mShared.Close()
	if mShared.ResidentForwardForTest() == nil {
		t.Fatalf("shared load did not go resident: %s", mShared.ResidentDecline())
	}

	// Turn 1: prompt crossing EOS=2 so PLE segment-relative history resets mid-prompt.
	prompt1 := []int{1, 10, 20, 30, 2, 40, 50}
	gen1, g1 := genGreedy(t, mShared, prompt1, 4)
	t.Logf("turn 1: prompt=%d reused=%d gen=%v", len(prompt1), g1.PrefillReused, gen1)

	// Turn 2: strict extension of turn 1's committed sequence so prefix reuse fires (from > 0).
	prompt2 := append(append(slices.Clone(prompt1), gen1...), 60, 70, 80, 90)
	gen2, g2 := genGreedy(t, mShared, prompt2, 6)
	t.Logf("turn 2 (reuse): prompt=%d reused=%d gen=%v", len(prompt2), g2.PrefillReused, gen2)
	if g2.PrefillReused <= 0 {
		t.Fatalf("turn 2 did not reuse prefix: PrefillReused = %d, want > 0", g2.PrefillReused)
	}

	// Fresh CUDA load for prompt2 must produce identical tokens.
	mFresh2, err := decoder.Load(ckpt, decoder.Options{Backend: "cuda", Quant: "int8int8"})
	if err != nil {
		t.Fatalf("Load fresh2: %v", err)
	}
	fresh2, gf2 := genGreedy(t, mFresh2, prompt2, 6)
	mFresh2.Close()
	t.Logf("fresh 2: prompt=%d reused=%d gen=%v", len(prompt2), gf2.PrefillReused, fresh2)
	if !slices.Equal(gen2, fresh2) {
		t.Fatalf("reused turn 2 tokens %v != fresh load tokens %v (PrefillReused=%d)", gen2, fresh2, g2.PrefillReused)
	}

	// Turn 3: divergent prompt triggers a full reset (from == 0) through Generate and must match a fresh load.
	prompt3 := []int{5, 15, 25, 35, 2, 45, 55}
	gen3, g3 := genGreedy(t, mShared, prompt3, 6)
	t.Logf("turn 3 (reset): prompt=%d reused=%d gen=%v", len(prompt3), g3.PrefillReused, gen3)
	if g3.PrefillReused != 0 {
		t.Fatalf("turn 3 should not reuse prefix on divergent prompt: PrefillReused = %d", g3.PrefillReused)
	}
	mFresh3, err := decoder.Load(ckpt, decoder.Options{Backend: "cuda", Quant: "int8int8"})
	if err != nil {
		t.Fatalf("Load fresh3: %v", err)
	}
	fresh3, _ := genGreedy(t, mFresh3, prompt3, 6)
	mFresh3.Close()
	if !slices.Equal(gen3, fresh3) {
		t.Fatalf("reset turn 3 tokens %v != fresh load tokens %v", gen3, fresh3)
	}

	// TruncateTo keeps per-sequence PLE token history in step with the cache: TruncateTo(k) trims
	// pleTokens to k, and TruncateTo(0) resets Qwen4 state directly (without calling Reset()) so
	// forwarding prompt3 from position 0 produces bit-identical logits to a Reset() run.
	rf := mShared.ResidentForwardForTest()
	cr := rf.(*cudaResident)
	rf.Reset()
	var resetLogits []float32
	for i, tok := range prompt3 {
		l, err := rf.Forward(mShared.EmbedResidentForTest(tok), i)
		if err != nil {
			t.Fatalf("reset forward[%d]: %v", i, err)
		}
		if i == len(prompt3)-1 {
			resetLogits = slices.Clone(l)
		}
	}
	rf.TruncateTo(3)
	var trimmedLen int
	if err := cr.do(func() error {
		trimmedLen = len(cr.q4.pleTokens)
		return nil
	}); err != nil {
		t.Fatalf("inspect pleTokens after TruncateTo(3): %v", err)
	}
	if trimmedLen != 3 {
		t.Fatalf("pleTokens len after TruncateTo(3) = %d, want 3", trimmedLen)
	}
	rf.TruncateTo(0)
	var truncLogits []float32
	for i, tok := range prompt3 {
		l, err := rf.Forward(mShared.EmbedResidentForTest(tok), i)
		if err != nil {
			t.Fatalf("post-TruncateTo(0) forward[%d]: %v", i, err)
		}
		if i == len(prompt3)-1 {
			truncLogits = slices.Clone(l)
		}
	}
	for j := range resetLogits {
		if math.Float32bits(truncLogits[j]) != math.Float32bits(resetLogits[j]) {
			t.Fatalf("post-TruncateTo(0) logits diverged at vocab %d: got %g, want %g", j, truncLogits[j], resetLogits[j])
		}
	}
}

// TestCUDAUploadLayers_emptyFinalNormRefusedForNonQwen4 verifies that uploadLayers only skips
// finalNorm upload for Qwen4-MoE (which uses finalMixer instead of a final norm) and fails loudly
// when any other family has an empty FinalNorm tensor.
func TestCUDAUploadLayers_emptyFinalNormRefusedForNonQwen4(t *testing.T) {
	requireCUDADevice(t)
	const ckpt = "../../decoder/testdata/seed-oss-tiny"
	if _, err := os.Stat(ckpt + "/model.safetensors"); err != nil {
		t.Skipf("seed-oss-tiny fixture missing: %v", err)
	}
	m, err := decoder.Load(ckpt, decoder.Options{Backend: "cpu", Quant: "int4"})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer m.Close()

	m.BackendView().Weights().FinalNorm = nil
	be := &cudaBackend{}
	rf, ok, err := be.BuildResident(m)
	if rf != nil {
		_ = rf.Close()
	}
	if ok || err == nil {
		t.Fatalf("BuildResident on non-Qwen4 model with empty FinalNorm: ok=%v err=%v, want failure", ok, err)
	}
	t.Logf("non-Qwen4 empty FinalNorm refused as expected: %v", err)
}

// TestQwen4BuildParams_refusesHCCountOver32 verifies that buildQwen4Params refuses HCCount > 32
// because qwen4_hc_inject_gate launches a single 32-thread block.
func TestQwen4BuildParams_refusesHCCountOver32(t *testing.T) {
	const ckpt = "../../decoder/testdata/qwen4-moe-tiny"
	if _, err := os.Stat(ckpt + "/model.safetensors"); err != nil {
		t.Skipf("qwen4-moe-tiny fixture missing: %v", err)
	}
	m, err := decoder.Load(ckpt, decoder.Options{Backend: "cpu"})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer m.Close()

	m.BackendView().Weights().Arch.Qwen4.HCCount = 33
	if _, err := buildQwen4Params(m, 512); err == nil {
		t.Fatalf("buildQwen4Params accepted HCCount=33, want refusal (> 32 threads in qwen4_hc_inject_gate)")
	}
}

// TestQwen4_cudaPLEReadErrorPropagates verifies that a failing disk-backed PLE n-gram row read
// returns an error from Model.Generate (both during prefill and during decode) rather than
// logging a warning and continuing with zeroed PLE inputs.
func TestQwen4_cudaPLEReadErrorPropagates(t *testing.T) {
	requireCUDADevice(t)
	const ckpt = "../../decoder/testdata/qwen4-moe-tiny"
	if _, err := os.Stat(ckpt + "/model.safetensors"); err != nil {
		t.Skipf("qwen4-moe-tiny fixture missing: %v", err)
	}
	m, err := decoder.Load(ckpt, decoder.Options{Backend: "cuda", Quant: "int8int8"})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer m.Close()
	if m.ResidentForwardForTest() == nil {
		t.Fatalf("expected resident CUDA load, decline=%s", m.ResidentDecline())
	}

	a := m.BackendView().Weights().Arch
	q4 := a.Qwen4
	if q4 == nil || len(q4.PLELayerIDs) == 0 {
		t.Fatalf("expected Qwen4 arch with PLE layers")
	}
	pleLayer := a.Qwen4Head.Layers[q4.PLELayerIDs[0]-1].PLE
	origTable := pleLayer.NgramTable
	origShards := pleLayer.DiskShards
	t.Cleanup(func() {
		pleLayer.NgramTable = origTable
		pleLayer.DiskShards = origShards
	})

	injected := errors.New("injected ple disk read failure")

	// 1. Fail on the first prefill token.
	pleLayer.NgramTable = nil
	pleLayer.DiskShards = []archparts.Qwen4NgramShard{{
		RowStart: 0,
		Rows:     1 << 30,
		RowInto:  func(int, []float32) error { return injected },
	}}
	ch, g := m.Generate(context.Background(), []int{1, 10}, 4, decoder.SamplingParams{Temperature: 0})
	for range ch {
	}
	if err := g.Err(); err == nil || !strings.Contains(err.Error(), injected.Error()) {
		t.Fatalf("prefill PLE read failure: Generate.Err() = %v, want error containing %q", err, injected.Error())
	}

	// 2. Succeed on 2-token prefill, then fail on the first decode token.
	readsPerToken := (q4.NgramSize - 1) * q4.HeadsPerNgram
	failAfter := 2 * readsPerToken
	reads := 0
	pleLayer.DiskShards = []archparts.Qwen4NgramShard{{
		RowStart: 0,
		Rows:     1 << 30,
		RowInto: func(off int, dst []float32) error {
			reads++
			if reads > failAfter {
				return injected
			}
			copy(dst, origTable[off:off+len(dst)])
			return nil
		},
	}}
	ch2, g2 := m.Generate(context.Background(), []int{1, 10}, 4, decoder.SamplingParams{Temperature: 0})
	for range ch2 {
	}
	if err := g2.Err(); err == nil || !strings.Contains(err.Error(), injected.Error()) {
		t.Fatalf("decode PLE read failure: Generate.Err() = %v, want error containing %q", err, injected.Error())
	}
}

// MiniCPM5-MoE on CUDA against the CPU. The committed fixture (minicpm5-moe-tiny: hidden 32, MoE intermediate 24) is under the
// CUDA MoE kernels' 32-element alignment and declines residency, so the test widens a copy in a temp dir
// (minicpm5WidenedFixture) and runs that. The bar is the family bar of TestQwen35ResidentParityCUDA (worst cosine >= 0.95,
// drift <= 0.02, the replay after Reset reproducing the first run), with one allowance: up to minicpm5TieMax positions may
// read under the floor when each is a near-tie. Both sides quantize activations at int4, each with its own rounding, and on
// random weights a router whose top experts nearly tie flips at one position. A near-tie here is a low position between two
// high ones (no decay) where the CPU's own logits also move when its int4 projections run on f32 activations
// (decoder.SetInt4FloatActForTest): the position is sensitive to activation rounding on the CPU itself, which a CUDA wiring
// error is not. The plant drops the shared expert from every layer of the built resident, and the same bar must go red on it.

const (
	minicpm5ParityTokens = 128
	minicpm5TieMax       = 2     // isolated near-tie positions allowed under the floor
	minicpm5TieNeighbour = 0.999 // a near-tie position's neighbours read at least this
)

type minicpm5Parity struct {
	cos    []float64
	agree  int
	replay float64
}

// grade returns the worst cosine and the drift (first minus worst) over every position but the near-ties, and the count of
// low positions that are not near-ties. sensitive marks the positions where the CPU's logits move with activation rounding.
func (p minicpm5Parity) grade(sensitive map[int]bool) (worst, drift float64, ties []int, bad int) {
	worst = 1
	for i, c := range p.cos {
		if c >= 0.95 {
			worst = min(worst, c)
			continue
		}
		isolated := i > 0 && i+1 < len(p.cos) && p.cos[i-1] >= minicpm5TieNeighbour && p.cos[i+1] >= minicpm5TieNeighbour
		if isolated && sensitive[i] && len(ties) < minicpm5TieMax {
			ties = append(ties, i)
			continue
		}
		bad++
		worst = min(worst, c)
	}
	return worst, p.cos[0] - worst, ties, bad
}

func (p minicpm5Parity) red(sensitive map[int]bool) bool {
	worst, drift, _, bad := p.grade(sensitive)
	return bad > 0 || worst < 0.95 || drift > 0.02 || p.agree < len(p.cos)-minicpm5TieMax || p.replay < 0.9999999
}

func (p minicpm5Parity) report(sensitive map[int]bool) string {
	worst, drift, ties, bad := p.grade(sensitive)
	return fmt.Sprintf("worst cosine %.6f outside near-ties (tok1 %.6f, drift %.4f), near-tie positions %v (cos %v), other low positions %d, argmax agree %d/%d, replay self-cosine %.9f",
		worst, p.cos[0], drift, ties, tieCos(p.cos, ties), bad, p.agree, len(p.cos), p.replay)
}

func tieCos(cos []float64, at []int) []string {
	var out []string
	for _, i := range at {
		out = append(out, fmt.Sprintf("%.3f", cos[i]))
	}
	return out
}

// minicpm5CUDARun decodes minicpm5ParityTokens positions resident on CUDA against the CPU logits cpu, then replays the first 16
// after Reset. plant, when non-nil, edits the built resident before the run.
func minicpm5CUDARun(t *testing.T, ckpt, quant string, cpu [][]float32, vocab int, plant func(*testing.T, *cudaResident)) minicpm5Parity {
	t.Helper()
	m, err := decoder.Load(ckpt, decoder.Options{Backend: "cuda", Quant: quant})
	if err != nil {
		t.Fatalf("load cuda: %v", err)
	}
	defer m.Close()
	rf := m.ResidentForwardForTest()
	if rf == nil {
		t.Fatalf("minicpm5_moe did not go resident on CUDA (path %q): %s", m.DecodePath(), m.ResidentDecline())
	}
	r, ok := rf.(*cudaResident)
	if !ok {
		t.Fatalf("resident is %T, want *cudaResident", rf)
	}
	if !slices.ContainsFunc(r.layers, func(l cudaLayer) bool { return l.walk.FFN.FFN.MoE.SharedIntermediateDim > 0 }) {
		t.Fatal("no layer of the resident carries a shared expert")
	}
	if plant != nil {
		plant(t, r)
	}
	rf.Reset()
	p := minicpm5Parity{replay: 1}
	var opening [][]float32
	for i := range minicpm5ParityTokens {
		lr, err := rf.Forward(m.EmbedResidentForTest((i*131+7)%vocab), i)
		if err != nil {
			t.Fatalf("resident forward[%d]: %v", i, err)
		}
		if len(opening) < 16 {
			opening = append(opening, slices.Clone(lr))
		}
		if argmaxF32(cpu[i]) == argmaxF32(lr) {
			p.agree++
		}
		cos, _ := cosF32(cpu[i], lr)
		p.cos = append(p.cos, cos)
	}
	rf.Reset()
	for i := range opening {
		lr, err := rf.Forward(m.EmbedResidentForTest((i*131+7)%vocab), i)
		if err != nil {
			t.Fatalf("resident replay[%d]: %v", i, err)
		}
		cos, _ := cosF32(opening[i], lr)
		p.replay = min(p.replay, cos)
	}
	return p
}

func TestMiniCPM5ResidentParityCUDA(t *testing.T) {
	const src, quant = "../../decoder/testdata/minicpm5-moe-tiny", "int4" // the CUDA stacked-expert GEMVs are int4 only
	requireDeviceAndFixture(t, src)
	ckpt := minicpm5WidenedFixture(t, src)

	cpuLogits := func(floatAct bool) ([][]float32, int) {
		mc, err := decoder.Load(ckpt, decoder.Options{Backend: "cpu", Quant: quant})
		if err != nil {
			t.Fatalf("load cpu: %v", err)
		}
		defer mc.Close()
		decoder.SetInt4FloatActForTest(mc, floatAct)
		defer decoder.SetInt4FloatActForTest(mc, false)
		_, _, _, _, _, _, vocab := mc.Dims()
		cache := mc.NewCache(minicpm5ParityTokens + 1)
		out := make([][]float32, minicpm5ParityTokens)
		for i := range minicpm5ParityTokens {
			l, err := mc.ForwardForTest((i*131+7)%vocab, cache)
			if err != nil {
				t.Fatalf("cpu forward[%d] (f32 activations %v): %v", i, floatAct, err)
			}
			out[i] = slices.Clone(l)
		}
		return out, vocab
	}
	cpu, vocab := cpuLogits(false)
	cpuF, _ := cpuLogits(true)
	if n := decoder.Int4FloatActMissedForTest(); n != 0 {
		t.Fatalf("%d int4 projections ran on int8 activations with f32 activations requested", n)
	}
	sensitive := map[int]bool{}
	for i := range cpu {
		if c, _ := cosF32(cpu[i], cpuF[i]); c < minicpm5TieNeighbour {
			sensitive[i] = true
		}
	}
	t.Logf("positions where the CPU's logits move with activation rounding (cosine under %g): %v", minicpm5TieNeighbour, slices.Sorted(maps.Keys(sensitive)))

	base := minicpm5CUDARun(t, ckpt, quant, cpu, vocab, nil)
	t.Logf("minicpm5_moe widened at %s, %d positions: %s", quant, minicpm5ParityTokens, base.report(sensitive))
	if base.red(sensitive) {
		t.Errorf("minicpm5_moe on CUDA fails the family bar against the CPU (worst >= 0.95 and drift <= 0.02 outside at most %d isolated near-ties, argmax agree >= %d/%d, replay >= 0.9999999)",
			minicpm5TieMax, minicpm5ParityTokens-minicpm5TieMax, minicpm5ParityTokens)
	}

	planted := minicpm5CUDARun(t, ckpt, quant, cpu, vocab, func(t *testing.T, r *cudaResident) {
		for i := range r.layers {
			r.layers[i].walk.FFN.FFN.MoE.SharedIntermediateDim = 0
		}
	})
	t.Logf("plant (shared expert dropped on every layer): %s, red=%v", planted.report(sensitive), planted.red(sensitive))
	if !planted.red(sensitive) {
		t.Error("with the shared expert dropped, the CUDA run still passes the bar: this test cannot see a broken MoE layer")
	}
}

// minicpm5WidenedFixture writes a random-weight copy of the MiniCPM5-MoE checkpoint at src into a test temp dir at widths the
// CUDA resident accepts (hidden 64, MoE and shared-expert intermediate 64, dense intermediate 128) and returns its path. Tensor
// names, attention head shapes and the rest of the config are the source's; each tensor is drawn from a normal at the source
// tensor's own mean and spread, from a fixed seed. It tests wiring, so the weights need no meaning.
func minicpm5WidenedFixture(t *testing.T, src string) string {
	t.Helper()
	const hidden, moeInter, denseInter = 64, 64, 128
	raw, err := os.ReadFile(filepath.Join(src, "model.safetensors"))
	if err != nil {
		t.Skipf("no fixture at %s: %v", src, err)
	}
	var cfg map[string]any
	cfgRaw, err := os.ReadFile(filepath.Join(src, "config.json"))
	if err != nil {
		t.Fatalf("read config: %v", err)
	}
	if err := json.Unmarshal(cfgRaw, &cfg); err != nil {
		t.Fatalf("parse config: %v", err)
	}
	cfg["hidden_size"], cfg["moe_intermediate_size"], cfg["intermediate_size"] = hidden, moeInter, denseInter

	if len(raw) < 8 {
		t.Fatalf("%s: truncated safetensors", src)
	}
	hlen := binary.LittleEndian.Uint64(raw[:8])
	var hdr map[string]json.RawMessage
	if err := json.Unmarshal(raw[8:8+hlen], &hdr); err != nil {
		t.Fatalf("parse safetensors header: %v", err)
	}
	data := raw[8+hlen:]
	type tinfo struct {
		Dtype   string `json:"dtype"`
		Shape   []int  `json:"shape"`
		Offsets [2]int `json:"data_offsets"`
	}
	// shape gives a tensor's widened [out, in]: only the hidden size and the FFN widths change.
	shape := func(name string, s []int) []int {
		inter := moeInter
		if strings.Contains(name, "layers.0.mlp.") { // the dense prefix layer (first_k_dense_replace 1)
			inter = denseInter
		}
		switch {
		case strings.HasSuffix(name, "norm.weight"):
			return []int{hidden}
		case strings.Contains(name, "e_score_correction_bias"):
			return s
		case strings.Contains(name, "down_proj"):
			return []int{hidden, inter}
		case strings.Contains(name, "gate_proj") || strings.Contains(name, "up_proj"):
			return []int{inter, hidden}
		case strings.Contains(name, "o_proj"):
			return []int{hidden, s[1]}
		default: // embed_tokens, lm_head, the router, q/k/v
			return []int{s[0], hidden}
		}
	}
	rng := rand.New(rand.NewPCG(20261217, 0))
	names := make([]string, 0, len(hdr))
	for name := range hdr {
		if name != "__metadata__" {
			names = append(names, name)
		}
	}
	slices.Sort(names)
	outHdr := map[string]tinfo{}
	var blob []byte
	for _, name := range names {
		var ti tinfo
		if err := json.Unmarshal(hdr[name], &ti); err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if ti.Dtype != "F32" {
			t.Fatalf("%s: dtype %s, want F32", name, ti.Dtype)
		}
		var mean, sq float64
		n := (ti.Offsets[1] - ti.Offsets[0]) / 4
		for off := ti.Offsets[0]; off < ti.Offsets[1]; off += 4 {
			v := float64(math.Float32frombits(binary.LittleEndian.Uint32(data[off:])))
			mean += v
			sq += v * v
		}
		mean /= float64(n)
		std := math.Sqrt(max(0, sq/float64(n)-mean*mean))
		if std == 0 {
			std = 0.02
		}
		s := shape(name, ti.Shape)
		cnt := 1
		for _, d := range s {
			cnt *= d
		}
		start := len(blob)
		for range cnt {
			blob = binary.LittleEndian.AppendUint32(blob, math.Float32bits(float32(mean+std*rng.NormFloat64())))
		}
		outHdr[name] = tinfo{Dtype: "F32", Shape: s, Offsets: [2]int{start, len(blob)}}
	}
	hb, err := json.Marshal(outHdr)
	if err != nil {
		t.Fatal(err)
	}
	for len(hb)%8 != 0 {
		hb = append(hb, ' ')
	}
	out := binary.LittleEndian.AppendUint64(nil, uint64(len(hb)))
	out = append(append(out, hb...), blob...)
	cb, err := json.Marshal(cfg)
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "config.json"), cb, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), out, 0o644); err != nil {
		t.Fatal(err)
	}
	return dir
}

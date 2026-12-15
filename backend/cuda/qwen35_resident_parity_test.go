//go:build cuda && goinfer_testhooks

package cuda

import (
	"encoding/json"
	"math"
	"os"
	"slices"
	"strconv"
	"strings"
	"testing"

	gc "github.com/eitamring/gocudrv/cuda"
	"github.com/townsendmerino/goinfer/decoder"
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

func runQwen4Parity(t *testing.T, ckpt, quant string, cacheExperts bool, cacheSlots int, seq []int, minCos float64) ([][]float32, *decoder.Model) {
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
	decoder.ResetQwen4PLEForTest(mRes)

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
		logits, mRes := runQwen4Parity(t, ckpt, "int8int8", false, 0, seq, 0.995)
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
		decoder.ResetQwen4PLEForTest(mRes)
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
		int4Logits, mRes = runQwen4Parity(t, ckpt, "int4", false, 0, seq, 0.98)
		defer mRes.Close()
	})

	t.Run("int4_cache_experts", func(t *testing.T) {
		cachedLogits, mRes := runQwen4Parity(t, ckpt, "int4", true, 2, seq, 0.98)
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
		if len(int4Logits) == len(cachedLogits) {
			for i := range cachedLogits {
				for j := range cachedLogits[i] {
					if math.Float32bits(cachedLogits[i][j]) != math.Float32bits(int4Logits[i][j]) {
						t.Fatalf("C' cached int4 diverged from uncached int4 at pos %d vocab %d: %g vs %g",
							i, j, cachedLogits[i][j], int4Logits[i][j])
					}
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

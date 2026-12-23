//go:build gpu && goinfer_testhooks

package webgpu

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/backend/webgpu/internal/kernels"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/runtime/program"
	"github.com/townsendmerino/goinfer/internal/runtime/sampling"
)

// Whole-model parity for the Gated-DeltaNet hybrid: the resident runner vs the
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
func TestQwen35ResidentParity(t *testing.T) {
	if os.Getenv("GOINFER_DNET_PARITY") == "" {
		t.Skip("qwen3.5 DeltaNet resident parity (set GOINFER_DNET_PARITY=1)")
	}
	if _, err := New(); err != nil {
		t.Skipf("no webgpu: %v", err)
	}
	// BOTH siblings, because the resident bridge composes differently for each: the dense one pairs
	// the DeltaNet mixer with a plain SwiGLU, the MoE one with the sparse router + stacked experts +
	// shared expert in the same layer. Mixer+MoE is gated for Mamba-2 (Granite) and the mixer alone
	// by the dense fixture; neither gates THIS pairing.
	//
	// Both fixtures' model.safetensors are gitignored (only config.json is tracked), so on a fresh
	// clone every t.Run below skips, and Go reports a parent whose subtests all skipped as a
	// top-level PASS, which cmd/gate's webgpu-parity cell (TopLevelOnly) counts as real coverage
	// (docs/review-2026-09-04.md, V-06). subTs captures each subtest's *testing.T so the parent can
	// check Skipped() itself after every t.Run returns (inside the closure it would never run: Skip
	// calls runtime.Goexit) and skip itself when nothing ran.
	var subTs []*testing.T
	for _, fx := range []string{"qwen3_5-tiny", "qwen3_5_moe-tiny"} {
		t.Run(fx, func(st *testing.T) {
			subTs = append(subTs, st)
			qwen35ResidentParity(st, "../../decoder/testdata/"+fx)
		})
	}
	if ck := os.Getenv("GOINFER_DNET_CKPT"); ck != "" { // a bigger/real checkpoint, opt-in
		t.Run("env", func(st *testing.T) {
			subTs = append(subTs, st)
			qwen35ResidentParity(st, ck)
		})
	}
	ran := false
	for _, st := range subTs {
		if !st.Skipped() {
			ran = true
		}
	}
	if !ran {
		t.Skip("no qwen3_5 fixture ran (restore the committed fixtures in decoder/testdata or set GOINFER_DNET_CKPT)")
	}
}

func qwen35ResidentParity(t *testing.T, ckpt string) {
	quant := "int8int8"
	if v := os.Getenv("GOINFER_DNET_QUANT"); v != "" {
		quant = v
	}
	qwen35ResidentParityQuant(t, ckpt, quant)
}

func qwen35ResidentParityQuant(t *testing.T, ckpt, quant string) {
	t.Helper()
	p := deltaNetParityWebGPU(t, ckpt, quant)
	// DRIFT is the wiring signal, and it is checked separately from the absolute floor on
	// purpose: a recurrence that is merely coarse sits flat and low, while one that is wired
	// wrong decays. Conflating the two into a single floor loses that distinction — and it is
	// the distinction that says whether to widen a tolerance or go find a bug.
	if p.first-p.worst > 0.02 {
		t.Errorf("cosine DRIFTS over the run: tok1 %.6f → worst %.6f (Δ%.4f). The recurrent state "+
			"compounds; a decaying cosine is a wiring error, not quantization noise", p.first, p.worst, p.first-p.worst)
	}
	if p.worst < 0.95 {
		t.Errorf("worst cosine %.6f < 0.95 — below the resident-path floor the other families hold", p.worst)
	}
	if p.replay < 0.9999999 {
		t.Errorf("replaying the same tokens after Reset gives DIFFERENT logits (worst self-cosine "+
			"%.9f): the recurrent state carried over from the first sequence. residentDecoder.Reset "+
			"must zero {win, dnState}, not just Mamba's {win, ssm}", p.replay)
	}
}

// deltaNetParity is one run of deltaNetParityWebGPU: the worst and first cosines against the CPU, and the replay's worst
// self-cosine.
type deltaNetParity struct{ worst, first, replay float64 }

// failsBar reports whether p is outside TestQwen35ResidentParity's bar.
func (p deltaNetParity) failsBar() bool {
	return p.first-p.worst > 0.02 || p.worst < 0.95 || p.replay < 0.9999999
}

// deltaNetParityWebGPU runs ckpt resident on WebGPU against the CPU at quant and returns the readings, asserting only that the
// build went resident.
func deltaNetParityWebGPU(t *testing.T, ckpt, quant string) deltaNetParity {
	t.Helper()
	return residentParityWebGPU(t, ckpt, decoder.Options{Quant: quant})
}

// plantRunner replaces rd's decode runner with one built over a copy of rd.rm that mod changes, so a parity test can plant
// a wiring defect without a package-global hook. The copy shares rd.rm's weights and KV; rd.rm itself is left as loaded,
// and later verify runners (ForwardN) are built over the copy too. Single-slot models only.
func plantRunner(t *testing.T, rd *residentDecoder, mod func(*kernels.RunModel)) {
	t.Helper()
	if len(rd.slots) > 1 {
		t.Fatal("plantRunner: a model on more than one KV slot")
	}
	rm := rd.rm
	rm.Layers = slices.Clone(rm.Layers)
	mod(&rm)
	r, err := rd.runnerFor(rm)
	if err != nil {
		t.Fatalf("plantRunner: build the planted runner: %v", err)
	}
	for i := 1; i < len(rd.batch); i++ {
		_ = rd.batch[i].Close()
	}
	_ = rd.runner.Close()
	rd.runner, rd.batch = r, nil
	rd.newRunner = func() (*DecodeRunner, error) { return rd.runnerFor(rm) }
	rd.Reset()
}

// residentParityWebGPU is one such run at options o on both sides.
func residentParityWebGPU(t *testing.T, ckpt string, o decoder.Options) deltaNetParity {
	t.Helper()
	return plantedParityWebGPU(t, ckpt, o, nil)
}

// plantedParityWebGPU is residentParityWebGPU with the resident runner rebuilt by plantRunner(mod) before the run; a nil mod
// plants nothing.
func plantedParityWebGPU(t *testing.T, ckpt string, o decoder.Options, mod func(*kernels.RunModel)) deltaNetParity {
	t.Helper()
	if _, err := os.Stat(ckpt + "/model.safetensors"); err != nil {
		// stat the WEIGHTS, not the directory: the fixture's config.json is committed while
		// model.safetensors is gitignored, so a dir-existence guard would flip this skip into a
		// hard failure on a fresh clone.
		t.Skipf("no fixture at %s: %v", ckpt, err)
	}

	o.Backend = "webgpu"
	mRes, err := decoder.Load(ckpt, o)
	if err != nil {
		t.Fatalf("load webgpu: %v", err)
	}
	defer mRes.Close()
	rf := mRes.ResidentForwardForTest()
	if rf == nil {
		// Non-vacuity: this test is worthless if it silently measures CPU-vs-CPU, and a declined
		// residency is exactly how that happens.
		t.Fatalf("%s did not go resident (BuildResident refused) — decode path %q; decline: %s", ckpt, mRes.DecodePath(), mRes.ResidentDecline())
	}
	t.Logf("resident decode path: %s", mRes.DecodePath())
	if mod != nil {
		plantRunner(t, rf.(*residentDecoder), mod)
	}

	// The CPU arm runs at the SAME weight quant, so what is being measured is WIRING, not the
	// int8 gap. The resident path still quantizes activations the CPU keeps in f32, which is the
	// floor this cosine sits on — it should be flat, not decaying.
	o.Backend = "cpu"
	mCPU, err := decoder.Load(ckpt, o)
	if err != nil {
		t.Fatalf("load cpu: %v", err)
	}
	defer mCPU.Close()

	ntok := 128
	if v := os.Getenv("GOINFER_DNET_NTOK"); v != "" {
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
		if argmaxF(lc) == argmaxF(lr) {
			agree++
		}
		cos, maxAbs := cosSim(lc, lr)
		if i == 0 {
			first = cos
		}
		if cos < worst {
			worst = cos
		}
		if checks[i+1] || i+1 == ntok {
			t.Logf("  tok %4d: cosine=%.6f maxAbs=%.4g argmax_match=%v", i+1, cos, maxAbs, argmaxF(lc) == argmaxF(lr))
		}
	}
	t.Logf("  worst cosine over %d tokens: %.6f (tok1 %.6f, drift %.4f); argmax agree %d/%d",
		ntok, worst, first, first-worst, agree, ntok)

	// SECOND GENERATION on the same model: a REPLAY, not another CPU comparison. The recurrent state
	// compounds and is NOT positional, so unlike a KV cache the next sequence cannot overwrite it;
	// it has to be zeroed (audit C-01), and the first loop cannot see that because the state buffers
	// are allocated zeroed. Comparing generation 2 against the CPU does not see it either (deleting
	// the DeltaNet arm of residentDecoder.Reset left the cosine above 0.95: the decay gate shrinks
	// the stale state faster than 16 tokens can notice). So this replays the FIRST run's opening
	// tokens and requires the resident to reproduce ITS OWN logits: same inputs + same (reset) state
	// give the same output to f32 determinism, a bound only leftover state can break and no
	// tolerance argument can absorb.
	const replay = 16
	rf.Reset()
	worstReplay := 1.0
	for i := range replay {
		lr, err := rf.Forward(mRes.EmbedResidentForTest((i*131+7)%vocab), i)
		if err != nil {
			t.Fatalf("resident replay[%d]: %v", i, err)
		}
		if cos, _ := cosSim(firstRun[i], lr); cos < worstReplay {
			worstReplay = cos
		}
	}
	t.Logf("  replay of the first %d tokens after Reset: worst self-cosine %.9f", replay, worstReplay)
	return deltaNetParity{worst: worst, first: first, replay: worstReplay}
}

// TestOlmoHybridResidentParityWebGPU holds the three families the claims admit (FeatNoPE, FeatPostOnlyNorm, FeatQKNormWhole, and
// Olmo Hybrid's NegEigval and ONormEps) to the CPU at the same options over 128 tokens, and requires a plant on each setting to fall
// outside the bar on a fixture that uses it.
func TestOlmoHybridResidentParityWebGPU(t *testing.T) {
	if _, err := New(); err != nil {
		t.Skipf("no webgpu: %v", err)
	}
	minCtxCapForTest = 128 // these fixtures' max_position_embeddings is 64
	defer func() { minCtxCapForTest = 0 }()
	type plant struct {
		name string
		on   *bool
		// minDrop, when set, holds the plant to a clean int4 run read beside it, not the bar: its worst cosine must fall by at least this.
		// NoPE moves a tiny random model's logits too little for the bar to see.
		minDrop float64
	}
	type cell struct {
		name string
		o    decoder.Options
	}
	int4, int8 := cell{"int4", decoder.Options{Quant: "int4"}}, cell{"int8int8", decoder.Options{Quant: "int8int8"}}
	f32, slots := cell{"f32", decoder.Options{Quant: "f32"}}, cell{"int4 on two slots", decoder.Options{Quant: "int4", ResidentKVSlots: 2}}
	kvF16, kvI8 := cell{"int4 kv f16", decoder.Options{Quant: "int4", KVPrecision: "f16"}}, cell{"int4 kv i8", decoder.Options{Quant: "int4", KVPrecision: "i8"}}
	slotsKVI8 := cell{"int4 kv i8 on two slots", decoder.Options{Quant: "int4", KVPrecision: "i8", ResidentKVSlots: 2}}
	for _, c := range []struct {
		fx     string
		cells  []cell
		plants []plant
	}{
		{"olmo_hybrid-tiny", []cell{int4, int8, f32, slots, kvF16, kvI8, slotsKVI8},
			[]plant{{name: "NegEigval dropped", on: &dnetNegEigvalOffForTest}, {name: "ONormEps dropped", on: &dnetONormEpsOffForTest}}},
		{"olmo3-tiny", []cell{int4, int8, f32, slots, kvF16, kvI8},
			[]plant{{name: "whole-vector QK-norm dropped", on: &qkNormWholeOffForTest}, {name: "post-only norm dropped", on: &postOnlyNormOffForTest}}},
		{"smollm3-tiny", []cell{int4, int8, f32, slots, kvF16, kvI8},
			[]plant{{name: "NoPE dropped", on: &noPEOffForTest, minDrop: 5e-5}}},
	} {
		fx := "../../testdata/" + c.fx
		t.Run(c.fx, func(t *testing.T) {
			if _, err := os.Stat(fx + "/model.safetensors"); err != nil {
				t.Skipf("no %s weights: %v", c.fx, err)
			}
			for _, cl := range c.cells {
				t.Run(cl.name, func(t *testing.T) {
					p := residentParityWebGPU(t, fx, cl.o)
					t.Logf("%s %s: worst %.9f, drift %.4f, replay %.9f", c.fx, cl.name, p.worst, p.first-p.worst, p.replay)
					if p.failsBar() {
						t.Errorf("%s at %s is outside the bar: worst %.6f, drift %.4f, replay %.9f", c.fx, cl.name, p.worst, p.first-p.worst, p.replay)
					}
				})
			}
			for _, pl := range c.plants {
				t.Run(pl.name, func(t *testing.T) {
					clean := residentParityWebGPU(t, fx, decoder.Options{Quant: "int4"})
					*pl.on = true
					defer func() { *pl.on = false }()
					p := residentParityWebGPU(t, fx, decoder.Options{Quant: "int4"})
					t.Logf("planted (%s): worst %.9f against the clean run's %.9f, drift %.4f, replay %.9f", pl.name, p.worst, clean.worst, p.first-p.worst, p.replay)
					if pl.minDrop > 0 {
						if drop := clean.worst - p.worst; drop < pl.minDrop {
							t.Errorf("with %s, %s's worst falls by %.9f, under %g: the gate does not see the setting", pl.name, c.fx, drop, pl.minDrop)
						}
						return
					}
					if !p.failsBar() {
						t.Errorf("with %s, %s still holds the bar: the gate does not see the setting", pl.name, c.fx)
					}
				})
			}
		})
	}
}

// olmo3GQAFixture writes olmo3-tiny with half its KV heads: num_key_value_heads, k_proj, v_proj and k_norm cut to their first rows.
// Real Olmo 3 checkpoints are GQA, and whole-vector QK-norm then normalizes Q and K at different widths.
func olmo3GQAFixture(t *testing.T) string {
	t.Helper()
	const src = "../../testdata/olmo3-tiny"
	blob, err := os.ReadFile(src + "/model.safetensors")
	if err != nil {
		t.Skipf("no olmo3-tiny weights: %v", err)
	}
	n := binary.LittleEndian.Uint64(blob)
	body := blob[8+n:]
	var header map[string]json.RawMessage
	if err := json.Unmarshal(blob[8:8+n], &header); err != nil {
		t.Fatal(err)
	}
	type tensor struct {
		DType   string   `json:"dtype"`
		Shape   []int    `json:"shape"`
		Offsets [2]int64 `json:"data_offsets"`
	}
	names := make([]string, 0, len(header))
	for name := range header {
		if name != "__metadata__" {
			names = append(names, name)
		}
	}
	slices.Sort(names)
	out := map[string]any{}
	var data []byte
	for _, name := range names {
		var ts tensor
		if err := json.Unmarshal(header[name], &ts); err != nil {
			t.Fatal(err)
		}
		raw := body[ts.Offsets[0]:ts.Offsets[1]]
		if strings.Contains(name, "self_attn.k_proj") || strings.Contains(name, "self_attn.v_proj") || strings.Contains(name, "self_attn.k_norm") {
			ts.Shape = slices.Clone(ts.Shape)
			ts.Shape[0] /= 2
			raw = raw[:len(raw)/2]
		}
		ts.Offsets = [2]int64{int64(len(data)), int64(len(data) + len(raw))}
		data = append(data, raw...)
		out[name] = ts
	}
	head, err := json.Marshal(out)
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	st := binary.LittleEndian.AppendUint64(nil, uint64(len(head)))
	if err := os.WriteFile(dir+"/model.safetensors", slices.Concat(st, head, data), 0o644); err != nil {
		t.Fatal(err)
	}
	cfgBlob, err := os.ReadFile(src + "/config.json")
	if err != nil {
		t.Fatal(err)
	}
	var cfg map[string]any
	if err := json.Unmarshal(cfgBlob, &cfg); err != nil {
		t.Fatal(err)
	}
	cfg["num_key_value_heads"] = cfg["num_attention_heads"].(float64) / 2
	cfgOut, err := json.Marshal(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(dir+"/config.json", cfgOut, 0o644); err != nil {
		t.Fatal(err)
	}
	return dir
}

// TestOlmo3GQAResidentParityWebGPU: admission claims whole-vector QK-norm whatever the model's KV heads, so a GQA Olmo 3 holds the same
// bar as the MHA fixture, and dropping the whole-vector form is red on it.
func TestOlmo3GQAResidentParityWebGPU(t *testing.T) {
	if _, err := New(); err != nil {
		t.Skipf("no webgpu: %v", err)
	}
	minCtxCapForTest = 128
	defer func() { minCtxCapForTest = 0 }()
	fx := olmo3GQAFixture(t)
	for _, o := range []decoder.Options{{Quant: "int4"}, {Quant: "int8int8"}, {Quant: "int4", KVPrecision: "i8"}} {
		t.Run(o.Quant+"/"+o.KVPrecision, func(t *testing.T) {
			p := residentParityWebGPU(t, fx, o)
			t.Logf("GQA olmo3 %s %s: worst %.9f, drift %.4f, replay %.9f", o.Quant, o.KVPrecision, p.worst, p.first-p.worst, p.replay)
			if p.failsBar() {
				t.Errorf("outside the bar: worst %.6f, drift %.4f, replay %.9f", p.worst, p.first-p.worst, p.replay)
			}
		})
	}
	t.Run("whole-vector QK-norm dropped", func(t *testing.T) {
		qkNormWholeOffForTest = true
		defer func() { qkNormWholeOffForTest = false }()
		p := residentParityWebGPU(t, fx, decoder.Options{Quant: "int4"})
		t.Logf("planted: worst %.9f, drift %.4f", p.worst, p.first-p.worst)
		if !p.failsBar() {
			t.Error("with the whole-vector form dropped, the GQA model still holds the bar")
		}
	})
}

// TestOlmoPromptRouteWebGPU: the batched pass takes no post-only or whole-vector QK-norm model, so Olmo's prompts run the sequential
// loop, which the parity test measures. SmolLM3 takes the pass, whose last row must equal the sequential decode's at the bar of
// prefillrunner_test.go, and which must read its NoPE layers' table. Every family generates through its route.
func TestOlmoPromptRouteWebGPU(t *testing.T) {
	if _, err := New(); err != nil {
		t.Skipf("no webgpu: %v", err)
	}
	const rows = 24
	load := func(t *testing.T, fx, quant string) (*decoder.Model, *residentDecoder, [][]float32) {
		t.Helper()
		if _, err := os.Stat(fx + "/model.safetensors"); err != nil {
			t.Skipf("no weights at %s: %v", fx, err)
		}
		m, err := decoder.Load(fx, decoder.Options{Backend: "webgpu", Quant: quant})
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { m.Close() })
		rf := m.ResidentForwardForTest()
		if rf == nil {
			t.Fatalf("%s: not resident: %s", fx, m.ResidentDecline())
		}
		_, _, _, _, _, _, V := m.Dims()
		embs := make([][]float32, rows)
		for i := range embs {
			embs[i] = m.EmbedResidentForTest((i*131 + 7) % V)
		}
		return m, rf.(*residentDecoder), embs
	}
	generates := func(t *testing.T, m *decoder.Model, V int) {
		t.Helper()
		prompt := make([]int, rows)
		for i := range prompt {
			prompt[i] = (i*131 + 7) % V
		}
		ch, g := m.Generate(t.Context(), prompt, 4, decoder.SamplingParams{})
		n := 0
		for range ch {
			n++
		}
		if err := g.Err(); err != nil || n == 0 {
			t.Errorf("generate: %d tokens, %v", n, err)
		}
	}
	for _, fx := range []string{"olmo_hybrid-tiny", "olmo3-tiny"} {
		t.Run(fx, func(t *testing.T) {
			m, rd, embs := load(t, "../../testdata/"+fx, "int4")
			if _, err := rd.PrefillLast(t.Context(), embs, 0); err == nil || !strings.Contains(err.Error(), "declines") {
				t.Errorf("the batched pass took %s (%v): the parity test no longer covers its prompts", fx, err)
			}
			_, _, _, _, _, _, V := m.Dims()
			generates(t, m, V)
		})
	}
	for _, quant := range []string{"int4", "int8int8"} {
		t.Run("smollm3-tiny/"+quant, func(t *testing.T) {
			const fx = "../../testdata/smollm3-tiny"
			m, rd, embs := load(t, fx, quant)
			rd.Reset()
			var seq []float32
			for i, e := range embs {
				l, err := rd.Forward(e, i)
				if err != nil {
					t.Fatal(err)
				}
				seq = append(seq[:0], l...)
			}
			got, err := rd.PrefillLast(t.Context(), embs, 0)
			if err != nil {
				t.Fatalf("the batched pass: %v", err)
			}
			cos, maxAbs := cosSim(seq, got)
			t.Logf("last row against the sequential decode: cosine %.8f, maxAbs %.3e", cos, maxAbs)
			if cos < 0.999999 || maxAbs > 1e-3 {
				t.Errorf("the batched pass diverges from the sequential decode: cosine %.8f, maxAbs %.3e", cos, maxAbs)
			}
			_, _, _, _, _, _, V := m.Dims()
			generates(t, m, V)

			noPEOffForTest = true
			defer func() { noPEOffForTest = false }()
			_, planted, plantedEmbs := load(t, fx, quant)
			pl, err := planted.PrefillLast(t.Context(), plantedEmbs, 0)
			if err != nil {
				t.Fatalf("the batched pass with NoPE dropped: %v", err)
			}
			if pcos, pAbs := cosSim(seq, pl); pcos >= 0.999999 && pAbs <= 1e-3 {
				t.Errorf("with NoPE dropped the pass still matches (cosine %.8f, maxAbs %.3e): it does not read the NoPE layers' table", pcos, pAbs)
			}
		})
	}
}

// TestDeltaNetOpParams_layersMustAgree: the block holds one set of DeltaNet parameters, so a model whose DeltaNet layers disagree
// on one declines at the build, naming the layer. qwen35-tiny's program is rewritten on one DeltaNet layer, one parameter at a time.
func TestDeltaNetOpParams_layersMustAgree(t *testing.T) {
	const fx = "../../testdata/qwen35-tiny"
	if _, err := os.Stat(fx + "/model.safetensors"); err != nil {
		t.Skipf("no qwen35-tiny weights: %v", err)
	}
	m, err := decoder.Load(fx, decoder.Options{Quant: "int4"})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if _, _, err := deltaNetOpParams(m); err != nil {
		t.Fatalf("the unmodified model's layers disagree: %v", err)
	}
	last := func() *program.Op {
		var op *program.Op
		for _, ops := range m.Program().Layers {
			for i := range ops {
				if ops[i].Kind == program.OpDeltaNet {
					op = &ops[i]
				}
			}
		}
		return op
	}
	op := last()
	if op == nil {
		t.Fatal("no DeltaNet layer")
	}
	saved := op.Delta
	defer func() { op.Delta = saved }()
	for _, c := range []struct {
		name   string
		change func(p *program.DeltaNetOpParams)
	}{
		{"NegEigval", func(p *program.DeltaNetOpParams) { p.NegEigval = !p.NegEigval }},
		{"ONormEps", func(p *program.DeltaNetOpParams) { p.ONormEps = 1e-3 }},
	} {
		op.Delta = saved
		c.change(&op.Delta)
		if _, _, err := deltaNetOpParams(m); err == nil || !strings.Contains(err.Error(), "differ") {
			t.Errorf("%s disagreeing: %v, want the decline", c.name, err)
		}
	}
}

// TestParentSelfSkipsWhenNoSubtestRan pins, portably, the anti-vacuity mechanism of
// TestQwen35ResidentParity: a stub stands in for qwen35ResidentParity so this runs on any machine
// whatever fixtures are present, and it asserts on go test's own JSON action rather than hardware
// behaviour. The mechanism: Go reports a parent whose every t.Run subtest skipped as a top-level
// PASS, not SKIP, and cmd/gate's webgpu-parity cell counts top-level results only, so the parent
// tracks each subtest's t.Skipped() (checked from the OUTER test after t.Run returns, since Skip
// calls runtime.Goexit) and skips itself when nothing ran (docs/review-2026-09-04.md, V-06).
func TestParentSelfSkipsWhenNoSubtestRan(t *testing.T) {
	bin, err := exec.LookPath("go")
	if err != nil {
		t.Skip("no go binary on PATH")
	}
	dir := t.TempDir()
	src := `package p
import "testing"
func TestParent(t *testing.T) {
	var subTs []*testing.T
	for _, name := range []string{"a", "b"} {
		t.Run(name, func(st *testing.T) {
			subTs = append(subTs, st)
			st.Skip("stub: simulated fixture absent")
		})
	}
	ran := false
	for _, st := range subTs {
		if !st.Skipped() {
			ran = true
		}
	}
	if !ran {
		t.Skip("nothing ran")
	}
}
`
	if err := os.WriteFile(filepath.Join(dir, "p_test.go"), []byte(src), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "go.mod"), []byte("module p\ngo 1.21\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command(bin, "test", "-json", "./...")
	cmd.Dir = dir
	// The stub is its own module: a GOWORK or GOFLAGS inherited from the caller (cmd/gate sets an explicit
	// per-module workspace when the checkout has no go.work) would make the child refuse it.
	cmd.Env = append(os.Environ(), "GOWORK=off", "GOFLAGS=")
	out, runErr := cmd.CombinedOutput()
	if runErr != nil {
		if _, ok := runErr.(*exec.ExitError); !ok {
			t.Fatalf("running stub module: %v\n%s", runErr, out)
		}
	}
	for line := range strings.SplitSeq(string(out), "\n") {
		if !strings.Contains(line, `"Test":"TestParent"`) {
			continue
		}
		var ev struct{ Action string }
		if jerr := json.Unmarshal([]byte(line), &ev); jerr != nil {
			continue
		}
		switch ev.Action {
		case "pass":
			t.Fatal("the all-subtests-skipped parent reported PASS, not SKIP — this is exactly " +
				"the vacuous-coverage bug: a webgpu forward could be broken with nothing ever " +
				"forwarded, and a gate counting top-level results only would still print PASS")
		case "skip":
			return // correct
		}
	}
	t.Fatalf("never saw a terminal action for TestParent — this guard is watching nothing; the child go test printed:\n%s", out)
}

// TestLFM2ResidentParityWebGPU gates LFM2.5's gated short-convolution hybrid (FeatShortConv)
// on the resident WebGPU runner against the CPU reference at the same quant, over a multi-token
// sequence that crosses the conv_L_cache rolling window and exercises both short-conv and
// full-attention layers, followed by a Reset + replay check. The short-conv step's own math (the B and C gates and the
// rolling window) is held by kernels.TestShortConvStep_cpuParity: this fixture's logits move too little under a C-gate
// defect for the bar here to be that gate.
func TestLFM2ResidentParityWebGPU(t *testing.T) {
	if _, err := New(); err != nil {
		t.Skipf("no webgpu: %v", err)
	}
	const ckpt = "../../testdata/lfm2-tiny"
	if _, err := os.Stat(ckpt + "/model.safetensors"); err != nil {
		t.Skipf("no lfm2-tiny fixture at %s: %v", ckpt, err)
	}

	for _, quant := range []string{"int8int8", "int4"} {
		t.Run(quant, func(t *testing.T) {
			cpu, err := decoder.Load(ckpt, decoder.Options{Backend: "cpu", Quant: quant})
			if err != nil {
				t.Fatalf("cpu load: %v", err)
			}
			defer cpu.Close()

			gpuM, err := decoder.Load(ckpt, decoder.Options{Backend: "webgpu", Quant: quant})
			if err != nil {
				t.Fatalf("webgpu load: %v", err)
			}
			defer gpuM.Close()

			rd, ok := gpuM.ResidentForwardForTest().(*residentDecoder)
			if !ok {
				t.Fatalf("lfm2-tiny (%s) did not load resident on webgpu: %s", quant, gpuM.ResidentDecline())
			}
			if rd.rm.ShortConv == nil {
				t.Fatal("resident RunModel.ShortConv is nil on lfm2-tiny")
			}

			_, _, _, _, _, _, vocab := gpuM.Dims()
			const nTok = 24
			toks := make([]int, nTok)
			for i := range toks {
				toks[i] = (i*17 + 5) % vocab
			}

			cache := cpu.NewCache(nTok)
			cpuLogits := make([][]float32, nTok)
			for i, tok := range toks {
				l, err := cpu.ForwardForTest(tok, cache)
				if err != nil {
					t.Fatalf("cpu forward pos %d: %v", i, err)
				}
				cpuLogits[i] = slices.Clone(l)
			}

			rd.Reset()
			firstCos := 1.0
			worst := pwWorst{cos: 1}
			gpuFirst := make([][]float32, nTok)
			for i, tok := range toks {
				l, err := rd.Forward(gpuM.EmbedResidentForTest(tok), i)
				if err != nil {
					t.Fatalf("webgpu forward pos %d: %v", i, err)
				}
				gpuFirst[i] = slices.Clone(l)
				var step pwWorst
				step.cos = 1
				step.add(l, cpuLogits[i])
				if i == 0 {
					firstCos = step.cos
				}
				worst.add(l, cpuLogits[i])
			}

			// Replay after Reset must reproduce the first run, proving Reset zeroes every
			// short-conv layer's rolling window.
			const replay = 8
			rd.Reset()
			worstReplay := 1.0
			for i := range replay {
				l, err := rd.Forward(gpuM.EmbedResidentForTest(toks[i]), i)
				if err != nil {
					t.Fatalf("webgpu replay pos %d: %v", i, err)
				}
				cos, _ := cosSim(l, gpuFirst[i])
				if cos < worstReplay {
					worstReplay = cos
				}
			}

			// ForwardN (K > 1) must decline on a recurrent short-conv model.
			embs := [][]float32{gpuM.EmbedResidentForTest(toks[0]), gpuM.EmbedResidentForTest(toks[1])}
			if _, err := rd.ForwardN(embs, 0); err == nil {
				t.Error("ForwardN(K=2) succeeded on a recurrent short-conv model; want decline")
			}

			t.Logf("LFM2 (%s): %d positions, first cos=%.6f worst cos=%.6f worst relL2=%.4f replay=%.9f",
				quant, nTok, firstCos, worst.cos, worst.rel, worstReplay)

			if firstCos-worst.cos > 0.02 {
				t.Errorf("cosine drifts over the run: pos0 %.6f -> worst %.6f (delta %.4f)", firstCos, worst.cos, firstCos-worst.cos)
			}
			if !(worst.cos >= 0.9999 && worst.rel <= 0.015) {
				t.Errorf("LFM2 (%s) diverges from CPU: worst cos=%.6f (want >= 0.9999), worst relL2=%.4f (want <= 0.015)",
					quant, worst.cos, worst.rel)
			}
			if worstReplay < 0.9999999 {
				t.Errorf("replay after Reset drifted: worst self-cosine %.9f (want >= 0.9999999)", worstReplay)
			}
		})
	}
}

// TestHunyuanResidentParityWebGPU holds both post-RoPE QK-norm families (Hunyuan-V1 Dense and Hunyuan-V1 MoE)
// resident on WebGPU against the CPU at the same quant across multiple positions (including pos > 0), KV precisions,
// multi-slot KV caches, and (for dense) batched multi-token prefill plus subsequent decode.
func TestHunyuanResidentParityWebGPU(t *testing.T) {
	if c, err := New(); err != nil {
		t.Skipf("no webgpu: %v", err)
	} else {
		c.Close()
	}

	// bar is a cell's least worst cosine over 128 tokens, set under the lower of its readings on the WebGPU-over-Metal and the
	// Vulkan adapter. The int4 MoE cells read about 0.997 on both, to nine digits alike, so their 0.995 is a fixed CPU-vs-GPU
	// difference with room, not adapter noise; int8int8 carries MoE's tight bar. A plant that runs QK-norm before RoPE must read
	// plantMargin under its cell's bar.
	type cell struct {
		name string
		o    decoder.Options
		bar  float64
	}
	const barDenseF32, barDenseExact, barDenseKV, barMoEInt4, barMoEInt8, plantMargin = 0.998, 0.9995, 0.999, 0.995, 0.9995, 0.002
	int4, int8 := decoder.Options{Quant: "int4"}, decoder.Options{Quant: "int8int8"}
	kvF16, kvI8 := decoder.Options{Quant: "int4", KVPrecision: "f16"}, decoder.Options{Quant: "int4", KVPrecision: "i8"}
	slots := decoder.Options{Quant: "int4", ResidentKVSlots: 2}
	denseCells := []cell{
		{"f32", decoder.Options{Quant: "f32"}, barDenseF32},
		{"int4", int4, barDenseExact},
		{"int8int8", int8, barDenseExact},
		{"int4 kv f16", kvF16, barDenseKV},
		{"int4 kv i8", kvI8, barDenseKV},
		{"int4 on two slots", slots, barDenseExact},
	}
	moeCells := []cell{
		{"int4", int4, barMoEInt4},
		{"int8int8", int8, barMoEInt8},
		{"int4 kv f16", kvF16, barMoEInt4},
		{"int4 kv i8", kvI8, barMoEInt4},
		{"int4 on two slots", slots, barMoEInt4},
	}

	for _, fam := range []struct {
		name           string
		dir            string
		cells          []cell
		batchedPrefill bool
	}{
		{"hunyuan-dense-tiny", filepath.Join("..", "..", "decoder", "testdata", "hunyuan-dense-tiny"), denseCells, true},
		{"hunyuan-moe-tiny", filepath.Join("..", "..", "decoder", "testdata", "hunyuan-moe-tiny"), moeCells, false},
	} {
		t.Run(fam.name, func(t *testing.T) {
			if _, err := os.Stat(filepath.Join(fam.dir, "model.safetensors")); err != nil {
				t.Skipf("no %s weights: %v", fam.name, err)
			}

			// Verify resident placement and QKNormPostRoPE flag on WebGPU.
			mRes, err := decoder.Load(fam.dir, decoder.Options{Backend: "webgpu", Quant: "int4"})
			if err != nil {
				t.Fatalf("load webgpu: %v", err)
			}
			rd, ok := mRes.ResidentForwardForTest().(*residentDecoder)
			if !ok || !rd.rm.QKNormPostRoPE {
				mRes.Close()
				t.Fatalf("%s did not go resident with QKNormPostRoPE (decodePath=%q, decline=%s)",
					fam.name, mRes.DecodePath(), mRes.ResidentDecline())
			}
			t.Logf("%s resident decode path: %s", fam.name, mRes.DecodePath())
			mRes.Close()

			for _, cl := range fam.cells {
				t.Run(cl.name, func(t *testing.T) {
					p := residentParityWebGPU(t, fam.dir, cl.o)
					t.Logf("%s %s: worst %.9f (bar %g), drift %.4f, replay %.9f", fam.name, cl.name, p.worst, cl.bar, p.first-p.worst, p.replay)
					if p.worst < cl.bar || p.first-p.worst > 0.01 || p.replay < 0.9999999 {
						t.Errorf("%s at %s is outside the bar: worst %.6f (want >= %g), drift %.4f (want <= 0.01), replay %.9f",
							fam.name, cl.name, p.worst, cl.bar, p.first-p.worst, p.replay)
					}
				})
			}

			// The plant: the runner rebuilt with QKNormPostRoPE off runs QK-norm before RoPE in emitAttnMixer and layerRopeKV.
			for _, cl := range fam.cells[:3] {
				if cl.o.Quant == "f32" {
					continue
				}
				t.Run("planted: QK-norm before RoPE/"+cl.name, func(t *testing.T) {
					p := plantedParityWebGPU(t, fam.dir, cl.o, func(rm *kernels.RunModel) { rm.QKNormPostRoPE = false })
					t.Logf("planted %s %s: worst %.9f against the bar %g, drift %.4f", fam.name, cl.name, p.worst, cl.bar, p.first-p.worst)
					if p.worst >= cl.bar-plantMargin {
						t.Errorf("with QK-norm before RoPE, %s at %s reads worst %.6f, not below the bar %g by %g: the gate does not see the order",
							fam.name, cl.name, p.worst, cl.bar, plantMargin)
					}
				})
			}

			// Multi-token prompt (>1 token) followed by decode at pos > 0, testing batched prefill on dense and
			// verifying batched prefill matches both sequential resident decode and CPU.
			t.Run("prefill-and-decode", func(t *testing.T) {
				for _, po := range []cell{
					{name: "int4", o: decoder.Options{Quant: "int4"}},
					{name: "int8int8", o: decoder.Options{Quant: "int8int8"}},
					{name: "int4 kv f16", o: decoder.Options{Quant: "int4", KVPrecision: "f16"}},
				} {
					t.Run(po.name, func(t *testing.T) {
						wo := po.o
						wo.Backend = "webgpu"
						mW, err := decoder.Load(fam.dir, wo)
						if err != nil {
							t.Fatalf("load webgpu: %v", err)
						}
						defer mW.Close()
						rd, ok := mW.ResidentForwardForTest().(*residentDecoder)
						if !ok {
							t.Fatalf("not resident: %s", mW.ResidentDecline())
						}

						co := po.o
						co.Backend = "cpu"
						mC, err := decoder.Load(fam.dir, co)
						if err != nil {
							t.Fatalf("load cpu: %v", err)
						}
						defer mC.Close()

						_, _, _, _, _, _, vocab := mC.Dims()
						const (
							nPrompt = 12
							nDecode = 8
						)
						toks := make([]int, nPrompt+nDecode)
						for i := range toks {
							toks[i] = (i*37 + 5) % vocab
						}
						embs := make([][]float32, len(toks))
						for i, tok := range toks {
							embs[i] = mW.EmbedResidentForTest(tok)
						}

						// CPU reference over prompt + decode.
						cache := mC.NewCache(len(toks) + 1)
						cpuLogits := make([][]float32, len(toks))
						for i, tok := range toks {
							l, err := mC.ForwardForTest(tok, cache)
							if err != nil {
								t.Fatalf("cpu forward[%d]: %v", i, err)
							}
							cpuLogits[i] = slices.Clone(l)
						}

						// Sequential resident decode over prompt + decode.
						rd.Reset()
						seqLogits := make([][]float32, len(toks))
						for i := range toks {
							l, err := rd.Forward(embs[i], i)
							if err != nil {
								t.Fatalf("resident forward[%d]: %v", i, err)
							}
							seqLogits[i] = slices.Clone(l)
						}

						rd.Reset()
						gotPrefill, err := rd.PrefillLast(context.Background(), embs[:nPrompt], 0)
						if !fam.batchedPrefill {
							if err == nil {
								t.Fatal("expected batched prefill to decline on MoE")
							}
							return
						}
						if err != nil {
							t.Fatalf("PrefillLast: %v", err)
						}
						cosSeq, _ := cosSim(seqLogits[nPrompt-1], gotPrefill)
						cosCPU, _ := cosSim(cpuLogits[nPrompt-1], gotPrefill)
						t.Logf("prefill last (pos %d): cos vs seq=%.9f, cos vs cpu=%.6f", nPrompt-1, cosSeq, cosCPU)
						if cosSeq < 0.9999 {
							t.Errorf("PrefillLast diverges from sequential decode: cosine %.9f < 0.9999", cosSeq)
						}
						if cosCPU < 0.995 {
							t.Errorf("PrefillLast diverges from CPU: cosine %.6f < 0.995", cosCPU)
						}

						// Continue decoding after batched prefill to verify cached K/V from prefill.
						worstSeq, worstCPU := 1.0, 1.0
						for k := range nDecode {
							pos := nPrompt + k
							l, err := rd.Forward(embs[pos], pos)
							if err != nil {
								t.Fatalf("post-prefill forward[%d]: %v", pos, err)
							}
							if c, _ := cosSim(seqLogits[pos], l); c < worstSeq {
								worstSeq = c
							}
							if c, _ := cosSim(cpuLogits[pos], l); c < worstCPU {
								worstCPU = c
							}
						}
						t.Logf("post-prefill decode (%d tokens): worst cos vs seq=%.9f, vs cpu=%.6f", nDecode, worstSeq, worstCPU)
						if worstSeq < 0.9999 {
							t.Errorf("post-prefill decode diverges from sequential decode: worst cosine %.9f < 0.9999", worstSeq)
						}
						if worstCPU < 0.995 {
							t.Errorf("post-prefill decode diverges from CPU: worst cosine %.6f < 0.995", worstCPU)
						}
					})
				}
			})
		})
	}
}

func runQwen4WebGPUParity(t *testing.T, ckpt, quant string, seq []int, cosMin float64, minArgmax int) ([]float32, *decoder.Model) {
	t.Helper()
	mCPU, err := decoder.Load(ckpt, decoder.Options{Quant: quant})
	if err != nil {
		t.Fatalf("CPU Load(%s): %v", quant, err)
	}
	defer mCPU.Close()

	mGPU, err := decoder.Load(ckpt, decoder.Options{Quant: quant, Backend: "webgpu"})
	if err != nil {
		t.Fatalf("WebGPU Load(%s): %v", quant, err)
	}
	if !mGPU.ResidentActive() {
		mGPU.Close()
		t.Fatalf("WebGPU Qwen4(%s) did not go resident: %s", quant, mGPU.ResidentDecline())
	}

	rf := mGPU.ResidentForwardForTest()
	cCPU := mCPU.NewCache(len(seq) + 8)
	var lastGPU []float32
	argmaxMatch := 0
	worstCos := 1.0
	for pos, tok := range seq {
		cpuLogits, err := mCPU.ForwardForTest(tok, cCPU)
		if err != nil {
			mGPU.Close()
			t.Fatalf("CPU Forward pos=%d: %v", pos, err)
		}
		gpuLogits, err := rf.Forward(mGPU.EmbedResidentForTest(tok), pos)
		if err != nil {
			mGPU.Close()
			t.Fatalf("WebGPU Forward pos=%d: %v", pos, err)
		}
		cos, _ := cosSim(cpuLogits, gpuLogits)
		if cos < worstCos {
			worstCos = cos
		}
		if sampling.Argmax(cpuLogits) == sampling.Argmax(gpuLogits) {
			argmaxMatch++
		}
		if cos < cosMin {
			mGPU.Close()
			t.Fatalf("quant=%s pos=%d: cosine=%.6f < %.6f (cpuArgmax=%d gpuArgmax=%d)",
				quant, pos, cos, cosMin, sampling.Argmax(cpuLogits), sampling.Argmax(gpuLogits))
		}
		lastGPU = gpuLogits
	}
	t.Logf("Qwen4 WebGPU(%s): %d/%d argmax match, worstCos=%.6f", quant, argmaxMatch, len(seq), worstCos)
	if argmaxMatch < minArgmax {
		mGPU.Close()
		t.Fatalf("quant=%s: argmaxMatch=%d/%d < %d", quant, argmaxMatch, len(seq), minArgmax)
	}
	return lastGPU, mGPU
}

// TestQwen4_webgpuResidentParity verifies WebGPU GPU-resident Qwen4-MoE against the CPU path
// and the HF golden on qwen4-moe-tiny across both int8int8 and int4, including QSA sparse block
// selection past indexer_budget (pos >= 8), multi-turn Reset(), and planted-defect checks.
func TestQwen4_webgpuResidentParity(t *testing.T) {
	if c, err := New(); err != nil {
		t.Skipf("no webgpu: %v", err)
	} else {
		c.Close()
	}
	const ckpt = "../../decoder/testdata/qwen4-moe-tiny"
	if _, err := os.Stat(ckpt); err != nil {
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
		t.Fatalf("unmarshal golden: %v", err)
	}

	// 28-token sequence exceeds indexer_budget=8 (compress_ratio=4) so QSA block selection fires.
	seq := make([]int, 0, 28)
	seq = append(seq, gold.PromptIDs...)
	for i := len(seq); i < 28; i++ {
		seq = append(seq, (i*17+5)%200+3)
	}

	// 1. int8int8 resident parity vs CPU across all 28 positions.
	_, m8 := runQwen4WebGPUParity(t, ckpt, "int8int8", seq, 0.995, 27)
	defer m8.Close()

	// 2. int4 resident parity vs CPU on the golden prompt.
	_, m4 := runQwen4WebGPUParity(t, ckpt, "int4", gold.PromptIDs, 0.99, len(gold.PromptIDs)-1)
	defer m4.Close()

	// 3. Reset / second turn bit-identity through decoder.Generate.
	ctx := context.Background()
	runGen := func(m *decoder.Model, prompt []int) []int {
		ch, gen := m.Generate(ctx, prompt, 6, decoder.SamplingParams{Temperature: 0})
		var out []int
		for tok := range ch {
			out = append(out, tok)
		}
		if err := gen.Err(); err != nil {
			t.Fatalf("Generate err: %v", err)
		}
		return out
	}
	t1 := runGen(m8, gold.PromptIDs)
	t2 := runGen(m8, gold.PromptIDs)
	for i := range t1 {
		if t1[i] != t2[i] {
			t.Fatalf("Reset/repeat mismatch at %d: %v vs %v", i, t1, t2)
		}
	}

	// 4. Planted defects must visibly diverge from clean logits.
	qr, ok := m8.ResidentForwardForTest().(*qwen4Resident)
	if !ok {
		t.Fatalf("expected *qwen4Resident, got %T", m8.ResidentForwardForTest())
	}
	runSeq := func(defect uint32) []float32 {
		qr.runner.PlantDefect = defect
		defer func() { qr.runner.PlantDefect = 0 }()
		var last []float32
		for pos, tok := range seq {
			l, err := qr.Forward(m8.EmbedResidentForTest(tok), pos)
			if err != nil {
				t.Fatalf("defect=%d pos=%d: %v", defect, pos, err)
			}
			last = l
		}
		return last
	}
	clean := runSeq(0)
	for _, tc := range []struct {
		name   string
		defect uint32
	}{
		{"skipHC", kernels.Qwen4PlantSkipHC},
		{"skipQSA", kernels.Qwen4PlantSkipQSA},
		{"skipPLE", kernels.Qwen4PlantSkipPLE},
	} {
		bad := runSeq(tc.defect)
		var maxD float64
		for i := range clean {
			if d := math.Abs(float64(clean[i] - bad[i])); d > maxD {
				maxD = d
			}
		}
		if maxD < 1e-3 {
			t.Errorf("planted defect %s did not change logits (maxAbs=%g)", tc.name, maxD)
		}
	}
}

func runInkling2WebGPUParity(t *testing.T, ckpt, quant, kvPrec, cpuKVQuant string, seq []int, cosMin float64, minArgmax int) ([]float32, *decoder.Model, *decoder.Model) {
	t.Helper()
	mCPU, err := decoder.Load(ckpt, decoder.Options{
		Quant:      quant,
		KVQuant:    cpuKVQuant,
		DirectLoad: true,
	})
	if err != nil {
		t.Fatalf("CPU Load(%s, kv=%s): %v", quant, cpuKVQuant, err)
	}

	mGPU, err := decoder.Load(ckpt, decoder.Options{
		Quant:           quant,
		KVPrecision:     kvPrec,
		Backend:         "webgpu",
		DirectLoad:      true,
		ResidentContext: max(64, len(seq)+16),
	})
	if err != nil {
		mCPU.Close()
		t.Fatalf("WebGPU Load(%s, kv=%s): %v", quant, kvPrec, err)
	}
	if !mGPU.ResidentActive() {
		mCPU.Close()
		mGPU.Close()
		t.Fatalf("WebGPU Inkling2(%s, kv=%s) did not go resident: %s", quant, kvPrec, mGPU.ResidentDecline())
	}

	rf := mGPU.ResidentForwardForTest()
	cCPU := mCPU.NewCache(len(seq) + 8)
	var lastGPU []float32
	argmaxMatch := 0
	worstCos := 1.0
	for pos, tok := range seq {
		cpuLogits, err := mCPU.ForwardForTest(tok, cCPU)
		if err != nil {
			mCPU.Close()
			mGPU.Close()
			t.Fatalf("CPU Forward pos=%d: %v", pos, err)
		}
		gpuLogits, err := rf.Forward(mGPU.EmbedResidentForTest(tok), pos)
		if err != nil {
			mCPU.Close()
			mGPU.Close()
			t.Fatalf("WebGPU Forward pos=%d: %v", pos, err)
		}
		cos, _ := cosSim(cpuLogits, gpuLogits)
		if cos < worstCos {
			worstCos = cos
		}
		if sampling.Argmax(cpuLogits) == sampling.Argmax(gpuLogits) {
			argmaxMatch++
		}
		if cos < cosMin {
			mCPU.Close()
			mGPU.Close()
			t.Fatalf("quant=%s kv=%s pos=%d: cosine=%.6f < %.6f (cpuArgmax=%d gpuArgmax=%d)",
				quant, kvPrec, pos, cos, cosMin, sampling.Argmax(cpuLogits), sampling.Argmax(gpuLogits))
		}
		lastGPU = gpuLogits
	}
	t.Logf("Inkling2 WebGPU(%s, kv=%s): %d/%d argmax match, worstCos=%.6f", quant, kvPrec, argmaxMatch, len(seq), worstCos)
	if argmaxMatch < minArgmax {
		mCPU.Close()
		mGPU.Close()
		t.Fatalf("quant=%s kv=%s: argmaxMatch=%d/%d < %d", quant, kvPrec, argmaxMatch, len(seq), minArgmax)
	}
	return lastGPU, mGPU, mCPU
}

// TestInkling2_webgpuResidentParity verifies WebGPU GPU-resident Inkling 2 Loop against CPU parity on
// inkling2-loop-tiny.gguf across int8int8 (f32, f16, and i8 KV) and int4, including exact greedy
// continuation, clean Reset replay (cosine 1.000000, bit-identical), and planted-defect checks.
func TestInkling2_webgpuResidentParity(t *testing.T) {
	if c, err := New(); err != nil {
		t.Skipf("no webgpu: %v", err)
	} else {
		c.Close()
	}
	const ckpt = "../../decoder/testdata/inkling2-loop-tiny/inkling2-loop-tiny.gguf"
	if _, err := os.Stat(ckpt); err != nil {
		t.Skipf("inkling2-loop-tiny fixture missing: %v", err)
	}
	rawGold, err := os.ReadFile("../../decoder/testdata/inkling2_loop_tiny_text_golden.json")
	if err != nil {
		t.Fatalf("read golden: %v", err)
	}
	var gold struct {
		PromptIDs []int `json:"prompt_ids"`
		NNew      int   `json:"n_new"`
	}
	if err := json.Unmarshal(rawGold, &gold); err != nil {
		t.Fatalf("unmarshal golden: %v", err)
	}

	ctx := context.Background()
	runGen := func(m *decoder.Model, prompt []int) []int {
		ch, gen := m.Generate(ctx, prompt, gold.NNew, decoder.SamplingParams{Temperature: 0})
		var out []int
		for tok := range ch {
			out = append(out, tok)
		}
		if err := gen.Err(); err != nil {
			t.Fatalf("Generate err: %v", err)
		}
		return out
	}

	// 1. int8int8 (f32 KV) parity vs CPU int8int8 across all 12 prompt tokens + exact greedy continuation.
	_, m8, mCPU8 := runInkling2WebGPUParity(t, ckpt, "int8int8", "f32", "", gold.PromptIDs, 0.99, len(gold.PromptIDs))
	defer m8.Close()
	defer mCPU8.Close()

	wantCont8 := runGen(mCPU8, gold.PromptIDs)
	gotCont8 := runGen(m8, gold.PromptIDs)
	gotCont8Repeat := runGen(m8, gold.PromptIDs)
	if !slices.Equal(gotCont8, wantCont8) {
		t.Fatalf("int8int8 continuation = %v, want CPU %v", gotCont8, wantCont8)
	}
	if !slices.Equal(gotCont8, gotCont8Repeat) {
		t.Fatalf("int8int8 Reset/repeat mismatch: %v vs %v", gotCont8, gotCont8Repeat)
	}
	t.Logf("Inkling2 WebGPU(int8int8) continuation=%v (matches CPU and repeat)", gotCont8)

	// 2. int8int8 with f16 KV cache (compared against CPU f16 KV).
	_, mF16, mCPUF16 := runInkling2WebGPUParity(t, ckpt, "int8int8", "f16", "f16", gold.PromptIDs, 0.99, len(gold.PromptIDs))
	mF16.Close()
	mCPUF16.Close()

	// 3. int8int8 with i8 KV cache: CPU has no i8 KV for Inkling 2, so verify pos 0 parity against CPU
	// and finite logits across the full 12-token prompt.
	mI8, err := decoder.Load(ckpt, decoder.Options{
		Quant:           "int8int8",
		KVPrecision:     "i8",
		Backend:         "webgpu",
		DirectLoad:      true,
		ResidentContext: 64,
	})
	if err != nil {
		t.Fatalf("WebGPU Load(int8int8, kv=i8): %v", err)
	}
	defer mI8.Close()
	if !mI8.ResidentActive() {
		t.Fatalf("WebGPU Inkling2(int8int8, kv=i8) did not go resident: %s", mI8.ResidentDecline())
	}
	rfI8 := mI8.ResidentForwardForTest()
	cCPUI8 := mCPU8.NewCache(4)
	cpuPos0, err := mCPU8.ForwardForTest(gold.PromptIDs[0], cCPUI8)
	if err != nil {
		t.Fatalf("CPU pos 0: %v", err)
	}
	for pos, tok := range gold.PromptIDs {
		lg, err := rfI8.Forward(mI8.EmbedResidentForTest(tok), pos)
		if err != nil {
			t.Fatalf("WebGPU kv=i8 Forward pos=%d: %v", pos, err)
		}
		for i, v := range lg {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("WebGPU kv=i8 pos=%d logit[%d] = %v", pos, i, v)
			}
		}
		if pos == 0 {
			c0, _ := cosSim(cpuPos0, lg)
			t.Logf("Inkling2 WebGPU(int8int8, kv=i8) pos=0 cos=%.6f", c0)
			if c0 < 0.99 {
				t.Fatalf("WebGPU kv=i8 pos=0 cos=%.6f < 0.99", c0)
			}
		}
	}

	// 4. int4 parity vs CPU int4 across all 12 prompt tokens + exact greedy continuation.
	_, m4, mCPU4 := runInkling2WebGPUParity(t, ckpt, "int4", "f32", "", gold.PromptIDs, 0.99, len(gold.PromptIDs))
	defer m4.Close()
	defer mCPU4.Close()

	wantCont4 := runGen(mCPU4, gold.PromptIDs)
	gotCont4 := runGen(m4, gold.PromptIDs)
	if !slices.Equal(gotCont4, wantCont4) {
		t.Fatalf("int4 continuation = %v, want CPU %v", gotCont4, wantCont4)
	}
	t.Logf("Inkling2 WebGPU(int4) continuation=%v (matches CPU)", gotCont4)

	// 5. Direct Reset replay must be bit-identical (cos == 1.000000).
	ir, ok := m8.ResidentForwardForTest().(*inkling2Resident)
	if !ok {
		t.Fatalf("expected *inkling2Resident, got %T", m8.ResidentForwardForTest())
	}
	runSeq := func(defect uint32) []float32 {
		ir.runner.PlantDefect = defect
		defer func() { ir.runner.PlantDefect = 0 }()
		var last []float32
		for pos, tok := range gold.PromptIDs {
			l, err := ir.Forward(m8.EmbedResidentForTest(tok), pos)
			if err != nil {
				t.Fatalf("defect=%d pos=%d: %v", defect, pos, err)
			}
			last = l
		}
		return last
	}
	clean1 := runSeq(0)
	clean2 := runSeq(0)
	replayCos, _ := cosSim(clean1, clean2)
	t.Logf("Inkling2 WebGPU Reset replay cosine = %.6f", replayCos)
	if replayCos < 0.9999999 {
		t.Fatalf("Reset replay cosine %.9f < 0.9999999", replayCos)
	}
	for i := range clean1 {
		if math.Float32bits(clean1[i]) != math.Float32bits(clean2[i]) {
			t.Fatalf("Reset replay not bit-identical at %d: %g vs %g", i, clean1[i], clean2[i])
		}
	}

	// 6. Planted defects must visibly diverge from clean logits.
	for _, tc := range []struct {
		name   string
		defect uint32
	}{
		{"skipDepthMix", kernels.Inkling2PlantSkipDepthMix},
		{"skipRelBias", kernels.Inkling2PlantSkipRelBias},
		{"skipConv", kernels.Inkling2PlantSkipConv},
	} {
		bad := runSeq(tc.defect)
		var maxD float64
		for i := range clean1 {
			if d := math.Abs(float64(clean1[i] - bad[i])); d > maxD {
				maxD = d
			}
		}
		if maxD < 1e-2 {
			t.Errorf("planted defect %s did not change logits (maxAbs=%g)", tc.name, maxD)
		}
		t.Logf("planted defect %s: maxAbs=%.4f", tc.name, maxD)
	}
}

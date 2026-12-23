//go:build darwin && goinfer_testhooks

package metal

import (
	"cmp"
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
)

// TestLoRAResidentParityMetal is the G3 numeric gate: compute-time LoRA on Metal's
// resident decode path must match the CPU reference (the same adapter through decoder's generic gatedMLP/causalAttention
// forward) within the resident-vs-CPU floor. 0.95 is the floor gpt2_resident_parity_test.go set for whole-model resident-vs-CPU
// logits (hiddenlast_resident_parity_test.go explains why 0.9999 does not apply once the LM head amplifies quantization
// noise), here with a LoRA delta on both sides.
//
// It drives decoder.ResidentRuntimeSubsystem directly (ResidentForwardForTest/ResidentAdapterLayersForTest) to isolate kernel
// correctness; the wiring (does an adapter session reach ResidentRuntimeSubsystem, does a backend without it decline) is gated by
// decoder/resident_adapter_seam_test.go's fake-backend tests.
//
// Fixture: testdata/llama-tiny, a committed resident-eligible safetensors checkpoint with GQA (4 heads/2 kv heads), so the
// o-proj and q/k/v-of-different-widths sites are genuinely exercised. Loaded at int4: int8int8 becomes int4 numerics on Metal
// anyway (G10).
func TestLoRAResidentParityMetal(t *testing.T) {
	const ckpt = "../../testdata/llama-tiny"
	adapterDir := buildLlamaTinyLoRAFixture(t)

	mRes, err := decoder.Load(ckpt, decoder.Options{Backend: "metal", Quant: "int4"})
	if err != nil {
		t.Fatalf("load metal: %v", err)
	}
	defer mRes.Close()
	rf := mRes.ResidentForwardForTest()
	if rf == nil {
		t.Fatalf("llama-tiny did not go resident (BuildResident refused) — decode path %q; decline: %s",
			mRes.DecodePath(), mRes.ResidentDecline())
	}
	ra := decoder.SubsystemsOf(rf).Runtime
	ok := ra.AdapterAvailable()
	if !ok {
		t.Fatalf("metal resident runner does not implement decoder.ResidentRuntimeSubsystem")
	}
	if err := mRes.LoadAdapter("a", adapterDir); err != nil {
		t.Fatalf("LoadAdapter (metal side): %v", err)
	}

	mCPU, err := decoder.Load(ckpt, decoder.Options{Backend: "cpu"})
	if err != nil {
		t.Fatalf("load cpu: %v", err)
	}
	defer mCPU.Close()
	if err := mCPU.LoadAdapter("a", adapterDir); err != nil {
		t.Fatalf("LoadAdapter (cpu side): %v", err)
	}

	_, _, _, _, _, _, vocab := mCPU.Dims()
	prompt := make([]int, 8)
	for i := range prompt {
		prompt[i] = (i*47 + 5) % vocab
	}

	want, err := mCPU.PrefillLogitsWithAdapterForTest(context.Background(), prompt, "a")
	if err != nil {
		t.Fatalf("cpu compute-time prefill: %v", err)
	}

	// runResident drives ntok sequential Forward calls from a clean KV (Reset) and returns a copy of the last logits: Forward's
	// slice aliases resident-owned storage and is reused across calls.
	runResident := func() []float32 {
		t.Helper()
		rf.Reset()
		var last []float32
		for i, tok := range prompt {
			lr, err := rf.Forward(mRes.EmbedResidentForTest(tok), i)
			if err != nil {
				t.Fatalf("resident forward[%d]: %v", i, err)
			}
			last = lr
		}
		return slices.Clone(last)
	}

	if err := ra.SetAdapter(mRes.ResidentAdapterLayersForTest("a")); err != nil {
		t.Fatalf("resident SetAdapter: %v", err)
	}
	got := runResident()
	cos, maxAbs := cosF32(want, got)
	t.Logf("resident-with-adapter vs CPU-with-adapter: cosine=%.6f maxAbs=%.4g argmax_match=%v",
		cos, maxAbs, argmaxF32(want) == argmaxF32(got))
	// N-14/N-52 (docs/audit-metal-2026-09-12.md, docs/audit-2026-09-10.md): 0.95 is far looser than a correct bind measures, so a
	// bug dropping one of the seven per-layer projections could still clear it when that projection's share of the variance is
	// small; the vacuousness check below proves only that some effect survives, not that every projection fired. Deliberately not
	// tightened (parked, not rejected): two single-machine runs are too few to set a measured-floor-minus-noise bar without
	// risking CI flakes. Figures: docs/code-notes/metal.md#TestLoRAResidentParityMetal.floor
	if cos < 0.95 {
		t.Errorf("resident LoRA cosine %.6f < 0.95 — below the established resident-vs-CPU floor", cos)
	}

	// Vacuousness check (as in decoder/lora_compute_test.go): clearing the adapter and re-running the same prompt from a clean
	// KV must give different logits. Otherwise every dispatch this row added could be a silent no-op (the class of bug G6 found
	// twice) and the cosine check above would still pass, comparing the CPU adapter's effect against identical unadapted output.
	if err := ra.SetAdapter(nil); err != nil {
		t.Fatalf("resident SetAdapter(nil): %v", err)
	}
	gotNoAdapter := runResident()
	if cosNoAdapter, _ := cosF32(got, gotNoAdapter); cosNoAdapter > 0.999999 {
		t.Error("resident logits WITH and WITHOUT the adapter are indistinguishable — the adapter " +
			"has no effect on Metal, the dispatches are silently no-op'ing")
	}
}

// TestLoRAResidentParityMetal_armedExecutorThenBind pins C-07 (docs/audit-2026-09-10.md) and closes G-06's Metal half. The gate
// above binds SetAdapter on a fresh executor (r.execReq == nil, nothing pre-encoded) and compares only the last token, so it
// can never observe a stale pre-encoded buffer. This test arms the pipelined executor with a plain (no-adapter) Forward first,
// which pre-encodes the next command buffer under r.loraLayers == nil, then binds the adapter and re-runs the same position.
// The KV cache is positional, so the second call overwrites the first and what survives is decided by which encode gets
// committed.
func TestLoRAResidentParityMetal_armedExecutorThenBind(t *testing.T) {
	const ckpt = "../../testdata/llama-tiny"
	adapterDir := buildLlamaTinyLoRAFixture(t)

	mRes, err := decoder.Load(ckpt, decoder.Options{Backend: "metal", Quant: "int4"})
	if err != nil {
		t.Fatalf("load metal: %v", err)
	}
	defer mRes.Close()
	rf := mRes.ResidentForwardForTest()
	if rf == nil {
		t.Fatalf("llama-tiny did not go resident (BuildResident refused) — decode path %q; decline: %s",
			mRes.DecodePath(), mRes.ResidentDecline())
	}
	ra := decoder.SubsystemsOf(rf).Runtime
	ok := ra.AdapterAvailable()
	if !ok {
		t.Fatalf("metal resident runner does not implement decoder.ResidentRuntimeSubsystem")
	}
	if err := mRes.LoadAdapter("a", adapterDir); err != nil {
		t.Fatalf("LoadAdapter (metal side): %v", err)
	}

	mCPU, err := decoder.Load(ckpt, decoder.Options{Backend: "cpu"})
	if err != nil {
		t.Fatalf("load cpu: %v", err)
	}
	defer mCPU.Close()
	if err := mCPU.LoadAdapter("a", adapterDir); err != nil {
		t.Fatalf("LoadAdapter (cpu side): %v", err)
	}

	_, _, _, _, _, _, vocab := mCPU.Dims()
	tok := 5 % vocab

	// ARM: a plain Forward with no adapter bound. Through ForwardEmbPipe, this both commits an
	// encode for position 0 AND pre-encodes the NEXT command buffer — still under the no-adapter
	// state, since SetAdapter has not run yet.
	if _, err := rf.Forward(mRes.EmbedResidentForTest(tok), 0); err != nil {
		t.Fatalf("arm: %v", err)
	}

	if err := ra.SetAdapter(mRes.ResidentAdapterLayersForTest("a")); err != nil {
		t.Fatalf("resident SetAdapter after arming: %v", err)
	}
	got, err := rf.Forward(mRes.EmbedResidentForTest(tok), 0)
	if err != nil {
		t.Fatalf("resident forward after bind: %v", err)
	}
	got = slices.Clone(got)

	want, err := mCPU.PrefillLogitsWithAdapterForTest(context.Background(), []int{tok}, "a")
	if err != nil {
		t.Fatalf("cpu compute-time prefill: %v", err)
	}

	cos, maxAbs := cosF32(want, got)
	t.Logf("armed-then-bound resident vs CPU-with-adapter: cosine=%.6f maxAbs=%.4g argmax_match=%v",
		cos, maxAbs, argmaxF32(want) == argmaxF32(got))
	// N-14/N-52: the same 0.95 floor as TestLoRAResidentParityMetal's, parked there (see its floor comment).
	if cos < 0.95 {
		t.Errorf("cosine %.6f < 0.95 after binding on an already-armed executor — the pre-encoded "+
			"buffer from the arming call was committed instead of a fresh encode under the bound "+
			"adapter (C-07)", cos)
	}

	if err := ra.SetAdapter(nil); err != nil {
		t.Fatalf("resident SetAdapter(nil): %v", err)
	}
}

// TestSetAdapter_cachesDeviceBuffersAcrossRebind pins P-10's Metal half (docs/audit-2026-09-10.md): SetAdapter must not
// release and re-upload every projection's device buffers on each bind (one chat session binds and clears the same adapter every
// turn). Pointer-level check: a rebind of the same adapter reuses the exact *residLoRAProj (no NewBufferFloats calls); a bind of
// a different adapter evicts the cache and uploads fresh. The identity check is pointer-based, not content-based: the test binds
// two adapters built from identical data (buildLlamaTinyLoRAFixture is deterministic) loaded as separate loraRuntime
// instances.
func TestSetAdapter_cachesDeviceBuffersAcrossRebind(t *testing.T) {
	const ckpt = "../../testdata/llama-tiny"
	adapterDirA := buildLlamaTinyLoRAFixture(t)
	adapterDirB := buildLlamaTinyLoRAFixture(t) // same content, different files/instance

	mRes, err := decoder.Load(ckpt, decoder.Options{Backend: "metal", Quant: "int4"})
	if err != nil {
		t.Fatalf("load metal: %v", err)
	}
	defer mRes.Close()
	rf := mRes.ResidentForwardForTest()
	mr, ok := rf.(*metalResident)
	if !ok {
		t.Fatalf("ResidentForwardForTest did not return *metalResident (%T)", rf)
	}
	if err := mRes.LoadAdapter("a", adapterDirA); err != nil {
		t.Fatalf("LoadAdapter a: %v", err)
	}
	if err := mRes.LoadAdapter("b", adapterDirB); err != nil {
		t.Fatalf("LoadAdapter b: %v", err)
	}

	if err := mr.SetAdapter(mRes.ResidentAdapterLayersForTest("a")); err != nil {
		t.Fatalf("bind a (1st): %v", err)
	}
	if mr.r.loraLayers == nil || mr.r.loraLayers[0].q == nil {
		t.Fatal("bind a (1st): loraLayers[0].q is nil — fixture targets q_proj on every layer")
	}
	firstQ := mr.r.loraLayers[0].q

	if err := mr.SetAdapter(nil); err != nil {
		t.Fatalf("clear: %v", err)
	}
	if mr.r.loraLayers != nil {
		t.Error("loraLayers not nil after SetAdapter(nil) — dispatch sites would still apply a delta")
	}
	if mr.r.loraCached == nil {
		t.Fatal("P-10: loraCached was released on clear instead of kept for a same-adapter rebind")
	}

	if err := mr.SetAdapter(mRes.ResidentAdapterLayersForTest("a")); err != nil {
		t.Fatalf("bind a (2nd, rebind): %v", err)
	}
	if mr.r.loraLayers[0].q != firstQ {
		t.Error("P-10: rebinding the SAME adapter got a NEW *residLoRAProj — the device buffers " +
			"were re-uploaded instead of reused from the cache")
	}

	if err := mr.SetAdapter(mRes.ResidentAdapterLayersForTest("b")); err != nil {
		t.Fatalf("bind b (different adapter): %v", err)
	}
	if mr.r.loraLayers[0].q == firstQ {
		t.Error("binding a DIFFERENT adapter (identical content, separate loraRuntime instance) " +
			"reused adapter a's cached buffers — the identity check is matching by content, not " +
			"by pointer, which would silently apply the wrong adapter's delta for two distinct binds")
	}
}

// loraPrefillFixtures are the output forms a delta is added into: a plain residual epilogue (llama), Gemma's norm of the
// sublayer output over a residual stored scaled, a post-only norm whose projections read the raw residual (OLMo 2), and a parallel
// block whose FFN reads the attention's input (Cohere).
var loraPrefillFixtures = []struct {
	name, ckpt string
	shape      tinyLoRA
}{
	{"llama", "../../testdata/llama-tiny", tinyLoRA{hidden: 64, qDim: 64, kvDim: 32, inter: 128, layers: 4, rank: 6}},
	{"gemma3", "../../testdata/gemma3-vl-tiny", tinyLoRA{hidden: 64, qDim: 64, kvDim: 32, inter: 128, layers: 2, rank: 6}},
	{"olmo2", "../../decoder/testdata/olmo2-tiny", tinyLoRA{hidden: 64, qDim: 64, kvDim: 64, inter: 128, layers: 2, rank: 6}},
	{"cohere", "../../testdata/cohere-tiny", tinyLoRA{hidden: 64, qDim: 64, kvDim: 32, inter: 128, layers: 4, rank: 6}},
}

// loadMetalForLoRA loads ckpt at int4 on Metal and returns it with its resident.
func loadMetalForLoRA(t *testing.T, ckpt string) (*decoder.Model, *metalResident) {
	t.Helper()
	m, err := decoder.Load(ckpt, decoder.Options{Backend: "metal", Quant: "int4", ResidentContext: 512})
	if err != nil {
		t.Fatalf("load metal: %v", err)
	}
	t.Cleanup(func() { m.Close() })
	a, ok := m.ResidentForwardForTest().(*metalResident)
	if !ok {
		t.Fatalf("%s did not go resident: %s", ckpt, m.ResidentDecline())
	}
	return m, a
}

// TestLoRAPrefillMetal_eachProjectionMatchesCPU: the batched pass applies each projection's delta as the CPU reference does. For
// one targeted projection at a time, and all seven, the change the adapter makes to the pass's logits must point the same way and
// have the same size as the change it makes on the CPU at the same int4 weights. Comparing changes rather than logits makes a
// projection the pass skipped read as no change at all.
func TestLoRAPrefillMetal_eachProjectionMatchesCPU(t *testing.T) {
	for _, f := range loraPrefillFixtures {
		t.Run(f.name, func(t *testing.T) {
			m, a := loadMetalForLoRA(t, f.ckpt)
			if !a.ResidentCaps().PrefillAppliesAdapter {
				t.Fatal("the resident does not report PrefillAppliesAdapter")
			}
			cpu, err := decoder.Load(f.ckpt, decoder.Options{Backend: "cpu", Quant: "int4"})
			if err != nil {
				t.Fatalf("load cpu: %v", err)
			}
			defer cpu.Close()
			_, _, _, _, _, _, vocab := cpu.Dims()
			prompt := make([]int, 60)
			for i := range prompt {
				prompt[i] = (i*47 + 5) % vocab
			}
			embs := getEmbs(a.r, prompt)
			pass := func() []float32 {
				t.Helper()
				lg, err := a.PrefillLast(context.Background(), embs, 0)
				if err != nil {
					t.Fatalf("batched pass: %v", err)
				}
				return slices.Clone(lg)
			}
			ref := func(name string) []float32 {
				t.Helper()
				lg, err := cpu.PrefillLogitsWithAdapterForTest(context.Background(), prompt, name)
				if err != nil {
					t.Fatalf("cpu prefill: %v", err)
				}
				return slices.Clone(lg)
			}
			change := func(with, without []float32) []float32 {
				d := make([]float32, len(with))
				for i := range d {
					d[i] = with[i] - without[i]
				}
				return d
			}
			norm := func(v []float32) float64 {
				var n float64
				for _, x := range v {
					n += float64(x) * float64(x)
				}
				return math.Sqrt(n)
			}
			gotBase, wantBase := pass(), ref("")
			for _, only := range [][]string{{"q_proj"}, {"k_proj"}, {"v_proj"}, {"o_proj"}, {"gate_proj"}, {"up_proj"}, {"down_proj"}, nil} {
				name := "all"
				if only != nil {
					name = only[0]
				}
				shape := f.shape
				shape.only = only
				dir := buildTinyLoRAFixture(t, shape)
				for _, x := range []*decoder.Model{m, cpu} {
					if err := x.LoadAdapter(name, dir); err != nil {
						t.Fatalf("LoadAdapter %s: %v", name, err)
					}
				}
				if err := a.SetAdapter(m.ResidentAdapterLayersForTest(name)); err != nil {
					t.Fatalf("SetAdapter %s: %v", name, err)
				}
				got, want := change(pass(), gotBase), change(ref(name), wantBase)
				if err := a.SetAdapter(nil); err != nil {
					t.Fatal(err)
				}
				cos, _ := cosF32(want, got)
				size := norm(got) / norm(want)
				t.Logf("%-9s change on the CPU %.4g, on the pass %.3fx of it, cosine %.5f", name, norm(want), size, cos)
				if !(cos >= 0.95) || !(size >= 0.9 && size <= 1.1) {
					t.Errorf("%s: the adapter's change to the pass's logits has cosine %.5f and size %.3fx of the CPU's, want >= 0.95 and within 0.9 to 1.1", name, cos, size)
				}
			}
			if d := norm(change(pass(), gotBase)); d != 0 {
				t.Errorf("the pass still changes its logits by %.4g after the adapter is cleared", d)
			}
		})
	}
}

// TestLoRAPrefillMetal_cutsAndTailsMatchCold: with an adapter bound the pass gives the same bits however the prompt is cut, so
// PrefillTailExact and the block split hold for it as they do without one. The fixture's head width takes the steel attention, so
// the last layer runs only its last block of rows (lastBlock). The deltas are small enough that no cut nears the f16 residual's
// range, where the pass declines.
func TestLoRAPrefillMetal_cutsAndTailsMatchCold(t *testing.T) {
	m, a := loadMetalForLoRA(t, mc3ChainFixture)
	r := a.r
	g := r.prefillGeom()
	dir := buildTinyLoRAFixture(t, tinyLoRA{hidden: r.H, qDim: r.nH * g.hd, kvDim: g.kvDim, inter: r.I, layers: r.nL, rank: 6, gain: 0.05})
	if err := m.LoadAdapter("a", dir); err != nil {
		t.Fatal(err)
	}
	const n = 200
	embs := getEmbs(r, mc3ChainPrompt(2, n))
	run := func(cuts ...int) []float32 {
		t.Helper()
		from := 0
		var lg []float32
		for _, to := range append(cuts, n) {
			var err error
			if lg, err = a.PrefillLast(context.Background(), embs[from:to], from); err != nil {
				t.Fatalf("rows [%d, %d): %v", from, to, err)
			}
			from = to
		}
		return slices.Clone(lg)
	}
	base := run()
	if err := a.SetAdapter(m.ResidentAdapterLayersForTest("a")); err != nil {
		t.Fatal(err)
	}
	defer a.SetAdapter(nil)
	cold := run()
	if slices.Equal(base, cold) {
		t.Fatal("the adapter changed no logit: this test would compare the base pass with itself")
	}
	for _, cuts := range [][]int{{n - 1}, {n - 2}, {n - 7}, {64, 128}, {33, 100, 199}} {
		if got := run(cuts...); !slices.Equal(got, cold) {
			t.Errorf("cut at %v: logits differ from the uncut pass", cuts)
		}
	}
}

// TestLoRAPrefillMetal_sessionPromptTakesThePass: an adapter session's prompt reaches the batched pass from the pass's own floor,
// where a prompt without an adapter would still take the batched step, whose kernels apply no delta.
func TestLoRAPrefillMetal_sessionPromptTakesThePass(t *testing.T) {
	m, a := loadMetalForLoRA(t, "../../testdata/llama-tiny")
	if err := m.LoadAdapter("a", buildLlamaTinyLoRAFixture(t)); err != nil {
		t.Fatal(err)
	}
	unbound := a.PrefillKernelFloor()
	if err := a.SetAdapter(m.ResidentAdapterLayersForTest("a")); err != nil {
		t.Fatal(err)
	}
	floor := a.PrefillKernelFloor()
	if err := a.SetAdapter(nil); err != nil {
		t.Fatal(err)
	}
	if own := metalFastPrefillFloorFor(""); floor != own || unbound <= own {
		t.Fatalf("the prefill's kernel floor is %d with an adapter bound and %d without, want the pass's own %d and a step's above it", floor, unbound, own)
	}
	ran := map[string]int{}
	prefillAttnRanForTest = ran
	defer func() { prefillAttnRanForTest = nil }()
	for _, n := range []int{floor - 1, floor, floor + 1, 60} {
		clear(ran)
		s := m.NewSession(0)
		if err := s.UseAdapter("a"); err != nil {
			t.Fatal(err)
		}
		prompt := make([]int, n)
		for i := range prompt {
			prompt[i] = (i*31 + n) % 256
		}
		out, g := s.Generate(context.Background(), prompt, 2, decoder.SamplingParams{Seed: 1})
		for range out {
		}
		if err := g.Err(); err != nil {
			t.Fatalf("%d tokens: %v", n, err)
		}
		if g.ResidentDeclined != "" {
			t.Fatalf("%d tokens: the session left the resident: %s", n, g.ResidentDeclined)
		}
		if took := len(ran) > 0; took != (n >= floor) {
			t.Errorf("a %d-token adapter prompt took the batched pass: %v, want %v (floor %d)", n, took, n >= floor, floor)
		}
	}
}

// TestLoRAPrefillMetal_declinesWhereThePassAppliesNoDelta: a mixture of experts has no delta in its pass, so its resident reports
// that and the pass refuses a prompt while an adapter is bound instead of running it on the base weights.
func TestLoRAPrefillMetal_declinesWhereThePassAppliesNoDelta(t *testing.T) {
	_, a := loadMetalForLoRA(t, "../../testdata/mixtral-tiny")
	r := a.r
	if a.ResidentCaps().PrefillAppliesAdapter {
		t.Fatal("a MoE resident reports PrefillAppliesAdapter")
	}
	embs := getEmbs(r, mc3ChainPrompt(3, 60))
	if _, err := a.PrefillLast(context.Background(), embs, 0); err != nil {
		t.Fatalf("the fixture's pass declines without an adapter, so this test would prove nothing: %v", err)
	}
	r.loraLayers = make([]residLoRALayer, r.nL)
	defer func() { r.loraLayers = nil }()
	if _, err := a.PrefillLast(context.Background(), embs, 0); err == nil {
		t.Error("the pass ran a MoE prompt with an adapter bound")
	}
}

// TestLoRAPrefillMetal_scratchIsPlanned: PrefillScratchBytes counts what an adapter adds to a pass: the rank-wide rows between a
// delta's two products, and the gate|up rows a gate or up delta keeps apart from the activation.
func TestLoRAPrefillMetal_scratchIsPlanned(t *testing.T) {
	m, a := loadMetalForLoRA(t, mc3ChainFixture)
	r := a.r
	g := r.prefillGeom()
	embs := getEmbs(r, mc3ChainPrompt(2, 100))
	measure := func() (seen, planned int64) {
		t.Helper()
		before := prefillScratchSeen.Load()
		if _, err := a.PrefillLast(context.Background(), embs, 0); err != nil {
			t.Fatal(err)
		}
		return prefillScratchSeen.Load() - before, a.PrefillScratchBytes(len(embs))
	}
	base, planned := measure()
	if base != planned {
		t.Fatalf("no adapter: the pass took %d bytes and the plan says %d", base, planned)
	}
	for _, only := range [][]string{{"q_proj"}, {"up_proj"}} {
		shape := tinyLoRA{hidden: r.H, qDim: r.nH * g.hd, kvDim: g.kvDim, inter: r.I, layers: r.nL, rank: 6, only: only}
		if err := m.LoadAdapter(only[0], buildTinyLoRAFixture(t, shape)); err != nil {
			t.Fatal(err)
		}
		if err := a.SetAdapter(m.ResidentAdapterLayersForTest(only[0])); err != nil {
			t.Fatal(err)
		}
		seen, planned := measure()
		t.Logf("%s: %d bytes with the adapter, %d without", only[0], seen, base)
		if seen != planned || seen <= base {
			t.Errorf("%s: the pass took %d bytes and the plan says %d (%d without an adapter)", only[0], seen, planned, base)
		}
	}
	if err := a.SetAdapter(nil); err != nil {
		t.Fatal(err)
	}
}

// buildLlamaTinyLoRAFixture writes a PEFT adapter for testdata/llama-tiny (hidden=64, qDim=64, kvDim=32, inter=128 —
// testdata/llama-tiny/config.json), rank 4 / alpha 8 (scale 2), on every projection a resident applies, not just the subset
// decoder/resident_adapter_seam_test.go's synthetic fixture targets.
func buildLlamaTinyLoRAFixture(t *testing.T) string {
	t.Helper()
	return buildTinyLoRAFixture(t, tinyLoRA{hidden: 64, qDim: 64, kvDim: 32, inter: 128, layers: 4, rank: 4})
}

// tinyLoRA is the shape of an adapter buildTinyLoRAFixture writes: the base's widths, the rank, the projections it targets (all
// seven when only is empty), and a factor on every delta (1 when gain is 0).
type tinyLoRA struct {
	hidden, qDim, kvDim, inter, layers, rank int
	only                                     []string
	gain                                     float32
}

// buildTinyLoRAFixture writes a PEFT adapter directory of shape f, at scale 2.
func buildTinyLoRAFixture(t *testing.T, f tinyLoRA) string {
	t.Helper()
	fill := func(n, seed int) []float32 {
		d := make([]float32, n)
		for i := range d {
			// Same magnitude decoder/lora_compute_test.go's TestLoRACompute_forwardParity already
			// proved gives a visible (non-vacuous) effect at this rank — not "as large as possible",
			// just large enough that cosine's precision can actually see the delta.
			d[i] = float32((i*5+seed)%11)*0.07 - 0.35
		}
		return d
	}
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "adapter_config.json"),
		fmt.Appendf(nil, `{"r":%d,"lora_alpha":%d}`, f.rank, 2*f.rank), 0o644); err != nil {
		t.Fatal(err)
	}
	at := map[string]loraStTensor{}
	for l := range f.layers {
		add := func(mod string, inDim, outDim, seed int) {
			if len(f.only) > 0 && !slices.Contains(f.only, mod[strings.LastIndex(mod, ".")+1:]) {
				return
			}
			pfx := fmt.Sprintf("base_model.model.model.layers.%d%s", l, mod)
			a := fill(f.rank*inDim, seed)
			for i := range a {
				a[i] *= cmp.Or(f.gain, 1)
			}
			at[pfx+".lora_A.weight"] = loraStTensor{[]int{f.rank, inDim}, a}
			at[pfx+".lora_B.weight"] = loraStTensor{[]int{outDim, f.rank}, fill(outDim*f.rank, seed+1)}
		}
		add(".self_attn.q_proj", f.hidden, f.qDim, 100+l*10)
		add(".self_attn.k_proj", f.hidden, f.kvDim, 200+l*10)
		add(".self_attn.v_proj", f.hidden, f.kvDim, 300+l*10)
		add(".self_attn.o_proj", f.qDim, f.hidden, 400+l*10)
		add(".mlp.gate_proj", f.hidden, f.inter, 500+l*10)
		add(".mlp.up_proj", f.hidden, f.inter, 600+l*10)
		add(".mlp.down_proj", f.inter, f.hidden, 700+l*10)
	}
	writeAdapterSafetensors(t, filepath.Join(dir, "adapter_model.safetensors"), at)
	return dir
}

// loraStTensor is one tensor's shape+data, for writeAdapterSafetensors below.
type loraStTensor struct {
	shape []int
	data  []float32
}

// writeAdapterSafetensors is a minimal F32 .safetensors writer — the same shape
// decoder/lora_test.go's writeSafetensors uses, duplicated here since it is unexported in
// package decoder and this test lives in package metal.
func writeAdapterSafetensors(t *testing.T, path string, tensors map[string]loraStTensor) {
	t.Helper()
	type meta struct {
		DType   string `json:"dtype"`
		Shape   []int  `json:"shape"`
		Offsets [2]int `json:"data_offsets"`
	}
	names := make([]string, 0, len(tensors))
	for n := range tensors {
		names = append(names, n)
	}
	header := map[string]meta{}
	var blob []byte
	off := 0
	for _, n := range names {
		d := tensors[n]
		b := make([]byte, len(d.data)*4)
		for i, f := range d.data {
			binary.LittleEndian.PutUint32(b[i*4:], math.Float32bits(f))
		}
		header[n] = meta{"F32", d.shape, [2]int{off, off + len(b)}}
		blob = append(blob, b...)
		off += len(b)
	}
	hjson, err := json.Marshal(header)
	if err != nil {
		t.Fatal(err)
	}
	var buf []byte
	lenHdr := make([]byte, 8)
	binary.LittleEndian.PutUint64(lenHdr, uint64(len(hjson)))
	buf = append(buf, lenHdr...)
	buf = append(buf, hjson...)
	buf = append(buf, blob...)
	if err := os.WriteFile(path, buf, 0o644); err != nil {
		t.Fatal(err)
	}
}

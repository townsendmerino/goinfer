//go:build darwin && goinfer_testhooks

package metal

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime/debug"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"

	"github.com/townsendmerino/goinfer/internal/testgate"
)

// lockstep is one fixture's Metal-resident run against the CPU at the same quant: the worst logit cosine over positions
// from 2, and on how many steps the argmax agreed.
type lockstep struct {
	minCos       float64
	exact, steps int
}

// residentLockstep builds dir's resident on Metal (buildResident, so a feature not yet declared does not decline it) and
// runs it against the CPU model it was built from, in greedy lockstep off the CPU: a fixed seed, then the CPU's argmax.
func residentLockstep(t *testing.T, dir, quant string, steps int) lockstep {
	t.Helper()
	return residentLockstepAt(t, filepath.Join("../../testdata", dir), decoder.Options{Quant: quant}, steps)
}

// residentLockstepAt is residentLockstep on the checkpoint at path, loaded with opts.
func residentLockstepAt(t *testing.T, path string, opts decoder.Options, steps int) lockstep {
	t.Helper()
	dir, quant := filepath.Base(path), opts.Quant
	if _, err := CreateSystemDefaultDevice(); err != nil {
		t.Skipf("no metal device: %v", err)
	}
	m, err := decoder.Load(path, opts)
	if err != nil {
		t.Fatalf("load %s: %v", dir, err)
	}
	defer m.Close()
	r, err := buildResident(m, metalCtxPlan{})
	if err != nil {
		t.Fatalf("%s at %s: build resident: %v", dir, quant, err)
	}
	defer r.Close()
	a := &metalResident{r: r, hidden: r.H}
	_, _, _, _, _, _, vocab := m.Dims()
	seed := []int{1, 17 % vocab, 113 % vocab, 29 % vocab, 71 % vocab, 5 % vocab}
	cache := m.NewCache(0)
	st := lockstep{minCos: 1, steps: steps}
	tok := seed[0]
	for i := range steps {
		cpuL, err := m.ForwardForTest(tok, cache)
		if err != nil {
			t.Fatalf("cpu forward: %v", err)
		}
		gpuL, err := a.Forward(m.EmbedResidentForTest(tok), i)
		if err != nil {
			t.Fatalf("metal forward: %v", err)
		}
		if i >= 2 {
			c, _ := mambaCos(cpuL, gpuL)
			st.minCos = min(st.minCos, c)
		}
		if argmaxF(cpuL) == argmaxF(gpuL) {
			st.exact++
		}
		if i+1 < len(seed) {
			tok = seed[i+1]
		} else {
			tok = argmaxF(cpuL)
		}
	}
	return st
}

// TestNemotronResident_tinyAgainstControl is OP2b's gate M on Metal (
// "OP2b on Metal", graded at int4 by the amendment after the data): nemotron-tiny resident on Metal against the CPU at int4,
// 32 steps of greedy lockstep, graded
// from position 2. The bar is relative to llama-tiny through the same harness in the same run: nemotron-tiny's min logit
// cosine at least the control's minus 0.001, and argmax agreement on at least the control's count minus 2. With the conv
// window's taps shifted in the Metal build only (mambaSrcPlantForTest), the same comparison must fail.
func TestNemotronResident_tinyAgainstControl(t *testing.T) {
	const steps = 32
	for _, quant := range []string{"int4"} { // int4 only: the amendment after the data (§4.7); int8int8 declines, TestNemotronResident_int8Declines
		ctrl := residentLockstep(t, "llama-tiny", quant, steps)
		nemo := residentLockstep(t, "nemotron-tiny", quant, steps)
		pass := func(s lockstep) bool { return s.minCos >= ctrl.minCos-0.001 && s.exact >= ctrl.exact-2 }
		t.Logf("%s: control llama-tiny min cosine %.6f, argmax %d/%d; nemotron-tiny min cosine %.6f, argmax %d/%d -> %s",
			quant, ctrl.minCos, ctrl.exact, ctrl.steps, nemo.minCos, nemo.exact, nemo.steps, map[bool]string{true: "pass", false: "FAIL"}[pass(nemo)])
		if !pass(nemo) {
			t.Errorf("%s: nemotron-tiny on Metal is outside the control's band", quant)
		}
		mambaSrcPlantForTest = [2]string{"s = s + convW[c * K + j] * wv;", "s = s + convW[c * K + j + 1u] * wv;"}
		planted := residentLockstep(t, "nemotron-tiny", quant, steps)
		mambaSrcPlantForTest = [2]string{}
		t.Logf("%s: plant (conv taps shifted, Metal only): min cosine %.6f, argmax %d/%d -> %s", quant, planted.minCos, planted.exact,
			planted.steps, map[bool]string{true: "passes, which it must not", false: "fails, as it must"}[pass(planted)])
		if pass(planted) {
			t.Errorf("%s: the planted conv defect stayed inside the band: gate M cannot see a broken Mamba kernel", quant)
		}
	}

}

// metalGreedyReply feeds prompt to the resident from position 0 (which resets its recurrent state) and returns n greedy
// tokens after it.
func metalGreedyReply(t *testing.T, a *metalResident, m *decoder.Model, prompt []int, n int) []int {
	t.Helper()
	var out []int
	tok, pos := prompt[0], 0
	for i := 0; i < len(prompt)+n-1; i++ {
		l, err := a.Forward(m.EmbedResidentForTest(tok), pos)
		if err != nil {
			t.Fatalf("metal forward: %v", err)
		}
		pos++
		if i+1 < len(prompt) {
			tok = prompt[i+1]
			continue
		}
		tok = argmaxF(l)
		out = append(out, tok)
	}
	return out
}

// TestNemotronResident_slots is OP2b's gate S on Metal: Nemotron-H asks for one KV slot at the no-backend request; Metal,
// whose table keeps Mamba-2's state per slot (OP4m-d6a), builds the slots asked of it; the batched step declines it; and two
// conversations taking turns on one slot, its state reset at each one's position 0, each give the reply they give alone.
// With the reset planted to leave the Mamba-2 state alone, the turns must differ.
func TestNemotronResident_slots(t *testing.T) {
	if _, err := CreateSystemDefaultDevice(); err != nil {
		t.Skipf("no metal device: %v", err)
	}
	m, err := decoder.Load(filepath.Join("../../testdata/nemotron-tiny"), decoder.Options{Quant: "int4", ResidentKVSlots: 4})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if got := m.ResidentKVSlotsRequest(); got != 1 {
		t.Errorf("Nemotron-H asks for %d resident KV slots, want 1: a recurrent family's state is not part of a slot", got)
	}
	build := func() *metalResident {
		r, err := buildResident(m, metalCtxPlan{})
		if err != nil {
			t.Fatalf("build resident: %v", err)
		}
		t.Cleanup(func() { _ = r.Close() })
		return &metalResident{r: r, hidden: r.H}
	}
	a := build()
	if n := a.r.kvSlotCount(); n != 4 {
		t.Errorf("the resident built %d KV slots, want the 4 asked for", n)
	}
	if why := a.r.batchIneligible(); why == "" {
		t.Error("the batched step admits Nemotron-H")
	}
	pA, pB := []int{1, 40, 9, 77, 3, 51}, []int{1, 12, 88, 6, 30}
	const n = 10
	aloneA := metalGreedyReply(t, build(), m, pA, n)
	aloneB := metalGreedyReply(t, build(), m, pB, n)
	turns := func(a *metalResident) (a1, b, a2 []int) {
		return metalGreedyReply(t, a, m, pA, n), metalGreedyReply(t, a, m, pB, n), metalGreedyReply(t, a, m, pA, n)
	}
	a1, b, a2 := turns(a)
	same := func(x, y []int) bool { return fmt.Sprint(x) == fmt.Sprint(y) }
	t.Logf("alone A %v, B %v; turns A %v, B %v, A %v", aloneA, aloneB, a1, b, a2)
	if !same(a1, aloneA) || !same(b, aloneB) || !same(a2, aloneA) {
		t.Error("a conversation taking turns on the slot does not give the reply it gives alone")
	}
	mambaResetSkipForTest = true
	p1, pb, p2 := turns(build())
	mambaResetSkipForTest = false
	t.Logf("plant (reset leaves the Mamba-2 state): turns A %v, B %v, A %v", p1, pb, p2)
	if same(pb, aloneB) && same(p2, aloneA) {
		t.Error("with the Mamba-2 state left between conversations the turns still match: gate S cannot see a missing reset")
	}
}

// TestNemotronResident_int8Declines: at int8int8 Metal declines Nemotron-H as resident, so the CPU runs it at the int8 it was
// loaded with, instead of re-quantizing its projections to int4 without notice (Metal's native int8 path covers no recurrent
// family). int4 builds. With the decline planted off, the int8int8 build must go through, which the gate must see.
func TestNemotronResident_int8Declines(t *testing.T) {
	if _, err := CreateSystemDefaultDevice(); err != nil {
		t.Skipf("no metal device: %v", err)
	}
	build := func(quant string) error {
		m, err := decoder.Load(filepath.Join("../../testdata/nemotron-tiny"), decoder.Options{Quant: quant})
		if err != nil {
			t.Fatalf("load at %s: %v", quant, err)
		}
		defer m.Close()
		r, err := buildResident(m, metalCtxPlan{})
		if err == nil {
			_ = r.Close()
		}
		return err
	}
	if err := build("int8int8"); err == nil || !strings.Contains(err.Error(), "int4 only") {
		t.Errorf("int8int8: buildResident = %v, want the int4-only decline", err)
	}
	if err := build("int4"); err != nil {
		t.Errorf("int4: buildResident = %v, want a build", err)
	}
	// Through the backend as well: a Metal load at int8int8 runs on the CPU, not resident.
	m, err := decoder.Load(filepath.Join("../../testdata/nemotron-tiny"), decoder.Options{Backend: "metal", Quant: "int8int8"})
	if err != nil {
		t.Fatal(err)
	}
	if m.ResidentForwardForTest() != nil {
		t.Error("a Metal load of Nemotron-H at int8int8 went resident")
	}
	_ = m.Close()
}

// TestNemotronResident_tier1Slice is OP2b's tier 1 on Metal on a layer slice (
// §4.7, "Tier 1 on a layer slice", registered before any run): layers 0, 1 and 14 of NVIDIA-Nemotron-Nano-9B-v2's Q8_0 GGUF
// as an int4 .giw, resident on Metal against the CPU model it was built from, 32 steps of greedy lockstep graded from
// position 2. G2-R's bars: min logit cosine >= 0.88 and argmax agreement >= 50%. The dense Qwen2.5-Coder-1.5B through its
// int4 Metal .giw runs first through the same harness; under min cosine 0.95 the run is void. A refused load is void too.
//
//	GOINFER_HEAVY_TESTS=1 go test -count=1 -timeout 10m -run '^TestNemotronResident_tier1Slice$' -v ./metal/
func TestNemotronResident_tier1Slice(t *testing.T) {
	nemotronTier1(t, fmt.Sprintf("nemotron-nano-9b-v2.slice-0-1-14.int4-metal.v%d.giw", decoder.GIWFormatVersion), "Nemotron-H slice 0,1,14")
}

// TestNemotronResident_tier1Whole is OP2b's tier 1 on Metal on the whole NVIDIA-Nemotron-Nano-9B-v2 (§4.7; B27 brought its
// int4 .giw to a size this Mac holds): the same arms, bars, control and voids as TestNemotronResident_tier1Slice.
//
//	GOINFER_HEAVY_TESTS=1 go test -count=1 -timeout 20m -run '^TestNemotronResident_tier1Whole$' -v ./metal/
func TestNemotronResident_tier1Whole(t *testing.T) {
	nemotronTier1(t, fmt.Sprintf("nemotron-nano-9b-v2-int4-metal.v%d.giw", decoder.GIWFormatVersion), "Nemotron-H whole 9B")
}

// nemotronTier1 runs the dense 1.5B control, then the Nemotron-H bundle ~/models/nemotron/<file>, each resident on Metal
// against the CPU model it was built from: 32 steps of greedy lockstep graded from position 2. The control under min
// cosine 0.95, or a missing or refused load, is VOID; the bundle passes on min cosine >= 0.88 and argmax >= 50%.
func nemotronTier1(t *testing.T, file, label string) {
	home, _ := os.UserHomeDir()
	residentTier1(t, filepath.Join(home, "models", "nemotron", file), label)
}

// residentTier1 is nemotronTier1 on the bundle or GGUF at path: the dense 1.5B control first, then path, each resident on
// Metal against the CPU model it was built from, with the same bars and voids.
func residentTier1(t *testing.T, path, label string) {
	testgate.RequireHeavy(t)
	const steps = 32
	home, _ := os.UserHomeDir()
	ctrlPath := filepath.Join(home, "models", fmt.Sprintf("qwen2.5-coder-1.5b-instruct-q4_k_m.int4.metal.v%d.giw", decoder.GIWFormatVersion))
	for _, p := range []string{ctrlPath, path} {
		if _, err := os.Stat(p); err != nil {
			t.Fatalf("VOID: %s is missing", p)
		}
	}
	opts := decoder.Options{Quant: "int4", ResidentContext: 64}
	if os.Getenv("GOINFER_TIER1_FITCHECK") == "1" { // the by-day fit check: each load and resident build, nothing run
		for _, p := range []string{ctrlPath, path} {
			m, err := decoder.Load(p, opts)
			if err != nil {
				t.Errorf("fit check: %s REFUSED: %v", filepath.Base(p), err)
				continue
			}
			r, err := buildResident(m, metalCtxPlan{})
			if err != nil {
				m.Close()
				t.Errorf("fit check: %s resident REFUSED: %v", filepath.Base(p), err)
				continue
			}
			t.Logf("fit check: %s admitted", filepath.Base(p))
			r.Close()
			m.Close()
			debug.FreeOSMemory()
		}
		return
	}
	ctrl := residentLockstepAt(t, ctrlPath, opts, steps)
	debug.FreeOSMemory()
	t.Logf("control, dense 1.5B: min cosine %.6f, argmax %d/%d", ctrl.minCos, ctrl.exact, ctrl.steps)
	if ctrl.minCos < 0.95 {
		t.Fatalf("VOID: the control's min cosine %.6f is under 0.95", ctrl.minCos)
	}
	nemo := residentLockstepAt(t, path, opts, steps)
	pass := nemo.minCos >= 0.88 && 2*nemo.exact >= nemo.steps
	t.Logf("%s: min cosine %.6f, argmax %d/%d -> %s", label, nemo.minCos, nemo.exact, nemo.steps,
		map[bool]string{true: "PASS", false: "FAIL"}[pass])
	if !pass {
		t.Errorf("%s misses G2-R's bars (min cosine >= 0.88, argmax >= 50%%)", label)
	}
}

// TestNemotronMoEResident_tiny verifies Nemotron 3 Nano / 3.5 Lightning's MoE FFN block (FfnNemotronMoE:
// non-gated relu² routed experts + ungated relu² shared expert alongside Mamba-2 and NoPE attention layers)
// runs resident on Metal at int4, matching CPU int4 on both single-token decode and batched prefill, and
// matching identically under paged expert caching.
func TestNemotronMoEResident_tiny(t *testing.T) {
	const path = "../../testdata/nemotron3nano-tiny"
	prompt := []int{1, 7, 13, 29, 41, 53, 67, 89}

	mCPU, err := decoder.Load(path, decoder.Options{Backend: "cpu", Quant: "int4"})
	if err != nil {
		t.Fatalf("CPU load: %v", err)
	}
	defer mCPU.Close()
	cCPU := mCPU.NewCache(64)
	var cpuLogits [][]float32
	for _, id := range prompt {
		l, err := mCPU.ForwardForTest(id, cCPU)
		if err != nil {
			t.Fatalf("CPU forward: %v", err)
		}
		cpuLogits = append(cpuLogits, slices.Clone(l))
	}

	mMetal, err := decoder.Load(path, decoder.Options{Backend: "metal", Quant: "int4", ResidentContext: 64})
	if err != nil {
		t.Fatalf("Metal load: %v", err)
	}
	defer mMetal.Close()
	if !mMetal.ResidentActive() {
		t.Fatalf("nemotron3nano-tiny did not go resident on Metal: %s", mMetal.ResidentDecline())
	}

	// 1. Single-token resident decode step-by-step against CPU int4.
	res, err := buildResident(mMetal, metalCtxPlan{})
	if err != nil {
		t.Fatalf("buildResident: %v", err)
	}
	defer res.Close()
	if res.moe == nil || !res.moe.isNemotron {
		t.Fatalf("resident moe=%v isNemotron=%v, want true", res.moe != nil, res.moe != nil && res.moe.isNemotron)
	}
	res.resetRecurrent()
	var lastDecode []float32
	for i, id := range prompt {
		got := res.Forward(id, i)
		if got == nil {
			t.Fatalf("Metal Forward[%d]: %v", i, res.takeExecErr())
		}
		lastDecode = slices.Clone(got)
		cos := cosineF32(got, cpuLogits[i])
		if cos < 0.999 {
			t.Fatalf("step %d: Metal vs CPU cosine = %.6f < 0.999", i, cos)
		}
		if argmaxF32(got) != argmaxF32(cpuLogits[i]) {
			t.Fatalf("step %d: Metal argmax=%d != CPU argmax=%d (cos=%.6f)", i, argmaxF32(got), argmaxF32(cpuLogits[i]), cos)
		}
	}

	// 2. Batched prefill (PrefillLast) against CPU int4 on the last prompt position.
	res.resetRecurrent()
	gotN := res.PrefillLast(getEmbs(res, prompt), 0)
	if gotN == nil {
		t.Fatalf("Metal PrefillLast: %v", res.takeExecErr())
	}
	lastCPU := cpuLogits[len(cpuLogits)-1]
	cosN := cosineF32(gotN, lastCPU)
	if cosN < 0.999 {
		t.Fatalf("PrefillLast vs CPU cosine = %.6f < 0.999", cosN)
	}
	if argmaxF32(gotN) != argmaxF32(lastCPU) {
		t.Fatalf("PrefillLast argmax=%d != CPU argmax=%d (cos=%.6f)", argmaxF32(gotN), argmaxF32(lastCPU), cosN)
	}

	// 3. Paged MoE (2 slots for 4 experts) matches CPU int4 decode.
	mPaged, err := decoder.Load(path, decoder.Options{Backend: "metal", Quant: "int4", ResidentContext: 64, MoECacheSlots: 2})
	if err != nil {
		t.Fatalf("Metal paged load: %v", err)
	}
	defer mPaged.Close()
	if !mPaged.ResidentActive() {
		t.Fatalf("paged nemotron3nano-tiny did not go resident on Metal: %s", mPaged.ResidentDecline())
	}
	rPaged, err := buildResident(mPaged, metalCtxPlan{})
	if err != nil {
		t.Fatalf("buildResident paged: %v", err)
	}
	defer rPaged.Close()
	if !rPaged.moe.paged {
		t.Fatal("expected paged MoE resident with MoECacheSlots=2")
	}
	rPaged.resetRecurrent()
	var lastPaged []float32
	for i, id := range prompt {
		lastPaged = rPaged.ForwardEmb(mPaged.EmbedResidentForTest(id), i)
		if lastPaged == nil {
			t.Fatalf("Metal paged ForwardEmb[%d]: %v", i, rPaged.takeExecErr())
		}
	}
	cosP := cosineF32(lastPaged, lastCPU)
	if cosP < 0.999 {
		t.Fatalf("paged Metal vs CPU cosine = %.6f < 0.999", cosP)
	}
	if argmaxF32(lastPaged) != argmaxF32(lastCPU) {
		t.Fatalf("paged Metal argmax=%d != CPU argmax=%d (cos=%.6f)", argmaxF32(lastPaged), argmaxF32(lastCPU), cosP)
	}
	t.Logf("nemotron3nano-tiny Metal resident PASS: decode cos=%.6f, prefillN cos=%.6f, paged cos=%.6f, argmax=%d",
		cosineF32(lastDecode, lastCPU), cosN, cosP, argmaxF32(gotN))
}

func cosineF32(a, b []float32) float64 {
	var dot, na, nb float64
	for i := range a {
		x, y := float64(a[i]), float64(b[i])
		dot += x * y
		na += x * x
		nb += y * y
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb))
}

// TestLlama4Resident_tiny verifies Llama 4's Metal residency (interleaved mlaRope, post-RoPE L2
// QK-norm, NoPE-layer attention temperature tuning with pos+1, chunked attention, and input-scaled
// sigmoid MoE + ungated shared expert) on testdata/llama4-tiny across int4 and int8int8.
func TestLlama4Resident_tiny(t *testing.T) {
	if _, err := CreateSystemDefaultDevice(); err != nil {
		t.Skipf("no metal device: %v", err)
	}
	const path = "../../testdata/llama4-tiny"
	// 10 tokens so floor((pos+1)/4) exercises 0, 1, and 2 on the NoPE layer (layer 2).
	prompt := []int{1, 5, 11, 19, 23, 7, 31, 42, 13, 29}

	for _, quant := range []string{"int4", "int8int8"} {
		t.Run(quant, func(t *testing.T) {
			mCPU, err := decoder.Load(path, decoder.Options{Backend: "cpu", Quant: quant})
			if err != nil {
				t.Fatalf("CPU load: %v", err)
			}
			defer mCPU.Close()
			cCPU := mCPU.NewCache(64)
			cpuLogits := make([][]float32, len(prompt))
			for i, id := range prompt {
				lg, err := mCPU.ForwardForTest(id, cCPU)
				if err != nil {
					t.Fatalf("CPU forward[%d]: %v", i, err)
				}
				cpuLogits[i] = slices.Clone(lg)
			}

			mMetal, err := decoder.Load(path, decoder.Options{Backend: "metal", Quant: quant, ResidentContext: 64})
			if err != nil {
				t.Fatalf("Metal load: %v", err)
			}
			defer mMetal.Close()
			if !mMetal.ResidentActive() {
				t.Fatalf("llama4-tiny (%s) did not go resident on Metal: %s", quant, mMetal.ResidentDecline())
			}
			res, err := buildResident(mMetal, metalCtxPlan{})
			if err != nil {
				t.Fatalf("buildResident: %v", err)
			}
			defer res.Close()
			if res.moe == nil || !res.moe.isLlama4 {
				t.Fatalf("resident moe=%v isLlama4=%v, want true", res.moe != nil, res.moe != nil && res.moe.isLlama4)
			}

			worstCos := 1.0
			for i, id := range prompt {
				got := res.Forward(id, i)
				if got == nil {
					t.Fatalf("Metal Forward[%d]: %v", i, res.takeExecErr())
				}
				cos := cosineF32(got, cpuLogits[i])
				if cos < worstCos {
					worstCos = cos
				}
				if cos < 0.999 {
					t.Fatalf("step %d: Metal vs CPU cosine = %.6f < 0.999", i, cos)
				}
				if argmaxF32(got) != argmaxF32(cpuLogits[i]) {
					t.Fatalf("step %d: Metal argmax=%d != CPU argmax=%d (cos=%.6f)", i, argmaxF32(got), argmaxF32(cpuLogits[i]), cos)
				}
			}
			t.Logf("Llama4 Metal resident (%s) OK: worst step cos=%.6f (%d/%d argmax-exact)", quant, worstCos, len(prompt), len(prompt))
		})
	}
}

//go:build cuda && goinfer_testhooks

package cuda

import (
	"bytes"
	"compress/gzip"
	"context"
	"encoding/json"
	"fmt"
	"log/slog"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"unsafe"

	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/runtime/logs"
	"github.com/townsendmerino/goinfer/internal/runtime/moecache"
	"github.com/townsendmerino/goinfer/internal/testassets"
)

// OP2b on CUDA, step 2b: Nemotron-H resident on CUDA. Gate M is the tiny model
// against the CPU in greedy lockstep with a same-run control; gate S is the slot behaviour; the int8 decline is pinned by name. CUDA's admission
// reads program.CUDA, which lists Mamba-2 and the non-gated ReLU² FFN, so these tests need no feature of their own.

// nemotronFeaturesForTest is a no-op kept for its callers: CUDA declares no feature set since OP4cu-c2, and program.CUDA, which
// lists Mamba-2 and the non-gated ReLU² FFN, admits Nemotron-H.
func nemotronFeaturesForTest() func() { return func() {} }

// lockstepReading is one fixture's CUDA-resident run against the CPU at the same quant: the worst logit cosine over positions from 2, and on how many
// steps the argmax agreed.
type lockstepReading struct {
	minCos       float64
	exact, steps int
}

// residentLockstepCUDA loads dir on CUDA and on the CPU at quant and runs them in greedy lockstep off the CPU: a fixed seed, then the CPU's argmax. The CUDA
// side must be resident (a silent CPU fallback passes every bar). Both logit rows are asserted non-zero before a cosine is taken, and a cosine where
// exactly one side is all zeros scores 0 (cosF32 would score it 1).
func residentLockstepCUDA(t *testing.T, dir, quant string, steps int) lockstepReading {
	t.Helper()
	path := filepath.Join("../../testdata", dir)
	mg, err := decoder.Load(path, decoder.Options{Backend: "cuda", Quant: quant})
	if err != nil {
		t.Fatalf("load (cuda) %s at %s: %v", dir, quant, err)
	}
	defer mg.Close()
	rf := mg.ResidentForwardForTest()
	if rf == nil {
		t.Fatalf("cuda resident DECLINED %s at %s (%s): %s", dir, quant, mg.DecodePath(), mg.ResidentDecline())
	}
	mc, err := decoder.Load(path, decoder.Options{Quant: quant})
	if err != nil {
		t.Fatalf("load (cpu) %s: %v", dir, err)
	}
	defer mc.Close()
	_, _, _, _, _, _, vocab := mc.Dims()
	seed := []int{1, 17 % vocab, 113 % vocab, 29 % vocab, 71 % vocab, 5 % vocab}
	cache := mc.NewCache(steps + 2)
	rf.Reset()
	st := lockstepReading{minCos: 1, steps: steps}
	tok := seed[0]
	for i := range steps {
		cl, err := mc.ForwardForTest(tok, cache)
		if err != nil {
			t.Fatalf("cpu forward: %v", err)
		}
		gl, err := rf.Forward(mc.EmbedResidentForTest(tok), i)
		if err != nil {
			t.Fatalf("cuda forward: %v", err)
		}
		if allZero(cl) || allZero(gl) {
			t.Fatalf("%s step %d: a logit row is all zeros (cpu %v, cuda %v): the reading is void", dir, i, allZero(cl), allZero(gl))
		}
		if i >= 2 { // the first positions are not a meaningful cosine (Metal's gate skips them for the same reason)
			c, _ := cosF32(cl, gl)
			if math.IsNaN(c) {
				c = 0
			}
			st.minCos = min(st.minCos, c)
		}
		if argmaxF(cl) == argmaxF(gl) {
			st.exact++
		}
		if i+1 < len(seed) {
			tok = seed[i+1]
		} else {
			tok = argmaxF(cl)
		}
	}
	return st
}

// TestNemotronResidentCUDA_tinyAgainstControl is OP2b's gate M on CUDA: nemotron-tiny resident on CUDA against the CPU at int4, 32 steps of greedy lockstep,
// graded from position 2, the bar relative to llama-tiny through the same harness in the same run: min logit cosine at least the control's minus 0.001,
// argmax agreement on at least the control's count minus 2. With mamba_conv reading its input one element off (mambaConvShiftForTest) in the CUDA build only,
// the same comparison must fail. nemotron3nano-tiny, whose MoE blocks decline by name (the decoder's admission says so before the build is asked; the build's own MoE decline is the backstop), is checked for exactly that decline.
func TestNemotronResidentCUDA_tinyAgainstControl(t *testing.T) {
	requireCUDADevice(t)
	defer nemotronFeaturesForTest()()
	const steps, quant = 32, "int4"
	ctrl := residentLockstepCUDA(t, "llama-tiny", quant, steps)
	nemo := residentLockstepCUDA(t, "nemotron-tiny", quant, steps)
	pass := func(s lockstepReading) bool { return s.minCos >= ctrl.minCos-0.001 && s.exact >= ctrl.exact-2 }
	t.Logf("%s: control llama-tiny min cosine %.6f, argmax %d/%d; nemotron-tiny min cosine %.6f, argmax %d/%d -> %s",
		quant, ctrl.minCos, ctrl.exact, ctrl.steps, nemo.minCos, nemo.exact, nemo.steps, map[bool]string{true: "pass", false: "FAIL"}[pass(nemo)])
	if !pass(nemo) {
		t.Errorf("%s: nemotron-tiny on CUDA is outside the control's band", quant)
	}
	mambaConvShiftForTest = 1
	planted := residentLockstepCUDA(t, "nemotron-tiny", quant, steps)
	mambaConvShiftForTest = 0
	t.Logf("%s: plant (mamba_conv input shifted one element, CUDA only): min cosine %.6f, argmax %d/%d -> %s", quant, planted.minCos, planted.exact,
		planted.steps, map[bool]string{true: "passes, which it must not", false: "fails, as it must"}[pass(planted)])
	if pass(planted) {
		t.Errorf("%s: the planted conv defect stayed inside the band: gate M cannot see a broken Mamba kernel", quant)
	}

	m, err := decoder.Load(filepath.Join("../../testdata/nemotron3nano-tiny"), decoder.Options{Backend: "cuda", Quant: quant})
	if err != nil {
		t.Fatalf("load nemotron3nano-tiny: %v", err)
	}
	defer m.Close()
	if m.ResidentForwardForTest() != nil {
		t.Error("nemotron3nano-tiny went resident on CUDA, whose build has no non-gated MoE")
	} else if why := m.ResidentDecline(); !strings.Contains(why, "Nemotron-H MoE FFN block has no GPU resident implementation") {
		t.Errorf("nemotron3nano-tiny declines with %q, want the decoder's Nemotron-H MoE decline by name", why)
	}
}

// greedyReplyCUDA feeds prompt to the resident from position 0 (which resets its recurrent state) and returns n greedy tokens after it.
func greedyReplyCUDA(t *testing.T, rf decoder.ResidentForward, m *decoder.Model, prompt []int, n int) []int {
	t.Helper()
	var out []int
	tok := prompt[0]
	for i := 0; i < len(prompt)+n-1; i++ {
		if i == 0 {
			rf.Reset()
		}
		l, err := rf.Forward(m.EmbedResidentForTest(tok), i)
		if err != nil {
			t.Fatalf("cuda forward: %v", err)
		}
		if i+1 < len(prompt) {
			tok = prompt[i+1]
			continue
		}
		tok = argmaxF(l)
		out = append(out, tok)
	}
	return out
}

// TestNemotronResidentCUDA_slots is OP2b's gate S on CUDA: a recurrent family gets the KV slots it asks for and the batched step declines it, and two conversations
// taking turns on one slot, its state reset at each one's position 0, each give the reply they give alone. With the reset planted to leave the Mamba-2
// state alone (mambaResetSkipForTest), the turns must differ.
func TestNemotronResidentCUDA_slots(t *testing.T) {
	requireCUDADevice(t)
	defer nemotronFeaturesForTest()()
	path := filepath.Join("../../testdata/nemotron-tiny")
	load := func() (*decoder.Model, *cudaResident) {
		m, err := decoder.Load(path, decoder.Options{Backend: "cuda", Quant: "int4", ResidentKVSlots: 4})
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { m.Close() })
		r, ok := m.ResidentForwardForTest().(*cudaResident)
		if !ok {
			t.Fatalf("nemotron-tiny not resident (%s): %s", m.DecodePath(), m.ResidentDecline())
		}
		return m, r
	}
	m, a := load()
	if got := m.ResidentKVSlotsRequestFor("cuda"); got != 4 {
		t.Errorf("Nemotron-H asks for %d resident KV slots on CUDA, want the 4 it was given", got)
	}
	if n := a.KVSlots(); n != 4 {
		t.Errorf("the resident built %d KV slots, want 4", n)
	}
	if lo, hi := a.BatchStepRange(); hi != 0 {
		t.Errorf("the batched step admits Nemotron-H (range %d..%d)", lo, hi)
	}
	pA, pB := []int{1, 40, 9, 77, 3, 51}, []int{1, 12, 88, 6, 30}
	const n = 10
	_, ra := load()
	aloneA := greedyReplyCUDA(t, ra, m, pA, n)
	_, rb := load()
	aloneB := greedyReplyCUDA(t, rb, m, pB, n)
	turns := func(r *cudaResident) (a1, b, a2 []int) {
		return greedyReplyCUDA(t, r, m, pA, n), greedyReplyCUDA(t, r, m, pB, n), greedyReplyCUDA(t, r, m, pA, n)
	}
	a1, b, a2 := turns(a)
	same := func(x, y []int) bool { return fmt.Sprint(x) == fmt.Sprint(y) }
	t.Logf("alone A %v, B %v; turns A %v, B %v, A %v", aloneA, aloneB, a1, b, a2)
	if !same(a1, aloneA) || !same(b, aloneB) || !same(a2, aloneA) {
		t.Error("a conversation taking turns on the slot does not give the reply it gives alone")
	}
	mambaResetSkipForTest = true
	_, rp := load()
	p1, pb, p2 := turns(rp)
	mambaResetSkipForTest = false
	t.Logf("plant (reset leaves the Mamba-2 state): turns A %v, B %v, A %v", p1, pb, p2)
	if same(pb, aloneB) && same(p2, aloneA) {
		t.Error("with the Mamba-2 state left between conversations the turns still match: gate S cannot see a missing reset")
	}
}

// TestNemotronResidentCUDA_int8Declines: at int8int8 Nemotron-H does not go resident on CUDA, so the CPU runs it at the int8 it was loaded with instead of
// re-quantizing its projections to int4 without notice. Two declines hold it: the decoder's (GOINFER_SSM_RESIDENT unset) and the build's own, reached when
// that variable admits int8 (the build is the backstop, and the arm that names it). int4 builds. With the build's decline planted off, the int8int8 build
// must go through, which this test must see.
func TestNemotronResidentCUDA_int8Declines(t *testing.T) {
	requireCUDADevice(t)
	defer nemotronFeaturesForTest()()
	path := filepath.Join("../../testdata/nemotron-tiny")
	load := func(quant string) (resident bool, why string) {
		m, err := decoder.Load(path, decoder.Options{Backend: "cuda", Quant: quant})
		if err != nil {
			t.Fatalf("load at %s: %v", quant, err)
		}
		defer m.Close()
		return m.ResidentForwardForTest() != nil, m.ResidentDecline()
	}
	if got, why := load("int8int8"); got || !strings.Contains(why, "int4") {
		t.Errorf("int8int8 with the decoder's default: resident = %v, decline %q, want the decoder's int4 decline", got, why)
	}
	if got, why := load("int4"); !got {
		t.Errorf("int4: not resident (%s)", why)
	}
	t.Setenv("GOINFER_SSM_RESIDENT", "1")
	if got, why := load("int8int8"); got || !strings.Contains(why, "int4 only") {
		t.Errorf("int8int8 with int8 admitted by the decoder: resident = %v, decline %q, want the build's int4-only decline", got, why)
	}
	mambaInt8DeclineOffForTest = true
	got, _ := load("int8int8")
	mambaInt8DeclineOffForTest = false
	if !got {
		t.Error("with the build's int8 decline planted off, int8int8 still does not go resident: this test cannot see a missing decline")
	}
}

// TestNemotronResidentCUDA_blockKinds: each block of nemotron-tiny is built as the one operation the family's own block kind says (Mamba-2 mixer with no
// feed-forward, attention with none, feed-forward only), read from decoder.Model.NemotronBlockKind and not from ResidentLayerOps. A Mamba block owns its two
// state buffers and no KV; a feed-forward-only block owns u and d and no norm after the pre-norm.
func TestNemotronResidentCUDA_blockKinds(t *testing.T) {
	requireCUDADevice(t)
	defer nemotronFeaturesForTest()()
	m, err := decoder.Load(filepath.Join("../../testdata/nemotron-tiny"), decoder.Options{Backend: "cuda", Quant: "int4"})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	r, ok := m.ResidentForwardForTest().(*cudaResident)
	if !ok {
		t.Fatalf("not resident (%s): %s", m.DecodePath(), m.ResidentDecline())
	}
	count := map[decoder.ResidentMixer]int{}
	for l := range r.layers {
		Ly := &r.layers[l]
		var wantMixer decoder.ResidentMixer
		var wantFFN bool
		switch m.BackendView().Layer(l).NemotronBlockKind() {
		case 0:
			wantMixer, wantFFN = decoder.MixerMamba, false
		case 1:
			wantMixer, wantFFN = decoder.MixerAttention, false
		case 2:
			wantMixer, wantFFN = decoder.MixerNone, true
		default:
			t.Fatalf("layer %d: block kind %d is not built in this test", l, m.BackendView().Layer(l).NemotronBlockKind())
		}
		if Ly.mixer != wantMixer || Ly.ffn != wantFFN {
			t.Errorf("layer %d: built as (%v, ffn %v), the family says (%v, ffn %v)", l, Ly.mixer, Ly.ffn, wantMixer, wantFFN)
		}
		count[Ly.mixer]++
		hasState := Ly.mbWin.Len() > 0 && Ly.mbSSM.Len() > 0
		if hasState != (wantMixer == decoder.MixerMamba) {
			t.Errorf("layer %d: Mamba state buffers present = %v for a %v block", l, hasState, wantMixer)
		}
		if Ly.noKV() != (wantMixer != decoder.MixerAttention) || (Ly.kvDim == 0) != (wantMixer != decoder.MixerAttention) {
			t.Errorf("layer %d: noKV %v, kvDim %d for a %v block", l, Ly.noKV(), Ly.kvDim, wantMixer)
		}
		if wantMixer == decoder.MixerNone && (Ly.u.N == 0 || Ly.d.N == 0 || Ly.ffnI != Ly.u.N) {
			t.Errorf("layer %d: feed-forward-only block has u %d, d %d, ffnI %d", l, Ly.u.N, Ly.d.N, Ly.ffnI)
		}
	}
	t.Logf("nemotron-tiny blocks by operation: %v", count)
	if count[decoder.MixerMamba] == 0 || count[decoder.MixerAttention] == 0 || count[decoder.MixerNone] == 0 {
		t.Errorf("VOID: nemotron-tiny no longer has all three block kinds (%v)", count)
	}
}

// MEM13-copies-CUDA (docs/measurements/mem13-copies-cuda-2026-11/README.md): a Mamba-2 layer's in_proj and out_proj are planned while the build walks the
// layers and streamed to the device at upload, like every other dense projection (pack_stream.go), so the host holds no packed copy of them.
//
//	go test -count=1 -tags 'cuda goinfer_testhooks' -run '^TestMambaHostCopy_' -v ./backend/cuda/

// mambaLayersOf loads the nemotron-tiny fixture on CUDA and returns, for each Mamba-2 layer, what the build's walk makes of it.
func mambaLayersOf(t *testing.T) (m *decoder.Model, layers []int, p *mambaParams, hidden int) {
	t.Helper()
	var err error
	m, err = decoder.Load(filepath.Join("../../testdata", "nemotron-tiny"), decoder.Options{Backend: "cuda", Quant: "int4"})
	if err != nil {
		t.Fatalf("load nemotron-tiny: %v", err)
	}
	t.Cleanup(func() { m.Close() })
	if p, err = buildMambaParams(m); err != nil || p == nil {
		t.Fatalf("nemotron-tiny has no Mamba-2 geometry: %v", err)
	}
	hidden, _, _, _, _, _, _ = m.Dims()
	for l, ly := range m.Program().Layers {
		if mix, _, ok := cudaMixerOf(ly); ok && mix == decoder.MixerMamba {
			layers = append(layers, l)
		}
	}
	if len(layers) == 0 {
		t.Fatal("nemotron-tiny has no Mamba-2 layer to read")
	}
	return m, layers, p, hidden
}

// packMambaLayer plans its two projections and holds no packed words; the buffers it names are the sizes packWeight would make.
func TestMambaHostCopy_planningHoldsNoPackedWords(t *testing.T) {
	m, layers, p, hidden := mambaLayersOf(t)
	for _, l := range layers {
		hm, err := packMambaLayer(m, l, hidden, p)
		if err != nil {
			t.Fatalf("layer %d: %v", l, err)
		}
		for name, h := range map[string]hostW{"in_proj": hm.in, "out_proj": hm.out} {
			if n := len(h.wpk) + len(h.ws) + len(h.ws16); n != 0 {
				t.Errorf("layer %d %s holds %d packed words before upload, want 0 (a planned weight is packed at upload)", l, name, n)
			}
			if h.src == nil {
				t.Errorf("layer %d %s is not a planned weight: it names no source for the upload to stream", l, name)
				continue
			}
			eager, err := packWeight(h.src)
			if err != nil {
				t.Fatalf("layer %d %s: packWeight: %v", l, name, err)
			}
			if h.kind != eager.kind || h.nWpk != len(eager.wpk) || h.nWs != len(eager.ws) || h.nWs16 != len(eager.ws16) {
				t.Errorf("layer %d %s: the plan names kind %s buffers %d/%d/%d, the packed weight is kind %s buffers %d/%d/%d", l, name,
					h.kind, h.nWpk, h.nWs, h.nWs16, eager.kind, len(eager.wpk), len(eager.ws), len(eager.ws16))
			}
		}
	}
}

// The device bytes a Mamba layer's projections get are the packed upload's, at one staging block and at several.
func TestMambaHostCopy_deviceBytesIdenticalToPackWeight(t *testing.T) {
	r := streamRig(t)
	m, layers, p, hidden := mambaLayersOf(t)
	planned := 0
	for _, l := range layers {
		hm, err := packMambaLayer(m, l, hidden, p)
		if err != nil {
			t.Fatalf("layer %d: %v", l, err)
		}
		for name, h := range map[string]hostW{"in_proj": hm.in, "out_proj": hm.out} {
			if h.src == nil {
				t.Fatalf("layer %d %s is packed eagerly, not planned: there is no streamed upload to compare with the packed one", l, name)
			}
			planned++
			eager, err := packWeight(h.src)
			if err != nil {
				t.Fatalf("layer %d %s: packWeight: %v", l, name, err)
			}
			want := devBytes(t, r.upW(eager), h)
			if len(want) == 0 {
				t.Fatalf("layer %d %s: the packed upload read back no device buffers", l, name)
			}
			for _, words := range []int{1 << 20, 64, 1} {
				withStage(t, words)
				r.pk = nil
				got := devBytes(t, r.upW(h), h)
				if len(got) != len(want) {
					t.Fatalf("layer %d %s, staging %d words: the streamed upload read back %d device buffers, the packed one %d", l, name, words, len(got), len(want))
				}
				for k, b := range want {
					if string(got[k]) != string(b) {
						t.Errorf("layer %d %s, staging %d words: device buffer %s differs from the packed upload's", l, name, words, k)
					}
				}
			}
		}
	}
	if planned == 0 {
		t.Fatal("no planned weight was compared")
	}
	if r.setupErr != nil {
		t.Fatalf("upload error: %v", r.setupErr)
	}
}

func TestInkling2_cudaResidentParity(t *testing.T) {
	if dev, err := CreateSystemDefaultDevice(); err != nil {
		t.Skipf("no cuda device: %v", err)
	} else {
		dev.ReleaseObjects()
	}
	const gguf = "../../decoder/testdata/inkling2-loop-tiny/inkling2-loop-tiny.gguf"
	f, err := os.Open("../../decoder/testdata/inkling2-loop-tiny/golden.json.gz")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	gz, err := gzip.NewReader(f)
	if err != nil {
		t.Fatal(err)
	}
	var golden struct {
		InputIDs []int       `json:"input_ids"`
		Logits   [][]float32 `json:"logits"`
	}
	if err := json.NewDecoder(gz).Decode(&golden); err != nil {
		t.Fatal(err)
	}

	cos := func(a, b []float32) float64 {
		var ab, aa, bb float64
		for i := range a {
			ab += float64(a[i]) * float64(b[i])
			aa += float64(a[i]) * float64(a[i])
			bb += float64(b[i]) * float64(b[i])
		}
		return ab / math.Sqrt(aa*bb)
	}
	embedRow := func(m *decoder.Model, id int) []float32 {
		h := make([]float32, m.Weights().Arch.HiddenDim)
		m.Weights().Embed.Row(id, h)
		return h
	}
	runSeq := func(t *testing.T, m *decoder.Model, ids []int) [][]float32 {
		t.Helper()
		rf := m.ResidentForwardForTest()
		if rf == nil {
			t.Fatalf("expected CUDA resident forward, got nil (path=%s)", m.DecodePath())
		}
		out := make([][]float32, len(ids))
		for i, id := range ids {
			lg, err := rf.Forward(embedRow(m, id), i)
			if err != nil {
				t.Fatalf("Forward pos %d: %v", i, err)
			}
			out[i] = slices.Clone(lg)
		}
		return out
	}

	var int4Resident [][]float32
	for _, tc := range []struct {
		name  string
		quant string
		cache bool
	}{
		{"int8int8", "int8int8", false},
		{"int4", "int4", false},
		{"int4_cache2", "int4", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			opts := decoder.Options{Backend: "cuda", Quant: tc.quant}
			if tc.cache {
				opts.MoECacheExperts = true
				opts.MoECacheSlots = 2
			}
			m, err := decoder.Load(gguf, opts)
			if err != nil {
				t.Fatalf("Load: %v", err)
			}
			defer m.Close()
			if !strings.Contains(m.DecodePath(), "cuda-resident") {
				t.Fatalf("expected cuda-resident, got %s", m.DecodePath())
			}

			// CPU reference at same quant.
			mCPU, err := decoder.Load(gguf, decoder.Options{Backend: "cpu", Quant: tc.quant})
			if err != nil {
				t.Fatalf("Load CPU: %v", err)
			}
			defer mCPU.Close()
			cCPU := mCPU.NewCache(len(golden.InputIDs) + 4)
			cpuLogits := make([][]float32, len(golden.InputIDs))
			for i, id := range golden.InputIDs {
				lg, _, err := mCPU.ForwardCapture(id, cCPU, nil)
				if err != nil {
					t.Fatalf("CPU pos %d: %v", i, err)
				}
				cpuLogits[i] = slices.Clone(lg)
			}

			got := runSeq(t, m, golden.InputIDs)
			// The bar grades the GPU against the CPU at the same quant, not against the f32 golden: on this random-init fixture,
			// top-2-of-8 routing has near-ties that quantization flips, so f32 measures the ties, not the kernel (the diagnosis
			// under row PT5d, PR #1788). The f32 cosines are logged only.
			var sumPair float64
			for i := range golden.InputIDs {
				cPair := cos(got[i], cpuLogits[i])
				sumPair += cPair
				t.Logf("pos %d: cos(gpu,cpu)=%.6f cos(gpu,f32)=%.6f cos(cpu,f32)=%.6f", i, cPair, cos(got[i], golden.Logits[i]), cos(cpuLogits[i], golden.Logits[i]))
				if i == 0 && tc.quant == "int8int8" && cPair < 0.99 {
					t.Errorf("pos 0 cos(gpu,cpu) = %.6f < 0.99", cPair)
				}
			}
			// 0.999, not 0.5: the same-quant CPU agrees at 1.000000, and a mean of 0.5 passed with one layer's attention output zeroed.
			if meanPair := sumPair / float64(len(golden.InputIDs)); meanPair < 0.999 {
				t.Errorf("mean cos(gpu,cpu)=%.6f < 0.999", meanPair)
			}

			// Reset + determinism check.
			m.ResidentForwardForTest().Reset()
			got2 := runSeq(t, m, golden.InputIDs)
			for i := range got {
				if !slices.Equal(got[i], got2[i]) {
					t.Fatalf("pos %d: reset+rerun not bit-identical", i)
				}
			}

			if tc.name == "int4" {
				int4Resident = got
			}
			if tc.cache {
				r := m.ResidentForwardForTest().(*cudaResident)
				if !r.cacheExperts || r.cacheSlots != 2 {
					t.Fatalf("expected C' cache with 2 slots, got cacheExperts=%v cacheSlots=%d", r.cacheExperts, r.cacheSlots)
				}
				cached := 0
				for i := range r.layers {
					if r.layers[i].expCache != nil {
						cached++
					}
				}
				if want := m.Weights().Arch.Inkling2.PhysLayers; cached != want {
					t.Fatalf("expected %d physical-layer expert caches, got %d", want, cached)
				}
				if len(int4Resident) > 0 {
					for i := range got {
						if !slices.Equal(got[i], int4Resident[i]) {
							t.Fatalf("pos %d: C' cache (2 slots) not bit-identical to resident int4", i)
						}
					}
				}
			}
		})
	}
}

// TestInkling2_cudaNativeExperts drives Options.NativeExperts on CUDA through the tiny Inkling 2 rewritten with native gate‖up
// experts (testassets.WriteNativeTinyInkling2GGUF; its down stays F32 and loads at the quant): every physical layer's gate‖up
// stack is native on the device and the resident's logits track the CPU's NativeExperts load at the same quant at every position
// (cosine ≥ 0.99), at int8int8 and int4. Under int4, the C' expert cache, filling its slots from the GGUF mapping, is
// bit-identical to the fully resident stack, and a Generate prompt's first token is the argmax of the resident's per-token
// forward over the same prompt.
func TestInkling2_cudaNativeExperts(t *testing.T) {
	if dev, err := CreateSystemDefaultDevice(); err != nil {
		t.Skipf("no cuda device: %v", err)
	} else {
		dev.ReleaseObjects()
	}
	gguf := filepath.Join(t.TempDir(), "testdata/inkling2-native-tiny.gguf") // a written fixture, in the small heavy group
	if err := os.MkdirAll(filepath.Dir(gguf), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := testassets.WriteNativeTinyInkling2GGUF("../../decoder/testdata/inkling2-loop-tiny/inkling2-loop-tiny.gguf", gguf); err != nil {
		t.Fatal(err)
	}
	ids := []int{3, 17, 42, 5, 88, 23, 23, 61, 7, 70, 11, 54} // the fixture golden's prompt; the vocabulary is 90
	cos := func(a, b []float32) float64 {
		var ab, aa, bb float64
		for i := range a {
			ab += float64(a[i]) * float64(b[i])
			aa += float64(a[i]) * float64(a[i])
			bb += float64(b[i]) * float64(b[i])
		}
		return ab / math.Sqrt(aa*bb)
	}
	run := func(t *testing.T, m *decoder.Model) [][]float32 {
		t.Helper()
		rf := m.ResidentForwardForTest()
		if rf == nil {
			t.Fatalf("expected the CUDA resident, got path %s", m.DecodePath())
		}
		rf.Reset()
		out := make([][]float32, len(ids))
		for i, id := range ids {
			h := make([]float32, m.Weights().Arch.HiddenDim)
			m.Weights().Embed.Row(id, h)
			lg, err := rf.Forward(h, i)
			if err != nil {
				t.Fatalf("Forward pos %d: %v", i, err)
			}
			out[i] = slices.Clone(lg)
		}
		return out
	}
	// int8int8, not int8: the resident's int8 GEMVs quantize their activations, which the CPU does only under int8int8. The expert
	// cache takes int4 stacks, so the int8 arm runs fully resident only.
	for _, quant := range []string{"int8int8", "int4"} {
		t.Run(quant, func(t *testing.T) {
			cpu, err := decoder.Load(gguf, decoder.Options{Backend: "cpu", Quant: quant, NativeExperts: true})
			if err != nil {
				t.Fatal(err)
			}
			defer cpu.Close()
			c := cpu.NewCache(len(ids) + 4)
			want := make([][]float32, len(ids))
			for i, id := range ids {
				lg, _, err := cpu.ForwardCapture(id, c, nil)
				if err != nil {
					t.Fatal(err)
				}
				want[i] = slices.Clone(lg)
			}
			var resident [][]float32
			for _, cache := range []bool{false, true} {
				if cache && quant != "int4" {
					continue
				}
				opts := decoder.Options{Backend: "cuda", Quant: quant, NativeExperts: true}
				if cache {
					opts.MoECacheExperts, opts.MoECacheSlots = true, 2
				}
				m, err := decoder.Load(gguf, opts)
				if err != nil {
					t.Fatalf("Load (cache %v): %v", cache, err)
				}
				r, ok := m.ResidentForwardForTest().(*cudaResident)
				if !ok {
					m.Close()
					t.Fatalf("expected the CUDA resident, got path %s", m.DecodePath())
				}
				native := 0
				for i := range r.layers {
					if L := &r.layers[i]; L.isMoE {
						if !L.expGU.native || L.expDown.native {
							t.Errorf("layer %d: gate-up native %v, down native %v; want a native gate-up and a %s down", i, L.expGU.native, L.expDown.native, quant)
						}
						if cache && (L.expCache == nil || L.expGU.giw == nil) {
							t.Errorf("layer %d: no expert cache filled from the mapping", i)
						}
						native++
					}
				}
				if wantN := m.Weights().Arch.Inkling2.PhysLayers; native != wantN {
					t.Errorf("%d layers hold a native stack, want %d", native, wantN)
				}
				got := run(t, m)
				for i := range ids {
					c := cos(got[i], want[i])
					t.Logf("cache %v pos %d: cos(gpu, cpu) = %.6f", cache, i, c)
					if c < 0.99 {
						t.Errorf("cache %v pos %d: cos(gpu, cpu) = %.6f < 0.99", cache, i, c)
					}
				}
				if !cache {
					resident = got
				} else {
					for i := range got {
						if !slices.Equal(got[i], resident[i]) {
							t.Fatalf("pos %d: the C' cache (2 slots) is not bit-identical to the fully resident native stack", i)
						}
					}
				}
				ch, g := m.Generate(context.Background(), ids, 1, decoder.SamplingParams{})
				var first []int
				for tok := range ch {
					first = append(first, tok)
				}
				if err := g.Err(); err != nil {
					t.Fatalf("Generate: %v", err)
				}
				last := got[len(ids)-1]
				if len(first) != 1 || first[0] != slices.Index(last, slices.Max(last)) {
					t.Errorf("cache %v: Generate's first token %v, want the per-token forward's argmax %d", cache, first, slices.Index(last, slices.Max(last)))
				}
				m.Close()
			}
		})
	}
}

// TestMoECPUMisses_inkling2MatchesTheCard loads the tiny Inkling 2 whose experts are all native blocks with fewer slots (2) than
// experts (8) and the CPU-miss option on. With the CPU taking the visits of two misses (the default), then every miss, the CPU
// computes exactly those experts; each output compared agrees with the card's kernel on the same input and slot; the logits stay within
// twice the drift of the card with its input nudged; and the greedy token is the same. A load whose down experts are int4 cannot use the option and says so.
func TestMoECPUMisses_inkling2MatchesTheCard(t *testing.T) {
	requireCUDADevice(t)
	const src = "../../decoder/testdata/inkling2-loop-tiny/inkling2-loop-tiny.gguf"
	load := func(write func(src, dst string) error) (*decoder.Model, *cudaResident, string) {
		t.Helper()
		gguf := filepath.Join(t.TempDir(), "testdata/inkling2-native-tiny.gguf") // a written fixture, in the small heavy group
		if err := os.MkdirAll(filepath.Dir(gguf), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := write(src, gguf); err != nil {
			t.Fatal(err)
		}
		var log bytes.Buffer
		logs.Set(slog.New(slog.NewTextHandler(&log, nil)))
		defer logs.Set(nil)
		m, err := decoder.Load(gguf, decoder.Options{Backend: "cuda", Quant: "int4", NativeExperts: true,
			MoECacheExperts: true, MoECacheSlots: 2, MoECPUMisses: true})
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { m.Close() })
		r, ok := m.ResidentForwardForTest().(*cudaResident)
		if !ok {
			t.Fatalf("not CUDA-resident: %s", m.ResidentDecline())
		}
		return m, r, log.String()
	}
	_, r, log := load(testassets.WriteNativeTinyInkling2GGUF)
	if r.cpu.on || !strings.Contains(log, "--moe-cpu-misses is not used") {
		t.Errorf("int4 down experts: CPU path on %v, log %q; want it off and the load saying so", r.cpu.on, log)
	}

	m, r, log := load(testassets.WriteAllNativeTinyInkling2GGUF)
	if !r.cpu.on || !strings.Contains(log, "the CPU computes a layer's experts") {
		t.Fatalf("Options.MoECPUMisses: CPU path on %v, log %q; want it on and named", r.cpu.on, log)
	}
	ids := []int{3, 17, 42, 5, 88, 23, 23, 61, 7, 70, 11, 54, 2, 33, 80, 19}
	nudge := false // the null arm: every input element one unit in the last place up
	// checkRows compares the last visit's CPU rows with what the card's kernel makes of the same input from the slots the copies filled.
	checkRows := func(pos int) (rows int) {
		ik := r.ink
		if err := r.do(func() error {
			if err := r.stream.Sync(); err != nil {
				return err
			}
			if err := r.dmaQ.Sync(); err != nil {
				return err
			}
			L := &r.layers[len(r.layers)-1]
			for j := range r.topK {
				if !r.cpu.mask[j] {
					continue
				}
				rows++
				cpu := slices.Clone(unsafe.Slice((*float32)(unsafe.Pointer(&r.cpu.nat.rows.Bytes()[4*j*r.hidden])), r.hidden))
				if err := r.runNativeBatch(&L.expGU, &L.expDown, r.cpu.nat.slots.Buffer(), 1, uint32(j)); err != nil {
					return err
				}
				if err := r.stream.Sync(); err != nil {
					return err
				}
				card := make([]float32, r.hidden)
				if err := gpu.Download(ik.moeDown.At(4*j*r.hidden), card); err != nil {
					return err
				}
				if d := relL2(cpu, card); d > 5e-6 {
					t.Errorf("position %d rank %d: the CPU's expert output is relative L2 %.3g from the card's on the same input, over 5e-6", pos, j, d)
				}
			}
			return nil
		}); err != nil {
			t.Fatal(err)
		}
		return rows
	}
	rows := 0
	run := func(min int) (out [][]float32, want uint64) { // min 0: the card alone
		if !r.SetCPUMissesForTest(min > 0) {
			t.Fatal("SetCPUMissesForTest refused this load")
		}
		r.cpu.minMisses, r.cpu.experts = max(min, 1), 0
		caches := map[int]*moecache.SlotCache{}
		for i := range r.layers {
			if r.layers[i].expCache != nil {
				caches[i] = moecache.NewSlotCache(r.nE, r.cacheSlots)
				r.layers[i].expCache = moecache.NewSlotCache(r.nE, r.cacheSlots)
			}
		}
		r.SetRouteRecordForTest(func(layer int, routed []uint32) { // the count an independent copy of the cache predicts
			var misses uint64
			missing := 0
			for _, e := range routed {
				if !caches[layer].Resident(e) {
					missing++
				}
			}
			for _, e := range routed { // an earlier rank can evict a later one's expert, so a visit can copy more than it was missing
				if _, hit := caches[layer].Admit(e); !hit {
					misses++
				}
			}
			if min > 0 && missing >= min {
				want += misses
			}
		})
		defer r.SetRouteRecordForTest(nil)
		r.Reset()
		for i, id := range ids {
			in := slices.Clone(m.EmbedResidentForTest(id))
			for k := range in {
				if nudge {
					in[k] = math.Nextafter32(in[k], float32(math.Inf(1)))
				}
			}
			l, err := r.Forward(in, i)
			if err != nil {
				t.Fatalf("min %d position %d: %v", min, i, err)
			}
			if min > 0 {
				rows += checkRows(i)
			}
			out = append(out, slices.Clone(l))
		}
		return out, want
	}
	card, _ := run(0)
	if r.cpu.experts != 0 {
		t.Fatalf("the CPU computed %d experts with the path off", r.cpu.experts)
	}
	worst := func(got [][]float32) (w float64) {
		for i := range card {
			w = max(w, relL2(got[i], card[i]))
		}
		return w
	}
	nudge = true
	moved, _ := run(0)
	nudge = false
	null := worst(moved) // this model's int8 steps turn one unit in the last place into this much
	for _, min := range []int{nativeMissMin, 1} {
		rows = 0
		got, want := run(min)
		if r.cpu.experts != want || want == 0 || rows == 0 {
			t.Errorf("min %d: the CPU computed %d experts, want %d (more than 0); %d rows compared", min, r.cpu.experts, want, rows)
		}
		w := worst(got)
		if w > 2*null {
			t.Errorf("min %d: logits differ by relative L2 %.3g, over twice the %.3g of the card with its input nudged", min, w, null)
		}
		for i := range card {
			if a, b := hostArgmax(card[i]), hostArgmax(got[i]); a != b {
				t.Errorf("min %d position %d: greedy token %d on the card, %d with the CPU path", min, i, a, b)
			}
		}
		t.Logf("min %d: %d experts computed on the CPU over %d positions, %d rows compared; worst logits %.3g (nudged card %.3g)", min, r.cpu.experts, len(ids), rows, w, null)
	}
}

// TestInkling2_cudaGIWSidecar checks that the tiny Inkling 2 fixture loaded on CUDA from its sidecar .giw (the CUDA
// target, as serve builds it) decodes bit-identically to the direct .gguf load, resident and through the C' expert cache.
// Under --moe-experts-unpinned the sidecar load fills the cache's slots from the .giw mapping itself, with no packed-experts file
// (every stack is a giwStack, none a pageableStack), on the overlapped and the batched fill alike, and is still bit-identical.
func TestInkling2_cudaGIWSidecar(t *testing.T) {
	if dev, err := CreateSystemDefaultDevice(); err != nil {
		t.Skipf("no cuda device: %v", err)
	} else {
		dev.ReleaseObjects()
	}
	const gguf = "../../decoder/testdata/inkling2-loop-tiny/inkling2-loop-tiny.gguf"
	ids := []int{3, 17, 42, 5, 88, 23, 7, 61}
	var check func(t *testing.T, r *cudaResident) // checks a load's resident before it decodes, when set
	run := func(t *testing.T, path string, opts decoder.Options) [][]float32 {
		t.Helper()
		m, err := decoder.Load(path, opts)
		if err != nil {
			t.Fatalf("Load(%s): %v", filepath.Base(path), err)
		}
		defer m.Close()
		if check != nil {
			check(t, m.ResidentForwardForTest().(*cudaResident))
		}
		if !strings.Contains(m.DecodePath(), "cuda-resident") {
			t.Fatalf("Load(%s): expected cuda-resident, got %s", filepath.Base(path), m.DecodePath())
		}
		if opts.MoECacheExperts {
			if r := m.ResidentForwardForTest().(*cudaResident); !r.cacheExperts || r.cacheSlots != opts.MoECacheSlots {
				t.Fatalf("Load(%s): expected a C' cache of %d slots, got cacheExperts=%v slots=%d", filepath.Base(path), opts.MoECacheSlots, r.cacheExperts, r.cacheSlots)
			}
		}
		rf := m.ResidentForwardForTest()
		out := make([][]float32, len(ids))
		for i, id := range ids {
			h := make([]float32, m.Weights().Arch.HiddenDim)
			m.Weights().Embed.Row(id, h)
			lg, err := rf.Forward(h, i)
			if err != nil {
				t.Fatalf("Load(%s): Forward pos %d: %v", filepath.Base(path), i, err)
			}
			out[i] = slices.Clone(lg)
		}
		return out
	}
	for _, quant := range []string{"int8", "int4"} {
		giwPath := filepath.Join(t.TempDir(), "inkling2-cuda-"+quant+".giw") // a temp bundle of the tiny fixture
		if err := decoder.TranscodeGIW(t.Context(), gguf, giwPath, quant, false, decoder.GIWTargetForBackend("cuda")); err != nil {
			t.Fatalf("TranscodeGIW(%s): %v", quant, err)
		}
		for _, cache := range []bool{false, true} {
			if quant == "int8" && cache {
				continue // the C' cache does not take int8 Inkling 2 experts from either load
			}
			t.Run(fmt.Sprintf("%s_cache%v", quant, cache), func(t *testing.T) {
				opts := decoder.Options{Backend: "cuda", Quant: quant, DirectLoad: true}
				if cache {
					opts.MoECacheExperts, opts.MoECacheSlots = true, 2
				}
				want := run(t, gguf, opts)
				opts.Quant = ""
				got := run(t, giwPath, opts)
				for i := range want {
					for v := range want[i] {
						if math.Float32bits(got[i][v]) != math.Float32bits(want[i][v]) {
							t.Fatalf("pos %d vocab %d: .giw %g, direct %g", i, v, got[i][v], want[i][v])
						}
					}
				}
				if quant != "int4" || !cache {
					return
				}
				opts.MoEExpertsUnpinned = true
				for _, overlap := range []bool{true, false} {
					check = func(t *testing.T, r *cudaResident) {
						if r.pageableStacks != 0 || r.giwStacks == 0 {
							t.Fatalf("unpinned .giw load: %d stacks from a packed-experts file, %d from the mapping; want 0 and every stack", r.pageableStacks, r.giwStacks)
						}
						if !r.SetOverlapForTest(overlap) && overlap {
							t.Fatal("the load has no overlapped fill to test")
						}
					}
					got := run(t, giwPath, opts)
					check = nil
					for i := range want {
						for v := range want[i] {
							if math.Float32bits(got[i][v]) != math.Float32bits(want[i][v]) {
								t.Fatalf("unpinned from the mapping, overlap %v: pos %d vocab %d: %g, pinned direct %g", overlap, i, v, got[i][v], want[i][v])
							}
						}
					}
				}
			})
		}
	}
}

// TestInkling2_cudaKVF16 checks f16 KV on the tiny Inkling 2 fixture: `--kv-precision f16` is delivered (the resident holds f16 KV and its
// device KV is half the f32 load's, give or take a few bytes of block table), the logits differ from the f32 KV load's, and with the
// default on as serve ships it, no `--kv` loads f16 and gives the explicit f16 load's logits bit for bit (the family's auto is f16 by
// decision; docs/kv-precision-matrix.md). Its cosine bar grades the GPU's f16 KV against the CPU's f16 cache at the same quant, not
// against an f32 cache: the random-init fixture's top-2-of-8 routing has near-ties that f16 rounding flips, so an f32 reference measures
// the ties, not the kernel. The bar is resident parity's, a mean of 0.999 over positions, with the old 0.9 kept as a per-position floor.
// It does not grade f16 KV fidelity; that is the real-checkpoint gate's
// (goinfer-notes measurements/inkling2-small-card-2026-12/is2b-kv16-registration.md).
func TestInkling2_cudaKVF16(t *testing.T) {
	if dev, err := CreateSystemDefaultDevice(); err != nil {
		t.Skipf("no cuda device: %v", err)
	} else {
		dev.ReleaseObjects()
	}
	kvF16Auto.Store(true)
	t.Cleanup(func() { kvF16Auto.Store(false) })
	const gguf = "../../decoder/testdata/inkling2-loop-tiny/inkling2-loop-tiny.gguf"
	ids := []int{3, 17, 42, 5, 88, 23, 7, 61, 9, 72, 33, 2}
	run := func(t *testing.T, kv string, cache bool) (logits [][]float32, f16 bool, kvBytes int64, prec string) {
		t.Helper()
		opts := decoder.Options{Backend: "cuda", Quant: "int4", KVPrecision: kv, ResidentContext: 256}
		if cache {
			opts.MoECacheExperts, opts.MoECacheSlots = true, 2
		}
		m, err := decoder.Load(gguf, opts)
		if err != nil {
			t.Fatalf("Load(kv %q): %v", kv, err)
		}
		defer m.Close()
		r, ok := m.ResidentForwardForTest().(*cudaResident)
		if !ok {
			t.Fatalf("Load(kv %q): expected the CUDA resident, got %s", kv, m.DecodePath())
		}
		if l, ok := r.dev.Leaser().(*deviceLedger); ok {
			kvBytes = l.Usage().ByLine["kv"]
		}
		for i, id := range ids {
			h := make([]float32, m.Weights().Arch.HiddenDim)
			m.Weights().Embed.Row(id, h)
			lg, err := r.Forward(h, i)
			if err != nil {
				t.Fatalf("kv %q: Forward pos %d: %v", kv, i, err)
			}
			logits = append(logits, slices.Clone(lg))
		}
		return logits, r.kvF16, kvBytes, m.ResidentKVPrecision()
	}
	mCPU, err := decoder.Load(gguf, decoder.Options{Backend: "cpu", Quant: "int4", KVQuant: "f16"})
	if err != nil {
		t.Fatalf("Load CPU with KVQuant f16: %v", err)
	}
	defer mCPU.Close()
	if p := mCPU.CPUKVPrecision(); p != "f16" {
		t.Fatalf("CPU reference KV precision = %q, want f16", p)
	}
	cCPU := mCPU.NewCache(len(ids))
	cpu := make([][]float32, len(ids))
	for i, id := range ids {
		lg, _, err := mCPU.ForwardCapture(id, cCPU, nil)
		if err != nil {
			t.Fatalf("CPU pos %d: %v", i, err)
		}
		cpu[i] = slices.Clone(lg)
	}
	for _, cache := range []bool{false, true} {
		t.Run(fmt.Sprintf("cache%v", cache), func(t *testing.T) {
			ref, refF16, refBytes, refPrec := run(t, "f32", cache)
			got, f16, f16Bytes, prec := run(t, "f16", cache)
			auto, autoF16, _, autoPrec := run(t, "", cache)
			if refF16 || !f16 || !autoF16 || refPrec != "f32" || prec != "f16" || autoPrec != "f16" {
				t.Fatalf("KV precision: f32 load f16=%v (%s), f16 load f16=%v (%s), auto f16=%v (%s); want false, true, true", refF16, refPrec, f16, prec, autoF16, autoPrec)
			}
			for i := range got {
				if !slices.Equal(auto[i], got[i]) {
					t.Fatalf("pos %d: the default load's logits differ from the explicit f16 load's", i)
				}
			}
			if d := f16Bytes*2 - refBytes; refBytes == 0 || d < -64 || d > 64 {
				t.Errorf("device KV: f16 %d bytes, f32 %d bytes; want half", f16Bytes, refBytes)
			}
			differ, sum := 0, 0.0
			for i := range ref {
				if !slices.Equal(ref[i], got[i]) {
					differ++
				}
				c, _ := cosMaxAbs(got[i], cpu[i])
				f32c, _ := cosMaxAbs(got[i], ref[i])
				sum += c
				t.Logf("pos %d: cos(gpu f16, cpu f16) = %.6f, cos(gpu f16, gpu f32) = %.6f", i, c, f32c)
				if c < 0.9 {
					t.Errorf("pos %d: cos(gpu f16 KV, cpu f16 KV) = %.6f < 0.9", i, c)
				}
			}
			if mean := sum / float64(len(ref)); mean < 0.999 {
				t.Errorf("mean cos(gpu f16 KV, cpu f16 KV) = %.6f < 0.999", mean)
			}
			if differ == 0 {
				t.Error("f16 KV logits equal f32's at every position: the f16 path did not run")
			}
		})
	}
}

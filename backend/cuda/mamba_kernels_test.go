//go:build cuda && goinfer_testhooks

package cuda

import (
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"slices"
	"testing"

	gc "github.com/eitamring/gocudrv/cuda"
	"github.com/townsendmerino/goinfer/decoder"
)

// OP2b on CUDA, gate K: the Mamba-2 kernels against the CPU's own computation
// (decoder/mamba2.go:mamba2Step) on the tiny fixtures' real per-token inputs. The gated norm at other group counts and the squared-ReLU quantize are
// tested in cuda/kernels/mamba_kernels_test.go. Every reading asserts both outputs are non-zero before it takes a cosine (mambaCosNonZero), because
// CUDA's cosF32 scores 1 for an all-zero side.

var adMamba = adMod{"mamba", mambaPTX}

// mambaFixture is one tiny SSM fixture's first Mamba-2 layer, its geometry, and its real per-token mixer inputs and outputs, captured from the CPU's own
// mamba2Step (decoder.SetMambaCapHook) over a prompt long enough to cross the conv window many times.
type mambaFixture struct {
	name                                  string
	nHeads, headDim, dState, nGroups, K   int
	normGroups                            int
	eps                                   float32
	convW, convB, headP, normW            []float32
	proj, gated                           [][]float32 // per step: the in_proj output [z | xBC | dt], and the gated-norm output
	dInner, gSize, convDim, repeat, steps int
}

const mambaGateSteps = 72 // at least 64 steps past the conv window (K-1 <= 3)

func loadMambaFixture(t *testing.T, dir string) mambaFixture {
	t.Helper()
	path := filepath.Join("../../testdata", dir)
	if _, err := os.Stat(filepath.Join(path, "config.json")); err != nil {
		t.Skipf("no fixture at %s (a fresh clone lacks the gitignored tiny checkpoints, and their skips are expected: docs/measurements/cuda-device-suite-2026-10-18/README.md, \"On a fresh clone\")", path)
	}
	m, err := decoder.Load(path, decoder.Options{Backend: "cpu"})
	if err != nil {
		t.Fatalf("load %s: %v", dir, err)
	}
	defer m.Close()
	f := mambaFixture{name: dir, eps: m.NormEps()}
	_, nLayers, _, _, _, _, vocab := m.Dims()
	isMamba := func(i int) bool { return m.BackendView().Layer(i).GraniteMamba() }
	if np, ok := m.BackendView().Nemotron(); ok {
		nh, hd, ds, ng, k, normG := np.NHeads, np.HeadDim, np.DState, np.NGroups, np.DConv, np.NormGroups
		f.nHeads, f.headDim, f.dState, f.nGroups, f.K, f.normGroups = nh, hd, ds, ng, k, normG
		isMamba = func(i int) bool { return m.BackendView().Layer(i).NemotronBlockKind() == 0 }
	} else if g, ok := m.BackendView().Granite(); ok {
		f.nHeads, f.headDim, f.dState, f.nGroups, f.K, f.normGroups = g.NHeads, g.HeadDim, g.DState, g.NGroups, g.DConv, 1
	} else {
		t.Fatalf("%s is neither Nemotron-H nor Granite-4.0-H", dir)
	}
	first, nMamba := -1, 0
	for i := range nLayers {
		if isMamba(i) {
			if first < 0 {
				first = i
			}
			nMamba++
		}
	}
	if first < 0 {
		t.Fatalf("%s has no Mamba layer", dir)
	}
	_, convW, convB, aLog, dW, dtBias, normW, _ := m.BackendView().Layer(first).GraniteMambaWeights()
	// Copied: the slices alias the model's weights, which Close releases (the deferred Close above runs before the replay).
	f.convW, f.convB, f.normW = slices.Clone(convW), slices.Clone(convB), slices.Clone(normW)
	f.headP = make([]float32, f.nHeads*3)
	for h := range f.nHeads {
		f.headP[h*3] = float32(-math.Exp(float64(aLog[h])))
		f.headP[h*3+1], f.headP[h*3+2] = dtBias[h], dW[h]
	}
	f.dInner, f.gSize = f.nHeads*f.headDim, f.nGroups*f.dState
	f.convDim, f.repeat = f.dInner+2*f.gSize, f.nHeads/f.nGroups

	cnt := 0
	decoder.SetMambaCapHook(func(proj, gated []float32) {
		if cnt%nMamba == 0 { // the first Mamba layer of each token
			f.proj = append(f.proj, slices.Clone(proj))
			f.gated = append(f.gated, slices.Clone(gated))
		}
		cnt++
	})
	defer decoder.SetMambaCapHook(nil)
	rng := rand.New(rand.NewSource(5))
	prompt := make([]int, mambaGateSteps)
	for i := range prompt {
		prompt[i] = rng.Intn(vocab)
	}
	cache := m.NewCache(0)
	for _, tok := range prompt {
		if _, err := m.ForwardForTest(tok, cache); err != nil {
			t.Fatalf("%s forward: %v", dir, err)
		}
	}
	f.steps = len(f.proj)
	if f.steps < mambaGateSteps {
		t.Fatalf("%s: captured %d steps, want %d: the gate would not cross the conv window often enough", dir, f.steps, mambaGateSteps)
	}
	return f
}

// allZero reports whether every element of x is exactly zero.
func allZero(x []float32) bool {
	for _, v := range x {
		if v != 0 {
			return false
		}
	}
	return true
}

// mambaCosNonZero is the cosine and max |diff| of a against b, after asserting that neither is all zeros. A kernel that writes nothing, or a replay of
// a model closed under it, must fail the reading by name and not agree with a zero reference (cosF32 returns 1 for that case).
func mambaCosNonZero(t *testing.T, what string, a, b []float32) (cos, maxAbs float64) {
	t.Helper()
	if allZero(a) {
		t.Fatalf("%s: the reference output is all zeros: the reading is void", what)
	}
	if allZero(b) {
		t.Fatalf("%s: the kernel's output is all zeros: the reading is void", what)
	}
	return cosF32(a, b)
}

// mambaChainWorst replays a fixture's captured inputs through the CUDA conv -> SSM -> gated-norm chain from a fresh state and returns the worst per-step
// cosine and max |diff| of the gated output against the CPU's.
func mambaChainWorst(t *testing.T, r *adRig, f mambaFixture, normGroups int) (worstCos, worstAbs float64) {
	t.Helper()
	dConvW, dConvB, dHeadP, dNormW := r.f32(f.convW), r.f32(f.convB), r.f32(f.headP), r.f32(f.normW)
	dWin := r.zeros((f.K - 1) * f.convDim)
	dState := r.zeros(f.nHeads * f.headDim * f.dState)
	dConv, dY, dGated := r.zeros(f.convDim), r.zeros(f.dInner), r.zeros(f.dInner)
	worstCos = 1
	for s := range f.steps {
		dProj := r.f32(f.proj[s])
		r.launch(adMamba, "mamba_conv", adCfg((f.convDim+127)/128, 1, 1, 128, 0), gc.Arg(dProj), gc.Arg(dConvW), gc.Arg(dConvB), gc.Arg(dWin), gc.Arg(dConv),
			adI(f.convDim), adI(f.K), adI(f.dInner))
		r.launch(adMamba, "mamba_ssm", adCfg((f.nHeads*f.headDim+127)/128, 1, 1, 128, 0), gc.Arg(dConv), gc.Arg(dProj), gc.Arg(dHeadP), gc.Arg(dState), gc.Arg(dY),
			adI(f.nHeads), adI(f.headDim), adI(f.dState), adI(f.repeat), adI(f.gSize), adI(f.dInner), adI(f.dInner+f.convDim))
		r.launch(adMamba, "mamba_gnorm", adCfg(normGroups, 1, 1, 256, 0), gc.Arg(dY), gc.Arg(dProj), gc.Arg(dNormW), gc.Arg(dGated),
			adI(f.dInner/normGroups), gc.ArgValue(f.eps), adI(0))
		cos, maxAbs := mambaCosNonZero(t, f.name+" step "+itoa(s), f.gated[s], r.read(dGated, f.dInner))
		worstCos, worstAbs = min(worstCos, cos), max(worstAbs, maxAbs)
	}
	return worstCos, worstAbs
}

// TestMambaKernels_cpuParity is K for the chain: the conv, SSM and gated-norm kernels, chained as the resident will run them, against mamba2Step on the tiny
// Nemotron-H (normalized per group) and Granite-4.0-H (over the full width) fixtures' real per-token inputs, 72 steps, from a fresh state. Bar (gpu/mamba_test.go's):
// cosine >= 0.99999 and max |diff| <= 1e-3 at every step.
func TestMambaKernels_cpuParity(t *testing.T) {
	r, _ := newAdRig(t)
	for _, dir := range []string{"nemotron-tiny", "granite-tiny"} {
		f := loadMambaFixture(t, dir)
		c, a := mambaChainWorst(t, r, f, f.normGroups)
		r.release()
		t.Logf("%s: %d steps, nHeads=%d headDim=%d dState=%d nGroups=%d normGroups=%d K=%d: worst cosine %.9f, max |diff| %.3g",
			dir, f.steps, f.nHeads, f.headDim, f.dState, f.nGroups, f.normGroups, f.K, c, a)
		if !(c >= 0.99999) || !(a <= 1e-3) {
			t.Errorf("%s: the CUDA Mamba-2 chain drifts from the CPU: worst cosine %.9f, max |diff| %.3g", dir, c, a)
		}
	}
}

// cosF32 is the cosine and max |diff| of a against b. It returns cosine 1 when either side is all zeros, so a caller that
// must not accept a zero output checks for it first (mambaCosNonZero).
func cosF32(a, b []float32) (cos, maxAbs float64) {
	var dot, na, nb float64
	for i := range a {
		x, y := float64(a[i]), float64(b[i])
		dot += x * y
		na += x * x
		nb += y * y
		if d := math.Abs(x - y); d > maxAbs {
			maxAbs = d
		}
	}
	if na == 0 || nb == 0 {
		return 1, maxAbs
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb)), maxAbs
}

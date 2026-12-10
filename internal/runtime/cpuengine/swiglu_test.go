package cpuengine

import (
	"cmp"
	"math"
	"math/rand/v2"
	"runtime"
	"slices"
	"sync"
	"testing"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/normact"
)

// TestSwiglu_isSiLUTimesUp: Swiglu is normact.SiLU(gate) * up bit for bit at the decode sizes, at a fan-out shard's odd length, and with
// zeros, huge values and infinities among the gates.
func TestSwiglu_isSiLUTimesUp(t *testing.T) {
	r := rand.New(rand.NewPCG(5, 12))
	for _, n := range []int{0, 1, 3, 4, 5, 811, 1494, 4864, 8960} {
		for _, scale := range []float64{0.01, 2, 50, 2000} {
			gate, up := make([]float32, n), make([]float32, n)
			for i := range gate {
				gate[i], up[i] = float32(r.NormFloat64()*scale), float32(r.NormFloat64())
			}
			for i, v := range []float32{0, float32(math.Inf(1)), float32(math.Inf(-1)), -1e30} {
				if at := 7*i + 2; at < n {
					gate[at] = v
				}
			}
			want := slices.Clone(gate)
			for i := range want {
				want[i] = normact.SiLU(want[i]) * up[i]
			}
			Swiglu(gate, up)
			for i := range want {
				if math.Float32bits(gate[i]) != math.Float32bits(want[i]) && !(gate[i] != gate[i] && want[i] != want[i]) {
					t.Fatalf("n=%d scale=%g i=%d: got %v, want %v", n, scale, i, gate[i], want[i])
				}
			}
		}
	}
}

// TestActivateRows_siluIsSiLUTimesUp: the batched pass's activation, below and above its fan-out threshold and at a prefill's size, is
// normact.SiLU(gate) * up bit for bit.
func TestActivateRows_siluIsSiLUTimesUp(t *testing.T) {
	r := rand.New(rand.NewPCG(6, 12))
	for _, n := range []int{4864, activationFanoutThreshold - 1, activationFanoutThreshold, 2 * 8960, 64 * 4864} {
		gate, up := make([]float32, n), make([]float32, n)
		for i := range gate {
			gate[i], up[i] = float32(r.NormFloat64()*3), float32(r.NormFloat64())
		}
		gate[n/2], gate[n-1] = 0, -1e30
		want := slices.Clone(gate)
		for i := range want {
			want[i] = normact.SiLU(want[i]) * up[i]
		}
		if err := activateRows(darch.ActSiLU, gate, up); err != nil {
			t.Fatal(err)
		}
		for i := range want {
			if math.Float32bits(gate[i]) != math.Float32bits(want[i]) {
				t.Fatalf("n=%d i=%d: got %v, want %v", n, i, gate[i], want[i])
			}
		}
	}
}

// TestParallelElementwise_prefillThreshold gates the platform activation fan-out contract:
// ActivationFanoutEnabled is on, single-token MLP decode below activationFanoutThreshold stays
// serial (including 1.5B/7B/70B decode sizes up to 32k on non-arm64), prefill-sized work (>= 65536)
// splits into activationFanoutWorkers() contiguous shards, and activateRows is bit-identical across
// all three gated activations with the fan-out toggled.
func TestParallelElementwise_prefillThreshold(t *testing.T) {
	if !ActivationFanoutEnabled {
		t.Fatalf("ActivationFanoutEnabled = false on %s; want true so prefill activations fan out", runtime.GOARCH)
	}

	type span struct{ lo, hi int }
	collect := func(n int) []span {
		var mu sync.Mutex
		var got []span
		parallelElementwise(n, func(lo, hi int) {
			mu.Lock()
			got = append(got, span{lo, hi})
			mu.Unlock()
		})
		slices.SortFunc(got, func(a, b span) int { return cmp.Compare(a.lo, b.lo) })
		return got
	}

	serialSizes := []int{4864, activationFanoutThreshold - 1}
	if runtime.GOARCH != "arm64" {
		serialSizes = append(serialSizes, 8960, 18944, 29568)
	}
	for _, n := range serialSizes {
		got := collect(n)
		if len(got) != 1 || got[0] != (span{0, n}) {
			t.Fatalf("n=%d (< threshold %d): got shards %v, want single [0,%d)", n, activationFanoutThreshold, got, n)
		}
	}

	for _, n := range []int{65536, 512 * 8960} {
		got := collect(n)
		if len(got) != activationFanoutWorkers() {
			t.Fatalf("n=%d: got %d shards %v, want %d", n, len(got), got, activationFanoutWorkers())
		}
		pos := 0
		for _, s := range got {
			if s.lo != pos || s.hi <= s.lo {
				t.Fatalf("n=%d: non-contiguous shards %v", n, got)
			}
			pos = s.hi
		}
		if pos != n {
			t.Fatalf("n=%d: shards end at %d", n, pos)
		}
	}

	r := rand.New(rand.NewPCG(7, 13))
	const n = 8 * 8960 // 71,680 >= 65,536: fans out on every architecture
	baseGate, up := make([]float32, n), make([]float32, n)
	for i := range baseGate {
		baseGate[i], up[i] = float32(r.NormFloat64()*4), float32(r.NormFloat64())
	}
	orig := ActivationFanoutEnabled
	defer func() { ActivationFanoutEnabled = orig }()
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(0))
	for _, act := range []darch.ActKind{darch.ActSiLU, darch.ActGeluTanh, darch.ActGelu} {
		serial := slices.Clone(baseGate)
		ActivationFanoutEnabled = false
		if err := activateRows(act, serial, up); err != nil {
			t.Fatal(err)
		}
		ActivationFanoutEnabled = true
		// Every width the cap can give: the floor, a count between the floor and the cap, and the cap.
		for _, procs := range []int{1, 12, 32} {
			runtime.GOMAXPROCS(procs)
			parallel := slices.Clone(baseGate)
			if err := activateRows(act, parallel, up); err != nil {
				t.Fatal(err)
			}
			for i := range serial {
				if math.Float32bits(parallel[i]) != math.Float32bits(serial[i]) {
					t.Fatalf("act=%v GOMAXPROCS=%d (%d shards) i=%d: parallel=%v != serial=%v", act, procs, activationFanoutWorkers(), i, parallel[i], serial[i])
				}
			}
		}
	}
}

// TestActivationFanoutWorkers_cap: the fan-out width is GOMAXPROCS up to the architecture's cap, and never under MaxAttnWorkers.
func TestActivationFanoutWorkers_cap(t *testing.T) {
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(0))
	if activationFanoutWorkersMax < MaxAttnWorkers {
		t.Fatalf("activationFanoutWorkersMax = %d, under MaxAttnWorkers (%d)", activationFanoutWorkersMax, MaxAttnWorkers)
	}
	for _, procs := range []int{1, 4, MaxAttnWorkers, 8, 12, 16, 32} {
		runtime.GOMAXPROCS(procs)
		want := min(max(procs, MaxAttnWorkers), activationFanoutWorkersMax)
		if got := activationFanoutWorkers(); got != want {
			t.Errorf("GOMAXPROCS=%d: %d workers, want %d (cap %d)", procs, got, want, activationFanoutWorkersMax)
		}
	}
}

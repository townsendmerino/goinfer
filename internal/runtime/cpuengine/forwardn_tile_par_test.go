package cpuengine

import (
	"math"
	"math/rand/v2"
	"testing"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
)

// TestF32Heads_tileParallelMatchesSerial checks that f32Heads's (head, query-tile) work-stealing
// path (engaged when len(pool) > nH and K > tile) produces output bit-identical to the single-worker
// and head-parallel paths.
func TestF32Heads_tileParallelMatchesSerial(t *testing.T) {
	const (
		nH    = 12
		nKV   = 2
		hd    = 64
		K     = 520 // > 256-row AttnRowTile so K spans 3 query tiles
		nKeys = K
	)
	rng := rand.New(rand.NewPCG(7, 42))
	fill := func(n int) []float32 {
		s := make([]float32, n)
		for i := range s {
			s[i] = float32(rng.NormFloat64() * 0.25)
		}
		return s
	}
	qDim, kvDim := nH*hd, nKV*hd
	q := fill(K * qDim)
	keys := fill(nKeys * kvDim)
	vals := fill(nKeys * kvDim)

	arch := &darch.Architecture{
		NumHeads:   nH,
		NumKVHeads: nKV,
		HeadDim:    hd,
	}
	run := func(workers int) []float32 {
		ctx := make([]float32, K*qDim)
		cache := &Cache{}
		pool := make([]HeadWorkerScratch, workers)
		for i := range pool {
			pool[i].QH = make([]float32, 256*hd)
			pool[i].KH = make([]float32, nKeys*hd)
			pool[i].VT = make([]float32, hd*nKeys)
			pool[i].Scores = make([]float32, 256*nKeys)
			pool[i].CH = make([]float32, 256*hd)
			pool[i].Fused = newFusedScratch(256, hd, nKeys)
			pool[i].mmWS = SerialMMWorkspace()
		}
		a := kvAttend{
			q:        q,
			ctx:      ctx,
			keys:     keys,
			vals:     vals,
			rs:       kvDim,
			base:     0,
			startPos: 0,
			K:        K,
			cache:    cache,
			arch:     arch,
			nH:       nH,
			nKV:      nKV,
			hd:       hd,
			group:    nH / nKV,
			qDim:     qDim,
			nKeys:    nKeys,
			scale:    1.0 / math.Sqrt(float64(hd)),
			fusedOK:  true,
		}
		a.f32Heads(pool)
		return ctx
	}

	want := run(12) // head-parallel (len(pool) == nH)
	got := run(16)  // (head, tile) work-stealing (len(pool) > nH)
	if len(got) != len(want) {
		t.Fatalf("len(got)=%d want %d", len(got), len(want))
	}
	for i := range want {
		if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
			t.Fatalf("mismatch at %d: got %v (%#x), want %v (%#x)",
				i, got[i], math.Float32bits(got[i]), want[i], math.Float32bits(want[i]))
		}
	}
}

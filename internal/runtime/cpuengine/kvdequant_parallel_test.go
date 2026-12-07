package cpuengine

import (
	"math"
	"math/rand"
	"testing"

	"github.com/townsendmerino/aikit/v2/linalg"
)

func TestDequantKVRows_bitIdenticalToTheSerialWiden(t *testing.T) {
	origMin, origPar := KVDequantMinFloats, KVDequantParallel
	t.Cleanup(func() { KVDequantMinFloats, KVDequantParallel = origMin, origPar })
	rng := rand.New(rand.NewSource(15))
	forks := 0
	for _, tc := range []struct{ rows, cols, minFloats int }{
		{1, 128, 1}, {2, 128, 1}, {7, 64, 1}, {64, 128, 1}, {1000, 128, 1}, {1001, 96, 1}, {4096, 128, 1},
		{600, 128, 1 << 17}, // above the real threshold, nothing forced
		{50, 128, 1 << 17},  // below it: must stay serial and still be right
	} {
		KVDequantMinFloats, KVDequantParallel = tc.minFloats, true
		n := tc.rows * tc.cols
		kq, vq := make([]int8, n), make([]int8, n)
		for i := range kq {
			kq[i], vq[i] = int8(rng.Intn(256)-128), int8(rng.Intn(256)-128)
		}
		ksc, vsc := make([]float32, tc.rows), make([]float32, tc.rows)
		for i := range ksc {
			ksc[i], vsc[i] = float32(rng.NormFloat64())*0.05, float32(rng.NormFloat64())*0.05
		}
		wantK, wantV := make([]float32, n), make([]float32, n)
		linalg.DequantizeRowsInt8Into(wantK, kq, ksc, tc.rows, tc.cols)
		linalg.DequantizeRowsInt8Into(wantV, vq, vsc, tc.rows, tc.cols)
		gotK, gotV := make([]float32, n), make([]float32, n)
		for i := range gotK { // poison: every element must be written
			gotK[i], gotV[i] = float32(math.NaN()), float32(math.NaN())
		}
		before := KVDequantFanouts.Load()
		DequantKVRows(gotK, gotV, kq, vq, ksc, vsc, tc.rows, tc.cols)
		forks += int(KVDequantFanouts.Load() - before)
		for i := range wantK {
			if math.Float32bits(gotK[i]) != math.Float32bits(wantK[i]) || math.Float32bits(gotV[i]) != math.Float32bits(wantV[i]) {
				t.Fatalf("rows=%d cols=%d: element %d differs from the serial widen", tc.rows, tc.cols, i)
			}
		}
	}
	if forks == 0 {
		t.Fatal("no case actually forked (is GOMAXPROCS 1?): the fan-out was never exercised, so this proved nothing")
	}
}

package wbuild

import (
	"fmt"
	"sync"
	"testing"

	"github.com/townsendmerino/aikit/v2/gguf"
	"github.com/townsendmerino/aikit/v2/linalg"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
)

// TestGGUFLoadLayers_attnGateReadOncePerLayer: the shared GGUF layer loader reads each layer's attn_gate.weight exactly once
// for a GateSigmoid family, and every other projection once too, so no tensor is dequantised and quantised twice.
func TestGGUFLoadLayers_attnGateReadOncePerLayer(t *testing.T) {
	const layers, hidden, hd = 2, 4, 4
	var ts []nativeTestTensor
	for i := range layers {
		ts = append(ts, nativeTestTensor{fmt.Sprintf("blk.%d.attn_gate.weight", i), []uint64{hidden, hd}, 0, make([]byte, 4*hidden*hd)})
	}
	g, err := gguf.OpenGGUFBytes(nativeTestGGUF(ts))
	if err != nil {
		t.Fatal(err)
	}
	arch := &darch.Architecture{Name: "minicpm5_moe", NumLayers: layers, NumHeads: 1, NumKVHeads: 1, HiddenDim: hidden, HeadDim: hd,
		IntermediateDim: hidden, AttnGate: darch.GateSigmoid}
	var mu sync.Mutex
	reads := map[string]int{}
	mat := func(name string, out, in int) (linalg.WeightMat, error) {
		mu.Lock()
		reads[name]++
		mu.Unlock()
		return linalg.WrapF32(make([]float32, out*in), out, in), nil
	}
	vec := func(name string, n int) ([]float32, error) { return make([]float32, n), nil }
	b := &ggufBuild{arch: arch, g: g, w: &darch.Weights{Layers: make([]darch.LayerWeights, layers)}, hidden: hidden, hd: hd,
		mat: mat, vec: vec, vnorm: vec, scales: newGGUFScales(g)}
	if _, err := b.loadLayers(); err != nil {
		t.Fatal(err)
	}
	for i := range layers {
		if n := reads[fmt.Sprintf("blk.%d.attn_gate.weight", i)]; n != 1 {
			t.Errorf("layer %d: attn_gate.weight read %d times, want 1", i, n)
		}
	}
	for name, n := range reads {
		if n != 1 {
			t.Errorf("%s read %d times, want 1", name, n)
		}
	}
}

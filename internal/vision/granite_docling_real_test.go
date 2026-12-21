//go:build realckpt

package vision

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"testing"
)

// TestGraniteDoclingVision_realWeightOracle verifies LoadGraniteDoclingVisionEncoder and Forward
// (coarse, fine, and auto density router + all 3 DeepStack mergers) against PyTorch fp32 reference
// tensors dumped in GOINFER_GRANITE_DOCLING_VISION_DIR.
func TestGraniteDoclingVision_realWeightOracle(t *testing.T) {
	dir := os.Getenv("GOINFER_GRANITE_DOCLING_VISION_DIR")
	if dir == "" {
		t.Skip("GOINFER_GRANITE_DOCLING_VISION_DIR unset")
	}
	metaRaw, err := os.ReadFile(filepath.Join(dir, "vision_ref.json"))
	if errors.Is(err, fs.ErrNotExist) {
		t.Skipf("no vision_ref.json in %s", dir)
	}
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		NumTiles   int     `json:"num_tiles"`
		RouterProb float32 `json:"router_prob"`
	}
	if err := json.Unmarshal(metaRaw, &ref); err != nil {
		t.Fatal(err)
	}
	readF32 := func(name string) []float32 {
		b, err := os.ReadFile(filepath.Join(dir, name))
		if err != nil {
			t.Fatalf("read %s: %v", name, err)
		}
		out := make([]float32, len(b)/4)
		for i := range out {
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
		}
		return out
	}
	tiles := readF32("tiles.bin")

	enc, err := LoadGraniteDoclingVisionEncoder(dir, false)
	if err != nil {
		t.Fatalf("LoadGraniteDoclingVisionEncoder: %v", err)
	}

	checkVec := func(label string, got, want []float32) {
		if len(got) != len(want) {
			t.Fatalf("%s len=%d want %d", label, len(got), len(want))
		}
		var dot, ng, nw, maxAbs float64
		for i := range got {
			g, w := float64(got[i]), float64(want[i])
			dot += g * w
			ng += g * g
			nw += w * w
			if d := math.Abs(g - w); d > maxAbs {
				maxAbs = d
			}
		}
		cos := dot / (math.Sqrt(ng) * math.Sqrt(nw))
		t.Logf("%s: cosine=%.8f maxAbs=%.3e (len=%d)", label, cos, maxAbs, len(got))
		if cos < 0.99999 || maxAbs > 1e-3 {
			t.Fatalf("%s mismatch: cosine=%.8f maxAbs=%.3e", label, cos, maxAbs)
		}
	}

	outCoarse, err := enc.Forward(tiles, ref.NumTiles, "coarse")
	if err != nil {
		t.Fatalf("Forward(coarse): %v", err)
	}
	checkVec("coarse.pooler_output", outCoarse.ImageFeatures, readF32("coarse_pooler.bin"))
	for k := range outCoarse.DeepStack {
		checkVec("coarse.deepstack_"+string(rune('0'+k)), outCoarse.DeepStack[k], readF32("coarse_ds_"+string(rune('0'+k))+".bin"))
	}

	outFine, err := enc.Forward(tiles, ref.NumTiles, "fine")
	if err != nil {
		t.Fatalf("Forward(fine): %v", err)
	}
	checkVec("fine.pooler_output", outFine.ImageFeatures, readF32("fine_pooler.bin"))
	for k := range outFine.DeepStack {
		checkVec("fine.deepstack_"+string(rune('0'+k)), outFine.DeepStack[k], readF32("fine_ds_"+string(rune('0'+k))+".bin"))
	}

	outAuto, err := enc.Forward(tiles, ref.NumTiles, "auto")
	if err != nil {
		t.Fatalf("Forward(auto): %v", err)
	}
	routerDiff := math.Abs(float64(outAuto.RouterProb - ref.RouterProb))
	t.Logf("auto router: got=%.8f want=%.8f diff=%.3e usedFine=%v", outAuto.RouterProb, ref.RouterProb, routerDiff, outAuto.UsedFine)
	if routerDiff > 1e-5 {
		t.Fatalf("router prob diff=%.3e > 1e-5", routerDiff)
	}
}

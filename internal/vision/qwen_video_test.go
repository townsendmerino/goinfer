package vision

import (
	"archive/tar"
	"compress/gzip"
	"encoding/base64"
	"encoding/binary"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

func videoGoldenF32(t *testing.T, s string) []float32 {
	t.Helper()
	raw, err := base64.StdEncoding.DecodeString(s)
	if err != nil {
		t.Fatal(err)
	}
	out := make([]float32, len(raw)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[4*i:]))
	}
	return out
}

// swapTemporalHalves exchanges the two frames inside every patch of Qwen pixel_values laid out (channel, frame, row,
// column): the same as swapping the patch conv's two temporal weight halves (F5d).
func swapTemporalHalves(pv []float32, patch int) []float32 {
	out := slices.Clone(pv)
	area := patch * patch
	dim := 3 * 2 * area
	for p := 0; p < len(pv)/dim; p++ {
		for c := range 3 {
			a, b := p*dim+(c*2)*area, p*dim+(c*2+1)*area
			copy(out[a:a+area], pv[b:b+area])
			copy(out[b:b+area], pv[a:a+area])
		}
	}
	return out
}

// CheckQwenVideoTower is G-S15b for one Qwen2.5-VL tower and clip: every merged token at cosine >= 0.9999 against
// transformers' features, and each planted defect alone below that bar on some token. zeroPadGroup >= 0 names the
// frame group whose second frame is the padding of an odd count; that defect pads it with zeros instead.
func checkQwenVideoTower(t *testing.T, enc *QwenVisionEncoder, pv []float32, grid [3]int, want []float32, zeroPadGroup int) {
	t.Helper()
	const bar = 0.9999
	dim := enc.Cfg.OutHiddenSize
	run := func(what string, pv []float32) float64 {
		got, err := enc.Forward(pv, [][3]int{grid})
		if err != nil {
			t.Fatalf("%s: %v", what, err)
		}
		if len(got) != len(want) {
			t.Fatalf("%s: %d features, want %d", what, len(got), len(want))
		}
		worst, row, _ := rowCosines(got, want, dim)
		t.Logf("%s: grid %v, worst token cosine %.7f (token %d of %d)", what, grid, worst, row, len(want)/dim)
		return worst
	}
	if worst := run("video tower", pv); worst < bar {
		t.Errorf("video tower: worst token cosine %.7f < %.4f", worst, bar)
	}
	red := func(what string, worst float64) {
		if worst >= bar {
			t.Errorf("BLIND: %s still clears the bar (worst token cosine %.7f)", what, worst)
		}
	}
	red("planted defect 1, temporal halves swapped", run("planted defect 1, temporal halves swapped", swapTemporalHalves(pv, enc.Cfg.PatchSize)))
	qwenFullSegments = func(g [][3]int) []int {
		n := 0
		for _, x := range g {
			n += x[0] * x[1] * x[2]
		}
		return []int{0, n}
	}
	merged := run("planted defect 2, frame groups' attention segments merged", pv)
	qwenFullSegments = cuSeqlensFull
	red("planted defect 2, frame groups' attention segments merged", merged)
	if zeroPadGroup >= 0 {
		zp := slices.Clone(pv)
		area := enc.Cfg.PatchSize * enc.Cfg.PatchSize
		dim := 3 * 2 * area
		perGroup := grid[1] * grid[2]
		for p := zeroPadGroup * perGroup; p < (zeroPadGroup+1)*perGroup; p++ {
			for c := range 3 {
				clear(zp[p*dim+(c*2+1)*area : p*dim+(c*2+2)*area])
			}
		}
		red("planted defect 3, the odd count padded with zeros", run("planted defect 3, the odd count padded with zeros", zp))
	}
}

// TestQwenVideoTower_tiny is G-S15b on the sharpened tiny fixture (testdata/qwen25vl-video-tiny.tar.gz): a 3-frame clip
// (grid t = 2, the second group padded with the third frame) against transformers' tower
// (scripts/s15_video_hf_reference.py).
func TestQwenVideoTower_tiny(t *testing.T) {
	var g struct {
		Video struct {
			Grid        [3]int `json:"grid"`
			PixelValues string `json:"pixel_values"`
			Features    string `json:"features"`
		} `json:"video"`
	}
	readMaybeGzipJSON(t, "../../testdata/qwen25vl_video_tiny_golden.json.gz", &g)
	enc, err := LoadQwenVisionEncoder(unpackVideoTiny(t, "../../testdata/qwen25vl-video-tiny.tar.gz"), false)
	if err != nil {
		t.Fatalf("LoadQwenVisionEncoder: %v", err)
	}
	defer enc.Close()
	checkQwenVideoTower(t, enc, videoGoldenF32(t, g.Video.PixelValues), g.Video.Grid, videoGoldenF32(t, g.Video.Features), 1)
}

// unpackVideoTiny unpacks testdata/qwen25vl-video-tiny.tar.gz (scripts/s15_video_hf_reference.py tiny) into a temporary
// directory and returns it: the sharpened fixture the video goldens were made from, committed as an archive because it
// is qwen25vl-tiny's architecture, which the decision census already reads.
func unpackVideoTiny(t *testing.T, archive string) string {
	t.Helper()
	f, err := os.Open(archive)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	zr, err := gzip.NewReader(f)
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	tr := tar.NewReader(zr)
	for {
		h, err := tr.Next()
		if err == io.EOF {
			return dir
		}
		if err != nil {
			t.Fatal(err)
		}
		if h.Name != filepath.Base(h.Name) || h.Typeflag != tar.TypeReg {
			t.Fatalf("%s: unexpected entry %q", archive, h.Name)
		}
		b, err := io.ReadAll(tr)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, h.Name), b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
}

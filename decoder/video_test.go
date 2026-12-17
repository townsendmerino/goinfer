package decoder

import (
	"archive/tar"
	"compress/gzip"
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"io"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/rope"
	"github.com/townsendmerino/goinfer/internal/runtime/sampling"
	"github.com/townsendmerino/goinfer/internal/runtime/vlprep"
	"github.com/townsendmerino/goinfer/multimodal"
)

// videoTinyGolden is testdata/qwen25vl_video_tiny_golden.json.gz, written by scripts/s15_video_hf_reference.py.
type videoTinyGolden struct {
	Meta struct {
		VideoToken      int `json:"video_token_id"`
		ImageToken      int `json:"image_token_id"`
		TokensPerSecond int `json:"tokens_per_second"`
	} `json:"meta"`
	Video, Image struct {
		Grid        [3]int `json:"grid"`
		PixelValues string `json:"pixel_values"`
		Features    string `json:"features"`
	}
	Layouts map[string]struct {
		FPS          float64  `json:"fps"`
		InputIDs     []int    `json:"input_ids"`
		Spans        [][3]int `json:"spans"` // [pos, len, is video]
		PositionIDs  [][]int  `json:"position_ids"`
		RopeDelta    int      `json:"rope_delta"`
		TimeInterval int      `json:"time_interval"`
		Logits       string   `json:"logits"`
		Vocab        int      `json:"vocab"`
	}
}

func goldenF32(t *testing.T, s string) []float32 {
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

// TestQwen25VLVideo_tiny is G-S15c on the sharpened tiny fixture (norms and biases randomised): a Qwen2.5-VL prompt
// holding a 3-frame video (grid t = 2), alone and after a still image, at 1, 2 and 4 frames per second, against
// transformers given the same tower features. The bar, as registered: the m-RoPE positions equal, the last position at
// cosine >= 0.9999 with an equal argmax, and an equal argmax at every text position after the video. The planted
// defect, which must miss it: the video's time step ignored (every frame group one position apart, as an image's would
// be). It is not visible at 4 fps, where transformers' step is 0, so it is graded on the other rates only.
func TestQwen25VLVideo_tiny(t *testing.T) {
	ckpt := unpackVideoTiny(t, "../testdata/qwen25vl-video-tiny.tar.gz")
	var g videoTinyGolden
	raw, err := readTwoImageGolden("../testdata/qwen25vl_video_tiny_golden.json.gz")
	if err != nil {
		t.Fatalf("read golden: %v", err)
	}
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatal(err)
	}
	m, err := Load(ckpt, Options{})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer m.Close()
	const merge, bar = 2, 0.9999
	ctx := context.Background()
	vfeat, ifeat := goldenF32(t, g.Video.Features), goldenF32(t, g.Image.Features)
	allLogits := func(ids []int, spans []ImageSpan, feats []float32, pos [][3]int) [][]float32 {
		c := m.NewCache(len(ids))
		cc := m.cpuCache(c)
		cc.MRopePos, cc.MRopeDelta = pos, rope.MRoPEDelta(pos, len(ids))
		e := m.cpuEngine()
		hN, err := vlprep.PrefillSpliced(ctx, &e, ids, spans, feats, cc, false)
		if err != nil {
			t.Fatalf("prefill: %v", err)
		}
		return rowsOf(m.lmHeadN(hN, len(ids)), len(ids))
	}
	for name, l := range g.Layouts {
		step := multimodal.QwenVideoTimeStep(g.Meta.TokensPerSecond, 2, l.FPS)
		if step != l.TimeInterval {
			t.Errorf("%s: time step %d, transformers %d", name, step, l.TimeInterval)
		}
		var spans []ImageSpan
		var grids [][3]int
		var feats []float32
		for _, s := range l.Spans {
			if s[2] == 1 {
				spans = append(spans, ImageSpan{Pos: s[0], Len: s[1], Video: true, TimeStep: step})
				grids, feats = append(grids, g.Video.Grid), append(feats, vfeat...)
			} else {
				spans = append(spans, ImageSpan{Pos: s[0], Len: s[1]})
				grids, feats = append(grids, g.Image.Grid), append(feats, ifeat...)
			}
		}
		pos, err := vlprep.MRoPEPositions(l.InputIDs, spans, grids, merge, g.Meta.ImageToken)
		if err != nil {
			t.Fatalf("%s: positions: %v", name, err)
		}
		samePos := true
		for i := range pos {
			for a := range 3 {
				samePos = samePos && pos[i][a] == l.PositionIDs[a][i]
			}
		}
		if !samePos || rope.MRoPEDelta(pos, len(l.InputIDs)) != l.RopeDelta {
			t.Errorf("%s: m-RoPE positions (or delta %d, transformers %d) differ from transformers'", name, rope.MRoPEDelta(pos, len(l.InputIDs)), l.RopeDelta)
		}
		want := rowsOf(goldenF32(t, l.Logits), len(l.InputIDs))
		videoEnd := 0
		for _, s := range spans {
			if s.Video {
				videoEnd = s.Pos + s.Len
			}
		}
		grade := func(got [][]float32) (cos float64, pass bool) {
			n := len(want) - 1
			cos = logitCosine(got[n], want[n])
			pass = cos >= bar
			for i := videoEnd; i <= n; i++ {
				pass = pass && sampling.Argmax(got[i]) == sampling.Argmax(want[i])
			}
			return cos, pass
		}
		cos, pass := grade(allLogits(l.InputIDs, spans, feats, pos))
		t.Logf("%s: step %d, last cosine %.7f, pass %v", name, step, cos, pass)
		if !pass {
			t.Errorf("%s: misses the bar (last cosine %.7f >= %.4f, argmax equal after the video)", name, cos, bar)
		}
		if step == 1 || step == 0 {
			continue
		}
		flat := make([]ImageSpan, len(spans))
		for i, s := range spans {
			flat[i] = s
			flat[i].TimeStep = 1
		}
		bad, err := vlprep.MRoPEPositions(l.InputIDs, flat, grids, merge, g.Meta.ImageToken)
		if err != nil {
			t.Fatal(err)
		}
		bcos, bpass := grade(allLogits(l.InputIDs, spans, feats, bad))
		t.Logf("%s: planted defect, time step ignored: last cosine %.7f, pass %v", name, bcos, bpass)
		if bpass {
			t.Errorf("%s: BLIND: the video's time step ignored still clears the bar (cosine %.7f)", name, bcos)
		}
	}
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

// qwen3VideoTinyGolden is the Qwen3.5 half of testdata/qwen3_video_tiny_golden.json.gz (scripts/s15_video_hf_reference.py qwen3).
type qwen3VideoTinyGolden struct {
	Meta struct {
		VideoToken int `json:"video_token"`
	} `json:"meta"`
	Qwen35 struct {
		Grid     [3]int `json:"grid"`
		Features string `json:"features"`
		Layouts  map[string]struct {
			InputIDs    []int    `json:"input_ids"`
			Spans       [][2]int `json:"spans"` // [pos, len], one per frame group
			PositionIDs [][]int  `json:"position_ids"`
			RopeDelta   int      `json:"rope_delta"`
			Logits      string   `json:"logits"`
		} `json:"layouts"`
	} `json:"qwen35"`
}

// TestQwen35Video_tiny is G-S15c on testdata/qwen35vl-tiny for the Qwen3-VL video layout Qwen3.5 shares: a 3-frame
// clip (two frame groups), each group a t = 1 grid after its "<t seconds>" text (stand-in tokens here), the whole inside
// the template's outer <|vision_start|>…<|vision_end|>, against transformers given the same tower features. The bar, as
// registered: positions equal, last position at cosine >= 0.9999 with an equal argmax, and an equal argmax at every
// position after the video. The planted defect, which must miss it: the timestamps dropped from the prompt.
func TestQwen35Video_tiny(t *testing.T) {
	var g qwen3VideoTinyGolden
	raw, err := readTwoImageGolden("../testdata/qwen3_video_tiny_golden.json.gz")
	if err != nil {
		t.Fatalf("read golden: %v", err)
	}
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatal(err)
	}
	m, err := Load("../testdata/qwen35vl-tiny", Options{})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer m.Close()
	const merge, bar = 2, 0.9999
	ctx := context.Background()
	feats := goldenF32(t, g.Qwen35.Features)
	layout := func(name string) ([]int, []ImageSpan, [][3]int, [][3]int) {
		l := g.Qwen35.Layouts[name]
		var spans []ImageSpan
		var grids [][3]int
		for _, s := range l.Spans {
			spans = append(spans, ImageSpan{Pos: s[0], Len: s[1], Video: true})
			grids = append(grids, [3]int{1, g.Qwen35.Grid[1], g.Qwen35.Grid[2]})
		}
		pos, err := vlprep.MRoPEPositions(l.InputIDs, spans, grids, merge, -1)
		if err != nil {
			t.Fatalf("%s: positions: %v", name, err)
		}
		samePos := len(pos) == len(l.PositionIDs[0])
		for i := 0; samePos && i < len(pos); i++ {
			for a := range 3 {
				samePos = samePos && pos[i][a] == l.PositionIDs[a][i]
			}
		}
		if !samePos || rope.MRoPEDelta(pos, len(l.InputIDs)) != l.RopeDelta {
			t.Errorf("%s: m-RoPE positions (or delta %d, transformers %d) differ from transformers'", name, rope.MRoPEDelta(pos, len(l.InputIDs)), l.RopeDelta)
		}
		return l.InputIDs, spans, pos, grids
	}
	// last is the logits at ids' last position, through the hybrid's own image prefill.
	last := func(ids []int, spans []ImageSpan, pos [][3]int) []float32 {
		c := m.NewCache(len(ids))
		lg, err := m.prefillLogitsQwenVLSpans(ctx, ids, spans, feats, pos, c)
		if err != nil {
			t.Fatalf("prefill: %v", err)
		}
		return lg
	}
	for _, name := range []string{"stamped", "unstamped"} {
		ids, spans, pos, _ := layout(name)
		want := rowsOf(goldenF32(t, g.Qwen35.Layouts[name].Logits), len(ids))
		end := spans[len(spans)-1].Pos + spans[len(spans)-1].Len
		got := last(ids, spans, pos)
		cos := logitCosine(got, want[len(ids)-1])
		pass := cos >= bar
		for i := end; i < len(ids); i++ { // each position after the video, by its own prefix
			pass = pass && sampling.Argmax(last(ids[:i+1], spans, pos[:i+1])) == sampling.Argmax(want[i])
		}
		t.Logf("%s: last cosine %.7f, argmax %d (transformers %d), pass %v", name, cos, sampling.Argmax(got), sampling.Argmax(want[len(ids)-1]), pass)
		if !pass {
			t.Errorf("%s: misses the bar (last cosine %.7f >= %.4f, argmax equal after the video)", name, cos, bar)
		}
	}
	// Planted defect: goinfer's prompt without the timestamps, against transformers' prompt with them.
	ids, spans, pos, _ := layout("unstamped")
	stamped := g.Qwen35.Layouts["stamped"]
	want := rowsOf(goldenF32(t, stamped.Logits), len(stamped.InputIDs))[len(stamped.InputIDs)-1]
	got := last(ids, spans, pos)
	cos := logitCosine(got, want)
	t.Logf("planted defect, timestamps dropped: last cosine %.7f, argmax %d (transformers %d)", cos, sampling.Argmax(got), sampling.Argmax(want))
	if cos >= bar && sampling.Argmax(got) == sampling.Argmax(want) {
		t.Errorf("BLIND: the timestamps dropped still clears the bar (cosine %.7f)", cos)
	}
}

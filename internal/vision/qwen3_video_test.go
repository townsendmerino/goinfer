package vision

import "testing"

// qwen3VideoTiny is testdata/qwen3_video_tiny_golden.json.gz's tower half (scripts/s15_video_hf_reference.py qwen3).
type qwen3VideoTiny struct {
	Tower3VL struct {
		Grid        [3]int
		PixelValues string `json:"pixel_values"`
		Features    string
		Deepstack   []string
	} `json:"tower_qwen3vl"`
	Qwen35 struct {
		Grid        [3]int
		PixelValues string `json:"pixel_values"`
		Features    string
	} `json:"qwen35"`
}

// checkQwen3VideoTower is G-S15b for one Qwen3 tower and clip: every merged token, and every DeepStack set's token,
// at cosine >= 0.9999 against transformers; planted defects 1 (temporal halves swapped) and 2 (frame groups' attention
// segments merged) each alone below that bar on some token of the merged rows.
func checkQwen3VideoTower(t *testing.T, name string, enc *Qwen3VisionEncoder, pv []float32, grid [3]int, want []float32, wantDeep [][]float32) {
	t.Helper()
	const bar = 0.9999
	dim := enc.Cfg.OutHiddenSize
	run := func(what string, pv []float32) float64 {
		got, deep, err := enc.ForwardDeepstack(pv, [][3]int{grid})
		if err != nil {
			t.Fatalf("%s %s: %v", name, what, err)
		}
		if len(got) != len(want) || len(deep) != len(wantDeep) {
			t.Fatalf("%s %s: %d features and %d DeepStack sets, want %d and %d", name, what, len(got), len(deep), len(want), len(wantDeep))
		}
		worst, row, _ := rowCosines(got, want, dim)
		t.Logf("%s %s: grid %v, worst token cosine %.7f (token %d of %d)", name, what, grid, worst, row, len(want)/dim)
		for k := range deep {
			w, r, _ := rowCosines(deep[k], wantDeep[k], dim)
			t.Logf("%s %s: DeepStack set %d worst token cosine %.7f (token %d)", name, what, k, w, r)
			worst = min(worst, w)
		}
		return worst
	}
	if worst := run("video tower", pv); worst < bar {
		t.Errorf("%s video tower: worst token cosine %.7f < %.4f", name, worst, bar)
	}
	red := func(what string, worst float64) {
		if worst >= bar {
			t.Errorf("BLIND: %s %s still clears the bar (worst token cosine %.7f)", name, what, worst)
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
}

// TestQwen3VideoTower_tiny is G-S15b's tiny half for Qwen3-VL (the DeepStack tower fixture at t = 3, its DeepStack sets
// graded too) and Qwen3.5 (testdata/qwen35vl-tiny's tower at t = 2), against transformers 5.15. The odd-count padding
// defect is G-S15a's (QwenVideoPreprocess pads; these inputs are already padded).
func TestQwen3VideoTower_tiny(t *testing.T) {
	var g qwen3VideoTiny
	readMaybeGzipJSON(t, "../../testdata/qwen3_video_tiny_golden.json.gz", &g)
	vl, err := LoadQwen3VisionEncoder("testdata/qwen3vl-vision-tiny", false)
	if err != nil {
		t.Fatal(err)
	}
	defer vl.Close()
	var deep [][]float32
	for _, d := range g.Tower3VL.Deepstack {
		deep = append(deep, videoGoldenF32(t, d))
	}
	checkQwen3VideoTower(t, "Qwen3-VL", vl, videoGoldenF32(t, g.Tower3VL.PixelValues), g.Tower3VL.Grid, videoGoldenF32(t, g.Tower3VL.Features), deep)
	q35, err := LoadQwen3VisionEncoder("../../testdata/qwen35vl-tiny", false)
	if err != nil {
		t.Fatal(err)
	}
	defer q35.Close()
	checkQwen3VideoTower(t, "Qwen3.5", q35, videoGoldenF32(t, g.Qwen35.PixelValues), g.Qwen35.Grid, videoGoldenF32(t, g.Qwen35.Features), nil)
}

//go:build cuda && goinfer_testhooks

package cuda

import (
	"context"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
)

// P26b: an image turn on a Gated-DeltaNet hybrid runs its prefill AND decode on the CUDA resident, through
// GenerateQwenVL's resident m-RoPE prefill branch, which a recurrent family could not enter before (it had no hybrid m-RoPE prefill and
// no way to upload recurrent state). The tiny Qwen3.5 vision-language fixture, the same image prompt and features on both sides, both at
// int4 so the only difference is where it runs.
//
// What this asserts, and why each part is not circular:
//   - the GPU run reports ImgPrefillResident (the new branch ran) and the CPU run does not (it is the reference, not the same path);
//   - the m-RoPE layout the resident used is the interleaved one (mode 1), so a resident rotating by the wrong rule would diverge;
//   - the greedy continuation after the image is the same on both: that exercises the recurrent state the resident prefill built,
//     the m-RoPE decode position (pos + delta) and the KV, since every decode token depends on all three;
//   - a SECOND request on the same resident (the same image, a new question) still matches the CPU: the resident's recorded ids for a
//     recurrent family are only ever a strict extension (residentReuseLen), and nothing here may let a stale record resume from state
//     the first turn left behind.
func TestGenerateQwenVL_hybridResidentPrefillMatchesCPU(t *testing.T) {
	requireCUDADevice(t)
	path := filepath.Join("../../testdata/qwen35vl-tiny")
	rawG, err := os.ReadFile(filepath.Join("../../testdata/qwen35vl_tiny_image_golden.json"))
	if err != nil {
		t.Skipf("no golden: %v", err)
	}
	if _, err := os.Stat(filepath.Join(path, "model.safetensors")); err != nil {
		t.Skipf("no fixture at %s", path)
	}
	var g struct {
		InputIDs      []int     `json:"input_ids"`
		ImageToken    int       `json:"image_token_id"`
		ImageStart    int       `json:"image_token_start"`
		NImageTokens  int       `json:"n_image_tokens"`
		GridTHW       [][3]int  `json:"grid_thw"`
		ImageFeatures []float32 `json:"image_features"`
	}
	if err := json.Unmarshal(rawG, &g); err != nil {
		t.Fatal(err)
	}
	const merge = 2 // vision_config.spatial_merge_size

	gpuM, err := decoder.Load(path, decoder.Options{Backend: "cuda", Quant: "int4", ResidentContext: 4096})
	if err != nil {
		t.Fatalf("load (cuda): %v", err)
	}
	defer gpuM.Close()
	r, ok := gpuM.ResidentForwardForTest().(*cudaResident)
	if !ok {
		t.Skipf("not CUDA-resident (%T)", gpuM.ResidentForwardForTest())
	}
	if !r.HybridMRoPEPrefill() {
		t.Skip("the resident does not claim hybrid m-RoPE prefill on this build")
	}
	if r.mropeMode != 1 {
		t.Fatalf("m-RoPE mode %d for the interleaved Qwen3.5 layout, want 1", r.mropeMode)
	}
	cpuM, err := decoder.Load(path, decoder.Options{Quant: "int4"})
	if err != nil {
		t.Fatalf("load (cpu): %v", err)
	}
	defer cpuM.Close()

	run := func(m *decoder.Model, ids []int, hash uint64) ([]int, *decoder.Generation) {
		stream, gen := m.GenerateQwenVL(context.Background(), ids, g.ImageStart, g.NImageTokens, hash,
			func() ([]float32, error) { return g.ImageFeatures, nil }, g.GridTHW, merge, g.ImageToken, 8, decoder.SamplingParams{})
		var out []int
		for id := range stream {
			out = append(out, id)
		}
		if e := gen.Err(); e != nil {
			t.Fatalf("generation: %v", e)
		}
		return out, gen
	}

	// The continuation above is a coarse check on a tiny random model (it did not react to a wrong m-RoPE layout in the mutation run),
	// so the last-token LOGITS of the resident prefill are held to the CPU prefill's too. The 0.9999 bar is the one the HF-golden tests
	// use for the same fixture (decoder/qwen35vl_test.go); dropping the image rotation reads ~0.99 there.
	mropePos, err := decoder.MRopePositionsForTest(g.InputIDs, g.ImageToken, g.GridTHW, merge)
	if err != nil {
		t.Fatal(err)
	}
	wantLogits, err := cpuM.PrefillLogitsQwenVLForTest(context.Background(), g.InputIDs, g.ImageFeatures, g.ImageStart, g.NImageTokens, mropePos, cpuM.NewCache(len(g.InputIDs)+8))
	if err != nil {
		t.Fatalf("cpu prefill: %v", err)
	}
	r.Reset()
	gotLogits, _, err := gpuM.ResidentMRoPEPrefillForTest(context.Background(), r, g.InputIDs, g.ImageFeatures, g.ImageStart, g.NImageTokens, mropePos)
	if err != nil {
		t.Fatalf("resident m-RoPE prefill: %v", err)
	}
	if c := logitCos(gotLogits, wantLogits); c < 0.9999 {
		t.Errorf("resident vs CPU last-token logits cosine %.6f < 0.9999 (same int4 weights, same image features)", c)
	} else {
		t.Logf("resident vs CPU last-token logits cosine %.6f", c)
	}

	// A second turn: the same image and prompt followed by extra text, so it is a strict extension of the first prompt's ids.
	second := slices.Concat(g.InputIDs, []int{5, 6, 7})
	for turn, ids := range [][]int{g.InputIDs, second} {
		want, cg := run(cpuM, ids, 0xfeed)
		got, gg := run(gpuM, ids, 0xfeed)
		if cg.ImgPrefillResident {
			t.Fatalf("turn %d: the CPU reference reports a resident prefill; the comparison would be a path against itself", turn+1)
		}
		if !gg.ImgPrefillResident {
			t.Fatalf("turn %d: the resident prefill did not run (ImgPrefillResident=false), so this compares the CPU path with itself", turn+1)
		}
		if !slices.Equal(got, want) {
			t.Errorf("turn %d: resident continuation %v, CPU %v (same int4 weights, same image features and prompt)", turn+1, got, want)
		}
	}
}

func logitCos(a, b []float32) float64 {
	var dot, na, nb float64
	for i := range a {
		dot += float64(a[i]) * float64(b[i])
		na += float64(a[i]) * float64(a[i])
		nb += float64(b[i]) * float64(b[i])
	}
	return dot / (math.Sqrt(na)*math.Sqrt(nb) + 1e-30)
}

// A hybrid's image conversation on the resident resumes from its recurrent checkpoint: a turn that repeats the last prompt (the
// image included) with a different reply and more text prefills only from the last prompt's end and runs no tower, a turn that adds
// a second image after that point runs the tower once and still resumes, and each turn's greedy continuation is the same prompt's
// prefilled whole on the resident.
func TestGenerateQwenVL_hybridImageTurnsResume(t *testing.T) {
	requireCUDADevice(t)
	path := filepath.Join("../../testdata/qwen35vl-tiny")
	rawG, err := os.ReadFile(filepath.Join("../../testdata/qwen35vl_tiny_image_golden.json"))
	if err != nil {
		t.Skipf("no golden: %v", err)
	}
	if _, err := os.Stat(filepath.Join(path, "model.safetensors")); err != nil {
		t.Skipf("no fixture at %s", path)
	}
	var g struct {
		InputIDs      []int     `json:"input_ids"`
		ImageToken    int       `json:"image_token_id"`
		ImageStart    int       `json:"image_token_start"`
		NImageTokens  int       `json:"n_image_tokens"`
		GridTHW       [][3]int  `json:"grid_thw"`
		ImageFeatures []float32 `json:"image_features"`
	}
	if err := json.Unmarshal(rawG, &g); err != nil {
		t.Fatal(err)
	}
	const merge = 2
	gpuM, err := decoder.Load(path, decoder.Options{Backend: "cuda", Quant: "int4", ResidentContext: 4096})
	if err != nil {
		t.Fatalf("load (cuda): %v", err)
	}
	defer gpuM.Close()
	r, ok := gpuM.ResidentForwardForTest().(*cudaResident)
	if !ok {
		t.Skipf("not CUDA-resident (%T)", gpuM.ResidentForwardForTest())
	}
	if !r.HybridMRoPEPrefill() || r.RecurrentCheckpointBytes() <= 0 {
		t.Skip("the resident has no hybrid m-RoPE prefill or keeps no recurrent checkpoint on this build")
	}
	text := func(seed, n int) []int { // ids clear of the image and vision-start tokens
		ids := make([]int, n)
		for i := range ids {
			ids[i] = (seed + i*37 + 3) % 200
		}
		return ids
	}
	type image struct {
		pos  int
		hash uint64
	}
	towerCalls := 0
	run := func(m *decoder.Model, ids []int, imgs []image) ([]int, *decoder.Generation) {
		t.Helper()
		var spans []decoder.ImageSpan
		var grids [][3]int
		for _, im := range imgs {
			spans = append(spans, decoder.ImageSpan{Pos: im.pos, Len: g.NImageTokens, Hash: im.hash})
			grids = append(grids, g.GridTHW[0])
		}
		features := func() ([]float32, [][]float32, error) {
			towerCalls++
			var all []float32
			for range imgs {
				all = append(all, g.ImageFeatures...)
			}
			return all, nil, nil
		}
		stream, gen := m.GenerateQwenVLDeepstackSpans(context.Background(), ids, spans, features, grids, merge, g.ImageToken, 8, decoder.SamplingParams{})
		var out []int
		for id := range stream {
			out = append(out, id)
		}
		if e := gen.Err(); e != nil {
			t.Fatalf("generation: %v", e)
		}
		return out, gen
	}
	// Each turn runs twice on the resident: as the conversation's next turn (resumed where it can be), then sent again, which is
	// shorter than what the slot then holds and so prefills whole. The two continuations must be the same tokens.
	turn := func(name string, ids []int, imgs []image, wantReused, wantTower int) []int {
		t.Helper()
		towerCalls = 0
		got, gen := run(gpuM, ids, imgs)
		if !gen.ImgPrefillResident {
			t.Fatalf("%s: not the resident prefill (%s)", name, gen.ImgPrefillDecline)
		}
		if gen.PrefillReused != wantReused || towerCalls != wantTower {
			t.Errorf("%s: reused %d rows with %d tower calls, want %d with %d (checkpoint restored at %d, declined %q)", name,
				gen.PrefillReused, towerCalls, wantReused, wantTower, gen.CheckpointRestored, gen.CheckpointDeclined)
		}
		cold, cg := run(gpuM, ids, imgs)
		if cg.PrefillReused != 0 {
			t.Fatalf("%s: sent again, it reused %d rows; the comparison needs a whole-prompt prefill", name, cg.PrefillReused)
		}
		if !slices.Equal(got, cold) {
			t.Errorf("%s: resumed continuation %v, whole-prompt prefill's %v", name, got, cold)
		}
		t.Logf("%s: %d rows, reused %d, %d tower calls; %v", name, len(ids), gen.PrefillReused, wantTower, got)
		return got
	}

	img1 := image{pos: g.ImageStart, hash: 0xfeed}
	p1 := slices.Concat(g.InputIDs, text(1, 64))
	turn("turn 1", p1, []image{img1}, 0, 1)
	p2 := slices.Concat(p1, text(2, 2), text(3, 64)) // a reply other than the one generated, then a new message
	turn("turn 2", p2, []image{img1}, len(p1), 0)
	img2 := image{pos: len(p2) + 40, hash: 0xbeef}
	p3 := slices.Concat(p2, text(4, 40), slices.Repeat([]int{g.ImageToken}, g.NImageTokens), text(5, 64))
	gen3 := turn("turn 3, a second image", p3, []image{img1, img2}, len(p2), 1)
	// A strict extension: turn 3's prompt, the reply exactly as generated, and more text. The live state goes on, with no restore.
	p4 := slices.Concat(p3, gen3, text(6, 64)) // all four turns within the fixture's 512 positions
	turn("turn 4, a strict extension", p4, []image{img1, img2}, len(p3)+len(gen3), 0)
}

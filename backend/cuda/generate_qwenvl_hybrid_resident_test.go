//go:build cuda && goinfer_testhooks

package cuda

import (
	"context"
	"encoding/json"
	"fmt"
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
	// The whole-prompt references run on a model of their own, so the conversation's resident state and checkpoint are each turn's
	// own: every resume restores what the turn before it saved, after a resumed prefill of its own.
	coldM, err := decoder.Load(path, decoder.Options{Backend: "cuda", Quant: "int4", ResidentContext: 4096})
	if err != nil {
		t.Fatalf("load (cuda, reference): %v", err)
	}
	defer coldM.Close()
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
	refs := 0
	readOnly := false
	run := func(m *decoder.Model, ids []int, imgs []image) ([]int, *decoder.Generation) {
		t.Helper()
		ctx := context.Background()
		if readOnly && m == gpuM { // a client's side request: it reads the conversation's cache and must leave it as it found it
			ctx = decoder.WithKVScope(ctx, decoder.KVScope{ReadOnly: true})
		}
		if m == coldM { // a namespace of its own each time: the reference reuses nothing, and leaves the conversation's slot alone
			refs++
			ctx = decoder.WithKVScope(ctx, decoder.KVScope{Namespace: fmt.Sprintf("reference %d", refs)})
		}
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
		stream, gen := m.GenerateQwenVLDeepstackSpans(ctx, ids, spans, features, grids, merge, g.ImageToken, 8, decoder.SamplingParams{})
		var out []int
		for id := range stream {
			out = append(out, id)
		}
		if e := gen.Err(); e != nil {
			t.Fatalf("generation: %v", e)
		}
		return out, gen
	}
	// Each turn runs as the conversation's next turn, resumed where it can be, and on the reference model prefilled whole; the two
	// continuations must be the same tokens. restoredAt is where the turn must restore a checkpoint (0: none, the live state or a
	// cold prefill), and every turn saves one for the next.
	turn := func(name string, ids []int, imgs []image, wantReused, wantTower, restoredAt int) []int {
		t.Helper()
		towerCalls = 0
		got, gen := run(gpuM, ids, imgs)
		calls := towerCalls
		if !gen.ImgPrefillResident {
			t.Fatalf("%s: not the resident prefill (%s)", name, gen.ImgPrefillDecline)
		}
		if gen.PrefillReused != wantReused || calls != wantTower || gen.CheckpointRestored != restoredAt || !gen.CheckpointSaved {
			t.Errorf("%s: reused %d rows with %d tower calls, checkpoint restored at %d (declined %q), saved %v; want %d, %d, %d, saved",
				name, gen.PrefillReused, calls, gen.CheckpointRestored, gen.CheckpointDeclined, gen.CheckpointSaved, wantReused, wantTower, restoredAt)
		}
		cold, cg := run(coldM, ids, imgs)
		if cg.PrefillReused != 0 || !cg.ImgPrefillResident {
			t.Fatalf("%s: the reference reused %d rows (resident %v); it must prefill whole on the resident", name, cg.PrefillReused, cg.ImgPrefillResident)
		}
		if !slices.Equal(got, cold) {
			t.Errorf("%s: resumed continuation %v, whole-prompt prefill's %v", name, got, cold)
		}
		t.Logf("%s: %d rows, reused %d, restored at %d, %d tower calls; %v", name, len(ids), gen.PrefillReused, gen.CheckpointRestored, calls, got)
		return got
	}

	img1 := image{pos: g.ImageStart, hash: 0xfeed}
	p1 := slices.Concat(g.InputIDs, text(1, 64))
	turn("turn 1", p1, []image{img1}, 0, 1, 0)
	p2 := slices.Concat(p1, text(2, 2), text(3, 64)) // a reply other than the one generated, then a new message
	turn("turn 2", p2, []image{img1}, len(p1), 0, len(p1))
	// A read-only side request (a client's next-message suggestion): turn 2's prompt, a reply, and an ask the next turn never
	// carries. It restores turn 2's checkpoint and saves none, so turn 3 below still restores at the end of turn 2's prompt and
	// matches its whole-prompt reference; a side request that saved its own state past the ask would leave turn 3 nothing to resume.
	readOnly = true
	pS := slices.Concat(p2, text(7, 2), text(8, 30))
	gotS, genS := run(gpuM, pS, []image{img1})
	readOnly = false
	if !genS.ImgPrefillResident || genS.PrefillReused != len(p2) || genS.CheckpointRestored != len(p2) || genS.CheckpointSaved {
		t.Errorf("read-only side request: resident %v, reused %d, restored at %d, saved %v; want resident, %d, %d, not saved",
			genS.ImgPrefillResident, genS.PrefillReused, genS.CheckpointRestored, genS.CheckpointSaved, len(p2), len(p2))
	}
	if coldS, _ := run(coldM, pS, []image{img1}); !slices.Equal(gotS, coldS) {
		t.Errorf("read-only side request: %v, whole-prompt prefill's %v", gotS, coldS)
	}
	img2 := image{pos: len(p2) + 40, hash: 0xbeef}
	p3 := slices.Concat(p2, text(4, 40), slices.Repeat([]int{g.ImageToken}, g.NImageTokens), text(5, 64))
	gen3 := turn("turn 3, a second image", p3, []image{img1, img2}, len(p2), 1, len(p2))
	// A strict extension: turn 3's prompt, the reply exactly as generated, and more text. The live state goes on, with no restore.
	p4 := slices.Concat(p3, gen3, text(6, 64)) // all four turns within the fixture's 512 positions
	turn("turn 4, a strict extension", p4, []image{img1, img2}, len(p3)+len(gen3), 0, 0)
}

// TestGenerateQwenVL_hybridImageTurnResumesAtKeep: a thinking template's next turn does not render the last prompt's generation tail
// back, so it parts from the prompt a few tokens before its end, where the scope's Keep says. An image turn saves its checkpoint at
// Keep's cut, not at the prompt's end, so that next turn restores there: it runs no tower, prefills from the cut, and its greedy tokens
// are the same prompt's from a cold prefill. A cut needs a prompt past the snapshot minimum (2048 rows), more than the tiny fixture's
// positions, so this runs on qwen3.5-0.8b (a GGUF or a checkpoint folder), with features of the right width standing in for a tower:
//
//	GOINFER_QWEN35_08B=qwen3.5-0.8b go test -tags 'cuda goinfer_testhooks' -run HybridImageTurnResumesAtKeep .
func TestGenerateQwenVL_hybridImageTurnResumesAtKeep(t *testing.T) {
	requireCUDADevice(t)
	path := os.Getenv("GOINFER_QWEN35_08B")
	if path == "" {
		t.Skip("GOINFER_QWEN35_08B is not set")
	}
	m, err := decoder.Load(path, decoder.Options{Backend: "cuda", Quant: "int4", RequireBackend: true, ResidentContext: 4096,
		Knobs: &decoder.Knobs{"GOINFER_PREFILL_CHUNK": "256"}, KVHostBytes: 1 << 30})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer m.Close()
	r := mustResident(t, m)
	if !r.HybridMRoPEPrefill() || r.RecurrentCheckpointBytes() <= 0 {
		t.Skip("the resident has no hybrid m-RoPE prefill or keeps no recurrent checkpoint on this build")
	}
	tailMin := max(8, r.PrefillTailMinRows()) // the decoder's final-pass minimum, or the resident's when larger
	hidden, _, _, _, _, _, vocab := m.Dims()
	imageToken := vocab - 1
	text := func(seed, n int) []int {
		ids := make([]int, n)
		for i := range ids {
			ids[i] = (seed + i*53 + 11) % (vocab - 1)
		}
		return ids
	}
	const side = 16
	feats := make([]float32, side*side*hidden)
	for i := range feats {
		feats[i] = float32(i%193)/193*0.05 - 0.025
	}
	towerCalls := 0
	ns := ""
	turn := func(name string, ids []int, imgPos, keep, wantReused int) []int {
		t.Helper()
		sc := decoder.KVScope{Keep: keep, Namespace: ns}
		if keep < 0 { // the reference: a namespace of its own, so it prefills whole and leaves the conversation's slot alone
			sc = decoder.KVScope{Namespace: "reference " + ns}
		}
		ctx := decoder.WithKVScope(t.Context(), sc)
		features := func() ([]float32, [][]float32, error) { towerCalls++; return feats, nil, nil }
		toks, g := m.GenerateQwenVLDeepstackSpans(ctx, ids, []decoder.ImageSpan{{Pos: imgPos, Len: side * side, Hash: 0x51}}, features,
			[][3]int{{1, 2 * side, 2 * side}}, 2, imageToken, 8, decoder.SamplingParams{})
		var out []int
		for tok := range toks {
			out = append(out, tok)
		}
		if err := g.Err(); err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if !g.ImgPrefillResident || g.PrefillReused != wantReused {
			t.Errorf("%s: resident %v (%s), reused %d, want %d", name, g.ImgPrefillResident, g.ImgPrefillDecline, g.PrefillReused, wantReused)
		}
		t.Logf("%s: %d rows, keep %d, reused %d; %v", name, len(ids), keep, g.PrefillReused, out)
		return out
	}
	block := slices.Repeat([]int{imageToken}, side*side)
	p1 := slices.Concat(text(1, 100), block, text(2, 2300), text(3, 4)) // the last 4 tokens: the generation tail
	keep := len(p1) - 4
	turn("turn 1", p1, 100, keep, 0)
	p2 := slices.Concat(p1[:keep], text(4, 3), text(5, 300)) // the reply rendered back, then a new message
	towerCalls = 0
	resumed := turn("turn 2, parting at Keep", p2, 100, len(p2)-4, min(keep, len(p1)-tailMin))
	if towerCalls != 0 {
		t.Errorf("turn 2 ran the tower %d times over an image the slot holds", towerCalls)
	}
	if cold := turn("turn 2, whole-prompt reference", p2, 100, -1, 0); !slices.Equal(resumed, cold) {
		t.Errorf("resumed at the cut %v, cold %v", resumed, cold)
	}

	// The image right before the generation tail, fewer rows than the final-pass minimum after it: the cut would fall inside the
	// image block, which no turn can restore, so it goes to the block's start; the next turn restores there and runs the tower once.
	ns = "image last"
	q1 := slices.Concat(text(11, 2400), block, text(13, 4))
	turn("image last, turn 1", q1, 2400, len(q1)-4, 0)
	q2 := slices.Concat(q1[:len(q1)-4], text(14, 3), text(15, 300))
	towerCalls = 0
	resumedB := turn("image last, turn 2", q2, 2400, len(q2)-4, 2400)
	if towerCalls != 1 {
		t.Errorf("image last, turn 2 ran the tower %d times, want once (the image lies past the restore)", towerCalls)
	}
	if coldB := turn("image last, reference", q2, 2400, -1, 0); !slices.Equal(resumedB, coldB) {
		t.Errorf("image last: resumed at the block's start %v, cold %v", resumedB, coldB)
	}
}

// An image turn on a Qwen3.5+ MoE hybrid (qwen3_5_moe-tiny: three Gated-DeltaNet layers, one full-attention layer, every layer's FFN
// routed) prefills and decodes on the CUDA resident, fully resident and through the expert cache with two slots of four experts, against
// the CPU at int4 over the same prompt and image features (standing in for a tower, as the fixture is text-only; its config's
// mrope_section, which a text turn never reads, is set to [2 1 1] to fit its rotary half of 4). Each arm must claim the
// hybrid m-RoPE prefill and rotate by the interleaved layout; its last-token logits after the image must be within 0.9999 cosine of the
// CPU's and drop below that with the image rows rotated as text (the plant); two turns, the second a strict extension, must take the
// resident prefill and give the CPU's greedy continuation. The expert-cache arm's logits must be bit-identical to the resident arm's,
// with misses counted.
func TestGenerateQwenVL_moeHybridResidentPrefillMatchesCPU(t *testing.T) {
	requireCUDADevice(t)
	path := moeHybridImageFixture(t)
	cpuM, err := decoder.Load(path, decoder.Options{Quant: "int4"})
	if err != nil {
		t.Fatalf("load (cpu): %v", err)
	}
	defer cpuM.Close()
	hidden, _, _, _, _, _, vocab := cpuM.Dims()
	const side, merge = 4, 2
	imageToken := vocab - 1
	text := func(seed, n int) []int {
		ids := make([]int, n)
		for i := range ids {
			ids[i] = (seed + i*53 + 11) % (vocab - 1)
		}
		return ids
	}
	feats := make([]float32, side*side*hidden)
	for i := range feats {
		feats[i] = float32((i*37)%193)/193*0.5 - 0.25
	}
	grid := [][3]int{{1, merge * side, merge * side}}
	const imgStart = 12
	ids := slices.Concat(text(1, imgStart), slices.Repeat([]int{imageToken}, side*side), text(2, 10))
	mropePos, err := decoder.MRopePositionsForTest(ids, imageToken, grid, merge)
	if err != nil {
		t.Fatal(err)
	}
	textPos, err := decoder.MRopePositionsForTest(ids, -1, nil, merge) // every row rotated as text: the plant
	if err != nil {
		t.Fatal(err)
	}
	wantLogits, err := cpuM.PrefillLogitsQwenVLForTest(context.Background(), ids, feats, imgStart, side*side, mropePos, cpuM.NewCache(len(ids)+8))
	if err != nil {
		t.Fatalf("cpu prefill: %v", err)
	}
	run := func(m *decoder.Model, ids []int) ([]int, *decoder.Generation) {
		stream, gen := m.GenerateQwenVL(context.Background(), ids, imgStart, side*side, 0xfeed,
			func() ([]float32, error) { return feats, nil }, grid, merge, imageToken, 8, decoder.SamplingParams{})
		var out []int
		for id := range stream {
			out = append(out, id)
		}
		if e := gen.Err(); e != nil {
			t.Fatalf("generation: %v", e)
		}
		return out, gen
	}
	var residentLogits []float32
	for _, arm := range []struct {
		name  string
		cache bool
	}{{"resident", false}, {"expert cache, 2 slots", true}} {
		o := decoder.Options{Backend: "cuda", Quant: "int4", ResidentContext: 512, MoECacheExperts: arm.cache}
		if arm.cache {
			o.MoECacheSlots = 2
		}
		gpuM, err := decoder.Load(path, o)
		if err != nil {
			t.Fatalf("%s: load (cuda): %v", arm.name, err)
		}
		r := mustResident(t, gpuM)
		if !r.HybridMRoPEPrefill() {
			gpuM.Close()
			t.Fatalf("%s: the resident does not claim the hybrid m-RoPE prefill for an MoE hybrid", arm.name)
		}
		if !decoder.HybridImagePrefillDeclared("cuda", true) {
			t.Errorf("%s: the resident claims an MoE hybrid's image prefill and the support table does not declare it", arm.name)
		}
		if arm.cache && (!r.cacheExperts || r.cacheSlots != 2) {
			gpuM.Close()
			t.Fatalf("%s: the expert cache did not engage with 2 slots (cacheExperts=%v, slots=%d)", arm.name, r.cacheExperts, r.cacheSlots)
		}
		if r.mropeMode != 1 {
			gpuM.Close()
			t.Fatalf("%s: m-RoPE mode %d for the interleaved Qwen3.5 layout, want 1", arm.name, r.mropeMode)
		}
		r.Reset()
		got, _, err := gpuM.ResidentMRoPEPrefillForTest(context.Background(), r, ids, feats, imgStart, side*side, mropePos)
		if err != nil {
			gpuM.Close()
			t.Fatalf("%s: resident m-RoPE prefill: %v", arm.name, err)
		}
		got = slices.Clone(got)
		c := logitCos(got, wantLogits)
		r.Reset()
		planted, _, err := gpuM.ResidentMRoPEPrefillForTest(context.Background(), r, ids, feats, imgStart, side*side, textPos)
		if err != nil {
			gpuM.Close()
			t.Fatalf("%s: resident m-RoPE prefill (plant): %v", arm.name, err)
		}
		cp := logitCos(planted, wantLogits)
		t.Logf("%s: resident vs CPU last-token logits cosine %.6f; image rows rotated as text %.6f", arm.name, c, cp)
		if c < 0.9999 {
			t.Errorf("%s: resident vs CPU last-token logits cosine %.6f < 0.9999 (same int4 weights, same image features)", arm.name, c)
		}
		if cp >= 0.9999 {
			t.Errorf("%s: the image rows rotated as text stay at cosine %.6f: the gate cannot see the image rotation", arm.name, cp)
		}
		if !arm.cache {
			residentLogits = got
		} else {
			for j := range got {
				if math.Float32bits(got[j]) != math.Float32bits(residentLogits[j]) {
					t.Errorf("%s: logit %d is %v, the resident arm's %v: the cache must not change a bit", arm.name, j, got[j], residentLogits[j])
					break
				}
			}
		}
		r.Reset()
		for turn, ids := range [][]int{ids, slices.Concat(ids, text(3, 3))} {
			want, cg := run(cpuM, ids)
			got, gg := run(gpuM, ids)
			if cg.ImgPrefillResident {
				t.Fatalf("%s, turn %d: the CPU reference reports a resident prefill", arm.name, turn+1)
			}
			if !gg.ImgPrefillResident {
				t.Fatalf("%s, turn %d: the resident prefill did not run (%s)", arm.name, turn+1, gg.ImgPrefillDecline)
			}
			if !slices.Equal(got, want) {
				t.Errorf("%s, turn %d: resident continuation %v, CPU %v", arm.name, turn+1, got, want)
			} else {
				t.Logf("%s, turn %d: %v, the CPU's", arm.name, turn+1, got)
			}
		}
		if arm.cache {
			if _, misses := r.CacheStatsForTest(); misses == 0 {
				t.Errorf("%s: the cache never missed: the arm did not exercise a copied-in expert", arm.name)
			}
		}
		gpuM.Close()
	}
}

// moeHybridImageFixture is decoder/testdata/qwen3_5_moe-tiny in a temporary directory, its weights linked and its config's mrope_section
// set to [2 1 1] (the rotary half of its 32-wide heads at partial_rotary_factor 0.25 is 4).
func moeHybridImageFixture(t *testing.T) string {
	t.Helper()
	src, err := filepath.Abs("../../decoder/testdata/qwen3_5_moe-tiny")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(src, "model.safetensors")); err != nil {
		t.Fatalf("the tracked fixture is missing: %v", err)
	}
	raw, err := os.ReadFile(filepath.Join(src, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	var cfg map[string]any
	if err := json.Unmarshal(raw, &cfg); err != nil {
		t.Fatal(err)
	}
	rp, ok := cfg["rope_parameters"].(map[string]any)
	if !ok {
		t.Fatal("the fixture's config has no rope_parameters")
	}
	rp["mrope_section"] = []int{2, 1, 1}
	dir := t.TempDir()
	out, err := json.Marshal(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), out, 0o644); err != nil {
		t.Fatal(err)
	}
	for _, f := range []string{"model.safetensors", "generation_config.json"} {
		if err := os.Symlink(filepath.Join(src, f), filepath.Join(dir, f)); err != nil {
			t.Fatal(err)
		}
	}
	return dir
}

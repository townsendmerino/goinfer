package decoder

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"testing"
)

// TestEstimateSafetensors_gptqPackFactor pins the GPTQ/AWQ pack factor (M-29) on a synthetic checkpoint: the estimator
// reads only tensor NAMES and SHAPES, so a fake .qweight with the real packed shape exercises the real path. qweight's
// on-disk shape is [in/8, out] (decoder/gptq.go: 8 4-bit codes pack into each int32); the logical matrix it
// reconstructs to is [in, out], 8x more elements than the raw shape reports. qzeros/g_idx/scales must be excluded
// entirely, not counted beside the corrected qweight price.
func TestEstimateSafetensors_gptqPackFactor(t *testing.T) {
	const in, out = 4096, 4096 // must be a multiple of 8 for the packed dims below
	dir := t.TempDir()
	fill := func(n int) []float32 {
		f := make([]float32, n)
		for i := range f {
			f[i] = float32(i%7) - 3
		}
		return f
	}
	writeSafetensors(t, filepath.Join(dir, "model.safetensors"), map[string]stTensor{
		"model.layers.0.self_attn.q_proj.qweight": {[]int{in / 8, out}, fill((in / 8) * out)},
		"model.layers.0.self_attn.q_proj.qzeros":  {[]int{32, out / 8}, fill(32 * (out / 8))},
		"model.layers.0.self_attn.q_proj.scales":  {[]int{32, out}, fill(32 * out)},
		"model.layers.0.self_attn.q_proj.g_idx":   {[]int{in}, fill(in)},
	})

	const q = quantInt4
	got := estimateSafetensorsWeightBytes(dir, q)

	// Expected: ONLY the (pack-corrected) qweight contributes, priced at quantInt4's bytes/elem —
	// qzeros/g_idx/scales must contribute ZERO, not their own (wrongly-priced) element counts.
	want := int64(quantBytesPerElem(q) * float64(in) * float64(out))
	if got != want {
		t.Errorf("estimateSafetensorsWeightBytes = %d, want %d (in*out=%d elements at quantInt4's "+
			"rate — pack-factor-corrected qweight only, qzeros/g_idx/scales excluded)", got, want, in*out)
	}
}

// TestEstimateSafetensors_visionTowerPricedAtF32 (M-29): a bundled multimodal checkpoint's vision_tower.* and
// multi_modal_projector.* tensors load at their OWN precision (aikit/vision.LoadEncoder's -vision-quant knob, default
// f32), not the text model's quant. decoder/weights.go's text loader never requests these names, but the estimator walks
// every tensor in the metadata and must recognise them explicitly or they are priced at the text quant's rate.
func TestEstimateSafetensors_visionTowerPricedAtF32(t *testing.T) {
	const dim = 1024
	dir := t.TempDir()
	fill := func(n int) []float32 {
		f := make([]float32, n)
		for i := range f {
			f[i] = float32(i%7) - 3
		}
		return f
	}
	writeSafetensors(t, filepath.Join(dir, "model.safetensors"), map[string]stTensor{
		"model.layers.0.self_attn.q_proj.weight": {[]int{dim, dim}, fill(dim * dim)},
		"vision_tower.blocks.0.attn.qkv.weight":  {[]int{dim, dim}, fill(dim * dim)},
		"multi_modal_projector.linear.weight":    {[]int{dim, dim}, fill(dim * dim)},
	})

	const q = quantInt4
	got := estimateSafetensorsWeightBytes(dir, q)
	want := int64(quantBytesPerElem(q)*float64(dim*dim)) + 2*int64(4*float64(dim*dim)) // text at quant, both vision tensors at f32
	if got != want {
		t.Errorf("estimateSafetensorsWeightBytes = %d, want %d (text tensor at quantInt4's rate, "+
			"vision_tower/multi_modal_projector tensors at f32 regardless of the text quant)", got, want)
	}
}

// TestEstimateSafetensors_qwen4PagedNgramTableNotResident: a Qwen 4 load copies a small PLE n-gram table into RAM and leaves
// a large or sharded one on the mapping (weights_qwen4.go), so the estimate prices a paged table at no resident bytes and a
// small one at the matrix rate. Shape-only, on synthetic checkpoints with the tiny Qwen 4 config.
func TestEstimateSafetensors_qwen4PagedNgramTableNotResident(t *testing.T) {
	cfg, err := os.ReadFile("testdata/qwen4-moe-tiny/config.json")
	if err != nil {
		t.Fatal(err)
	}
	const dim, cols = 64, 16
	const pre = "model.layers.1.ple.ple_embedding."
	proj := stTensor{[]int{dim, dim}, make([]float32, dim*dim)}
	table := func(rows int) stTensor { return stTensor{[]int{rows, cols}, make([]float32, rows*cols)} }
	bigRows := 4*1024*1024/cols + 1 // one row over the loader's in-memory limit
	for _, c := range []struct {
		name      string
		tensors   map[string]stTensor
		tableElem int // elements priced at the matrix rate
	}{
		{"single table over the limit", map[string]stTensor{pre + "ngram_embedding.weight": table(bigRows)}, 0},
		{"released shard_<k> blocks", map[string]stTensor{pre + "ngram_embedding.shard_0.weight": table(8), pre + "ngram_embedding.shard_1.weight": table(8)}, 0},
		{"ngram_embedding_parts blocks", map[string]stTensor{pre + "ngram_embedding_parts.0.weight": table(8), pre + "ngram_embedding_parts.1.weight": table(8)}, 0},
		{"single table under the limit", map[string]stTensor{pre + "ngram_embedding.weight": table(304)}, 304 * cols},
	} {
		t.Run(c.name, func(t *testing.T) {
			dir := t.TempDir()
			if err := os.WriteFile(filepath.Join(dir, "config.json"), cfg, 0o644); err != nil {
				t.Fatal(err)
			}
			c.tensors["model.layers.0.self_attn.q_proj.weight"] = proj
			writeSafetensors(t, filepath.Join(dir, "model.safetensors"), c.tensors)
			got := estimateSafetensorsWeightBytes(dir, quantNone)
			if want := int64(4 * (dim*dim + c.tableElem)); got != want {
				t.Errorf("estimateSafetensorsWeightBytes = %d, want %d (the projection at f32, %d n-gram table elements resident)",
					got, want, c.tableElem)
			}
		})
	}
}

// TestFitEstimate_qwen4ShardedTableAgreesWithLoad drives the same rule through the loader: the tiny Qwen 4 fixture, and a copy
// whose n-gram table is split into two shard_<k> blocks, so the load pages it. The estimate must move by exactly what the
// load's resident accounting moves by.
func TestFitEstimate_qwen4ShardedTableAgreesWithLoad(t *testing.T) {
	const src = "testdata/qwen4-moe-tiny"
	const mono = "model.layers.1.ple.ple_embedding.ngram_embedding.weight"
	dir := t.TempDir()
	cfg, err := os.ReadFile(filepath.Join(src, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), cfg, 0o644); err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(filepath.Join(src, "model.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	n := binary.LittleEndian.Uint64(raw)
	var hdr map[string]json.RawMessage
	if err := json.Unmarshal(raw[8:8+n], &hdr); err != nil {
		t.Fatal(err)
	}
	var tab struct {
		DType   string `json:"dtype"`
		Shape   []int  `json:"shape"`
		Offsets [2]int `json:"data_offsets"`
	}
	if err := json.Unmarshal(hdr[mono], &tab); err != nil || tab.DType != "F32" || len(tab.Shape) != 2 || tab.Shape[0]%2 != 0 {
		t.Fatalf("fixture table %s: %+v (%v), want an even-row F32 matrix", mono, tab, err)
	}
	delete(hdr, mono)
	half, mid := tab.Shape[0]/2, (tab.Offsets[0]+tab.Offsets[1])/2
	for k, off := range [][2]int{{tab.Offsets[0], mid}, {mid, tab.Offsets[1]}} {
		tab.Shape, tab.Offsets = []int{half, tab.Shape[1]}, off
		b, _ := json.Marshal(tab)
		hdr[fmt.Sprintf("model.layers.1.ple.ple_embedding.ngram_embedding.shard_%d.weight", k)] = b
	}
	h, _ := json.Marshal(hdr)
	out := binary.LittleEndian.AppendUint64(nil, uint64(len(h)))
	out = append(append(out, h...), raw[8+n:]...)
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), out, 0o644); err != nil {
		t.Fatal(err)
	}

	gap := func(path string) (est, resident int64) {
		m, err := Load(path, Options{Backend: "cpu"})
		if err != nil {
			t.Fatalf("Load(%s): %v", path, err)
		}
		defer m.Close()
		if ple := m.w.Arch.Qwen4Head.Layers[1].PLE; path == dir && (ple == nil || len(ple.DiskShards) != 2 || ple.NgramTable != nil) {
			t.Fatalf("the sharded copy did not page its table: %+v", ple)
		}
		return estimateSafetensorsWeightBytes(path, quantNone), m.ResidentWeightBytes()
	}
	estM, resM := gap(src)
	estS, resS := gap(dir)
	if estM-estS != resM-resS || resM == resS {
		t.Errorf("paging the table moved the resident bytes by %d and the estimate by %d; want equal and non-zero",
			resM-resS, estM-estS)
	}
}

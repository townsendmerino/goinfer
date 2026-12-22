package vision

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"
)

func TestMuseGlimmerVisionEncoder_forwardShapesAndDeterminism(t *testing.T) {
	dir := t.TempDir()
	const (
		h       = 32
		inter   = 64
		nH      = 4
		nL      = 2
		pSize   = 4
		pTemp   = 2
		posSide = 4
		merge   = 2
		projH   = 40
		textH   = 48
	)
	cfgJSON := `{
		"model_type": "muse_glimmer",
		"out_hidden_size": 128,
		"projector_hidden_size": 40,
		"projector_hidden_act": "gelu",
		"vision_config": {
			"patch_size": 4,
			"pos_emb_height": 4,
			"pos_emb_width": 4,
			"num_attention_heads": 4,
			"num_hidden_layers": 2,
			"hidden_size": 32,
			"intermediate_size": 64,
			"hidden_act": "gelu",
			"patch_temporal": 2,
			"merge_size": 2,
			"layer_norm_eps": 1e-5,
			"layer_types": ["window_attention", "full_attention"],
			"rope_parameters": {"rope_theta": 10000.0}
		},
		"text_config": {"hidden_size": 48, "rms_norm_eps": 1e-6}
	}`
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(cfgJSON), 0o644); err != nil {
		t.Fatal(err)
	}

	type entry struct {
		name  string
		shape []int
		data  []float32
	}
	var entries []entry
	seed := 1
	add := func(name string, shape ...int) {
		n := 1
		for _, d := range shape {
			n *= d
		}
		data := make([]float32, n)
		for i := range data {
			data[i] = float32(((i*17+seed*13)%29)-14) * 0.02
		}
		seed++
		entries = append(entries, entry{name: name, shape: shape, data: data})
	}
	patchDim := pTemp * 3 * pSize * pSize
	add("vision_tower.patch_embedder.patch_embedding.weight", h, patchDim)
	add("vision_tower.patch_embedder.position_embedding_table.weight", posSide*posSide, h)
	add("vision_tower.ln_pre.weight", h)
	add("vision_tower.ln_pre.bias", h)
	for i := range nL {
		lp := "vision_tower.layers." + string(rune('0'+i)) + "."
		add(lp+"norm1.weight", h)
		add(lp+"norm1.bias", h)
		add(lp+"norm2.weight", h)
		add(lp+"norm2.bias", h)
		add(lp+"attn.q_proj.weight", h, h)
		add(lp+"attn.q_proj.bias", h)
		add(lp+"attn.k_proj.weight", h, h)
		add(lp+"attn.k_proj.bias", h)
		add(lp+"attn.v_proj.weight", h, h)
		add(lp+"attn.v_proj.bias", h)
		add(lp+"attn.proj.weight", h, h)
		add(lp+"attn.proj.bias", h)
		add(lp+"mlp.fc1.weight", inter, h)
		add(lp+"mlp.fc1.bias", inter)
		add(lp+"mlp.fc2.weight", h, inter)
		add(lp+"mlp.fc2.bias", h)
	}
	add("vision_tower.ln_post.weight", h)
	add("vision_tower.ln_post.bias", h)
	add("vision_adapter.fc1.weight", projH, h*merge*merge)
	add("vision_adapter.fc2.weight", projH, projH)
	add("vision_projection.weight", textH, projH)

	header := make(map[string]any, len(entries))
	offset := 0
	for _, e := range entries {
		nbytes := len(e.data) * 4
		header[e.name] = map[string]any{
			"dtype":        "F32",
			"shape":        e.shape,
			"data_offsets": [2]int{offset, offset + nbytes},
		}
		offset += nbytes
	}
	hdrBytes, _ := json.Marshal(header)
	buf := make([]byte, 8+len(hdrBytes)+offset)
	binary.LittleEndian.PutUint64(buf[:8], uint64(len(hdrBytes)))
	copy(buf[8:], hdrBytes)
	pos := 8 + len(hdrBytes)
	for _, e := range entries {
		for _, v := range e.data {
			binary.LittleEndian.PutUint32(buf[pos:pos+4], math.Float32bits(v))
			pos += 4
		}
	}
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), buf, 0o644); err != nil {
		t.Fatal(err)
	}

	enc, err := LoadMuseGlimmerVisionEncoder(dir)
	if err != nil {
		t.Fatalf("LoadMuseGlimmerVisionEncoder: %v", err)
	}
	defer enc.Close()

	// Test multi-window non-square grid (1, 6, 4) -> 24 patches -> 6 merged tokens x 48.
	grids := [][3]int{{1, 6, 4}}
	patches := make([]float32, 24*patchDim)
	for i := range patches {
		patches[i] = float32((i%23)-11) * 0.05
	}
	out1, err := enc.Forward(patches, grids)
	if err != nil {
		t.Fatalf("Forward: %v", err)
	}
	if len(out1) != 6*textH {
		t.Fatalf("len(out) = %d, want %d", len(out1), 6*textH)
	}
	for i, v := range out1 {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("out[%d] = %v", i, v)
		}
	}
	out2, err := enc.Forward(patches, grids)
	if err != nil {
		t.Fatalf("Forward 2: %v", err)
	}
	for i := range out1 {
		if out1[i] != out2[i] {
			t.Fatalf("non-deterministic at %d: %v vs %v", i, out1[i], out2[i])
		}
	}
}

func TestMuseGlimmerVisionEncoder_oracleEnv(t *testing.T) {
	dir := os.Getenv("GOINFER_MUSE_VISION_ORACLE_DIR")
	if dir == "" {
		t.Skip("set GOINFER_MUSE_VISION_ORACLE_DIR to run PyTorch oracle parity check")
	}
	enc, err := LoadMuseGlimmerVisionEncoder(dir)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer enc.Close()
	readF32 := func(name string) []float32 {
		b, err := os.ReadFile(filepath.Join(dir, name))
		if err != nil {
			t.Fatal(err)
		}
		out := make([]float32, len(b)/4)
		for i := range out {
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[i*4:]))
		}
		return out
	}
	pv := readF32("pv.bin")
	want := readF32("want.bin")
	got, err := enc.Forward(pv, [][3]int{{1, 6, 4}, {1, 4, 6}})
	if err != nil {
		t.Fatalf("Forward: %v", err)
	}
	if len(got) != len(want) {
		t.Fatalf("len(got)=%d != len(want)=%d", len(got), len(want))
	}
	maxDiff := 0.0
	for i := range got {
		d := math.Abs(float64(got[i] - want[i]))
		if d > maxDiff {
			maxDiff = d
		}
	}
	t.Logf("MuseGlimmerVision vs PyTorch (2 non-square multi-window images, %d values): max_abs_diff=%.3e", len(got), maxDiff)
	if maxDiff > 1e-4 {
		t.Fatalf("max_abs_diff %.3e > 1e-4", maxDiff)
	}
}

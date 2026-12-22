package vision

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"
)

func TestLlama4VisionEncoder_forwardShapesAndDeterminism(t *testing.T) {
	dir := t.TempDir()
	const (
		h     = 32
		inter = 64
		nH    = 4
		nL    = 2
		imgS  = 16
		pSize = 4
		grid  = imgS / pSize // 4
		nP    = grid*grid + 1
		shufC = h * 4 // ratio=0.5
		projH = 40
		textH = 48
	)
	cfgJSON := `{
		"model_type": "llama4",
		"vision_config": {
			"image_size": 16,
			"patch_size": 4,
			"num_channels": 3,
			"hidden_size": 32,
			"intermediate_size": 64,
			"num_attention_heads": 4,
			"num_hidden_layers": 2,
			"pixel_shuffle_ratio": 0.5,
			"projector_input_dim": 40,
			"projector_output_dim": 40,
			"vision_output_dim": 40,
			"rope_theta": 10000.0
		},
		"text_config": {"hidden_size": 48}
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
			data[i] = float32(((i*19+seed*11)%29)-14) * 0.02
		}
		seed++
		entries = append(entries, entry{name: name, shape: shape, data: data})
	}

	const pfx = "vision_model."
	add(pfx+"patch_embedding.linear.weight", h, 3*pSize*pSize)
	add(pfx+"class_embedding", h)
	add(pfx+"positional_embedding_vlm", nP, h)
	add(pfx+"layernorm_pre.weight", h)
	add(pfx+"layernorm_pre.bias", h)
	for i := range nL {
		lp := pfx + "model.layers." + string(rune('0'+i)) + "."
		add(lp+"input_layernorm.weight", h)
		add(lp+"input_layernorm.bias", h)
		add(lp+"post_attention_layernorm.weight", h)
		add(lp+"post_attention_layernorm.bias", h)
		add(lp+"self_attn.q_proj.weight", h, h)
		add(lp+"self_attn.q_proj.bias", h)
		add(lp+"self_attn.k_proj.weight", h, h)
		add(lp+"self_attn.k_proj.bias", h)
		add(lp+"self_attn.v_proj.weight", h, h)
		add(lp+"self_attn.v_proj.bias", h)
		add(lp+"self_attn.o_proj.weight", h, h)
		add(lp+"self_attn.o_proj.bias", h)
		add(lp+"mlp.fc1.weight", inter, h)
		add(lp+"mlp.fc1.bias", inter)
		add(lp+"mlp.fc2.weight", h, inter)
		add(lp+"mlp.fc2.bias", h)
	}
	add(pfx+"layernorm_post.weight", h)
	add(pfx+"layernorm_post.bias", h)
	add(pfx+"vision_adapter.mlp.fc1.weight", projH, shufC)
	add(pfx+"vision_adapter.mlp.fc2.weight", projH, projH)
	add("multi_modal_projector.linear_1.weight", textH, projH)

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

	enc, err := LoadLlama4VisionEncoder(dir)
	if err != nil {
		t.Fatalf("LoadLlama4VisionEncoder: %v", err)
	}
	defer enc.Close()

	pixels := make([]float32, 2*3*imgS*imgS)
	for i := range pixels {
		pixels[i] = float32((i%23)-11) * 0.05
	}
	out1, err := enc.Forward(pixels, 2)
	if err != nil {
		t.Fatalf("Forward: %v", err)
	}
	wantLen := 2 * (grid / 2) * (grid / 2) * textH
	if len(out1) != wantLen {
		t.Fatalf("len(out) = %d, want %d", len(out1), wantLen)
	}
	out2, err := enc.Forward(pixels, 2)
	if err != nil {
		t.Fatalf("Forward 2: %v", err)
	}
	for i := range out1 {
		if out1[i] != out2[i] {
			t.Fatalf("non-deterministic at %d", i)
		}
	}
}

func TestLlama4VisionEncoder_oracleEnv(t *testing.T) {
	dir := os.Getenv("GOINFER_LLAMA4_VISION_ORACLE_DIR")
	if dir == "" {
		t.Skip("set GOINFER_LLAMA4_VISION_ORACLE_DIR to run PyTorch oracle parity check")
	}
	enc, err := LoadLlama4VisionEncoder(dir)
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
	got, err := enc.Forward(pv, 2)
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
	t.Logf("Llama4Vision vs PyTorch (2 tiles, %d values): max_abs_diff=%.3e", len(got), maxDiff)
	if maxDiff > 1e-4 {
		t.Fatalf("max_abs_diff %.3e > 1e-4", maxDiff)
	}
}

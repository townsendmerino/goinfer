package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestBatch13_BenchPromptsCalibrate(t *testing.T) {
	// Pretend tokenizer yields 1 token per word + 10 for instruction.
	res, err := bpcCalibrate([]int{128, 512}, 1.0, func(text string) (int, error) {
		before, _, _ := strings.Cut(text, bpcInstruction)
		words := len(strings.Fields(before))
		return words + 10, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	for _, target := range []int{128, 512} {
		pair := res[target]
		if pair[1] < target-3 || pair[1] > target+3 {
			t.Fatalf("depth %d calibrated to %v", target, pair)
		}
	}
}

func writeTestGGUFWithTensors(t *testing.T, path string, arch string, nLayers uint32, perLayer []uint32, tensors []struct {
	name string
	data []byte
}) {
	t.Helper()
	var hdr bytes.Buffer
	hdr.WriteString("GGUF")
	_ = binary.Write(&hdr, binary.LittleEndian, uint32(3))
	_ = binary.Write(&hdr, binary.LittleEndian, uint64(len(tensors)))
	nKV := uint64(2)
	if len(perLayer) > 0 {
		nKV++
	}
	_ = binary.Write(&hdr, binary.LittleEndian, nKV)
	ggufPutString(&hdr, "general.architecture")
	_ = binary.Write(&hdr, binary.LittleEndian, uint32(8))
	ggufPutString(&hdr, arch)

	ggufPutString(&hdr, arch+".block_count")
	_ = binary.Write(&hdr, binary.LittleEndian, uint32(4))
	_ = binary.Write(&hdr, binary.LittleEndian, nLayers)

	if len(perLayer) > 0 {
		ggufPutString(&hdr, arch+".head_count_kv")
		_ = binary.Write(&hdr, binary.LittleEndian, uint32(9))
		_ = binary.Write(&hdr, binary.LittleEndian, uint32(4))
		_ = binary.Write(&hdr, binary.LittleEndian, uint64(len(perLayer)))
		for _, v := range perLayer {
			_ = binary.Write(&hdr, binary.LittleEndian, v)
		}
	}

	const align = int64(32)
	var off int64
	for _, ts := range tensors {
		ggufPutString(&hdr, ts.name)
		_ = binary.Write(&hdr, binary.LittleEndian, uint32(1))
		_ = binary.Write(&hdr, binary.LittleEndian, uint64(len(ts.data)))
		_ = binary.Write(&hdr, binary.LittleEndian, uint32(0)) // F32
		_ = binary.Write(&hdr, binary.LittleEndian, uint64(off))
		off += ((int64(len(ts.data)) + align - 1) / align) * align
	}
	if pad := (align - int64(hdr.Len())%align) % align; pad > 0 {
		hdr.Write(make([]byte, pad))
	}
	var full bytes.Buffer
	full.Write(hdr.Bytes())
	for _, ts := range tensors {
		full.Write(ts.data)
		if pad := (align - int64(len(ts.data))%align) % align; pad > 0 {
			full.Write(make([]byte, pad))
		}
	}
	if err := os.WriteFile(path, full.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestBatch13_GGUFSameWeightsAndSlice(t *testing.T) {
	dir := t.TempDir()
	aPath := filepath.Join(dir, "a.gguf")
	bPath := filepath.Join(dir, "b.gguf")
	t0 := bytes.Repeat([]byte{0x11}, 32)
	t1 := bytes.Repeat([]byte{0x22}, 32)
	t2 := bytes.Repeat([]byte{0x33}, 32)
	emb := bytes.Repeat([]byte{0x44}, 32)
	writeTestGGUFWithTensors(t, aPath, "qwen2", 3, []uint32{4, 8, 12}, []struct {
		name string
		data []byte
	}{
		{"token_embd.weight", emb},
		{"blk.0.attn_q.weight", t0},
		{"blk.1.attn_q.weight", t1},
		{"blk.2.attn_q.weight", t2},
	})
	// Reversed tensor order -> same per-tensor weights, different container layout.
	writeTestGGUFWithTensors(t, bPath, "qwen2", 3, []uint32{4, 8, 12}, []struct {
		name string
		data []byte
	}{
		{"blk.2.attn_q.weight", t2},
		{"blk.1.attn_q.weight", t1},
		{"blk.0.attn_q.weight", t0},
		{"token_embd.weight", emb},
	})
	ha, err := ggufPerTensorMD5(aPath)
	if err != nil {
		t.Fatal(err)
	}
	hb, err := ggufPerTensorMD5(bPath)
	if err != nil {
		t.Fatal(err)
	}
	if len(ha) != 4 || len(hb) != 4 {
		t.Fatalf("len(ha)=%d len(hb)=%d", len(ha), len(hb))
	}
	for k, va := range ha {
		if hb[k].MD5 != va.MD5 {
			t.Fatalf("tensor %s MD5 mismatch: %s vs %s", k, va.MD5, hb[k].MD5)
		}
	}

	// Slice layers 0 and 2 (renumbered to 0 and 1).
	slicedPath := filepath.Join(dir, "sliced.gguf")
	if err := sliceGGUFLayers(aPath, slicedPath, "0,2"); err != nil {
		t.Fatal(err)
	}
	hs, err := ggufPerTensorMD5(slicedPath)
	if err != nil {
		t.Fatal(err)
	}
	if len(hs) != 3 {
		t.Fatalf("sliced tensor count = %d, want 3", len(hs))
	}
	if hs["blk.0.attn_q.weight"].MD5 != ha["blk.0.attn_q.weight"].MD5 {
		t.Fatalf("blk.0 mismatch after slice")
	}
	if hs["blk.1.attn_q.weight"].MD5 != ha["blk.2.attn_q.weight"].MD5 {
		t.Fatalf("blk.1 (renumbered from blk.2) mismatch after slice")
	}
}

func TestBatch13_ShardAndSliceSafetensors(t *testing.T) {
	dir := t.TempDir()
	src := filepath.Join(dir, "src")
	if err := os.MkdirAll(src, 0o755); err != nil {
		t.Fatal(err)
	}
	cfg := map[string]any{
		"num_hidden_layers": 3,
		"layer_types":       []string{"full", "sliding", "full"},
		"mlp_only_layers":   []int{0, 2},
	}
	cb, _ := json.Marshal(cfg)
	if err := os.WriteFile(filepath.Join(src, "config.json"), cb, 0o644); err != nil {
		t.Fatal(err)
	}

	// Build a minimal model.safetensors with 4 tensors.
	rawPath := filepath.Join(dir, "raw.bin")
	raw := bytes.Repeat([]byte{0x5A}, 64)
	if err := os.WriteFile(rawPath, raw, 0o644); err != nil {
		t.Fatal(err)
	}
	entries := []stSliceEntry{
		{Name: "model.embed_tokens.weight", DType: "F32", Shape: []int{4}, Src: rawPath, AbsOff: 0, Len: 16},
		{Name: "model.layers.0.self_attn.weight", DType: "F32", Shape: []int{4}, Src: rawPath, AbsOff: 16, Len: 16},
		{Name: "model.layers.1.self_attn.weight", DType: "F32", Shape: []int{4}, Src: rawPath, AbsOff: 32, Len: 16},
		{Name: "model.layers.2.self_attn.weight", DType: "F32", Shape: []int{4}, Src: rawPath, AbsOff: 48, Len: 16},
	}
	if _, err := stWriteSafetensors(filepath.Join(src, "model.safetensors"), map[string]string{"format": "pt"}, entries); err != nil {
		t.Fatal(err)
	}

	sharded := filepath.Join(dir, "sharded")
	if err := shardCheckpoint(src, sharded, 2); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(sharded, "model.safetensors.index.json")); err != nil {
		t.Fatalf("missing index: %v", err)
	}

	sliced := filepath.Join(dir, "sliced")
	if err := sliceCheckpointLayers(sharded, sliced, 2); err != nil {
		t.Fatal(err)
	}
	hdr, _, err := stReadHeader(filepath.Join(sliced, "model.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	if len(hdr) != 3 {
		t.Fatalf("sliced safetensors has %d tensors, want 3 (embed + layers 0..1)", len(hdr))
	}
	if _, ok := hdr["model.layers.2.self_attn.weight"]; ok {
		t.Fatalf("layer 2 should have been dropped")
	}
	var outCfg map[string]any
	b, err := os.ReadFile(filepath.Join(sliced, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(b, &outCfg); err != nil {
		t.Fatal(err)
	}
	if outCfg["num_hidden_layers"] != float64(2) {
		t.Fatalf("num_hidden_layers = %v, want 2", outCfg["num_hidden_layers"])
	}
}

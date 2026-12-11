package decoder

import (
	"encoding/binary"
	"encoding/json"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

// shardIndexTinyDir is a committed single-file checkpoint the test re-saves as two shards.
const shardIndexTinyDir = "testdata/granitemoe-tiny"

// writeWrongIndexShards re-saves src's model.safetensors as two shards in a temp dir, tensors alternating between them
// in name order, and writes a model.safetensors.index.json whose weight_map names the other shard for every third tensor.
// It returns the dir and how many entries name the wrong shard in each direction.
func writeWrongIndexShards(t *testing.T, src string) (dir string, wrongTo1, wrongTo2 int) {
	t.Helper()
	data, err := os.ReadFile(filepath.Join(src, "model.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	hl := binary.LittleEndian.Uint64(data[:8])
	var hdr map[string]json.RawMessage
	if err := json.Unmarshal(data[8:8+hl], &hdr); err != nil {
		t.Fatal(err)
	}
	payload := data[8+hl:]
	delete(hdr, "__metadata__")

	const s1, s2 = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"
	heads := map[string]map[string]map[string]any{s1: {}, s2: {}}
	bodies := map[string][]byte{}
	weightMap := map[string]string{}
	for i, name := range slices.Sorted(maps.Keys(hdr)) {
		var e struct {
			Dtype   string `json:"dtype"`
			Shape   []int  `json:"shape"`
			Offsets []int  `json:"data_offsets"`
		}
		if err := json.Unmarshal(hdr[name], &e); err != nil {
			t.Fatal(err)
		}
		holder, other := s1, s2
		if i%2 == 1 {
			holder, other = s2, s1
		}
		n := len(bodies[holder])
		bodies[holder] = append(bodies[holder], payload[e.Offsets[0]:e.Offsets[1]]...)
		heads[holder][name] = map[string]any{"dtype": e.Dtype, "shape": e.Shape,
			"data_offsets": []int{n, n + e.Offsets[1] - e.Offsets[0]}}
		weightMap[name] = holder
		if i%3 == 0 {
			weightMap[name] = other
			if other == s1 {
				wrongTo1++
			} else {
				wrongTo2++
			}
		}
	}

	dir = t.TempDir()
	cfg, err := os.ReadFile(filepath.Join(src, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), cfg, 0o600); err != nil {
		t.Fatal(err)
	}
	for _, s := range []string{s1, s2} {
		qwen4TinyWriteFile(t, filepath.Join(dir, s), heads[s], bodies[s])
	}
	idx, err := json.Marshal(map[string]any{"metadata": map[string]any{}, "weight_map": weightMap})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, shardIndexFile), idx, 0o600); err != nil {
		t.Fatal(err)
	}
	return dir, wrongTo1, wrongTo2
}

// TestLoad_shardIndexNamesWrongShard: a sharded checkpoint whose index names the wrong shard for some tensors, every
// tensor present in one shard, loads through Load (the mmap opener) and LoadWeightsFromFS (the fs opener), and Load's
// logits are bit-identical to the single-file checkpoint's, so each tensor resolved to its own bytes.
func TestLoad_shardIndexNamesWrongShard(t *testing.T) {
	dir, wrongTo1, wrongTo2 := writeWrongIndexShards(t, shardIndexTinyDir)
	if wrongTo1 == 0 || wrongTo2 == 0 {
		t.Fatalf("fixture names the wrong shard %d times toward shard 1 and %d toward shard 2: want both > 0", wrongTo1, wrongTo2)
	}

	want := qwen4TinyLogits(t, shardIndexTinyDir)
	got := qwen4TinyLogits(t, dir)
	if d := qwen4FirstLogitDiff(want, got); d != "" {
		t.Fatalf("sharded checkpoint with %d+%d wrong-shard index entries: logits differ from the single file: %s",
			wrongTo1, wrongTo2, d)
	}

	w, err := LoadWeightsFromFS(os.DirFS(dir), ".")
	if err != nil {
		t.Fatalf("LoadWeightsFromFS: %v", err)
	}
	if w.ST != nil {
		_ = w.ST.Close()
	}
}

package decoder

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

const (
	qwen4TinyDir       = "testdata/qwen4-moe-tiny"
	qwen4TinyNgramName = "model.layers.1.ple.ple_embedding.ngram_embedding.weight"
	qwen4TinyNgramCols = 16
	qwen4TinyNgramRows = 304
	qwen4TinyShards    = 4 // row blocks of 76: equal, so two can trade places
)

// qwen4TinyShardedCopy writes the tiny fixture to a temp dir with its n-gram table split into qwen4TinyShards equal row blocks,
// block k named name(k) (the payload is unchanged; only the header moves). Every block in skip is left out of the header.
func qwen4TinyShardedCopy(t *testing.T, name func(k int) string, skip ...int) string {
	t.Helper()
	dir := t.TempDir()
	cfg, err := os.ReadFile(filepath.Join(qwen4TinyDir, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), cfg, 0o600); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(filepath.Join(qwen4TinyDir, "model.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	hl := binary.LittleEndian.Uint64(data[:8])
	var hdr map[string]any
	if err := json.Unmarshal(data[8:8+hl], &hdr); err != nil {
		t.Fatal(err)
	}
	e, ok := hdr[qwen4TinyNgramName].(map[string]any)
	if !ok {
		t.Fatalf("no %s in the tiny fixture", qwen4TinyNgramName)
	}
	shape, offs := e["shape"].([]any), e["data_offsets"].([]any)
	if e["dtype"] != "F32" || len(shape) != 2 || shape[0].(float64) != qwen4TinyNgramRows || shape[1].(float64) != qwen4TinyNgramCols {
		t.Fatalf("%s is %v %v, want F32 [%d %d]", qwen4TinyNgramName, e["dtype"], shape, qwen4TinyNgramRows, qwen4TinyNgramCols)
	}
	delete(hdr, qwen4TinyNgramName)
	rows := qwen4TinyNgramRows / qwen4TinyShards
	blockBytes := rows * qwen4TinyNgramCols * 4
	lo := int(offs[0].(float64))
	for k := range qwen4TinyShards {
		if slices.Contains(skip, k) {
			continue
		}
		hdr[name(k)] = map[string]any{
			"dtype": "F32", "shape": []int{rows, qwen4TinyNgramCols},
			"data_offsets": []int{lo + k*blockBytes, lo + (k+1)*blockBytes},
		}
	}
	nh, err := json.Marshal(hdr)
	if err != nil {
		t.Fatal(err)
	}
	for len(nh)%8 != 0 {
		nh = append(nh, ' ')
	}
	out := binary.LittleEndian.AppendUint64(nil, uint64(len(nh)))
	out = append(append(out, nh...), data[8+hl:]...)
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), out, 0o600); err != nil {
		t.Fatal(err)
	}
	return dir
}

// qwen4TinyShardK names the tiny fixture's n-gram row block k in the released checkpoints' spelling.
func qwen4TinyShardK(k int) string {
	return fmt.Sprintf("model.layers.1.ple.ple_embedding.ngram_embedding.shard_%d.weight", k)
}

// qwen4TinyLogits loads dir on the CPU and returns the logits after every token of a fixed prompt, then of six greedy steps.
func qwen4TinyLogits(t *testing.T, dir string) [][]float32 {
	t.Helper()
	m, err := Load(dir, Options{Backend: "cpu"})
	if err != nil {
		t.Fatalf("Load(%s): %v", dir, err)
	}
	defer m.Close()
	c := m.NewCache(0)
	var all [][]float32
	step := func(id int) {
		logits, err := m.forward(id, c)
		if err != nil {
			t.Fatalf("forward(%d): %v", id, err)
		}
		all = append(all, slices.Clone(logits))
	}
	for _, id := range []int{1, 17, 42, 99, 200, 5, 63, 128, 17, 42} {
		step(id)
	}
	for range 6 {
		step(argmaxF32(all[len(all)-1]))
	}
	return all
}

// qwen4FirstLogitDiff names the first position and vocabulary index where a and b differ, or returns "".
func qwen4FirstLogitDiff(a, b [][]float32) string {
	if len(a) != len(b) {
		return fmt.Sprintf("%d positions vs %d", len(a), len(b))
	}
	for p := range a {
		for i := range a[p] {
			if a[p][i] != b[p][i] {
				return fmt.Sprintf("position %d logit %d: %g vs %g", p, i, a[p][i], b[p][i])
			}
		}
	}
	return ""
}

// TestQwen4MoeTiny_ngramShardSpellings: the tiny fixture's n-gram table, re-saved as row blocks under either sharded spelling
// (wbuild's qwen4NgramShardNames), gives bit-identical logits to the whole table. Two blocks trading names must change them,
// so the comparison sees the table.
func TestQwen4MoeTiny_ngramShardSpellings(t *testing.T) {
	want := qwen4TinyLogits(t, qwen4TinyDir)
	parts := func(k int) string {
		return fmt.Sprintf("model.layers.1.ple.ple_embedding.ngram_embedding_parts.%d.weight", k)
	}

	for _, tc := range []struct {
		label string
		name  func(int) string
	}{{"ngram_embedding.shard_<k>", qwen4TinyShardK}, {"ngram_embedding_parts.<k>", parts}} {
		if d := qwen4FirstLogitDiff(qwen4TinyLogits(t, qwen4TinyShardedCopy(t, tc.name)), want); d != "" {
			t.Errorf("%s: logits differ from the whole table at %s", tc.label, d)
		}
	}

	swapped := func(k int) string {
		switch k {
		case 0:
			return qwen4TinyShardK(1)
		case 1:
			return qwen4TinyShardK(0)
		}
		return qwen4TinyShardK(k)
	}
	if qwen4FirstLogitDiff(qwen4TinyLogits(t, qwen4TinyShardedCopy(t, swapped)), want) == "" {
		t.Error("shard_0 and shard_1 traded places and the logits did not move: the prompt never reads the n-gram table")
	}
}

// TestQwen4MoeTiny_ngramShardGapRefused: a sharded table missing a middle block loads as the blocks before the gap, shorter
// than the rows the hash heads index, and the load refuses it instead of failing at the first lookup past the end.
func TestQwen4MoeTiny_ngramShardGapRefused(t *testing.T) {
	m, err := Load(qwen4TinyShardedCopy(t, qwen4TinyShardK, 2), Options{Backend: "cpu"})
	if err == nil {
		m.Close()
		t.Fatal("a sharded n-gram table missing shard_2 loaded")
	}
	if !strings.Contains(err.Error(), "152 rows in 2 contiguous shards") {
		t.Fatalf("Load refused for another reason: %v", err)
	}
	// The same copy with every block present loads: the refusal is the gap's.
	m, err = Load(qwen4TinyShardedCopy(t, qwen4TinyShardK), Options{Backend: "cpu"})
	if err != nil {
		t.Fatalf("Load with every shard: %v", err)
	}
	m.Close()
}

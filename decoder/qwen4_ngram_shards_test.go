package decoder

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

const (
	qwen4TinyDir       = "testdata/qwen4-moe-tiny"
	qwen4TinyPLE       = "model.layers.1.ple.ple_embedding."
	qwen4TinyNgramName = qwen4TinyPLE + "ngram_embedding.weight"
	qwen4TinyNgramCols = 16
	qwen4TinyNgramRows = 304
	qwen4TinyNgramNeed = 290 // the largest ngram_heads_offsets[h] + ngram_heads_vocab_sizes[h] in the fixture
)

// qwen4TinyEqualBlocks splits the tiny fixture's n-gram table into four equal row blocks.
var qwen4TinyEqualBlocks = []int{76, 76, 76, 76}

// qwen4TinyCkpt is an editable copy of the tiny fixture's safetensors header and payload. Edits move header entries or append
// to the payload; write puts the result in a temp dir.
type qwen4TinyCkpt struct {
	hdr     map[string]map[string]any
	payload []byte
}

func qwen4TinyRead(t *testing.T) *qwen4TinyCkpt {
	t.Helper()
	data, err := os.ReadFile(filepath.Join(qwen4TinyDir, "model.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	hl := binary.LittleEndian.Uint64(data[:8])
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(data[8:8+hl], &raw); err != nil {
		t.Fatal(err)
	}
	c := &qwen4TinyCkpt{hdr: map[string]map[string]any{}, payload: slices.Clone(data[8+hl:])}
	for name, r := range raw {
		if name == "__metadata__" {
			continue
		}
		var e struct {
			Dtype   string `json:"dtype"`
			Shape   []int  `json:"shape"`
			Offsets []int  `json:"data_offsets"`
		}
		if err := json.Unmarshal(r, &e); err != nil {
			t.Fatal(err)
		}
		c.hdr[name] = map[string]any{"dtype": e.Dtype, "shape": e.Shape, "data_offsets": e.Offsets}
	}
	if e := c.hdr[qwen4TinyNgramName]; e == nil || e["dtype"] != "F32" ||
		!slices.Equal(e["shape"].([]int), []int{qwen4TinyNgramRows, qwen4TinyNgramCols}) {
		t.Fatalf("%s is %v, want F32 [%d %d]", qwen4TinyNgramName, e, qwen4TinyNgramRows, qwen4TinyNgramCols)
	}
	return c
}

func (c *qwen4TinyCkpt) span(name string) (lo, hi int) {
	o := c.hdr[name]["data_offsets"].([]int)
	return o[0], o[1]
}

// shard replaces the whole n-gram table with consecutive row blocks of the given sizes, block k named name(k); the bytes do not
// move. Every block in skip is left out of the header.
func (c *qwen4TinyCkpt) shard(t *testing.T, name func(k int) string, rows []int, skip ...int) {
	t.Helper()
	lo, hi := c.span(qwen4TinyNgramName)
	delete(c.hdr, qwen4TinyNgramName)
	for k, r := range rows {
		end := lo + r*qwen4TinyNgramCols*4
		if !slices.Contains(skip, k) {
			c.hdr[name(k)] = map[string]any{"dtype": "F32", "shape": []int{r, qwen4TinyNgramCols}, "data_offsets": []int{lo, end}}
		}
		lo = end
	}
	if lo != hi {
		t.Fatalf("blocks %v cover %d bytes of the table's %d", rows, lo, hi)
	}
}

// zero points tensor name at a fresh all-zero region of the same size.
func (c *qwen4TinyCkpt) zero(name string) {
	lo, hi := c.span(name)
	n := len(c.payload)
	c.payload = append(c.payload, make([]byte, hi-lo)...)
	c.hdr[name]["data_offsets"] = []int{n, n + hi - lo}
}

// setRows keeps the first rows rows of a 1-D or 2-D tensor.
func (c *qwen4TinyCkpt) setRows(name string, rows int) {
	shape := slices.Clone(c.hdr[name]["shape"].([]int))
	lo, hi := c.span(name)
	rowBytes := (hi - lo) / shape[0]
	shape[0] = rows
	c.hdr[name]["shape"] = shape
	c.hdr[name]["data_offsets"] = []int{lo, lo + rows*rowBytes}
}

// setI64 writes v as element i of an I64 tensor.
func (c *qwen4TinyCkpt) setI64(name string, i int, v int64) {
	lo, _ := c.span(name)
	binary.LittleEndian.PutUint64(c.payload[lo+8*i:], uint64(v))
}

// vlPrefix renames every model.* tensor to model.language_model.*, the VL wrapper's spelling.
func (c *qwen4TinyCkpt) vlPrefix() {
	for _, name := range slices.Collect(maps.Keys(c.hdr)) {
		if rest, ok := strings.CutPrefix(name, "model."); ok {
			c.hdr["model.language_model."+rest] = c.hdr[name]
			delete(c.hdr, name)
		}
	}
}

// write puts the checkpoint in a temp dir with the fixture's config.json. With no moved names it is one model.safetensors;
// otherwise the moved tensors go, with their bytes, to a second file and a model.safetensors.index.json names both.
func (c *qwen4TinyCkpt) write(t *testing.T, moved ...string) string {
	t.Helper()
	dir := t.TempDir()
	cfg, err := os.ReadFile(filepath.Join(qwen4TinyDir, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), cfg, 0o600); err != nil {
		t.Fatal(err)
	}
	if len(moved) == 0 {
		qwen4TinyWriteFile(t, filepath.Join(dir, "model.safetensors"), c.hdr, c.payload)
		return dir
	}
	const first, second = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"
	weightMap := map[string]string{}
	h1, h2 := map[string]map[string]any{}, map[string]map[string]any{}
	var p2 []byte
	for name, e := range c.hdr {
		if !slices.Contains(moved, name) {
			h1[name], weightMap[name] = e, first
			continue
		}
		lo, hi := c.span(name)
		e2 := maps.Clone(e)
		e2["data_offsets"] = []int{len(p2), len(p2) + hi - lo}
		p2 = append(p2, c.payload[lo:hi]...)
		h2[name], weightMap[name] = e2, second
	}
	if len(h2) != len(moved) {
		t.Fatalf("moved %v, found %d of them", moved, len(h2))
	}
	qwen4TinyWriteFile(t, filepath.Join(dir, first), h1, c.payload)
	qwen4TinyWriteFile(t, filepath.Join(dir, second), h2, p2)
	idx, err := json.Marshal(map[string]any{"metadata": map[string]any{}, "weight_map": weightMap})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors.index.json"), idx, 0o600); err != nil {
		t.Fatal(err)
	}
	return dir
}

func qwen4TinyWriteFile(t *testing.T, path string, hdr map[string]map[string]any, payload []byte) {
	t.Helper()
	nh, err := json.Marshal(hdr)
	if err != nil {
		t.Fatal(err)
	}
	for len(nh)%8 != 0 {
		nh = append(nh, ' ')
	}
	out := binary.LittleEndian.AppendUint64(nil, uint64(len(nh)))
	out = append(append(out, nh...), payload...)
	if err := os.WriteFile(path, out, 0o600); err != nil {
		t.Fatal(err)
	}
}

// qwen4TinyShardK names the tiny fixture's n-gram row block k in the released checkpoints' spelling.
func qwen4TinyShardK(k int) string {
	return fmt.Sprintf("%sngram_embedding.shard_%d.weight", qwen4TinyPLE, k)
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

// qwen4FirstLogitDiff names the first position and vocabulary index where a and b differ in any bit, or a length that differs,
// or returns "".
func qwen4FirstLogitDiff(a, b [][]float32) string {
	if len(a) != len(b) {
		return fmt.Sprintf("%d positions vs %d", len(a), len(b))
	}
	for p := range a {
		if len(a[p]) != len(b[p]) {
			return fmt.Sprintf("position %d: %d logits vs %d", p, len(a[p]), len(b[p]))
		}
		for i := range a[p] {
			if math.Float32bits(a[p][i]) != math.Float32bits(b[p][i]) {
				return fmt.Sprintf("position %d logit %d: %g (%#08x) vs %g (%#08x)", p, i,
					a[p][i], math.Float32bits(a[p][i]), b[p][i], math.Float32bits(b[p][i]))
			}
		}
	}
	return ""
}

// TestQwen4FirstLogitDiff: the comparison TestQwen4MoeTiny_ngramShardLayouts relies on reports +0 against -0 and a position
// with more logits on either side, and nothing for identical logits.
func TestQwen4FirstLogitDiff(t *testing.T) {
	negZero := float32(math.Copysign(0, -1))
	for _, tc := range []struct {
		label  string
		a, b   [][]float32
		differ bool
	}{
		{"identical", [][]float32{{1, 0}, {2}}, [][]float32{{1, 0}, {2}}, false},
		{"+0 against -0", [][]float32{{1, 0}}, [][]float32{{1, negZero}}, true},
		{"b longer at a position", [][]float32{{1, 2}}, [][]float32{{1, 2, 3}}, true},
		{"a longer at a position", [][]float32{{1, 2, 3}}, [][]float32{{1, 2}}, true},
		{"more positions", [][]float32{{1}}, [][]float32{{1}, {1}}, true},
	} {
		if d := qwen4FirstLogitDiff(tc.a, tc.b); (d != "") != tc.differ {
			t.Errorf("%s: qwen4FirstLogitDiff = %q, want a difference: %v", tc.label, d, tc.differ)
		}
	}
}

// TestQwen4MoeTiny_ngramShardLayouts: the tiny fixture's n-gram table, re-saved as row blocks (wbuild's qwen4NgramShardNames
// spellings, equal and unequal blocks, under the VL wrapper's model.language_model. prefix, and spread over two files named by
// a model.safetensors.index.json), gives logits bit-identical to the whole table. Zeroing any one block must change them, so
// the prompt reads every block and the equality is not vacuous.
func TestQwen4MoeTiny_ngramShardLayouts(t *testing.T) {
	want := qwen4TinyLogits(t, qwen4TinyDir)
	parts := func(k int) string { return fmt.Sprintf("%sngram_embedding_parts.%d.weight", qwen4TinyPLE, k) }

	for _, tc := range []struct {
		label string
		dir   func(c *qwen4TinyCkpt) string
	}{
		{"shard_<k>", func(c *qwen4TinyCkpt) string { c.shard(t, qwen4TinyShardK, qwen4TinyEqualBlocks); return c.write(t) }},
		{"ngram_embedding_parts.<k>", func(c *qwen4TinyCkpt) string { c.shard(t, parts, qwen4TinyEqualBlocks); return c.write(t) }},
		{"unequal blocks", func(c *qwen4TinyCkpt) string { c.shard(t, qwen4TinyShardK, []int{1, 150, 37, 116}); return c.write(t) }},
		{"model.language_model. prefix", func(c *qwen4TinyCkpt) string {
			c.shard(t, qwen4TinyShardK, qwen4TinyEqualBlocks)
			c.vlPrefix()
			return c.write(t)
		}},
		{"blocks over two files", func(c *qwen4TinyCkpt) string {
			c.shard(t, qwen4TinyShardK, qwen4TinyEqualBlocks)
			return c.write(t, qwen4TinyShardK(1), qwen4TinyShardK(3))
		}},
	} {
		if d := qwen4FirstLogitDiff(qwen4TinyLogits(t, tc.dir(qwen4TinyRead(t))), want); d != "" {
			t.Errorf("%s: logits differ from the whole table at %s", tc.label, d)
		}
	}

	for k := range qwen4TinyEqualBlocks {
		c := qwen4TinyRead(t)
		c.shard(t, qwen4TinyShardK, qwen4TinyEqualBlocks)
		c.zero(qwen4TinyShardK(k))
		if qwen4FirstLogitDiff(qwen4TinyLogits(t, c.write(t)), want) == "" {
			t.Errorf("shard_%d zeroed and the logits did not move: the prompt never reads it", k)
		}
	}
}

// TestQwen4MoeTiny_ngramTableRefused: Load refuses an n-gram table shorter than the rows the hash heads index (a sharded table
// missing a block, a truncated whole table) and hash-head tables pleForward cannot index, instead of failing at the first
// lookup in the middle of a generation. The controls, a table exactly as long as the heads index, sharded or whole, load.
func TestQwen4MoeTiny_ngramTableRefused(t *testing.T) {
	offsets, vocab := qwen4TinyPLE+"ngram_heads_offsets", qwen4TinyPLE+"ngram_heads_vocab_sizes"
	for _, tc := range []struct {
		label   string
		edit    func(c *qwen4TinyCkpt)
		wantErr string // "" for a control that must load
	}{
		{"every shard", func(c *qwen4TinyCkpt) { c.shard(t, qwen4TinyShardK, qwen4TinyEqualBlocks) }, ""},
		{"middle shard missing", func(c *qwen4TinyCkpt) { c.shard(t, qwen4TinyShardK, qwen4TinyEqualBlocks, 2) },
			"152 rows in 2 contiguous shards, the hash heads index 290"},
		{"last shard missing", func(c *qwen4TinyCkpt) { c.shard(t, qwen4TinyShardK, qwen4TinyEqualBlocks, 3) },
			"228 rows in 3 contiguous shards, the hash heads index 290"},
		{"whole table as long as the heads index", func(c *qwen4TinyCkpt) { c.setRows(qwen4TinyNgramName, qwen4TinyNgramNeed) }, ""},
		{"whole table one row short", func(c *qwen4TinyCkpt) { c.setRows(qwen4TinyNgramName, qwen4TinyNgramNeed-1) },
			"ngram_embedding.weight has 289 rows, the hash heads index 290"},
		{"fewer offsets than heads", func(c *qwen4TinyCkpt) { c.setRows(offsets, 3) },
			"ngram_heads_offsets has 3 entries and ngram_heads_vocab_sizes 4, want 4"},
		{"fewer vocab sizes than heads", func(c *qwen4TinyCkpt) { c.setRows(vocab, 3) },
			"ngram_heads_offsets has 4 entries and ngram_heads_vocab_sizes 3, want 4"},
		{"zero vocab size", func(c *qwen4TinyCkpt) { c.setI64(vocab, 2, 0) }, "hash head 2 has offset 138 and vocab size 0"},
		{"negative offset", func(c *qwen4TinyCkpt) { c.setI64(offsets, 1, -1) }, "hash head 1 has offset -1 and vocab size 71"},
	} {
		c := qwen4TinyRead(t)
		tc.edit(c)
		m, err := Load(c.write(t), Options{Backend: "cpu"})
		switch {
		case err == nil:
			m.Close()
			if tc.wantErr != "" {
				t.Errorf("%s: loaded, want a refusal naming %q", tc.label, tc.wantErr)
			}
		case tc.wantErr == "":
			t.Errorf("%s: %v, want it to load", tc.label, err)
		case !strings.Contains(err.Error(), tc.wantErr):
			t.Errorf("%s: refused for another reason: %v, want %q", tc.label, err, tc.wantErr)
		}
	}
}

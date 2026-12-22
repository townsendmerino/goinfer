package deberta

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"
)

func TestIsDeBERTaV2(t *testing.T) {
	dir := t.TempDir()
	if IsDeBERTaV2(dir) {
		t.Fatal("empty dir should not be DeBERTa")
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(`{"model_type":"deberta-v2"}`), 0o600); err != nil {
		t.Fatal(err)
	}
	if !IsDeBERTaV2(dir) {
		t.Fatal("deberta-v2 config.json should be detected")
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(`{"model_type":"llama"}`), 0o600); err != nil {
		t.Fatal(err)
	}
	if IsDeBERTaV2(dir) {
		t.Fatal("llama config.json should not be DeBERTa")
	}
}

func TestMakeLogBucketPos_symmetricAndMonotone(t *testing.T) {
	if got := makeLogBucketPos(0, 16, 64); got != 0 {
		t.Fatalf("bucket(0) = %d, want 0", got)
	}
	for d := 1; d <= 8; d++ {
		if got := makeLogBucketPos(d, 16, 64); got != d {
			t.Fatalf("bucket(%d) = %d, want %d (linear region)", d, got, d)
		}
		if got := makeLogBucketPos(-d, 16, 64); got != -d {
			t.Fatalf("bucket(%d) = %d, want %d (linear region)", -d, got, -d)
		}
	}
	for d := 9; d < 64; d++ {
		pos := makeLogBucketPos(d, 16, 64)
		neg := makeLogBucketPos(-d, 16, 64)
		if pos != -neg || pos < 9 || pos > 15 {
			t.Fatalf("bucket(±%d) = (%d, %d), want symmetric in [9,15]", d, pos, neg)
		}
	}
}

func TestDeBERTa_syntheticForwardAndRerank(t *testing.T) {
	dir := writeSyntheticDeBERTa(t, 1)
	if !IsDeBERTaV2(dir) {
		t.Fatalf("IsDeBERTaV2(%s) = false, want true", dir)
	}
	m, err := Load(dir)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer m.Close()

	if m.NumLabels() != 1 {
		t.Fatalf("NumLabels = %d, want 1", m.NumLabels())
	}
	scores, total, err := m.Rerank("a", []string{"b", "c"})
	if err != nil {
		t.Fatalf("Rerank: %v", err)
	}
	if len(scores) != 2 || total <= 0 {
		t.Fatalf("scores=%v total=%d", scores, total)
	}
	for i, s := range scores {
		if math.IsNaN(s) || math.IsInf(s, 0) {
			t.Fatalf("score[%d] = %v", i, s)
		}
	}
}

func writeSyntheticDeBERTa(t *testing.T, numLabels int) string {
	t.Helper()
	dir := t.TempDir()
	const (
		vocab = 16
		h     = 8
		inter = 16
		bkt   = 8
	)
	cfg := `{
  "model_type": "deberta-v2",
  "architectures": ["DebertaV2ForSequenceClassification"],
  "vocab_size": 16,
  "hidden_size": 8,
  "intermediate_size": 16,
  "num_hidden_layers": 1,
  "num_attention_heads": 2,
  "max_position_embeddings": 32,
  "position_buckets": 8,
  "relative_attention": true,
  "position_biased_input": false,
  "pos_att_type": ["p2c", "c2p"],
  "share_att_key": true,
  "norm_rel_ebd": "layer_norm",
  "type_vocab_size": 0,
  "pooler_hidden_size": 8,
  "pooler_hidden_act": "gelu",
  "layer_norm_eps": 1e-7,
  "cls_token_id": 1,
  "sep_token_id": 2
}`
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(cfg), 0o644); err != nil {
		t.Fatal(err)
	}
	tok := `{"version":"1.0","model":{"type":"BPE","vocab":{"[PAD]":0,"[CLS]":1,"[SEP]":2,"<unk>":3,"<s>":4,"</s>":5,"a":6,"b":7,"c":8,"ab":9},"merges":["a b"]},"added_tokens":[{"id":0,"content":"[PAD]","special":true},{"id":1,"content":"[CLS]","special":true},{"id":2,"content":"[SEP]","special":true},{"id":3,"content":"<unk>","special":true},{"id":4,"content":"<s>","special":true},{"id":5,"content":"</s>","special":true}]}`
	if err := os.WriteFile(filepath.Join(dir, "tokenizer.json"), []byte(tok), 0o644); err != nil {
		t.Fatal(err)
	}
	fill := func(n int, scale float32) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = float32((i%7)-3) * scale
		}
		return out
	}
	ones := func(n int) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = 1
		}
		return out
	}
	zeros := func(n int) []float32 { return make([]float32, n) }

	type tensorSpec struct {
		name  string
		shape []int
		data  []float32
	}
	specs := []tensorSpec{
		{"deberta.embeddings.word_embeddings.weight", []int{vocab, h}, fill(vocab*h, 0.1)},
		{"deberta.embeddings.LayerNorm.weight", []int{h}, ones(h)},
		{"deberta.embeddings.LayerNorm.bias", []int{h}, zeros(h)},
		{"deberta.encoder.rel_embeddings.weight", []int{2 * bkt, h}, fill(2*bkt*h, 0.05)},
		{"deberta.encoder.LayerNorm.weight", []int{h}, ones(h)},
		{"deberta.encoder.LayerNorm.bias", []int{h}, zeros(h)},
		{"deberta.encoder.layer.0.attention.self.query_proj.weight", []int{h, h}, fill(h*h, 0.05)},
		{"deberta.encoder.layer.0.attention.self.query_proj.bias", []int{h}, zeros(h)},
		{"deberta.encoder.layer.0.attention.self.key_proj.weight", []int{h, h}, fill(h*h, 0.05)},
		{"deberta.encoder.layer.0.attention.self.key_proj.bias", []int{h}, zeros(h)},
		{"deberta.encoder.layer.0.attention.self.value_proj.weight", []int{h, h}, fill(h*h, 0.05)},
		{"deberta.encoder.layer.0.attention.self.value_proj.bias", []int{h}, zeros(h)},
		{"deberta.encoder.layer.0.attention.output.dense.weight", []int{h, h}, fill(h*h, 0.05)},
		{"deberta.encoder.layer.0.attention.output.dense.bias", []int{h}, zeros(h)},
		{"deberta.encoder.layer.0.attention.output.LayerNorm.weight", []int{h}, ones(h)},
		{"deberta.encoder.layer.0.attention.output.LayerNorm.bias", []int{h}, zeros(h)},
		{"deberta.encoder.layer.0.intermediate.dense.weight", []int{inter, h}, fill(inter*h, 0.05)},
		{"deberta.encoder.layer.0.intermediate.dense.bias", []int{inter}, zeros(inter)},
		{"deberta.encoder.layer.0.output.dense.weight", []int{h, inter}, fill(h*inter, 0.05)},
		{"deberta.encoder.layer.0.output.dense.bias", []int{h}, zeros(h)},
		{"deberta.encoder.layer.0.output.LayerNorm.weight", []int{h}, ones(h)},
		{"deberta.encoder.layer.0.output.LayerNorm.bias", []int{h}, zeros(h)},
		{"pooler.dense.weight", []int{h, h}, fill(h*h, 0.05)},
		{"pooler.dense.bias", []int{h}, zeros(h)},
		{"classifier.weight", []int{numLabels, h}, fill(numLabels*h, 0.1)},
		{"classifier.bias", []int{numLabels}, zeros(numLabels)},
	}
	header := make(map[string]any, len(specs))
	var raw []byte
	for _, sp := range specs {
		start := len(raw)
		for _, v := range sp.data {
			var b [4]byte
			binary.LittleEndian.PutUint32(b[:], math.Float32bits(v))
			raw = append(raw, b[:]...)
		}
		header[sp.name] = map[string]any{
			"dtype":        "F32",
			"shape":        sp.shape,
			"data_offsets": []int{start, len(raw)},
		}
	}
	hb, err := json.Marshal(header)
	if err != nil {
		t.Fatal(err)
	}
	var out []byte
	var lb [8]byte
	binary.LittleEndian.PutUint64(lb[:], uint64(len(hb)))
	out = append(out, lb[:]...)
	out = append(out, hb...)
	out = append(out, raw...)
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), out, 0o644); err != nil {
		t.Fatal(err)
	}
	return dir
}

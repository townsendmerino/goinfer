package serveapp

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"
)

func tinyDeBERTaCheckpoint(t *testing.T) string {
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
	tok := `{"version":"1.0","model":{"type":"BPE","vocab":{"[PAD]":0,"[CLS]":1,"[SEP]":2,"<unk>":3,"<s>":4,"</s>":5,"q":6,"a":7,"b":8,"c":9,"ab":10},"merges":["a b"]},"added_tokens":[{"id":0,"content":"[PAD]","special":true},{"id":1,"content":"[CLS]","special":true},{"id":2,"content":"[SEP]","special":true},{"id":3,"content":"<unk>","special":true},{"id":4,"content":"<s>","special":true},{"id":5,"content":"</s>","special":true}]}`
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
	type spec struct {
		name  string
		shape []int
		data  []float32
	}
	specs := []spec{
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
		{"classifier.weight", []int{1, h}, fill(h, 0.1)},
		{"classifier.bias", []int{1}, zeros(1)},
	}
	header := make(map[string]any, len(specs))
	var body []byte
	for _, sp := range specs {
		start := len(body)
		for _, v := range sp.data {
			var b [4]byte
			binary.LittleEndian.PutUint32(b[:], math.Float32bits(v))
			body = append(body, b[:]...)
		}
		header[sp.name] = map[string]any{"dtype": "F32", "shape": sp.shape, "data_offsets": []int{start, len(body)}}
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
	out = append(out, body...)
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), out, 0o644); err != nil {
		t.Fatal(err)
	}
	return dir
}

func TestRerank_debertaV2(t *testing.T) {
	dir := tinyDeBERTaCheckpoint(t)
	h, closer, err := NewHandler([]string{"-model", "db=" + dir})
	if err != nil {
		t.Fatalf("NewHandler: %v", err)
	}
	defer closer.Close()

	rep := postRerank(t, h, `{"model":"db","query":"q","documents":["a","b","c"],"top_n":2,"return_documents":true}`)
	if rep.Model != "db" {
		t.Fatalf("model = %q, want db", rep.Model)
	}
	if rep.Goinfer.Route != "deberta-cross-encoder" {
		t.Fatalf("route = %q, want deberta-cross-encoder", rep.Goinfer.Route)
	}
	if len(rep.Results) != 2 {
		t.Fatalf("len(results) = %d, want 2", len(rep.Results))
	}
	if rep.Results[0].Score < rep.Results[1].Score {
		t.Fatalf("results not sorted descending: %v < %v", rep.Results[0].Score, rep.Results[1].Score)
	}
	if rep.Usage.Prompt != 15 || rep.Usage.Total != 15 {
		t.Fatalf("usage = %+v, want 15 tokens (3 docs * 5 tokens each)", rep.Usage)
	}
}

package serveapp

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/internal/decide"
)

// rerankCheckpoint is tinyChatCheckpoint with single "yes" and "no" tokens and a context long enough for a rerank prompt.
func rerankCheckpoint(t *testing.T) string {
	t.Helper()
	dir := tinyChatCheckpoint(t)
	edit := func(name string, f func(map[string]any)) {
		p := filepath.Join(dir, name)
		b, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		var v map[string]any
		if err := json.Unmarshal(b, &v); err != nil {
			t.Fatal(err)
		}
		f(v)
		if b, err = json.Marshal(v); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	edit("config.json", func(v map[string]any) { v["max_position_embeddings"] = 600 })
	edit("tokenizer.json", func(v map[string]any) {
		m := v["model"].(map[string]any)
		vocab := m["vocab"].(map[string]any)
		for _, w := range []string{"ye", "yes", "no"} {
			vocab[w] = len(vocab)
		}
		m["merges"] = append(m["merges"].([]any), "y e", "ye s", "n o")
	})
	return dir
}

type rerankReply struct {
	ID, Model string
	Results   []struct {
		Index    int
		Score    float64 `json:"relevance_score"`
		Document *struct{ Text string }
	}
	Usage struct {
		Prompt int `json:"prompt_tokens"`
		Total  int `json:"total_tokens"`
	}
	Goinfer struct {
		Route, Template string
		Labels          []string
		Calibrated      *bool
	}
}

func rerankRaw(t *testing.T, h http.Handler, body string) (int, string) {
	t.Helper()
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequestWithContext(t.Context(), http.MethodPost, "/v1/rerank", strings.NewReader(body)))
	return w.Code, w.Body.String()
}

func postRerank(t *testing.T, h http.Handler, body string) rerankReply {
	t.Helper()
	code, out := rerankRaw(t, h, body)
	var r rerankReply
	if err := json.Unmarshal([]byte(out), &r); code != http.StatusOK || err != nil {
		t.Fatalf("%s: %d %s (%v)", body, code, out, err)
	}
	return r
}

// TestRerank_realModel: on a model that loads and runs, every document gets the probability its own single prefill gives, in
// descending order, whatever order the documents came in; a conversation kept prefilled is untouched.
func TestRerank_realModel(t *testing.T) {
	h, closer, err := NewHandler([]string{"-model", "tiny=" + rerankCheckpoint(t), "-backend", "cpu", "-quant", "int8int8"})
	if err != nil {
		t.Fatal(err)
	}
	defer closer.Close()
	lm := closer.(*handlerCloser).srv.modelByName("tiny")
	docs := []string{"Paris is the capital.", "Bread needs flour.", "", "It rained."}
	const query = "capital of France?"

	tok := decide.NewPlainTokenizer(lm.tk)
	rr, err := lm.getReranker()
	if err != nil {
		t.Fatal(err)
	}
	prefill := decide.ModelPrefill(lm.model)
	id := func(w string) int {
		ids, err := tok.EncodePlain(w)
		if err != nil || len(ids) != 1 {
			t.Fatalf("%q encodes to %v, %v", w, ids, err)
		}
		return ids[0]
	}
	want, tokens := make([]float64, len(docs)), 0
	for i, d := range docs {
		ids, err := rr.Prompt(query, d)
		if err != nil {
			t.Fatal(err)
		}
		tokens += len(ids)
		logits, err := prefill(t.Context(), ids)
		if err != nil {
			t.Fatal(err)
		}
		y, n := math.Exp(float64(logits[id("yes")])), math.Exp(float64(logits[id("no")]))
		want[i] = y / (y + n)
	}

	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequestWithContext(t.Context(), http.MethodPost, "/v1/chat/completions",
		strings.NewReader(`{"max_tokens":2,"temperature":0,"messages":[{"role":"user","content":"hi"}]}`)))
	held := func() (out [][]int) {
		lm.sessMu.Lock()
		defer lm.sessMu.Unlock()
		for _, s := range lm.sessions.Order() {
			out = append(out, slices.Clone(s.Tokens()))
		}
		return out
	}
	before := held()
	if w.Code != http.StatusOK || len(before) != 1 || len(before[0]) == 0 {
		t.Fatalf("chat: %d %s; sessions %v", w.Code, w.Body, before)
	}

	const body = `{"model":"tiny","query":%q,"documents":[%q,{"text":%q},%q,%q],"return_documents":true}`
	r := postRerank(t, h, fmt.Sprintf(body, query, docs[0], docs[1], docs[2], docs[3]))
	if len(r.Results) != len(docs) || r.Usage.Prompt != tokens || r.Usage.Total != tokens || r.Model != "tiny" || !strings.HasPrefix(r.ID, "rerank-") {
		t.Fatalf("reply %+v, want %d results and %d tokens", r, len(docs), tokens)
	}
	if g := r.Goinfer; g.Route != "label" || g.Template != "rerank-v1" || !slices.Equal(g.Labels, []string{"yes", "no"}) || g.Calibrated == nil || *g.Calibrated {
		t.Errorf("provenance %+v", g)
	}
	distinct := map[float64]bool{}
	for k, x := range r.Results {
		distinct[x.Score] = true
		if math.Abs(x.Score-want[x.Index]) > 1e-5 || x.Score <= 0 || x.Score >= 1 {
			t.Errorf("document %d scores %v, its own prefill %v", x.Index, x.Score, want[x.Index])
		}
		if k > 0 && x.Score > r.Results[k-1].Score {
			t.Errorf("result %d scores above the one before it", k)
		}
		if x.Document == nil || x.Document.Text != docs[x.Index] {
			t.Errorf("document %d came back as %+v", x.Index, x.Document)
		}
	}
	if len(distinct) < 2 {
		t.Fatal("every document scored the same: the comparison proves nothing")
	}

	back := postRerank(t, h, fmt.Sprintf(body, query, docs[3], docs[2], docs[1], docs[0]))
	for k, x := range back.Results {
		if y := r.Results[k]; docs[len(docs)-1-x.Index] != docs[y.Index] || math.Abs(x.Score-y.Score) > 1e-5 {
			t.Errorf("reversed, result %d is %+v, before %+v", k, x, y)
		}
	}
	if one := postRerank(t, h, `{"query":"q","documents":["a","b","c"],"top_n":2}`); len(one.Results) != 2 || one.Results[0].Document != nil {
		t.Errorf("top_n 2 without return_documents: %+v", one.Results)
	}
	if all := postRerank(t, h, `{"query":"q","documents":["a"],"top_n":9}`); len(all.Results) != 1 {
		t.Errorf("top_n past the count: %+v", all.Results)
	}
	if after := held(); !slices.EqualFunc(before, after, slices.Equal) {
		t.Errorf("the chat sessions hold %v after reranking, before %v", after, before)
	}
}

// TestRerank_refusals: a request that cannot be served is the client's error and says why.
func TestRerank_refusals(t *testing.T) {
	h, closer, err := NewHandler([]string{"-model", "tiny=" + rerankCheckpoint(t), "-model", "nolabels=" + tinyChatCheckpoint(t), "-backend", "cpu", "-quant", "int8int8"})
	if err != nil {
		t.Fatal(err)
	}
	defer closer.Close()
	for _, c := range []struct {
		body string
		code int
		says string
	}{
		{`{"model":"tiny","documents":["a"]}`, 400, "query is required"},
		{`{"model":"tiny","query":"q"}`, 400, "documents is required"},
		{`{"model":"tiny","query":"q","documents":[]}`, 400, "documents is required"},
		{`{"model":"tiny","query":"q","documents":["a"],"top_n":0}`, 400, "top_n"},
		{`{"model":"tiny","query":"q","documents":["a",3]}`, 400, "each of documents"},
		{`{"model":"tiny","query":"q","documents":[null]}`, 400, "each of documents"},
		{`{"model":"tiny","query":"q","documents":[{"title":"a"}]}`, 400, "each of documents"},
		{`{"model":"tiny","query":"q","documents":["a"` + strings.Repeat(`,"a"`, maxRerankDocuments) + `]}`, 400, "at most 1000"},
		{`{"model":"tiny","query":"q","documents":["a","` + strings.Repeat("z ", 400) + `"]}`, 400, "document 1"},
		{`{"model":"tiny","query":3,"documents":["a"]}`, 400, "query"},
		{`{`, 400, "invalid request body"},
		{`{"model":"nolabels","query":"q","documents":["a"]}`, 400, "cannot rerank"},
		{`{"model":"other","query":"q","documents":["a"]}`, 404, "other"},
	} {
		if code, out := rerankRaw(t, h, c.body); code != c.code || !strings.Contains(out, c.says) {
			t.Errorf("%.80s: %d %s; want %d naming %q", c.body, code, out, c.code, c.says)
		}
	}
}

// TestRerank_order: equal scores keep the request's order, scores past a float64's resolution still rank and stay inside (0, 1),
// and a failed or unusable scoring is a 500.
func TestRerank_order(t *testing.T) {
	srv, lm := tinyServed(t)
	lm.caches.maxTokBytesOnce.Do(func() { lm.caches.maxTokBytes = 64 })
	odds := []float32{0, 100, -900, 200, 0}
	var fail error
	rr, err := decide.NewReranker(rerankTok{}, func(_ context.Context, prompts [][]int, each func(int, []float32)) error {
		for i := range prompts {
			each(i, []float32{odds[i], 0})
		}
		return fail
	})
	if err != nil {
		t.Fatal(err)
	}
	lm.decisions.rerankOnce.Do(func() { lm.decisions.reranker = rr })
	mux := http.NewServeMux()
	mux.HandleFunc("POST /v1/rerank", srv.handleRerank)
	const body = `{"query":"q","documents":["a","b","c","d","e"]}`
	var got []int
	for _, x := range postRerank(t, mux, body).Results {
		got = append(got, x.Index)
		if x.Score <= 0 || x.Score >= 1 {
			t.Errorf("document %d scores %v, outside (0, 1)", x.Index, x.Score)
		}
	}
	if !slices.Equal(got, []int{3, 1, 0, 4, 2}) {
		t.Errorf("order %v, want [3 1 0 4 2]", got)
	}
	odds[2] = float32(math.NaN())
	if code, out := rerankRaw(t, mux, body); code != http.StatusInternalServerError {
		t.Errorf("a NaN score: %d %s", code, out)
	}
	odds[2], fail = 0, errors.New("the device went away")
	if code, out := rerankRaw(t, mux, body); code != http.StatusInternalServerError {
		t.Errorf("a failed prefill: %d %s", code, out)
	}
}

// rerankTok gives yes and no the ids 0 and 1, and every prompt the same ids.
type rerankTok struct{}

func (rerankTok) EncodePlain(s string) ([]int, error) {
	return map[string][]int{"yes": {0}, "no": {1}}[s], nil
}
func (rerankTok) EncodeChatSystem(string, string) ([]int, error) { return []int{1, 2, 3}, nil }

// tinyModernBERTCheckpoint writes a 1-layer ModernBERT cross-encoder checkpoint with a tiny vocab.
func tinyModernBERTCheckpoint(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	const (
		vocab = 11
		h     = 4
		inter = 4
	)
	cfg := `{
  "model_type": "modernbert",
  "architectures": ["ModernBertForSequenceClassification"],
  "hidden_size": 4,
  "intermediate_size": 4,
  "num_hidden_layers": 1,
  "num_attention_heads": 2,
  "vocab_size": 11,
  "max_position_embeddings": 64,
  "cls_token_id": 1,
  "sep_token_id": 2,
  "pad_token_id": 0,
  "classifier_pooling": "cls",
  "global_attn_every_n_layers": 3,
  "local_attention": 16,
  "global_rope_theta": 160000.0,
  "local_rope_theta": 10000.0,
  "norm_eps": 1e-5
}`
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(cfg), 0o644); err != nil {
		t.Fatal(err)
	}
	tokJSON := `{
  "version": "1.0",
  "added_tokens": [
    {"id": 0, "content": "[PAD]", "special": true},
    {"id": 1, "content": "[CLS]", "special": true},
    {"id": 2, "content": "[SEP]", "special": true}
  ],
  "normalizer": null,
  "pre_tokenizer": {"type": "WhitespaceSplit"},
  "model": {
    "type": "BPE",
    "vocab": {"[PAD]": 0, "[CLS]": 1, "[SEP]": 2, "q": 3, "a": 4, "b": 5, "c": 6, "<unk>": 7, "<bos>": 8, "<eos>": 9, "qa": 10},
    "merges": ["q a"]
  }
}`
	if err := os.WriteFile(filepath.Join(dir, "tokenizer.json"), []byte(tokJSON), 0o644); err != nil {
		t.Fatal(err)
	}
	type tensorSpec struct {
		name  string
		shape []int
		data  []float32
	}
	ones := func(n int) []float32 {
		s := make([]float32, n)
		for i := range s {
			s[i] = 1
		}
		return s
	}
	fill := func(n int, v float32) []float32 {
		s := make([]float32, n)
		for i := range s {
			s[i] = v
		}
		return s
	}
	tokEmb := make([]float32, vocab*h)
	for i := range tokEmb {
		tokEmb[i] = float32((i%vocab)+1) * 0.1
	}
	specs := []tensorSpec{
		{"model.embeddings.tok_embeddings.weight", []int{vocab, h}, tokEmb},
		{"model.embeddings.norm.weight", []int{h}, ones(h)},
		{"model.layers.0.attn.Wqkv.weight", []int{3 * h, h}, fill(3*h*h, 0.05)},
		{"model.layers.0.attn.Wo.weight", []int{h, h}, fill(h*h, 0.05)},
		{"model.layers.0.mlp_norm.weight", []int{h}, ones(h)},
		{"model.layers.0.mlp.Wi.weight", []int{2 * inter, h}, fill(2*inter*h, 0.05)},
		{"model.layers.0.mlp.Wo.weight", []int{h, inter}, fill(h*inter, 0.05)},
		{"model.final_norm.weight", []int{h}, ones(h)},
		{"head.dense.weight", []int{h, h}, fill(h*h, 0.1)},
		{"head.norm.weight", []int{h}, ones(h)},
		{"classifier.weight", []int{1, h}, []float32{0.5, -0.25, 0.3, 0.1}},
		{"classifier.bias", []int{1}, []float32{0.2}},
	}
	header := map[string]any{}
	var body []byte
	for _, ts := range specs {
		start := len(body)
		for _, v := range ts.data {
			var b [4]byte
			binary.LittleEndian.PutUint32(b[:], math.Float32bits(v))
			body = append(body, b[:]...)
		}
		header[ts.name] = map[string]any{
			"dtype":        "F32",
			"shape":        ts.shape,
			"data_offsets": []int{start, len(body)},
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
	out = append(out, body...)
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), out, 0o644); err != nil {
		t.Fatal(err)
	}
	return dir
}

func TestRerank_modernBERT(t *testing.T) {
	dir := tinyModernBERTCheckpoint(t)
	h, closer, err := NewHandler([]string{"-model", "mb=" + dir})
	if err != nil {
		t.Fatalf("NewHandler: %v", err)
	}
	defer closer.Close()

	rep := postRerank(t, h, `{"model":"mb","query":"q","documents":["a","b","c"],"top_n":2,"return_documents":true}`)
	if rep.Model != "mb" {
		t.Fatalf("model = %q, want mb", rep.Model)
	}
	if rep.Goinfer.Route != "modernbert-cross-encoder" {
		t.Fatalf("route = %q, want modernbert-cross-encoder", rep.Goinfer.Route)
	}
	if len(rep.Results) != 2 {
		t.Fatalf("len(results) = %d, want 2", len(rep.Results))
	}
	if rep.Results[0].Score < rep.Results[1].Score {
		t.Fatalf("results not sorted descending: %v < %v", rep.Results[0].Score, rep.Results[1].Score)
	}
	for i, r := range rep.Results {
		if r.Score <= 0 || r.Score >= 1 {
			t.Fatalf("result[%d] score %v outside (0, 1)", i, r.Score)
		}
		if r.Document == nil || r.Document.Text == "" {
			t.Fatalf("result[%d] missing document text", i)
		}
	}
	if rep.Usage.Prompt != 15 || rep.Usage.Total != 15 {
		t.Fatalf("usage = %+v, want 15 tokens (3 docs * 5 tokens each)", rep.Usage)
	}
}

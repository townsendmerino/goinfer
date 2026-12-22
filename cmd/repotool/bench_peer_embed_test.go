package main

import (
	"encoding/json"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestBenchPeerEmbed_embedAndRerankFakeServers(t *testing.T) {
	// Fake OpenAI-compatible embeddings + rerank server (models goinfer and llama-server).
	makeServer := func(delay time.Duration, vec []float64, scores []float64) *httptest.Server {
		return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			time.Sleep(delay)
			w.Header().Set("Content-Type", "application/json")
			switch r.URL.Path {
			case "/v1/embeddings":
				var req struct {
					Input []string `json:"input"`
				}
				_ = json.NewDecoder(r.Body).Decode(&req)
				data := make([]map[string]any, len(req.Input))
				for i := range req.Input {
					data[i] = map[string]any{"index": i, "embedding": vec}
				}
				_ = json.NewEncoder(w).Encode(map[string]any{
					"data":  data,
					"usage": map[string]any{"prompt_tokens": len(req.Input) * 10},
				})
			case "/api/embed":
				var req struct {
					Input []string `json:"input"`
				}
				_ = json.NewDecoder(r.Body).Decode(&req)
				embs := make([][]float64, len(req.Input))
				for i := range req.Input {
					embs[i] = vec
				}
				_ = json.NewEncoder(w).Encode(map[string]any{
					"embeddings":        embs,
					"prompt_eval_count": len(req.Input) * 10,
				})
			case "/v1/rerank":
				results := make([]map[string]any, len(scores))
				for i, s := range scores {
					results[i] = map[string]any{"index": i, "relevance_score": s}
				}
				_ = json.NewEncoder(w).Encode(map[string]any{"results": results})
			default:
				http.NotFound(w, r)
			}
		}))
	}

	gSrv := makeServer(2*time.Millisecond, []float64{1, 0, 0}, []float64{0.1, 0.9, 0.5})
	defer gSrv.Close()
	oSrv := makeServer(6*time.Millisecond, []float64{0.99, 0.14, 0}, []float64{0.2, 0.8, 0.4})
	defer oSrv.Close()

	client := gSrv.Client()
	embedOpts := bpeOpts{Mode: "embed", Backend: "metal", BatchSize: 4, ApproxTokens: 32, Runs: 3, OllamaTag: "nomic"}
	gEmbed := bpeMeasureEndpoint(client, embedOpts, "goinfer", gSrv.URL+"/v1/embeddings", 0, time.Now(), nil)
	oEmbed := bpeMeasureEndpoint(client, embedOpts, "ollama", oSrv.URL+"/api/embed", 0, time.Now(), nil)
	if gEmbed.Error != "" || oEmbed.Error != "" {
		t.Fatalf("embed errors: goinfer=%q ollama=%q", gEmbed.Error, oEmbed.Error)
	}
	if len(gEmbed.Rates) != 3 || len(oEmbed.Rates) != 3 || gEmbed.ColdStartMS == nil {
		t.Fatalf("unexpected embed counts: g=%+v o=%+v", gEmbed, oEmbed)
	}
	cos, ok := bpeCosine(gEmbed.SampleVec, oEmbed.SampleVec)
	if !ok || math.Abs(cos-0.99) > 0.01 {
		t.Fatalf("cosine = %v (ok=%v), want ~0.99", cos, ok)
	}

	rerankOpts := bpeOpts{Mode: "rerank", Backend: "metal", Runs: 2, Documents: []string{"a", "b", "c"}}
	gRerank := bpeMeasureEndpoint(client, rerankOpts, "goinfer", gSrv.URL+"/v1/rerank", 0, time.Now(), nil)
	lRerank := bpeMeasureEndpoint(client, rerankOpts, "llamacpp", oSrv.URL+"/v1/rerank", 0, time.Now(), nil)
	if gRerank.Error != "" || lRerank.Error != "" {
		t.Fatalf("rerank errors: goinfer=%q llamacpp=%q", gRerank.Error, lRerank.Error)
	}
	overlap, top1 := bpeTopKOverlap(gRerank.RankOrder, lRerank.RankOrder, 3)
	if !top1 || overlap != 1.0 {
		t.Fatalf("rerank overlap=%v top1=%v, gOrder=%v lOrder=%v", overlap, top1, gRerank.RankOrder, lRerank.RankOrder)
	}
}

func TestBenchPeerGrade_embedAndRerank(t *testing.T) {
	dir := t.TempDir()
	csG, csP := 200.0, 400.0
	doc := bpeDoc{
		Kind: "bench-peer-embed",
		Mode: "embed",
		Header: map[string]any{
			"backend": "metal",
		},
		Cells: []bpeCell{{
			Model: "nomic-embed", Backend: "metal", Mode: "embed", BatchSize: 16,
			Arms: []bpeArmResult{
				{Engine: "goinfer", Block: 0, Rates: []float64{200, 202, 201}, ColdStartMS: &csG, SampleVec: []float64{1, 0}},
				{Engine: "llamacpp", Block: 0, Rates: []float64{100, 101, 100}, ColdStartMS: &csP, SampleVec: []float64{1, 0}},
			},
		}},
	}
	p := filepath.Join(dir, "embed.json")
	raw, _ := json.Marshal(doc)
	if err := os.WriteFile(p, raw, 0o644); err != nil {
		t.Fatal(err)
	}
	rows, _, graded, err := bpgGradeFile(p)
	if err != nil || !graded || len(rows) != 1 {
		t.Fatalf("bpgGradeFile: graded=%v len=%d err=%v", graded, len(rows), err)
	}
	b, _ := json.Marshal(rows[0])
	var got map[string]any
	_ = json.Unmarshal(b, &got)
	if got["outcome"] != "AHEAD" || got["median"] != 2.0 || got["cosine_sim"] != 1.0 || got["cold_start_label"] != "AHEAD" {
		t.Errorf("unexpected embed graded row: %s", b)
	}
}

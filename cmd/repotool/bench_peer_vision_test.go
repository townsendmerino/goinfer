package main

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestBenchPeerVision_fakeServers(t *testing.T) {
	makeOpenAI := func(firstDelay, stepDelay time.Duration, nToks int) *httptest.Server {
		return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			fl, _ := w.(http.Flusher)
			time.Sleep(firstDelay)
			for i := range nToks {
				if i > 0 {
					time.Sleep(stepDelay)
				}
				fmt.Fprintf(w, "data: {\"choices\":[{\"delta\":{\"content\":\"tok%d \"}}]}\n\n", i)
				if fl != nil {
					fl.Flush()
				}
			}
			fmt.Fprintf(w, "data: {\"choices\":[],\"usage\":{\"completion_tokens\":%d}}\n\n", nToks)
			fmt.Fprint(w, "data: [DONE]\n\n")
			if fl != nil {
				fl.Flush()
			}
		}))
	}

	gSrv := makeOpenAI(5*time.Millisecond, 2*time.Millisecond, 4)
	defer gSrv.Close()
	lSrv := makeOpenAI(12*time.Millisecond, 4*time.Millisecond, 4)
	defer lSrv.Close()

	images := []string{"img0", "img1", "img2", "img3"}
	opts := bpvOpts{Backend: "metal", NGen: 4, Ctx: 2048, Runs: 3}
	gRes := bpvMeasureEndpoint(opts, "goinfer", gSrv.URL+"/v1/chat/completions", images, 0, time.Now(), nil)
	lRes := bpvMeasureEndpoint(opts, "llamacpp", lSrv.URL+"/v1/chat/completions", images, 0, time.Now(), nil)
	if gRes.Error != "" || lRes.Error != "" {
		t.Fatalf("vision errors: goinfer=%q llamacpp=%q", gRes.Error, lRes.Error)
	}
	if len(gRes.TTFTMS) != 3 || len(gRes.DecodeTPS) != 3 || gRes.Tokens != 12 {
		t.Fatalf("unexpected goinfer vision result: %+v", gRes)
	}
	if gRes.ColdStartMS == nil || *gRes.ColdStartMS <= 0 {
		t.Fatalf("missing cold_start_ms: %+v", gRes)
	}
}

func TestBenchPeerGrade_vision(t *testing.T) {
	dir := t.TempDir()
	csG, csP := 300.0, 600.0
	doc := bpvDoc{
		Kind:   "bench-peer-vision",
		Header: map[string]any{"backend": "metal"},
		Cells: []bpvCell{{
			Model: "gemma-3-4b", Backend: "metal", NGen: 64, Ctx: 4096,
			Arms: []bpvArmResult{
				{Engine: "goinfer", Block: 0, TTFTMS: []float64{100, 101, 100}, DecodeTPS: []float64{60, 61, 60}, Tokens: 192, ColdStartMS: &csG},
				{Engine: "llamacpp", Block: 0, TTFTMS: []float64{200, 202, 200}, DecodeTPS: []float64{30, 30.5, 30}, Tokens: 192, ColdStartMS: &csP},
			},
		}},
	}
	p := filepath.Join(dir, "vision.json")
	raw, _ := json.Marshal(doc)
	if err := os.WriteFile(p, raw, 0o644); err != nil {
		t.Fatal(err)
	}
	rows, _, graded, err := bpgGradeFile(p)
	if err != nil || !graded || len(rows) != 2 {
		t.Fatalf("bpgGradeFile: graded=%v len=%d err=%v", graded, len(rows), err)
	}
	byPhase := map[string]map[string]any{}
	for _, r := range rows {
		b, _ := json.Marshal(r)
		var m map[string]any
		_ = json.Unmarshal(b, &m)
		byPhase[m["phase"].(string)] = m
	}
	if r := byPhase["vision_ttft"]; r["outcome"] != "AHEAD" || r["median"] != 2.0 || r["cold_start_label"] != "AHEAD" {
		t.Errorf("vision_ttft: got %v", r)
	}
	if r := byPhase["vision_decode"]; r["outcome"] != "AHEAD" || r["median"] != 2.0 {
		t.Errorf("vision_decode: got %v", r)
	}
}

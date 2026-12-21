package serveapp

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/internal/clairic"
)

type fakeClairicBackbone struct {
	hidden int
}

func (f fakeClairicBackbone) HiddenSize() int { return f.hidden }

func (f fakeClairicBackbone) PromptHiddenAll(_ context.Context, ids []int) ([][]float32, error) {
	rows := make([][]float32, len(ids))
	for i, id := range ids {
		row := make([]float32, f.hidden)
		for j := range f.hidden {
			row[j] = float32(((i+1)*13+(id+1)*7+(j+1)*3)%19-9) * 0.1
		}
		rows[i] = row
	}
	return rows, nil
}

type fakeClairicTok struct{}

func (fakeClairicTok) Encode(text string, _ bool) ([]int, error) {
	if text == "" {
		return nil, nil
	}
	ids := make([]int, 0, len(text))
	for _, r := range text {
		ids = append(ids, int(r))
	}
	return ids, nil
}

func (fakeClairicTok) Decode(ids []int) (string, error) {
	var b strings.Builder
	for _, id := range ids {
		b.WriteRune(rune(id))
	}
	return b.String(), nil
}

func TestSystemOne_clairicEndToEnd(t *testing.T) {
	headDir := filepath.Join("..", "..", "clairic", "testdata", "tiny-head")
	head, err := clairic.LoadHead(headDir)
	if err != nil {
		t.Fatalf("LoadHead: %v", err)
	}
	cm, err := clairic.NewModel(fakeClairicBackbone{hidden: head.Cfg.HiddenSize}, head, fakeClairicTok{}, 4096)
	if err != nil {
		t.Fatalf("NewModel: %v", err)
	}
	lm := &loadedModel{
		modelIdentity: modelIdentity{
			name: "clairic-tiny",
		},
		decisions: decisionState{clairic: cm},
	}
	srv := &server{
		models: map[string]*loadedModel{"clairic-tiny": lm},
	}
	mux := http.NewServeMux()
	mux.HandleFunc("POST /v1/systemone", srv.handleSystemOne)
	mux.HandleFunc("GET /v1/models", srv.handleModels)
	ts := httptest.NewServer(mux)
	defer ts.Close()

	// 1. Valid extraction request returns HTTP 200 with typed answers and usage.
	reqBody := `{
		"model": "clairic-tiny",
		"state": "Invoice #1042 from Acme Corp, total $89.50 due 2026-12-31 at 14:30.",
		"fields": {
			"vendor": {"type": "text", "instructions": "Vendor name"},
			"total": {"type": "number", "decimals": 2, "unit": "USD"},
			"due_date": {"type": "date"},
			"due_time": {"type": "time"},
			"risk": {"type": "estimate", "min": 0, "max": 100},
			"tags": {"type": "list", "items": "text"}
		},
		"options": {"return_state_text": true}
	}`
	resp, err := http.Post(ts.URL+"/v1/systemone", "application/json", bytes.NewBufferString(reqBody))
	if err != nil {
		t.Fatalf("POST /v1/systemone: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}
	var got struct {
		Model     string                    `json:"model"`
		Answers   map[string]map[string]any `json:"answers"`
		Truncated bool                      `json:"truncated"`
		StateText string                    `json:"state_text"`
		Usage     clairic.ExtractUsage      `json:"usage"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&got); err != nil {
		t.Fatalf("decode response: %v", err)
	}
	if got.Model != "clairic-tiny" || got.Truncated || got.Usage.Passes != 1 || got.Usage.StateTokens == 0 {
		t.Fatalf("unexpected envelope: %+v", got)
	}
	if got.StateText == "" {
		t.Fatal("return_state_text=true returned empty state_text")
	}
	for _, field := range []string{"vendor", "total", "due_date", "due_time", "risk", "tags"} {
		if _, ok := got.Answers[field]; !ok {
			t.Errorf("missing answer for field %q", field)
		}
	}

	// 3. Invalid field type returns HTTP 422.
	badResp, err := http.Post(ts.URL+"/v1/systemone", "application/json",
		bytes.NewBufferString(`{"model":"clairic-tiny","state":"hello","fields":{"x":{"type":"bogus"}}}`))
	if err != nil {
		t.Fatalf("POST bad request: %v", err)
	}
	defer badResp.Body.Close()
	if badResp.StatusCode != http.StatusUnprocessableEntity {
		t.Fatalf("bad field type status = %d, want 422", badResp.StatusCode)
	}
}
